"""WebKit bridge walks and native accessibility trees, converted to the shared snapshot format."""

import json
import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch

import dom_scout
from dom_scout import engine
from dom_scout.ax import MAX_AX_NODES, _ax_page, _ax_walk, ax_tree_to_snapshot, ax_tree_to_tiles, \
    capture_macos_ax_tree
from dom_scout.cdp import extract_from_page, extract_tiled_from_page
from dom_scout.graph import REL_LABEL, ROLE_TO_ID, _extract_tiles, _is_interactive, _role
from dom_scout.models import DOMScoutV4
from dom_scout.types import DOMSnapshot
from dom_scout.webkit import MAX_WALK_BYTES, MAX_WALK_CHUNKS, MAX_WALK_DEPTH, _tile_graphs, extract_from_walk, \
    walk_script
from test_browser_e2e import chromium, page  # noqa: F401  (shared live-browser fixtures)
from test_interfaces import model_config
from test_zoom import bundle, models  # noqa: F401  (stubbed engine fixtures)

SECRET = "hunter2-must-not-leak"


def _walk_dict():
    return {"els": [
        {"tag": "html", "attrs": {}, "parent": -1, "depth": 0, "t0": 0, "t1": 2, "bb": [0, 0, 800, 600]},
        {"tag": "h1", "attrs": {}, "parent": 0, "depth": 1, "t0": 0, "t1": 1, "bb": [0, 0, 800, 40]},
        {"tag": "button", "attrs": {"id": "go", "onmouseover": "x()"}, "parent": 0, "depth": 1,
         "t0": 1, "t1": 2, "bb": [10, 50, 80, 30]},
    ], "chunks": ["Orders", "Go"], "url": "https://example.com/", "title": "Orders", "website": "example.com"}


def _acts(snapshots):
    return [n for s in snapshots for n in s.nodes if n.is_act]


class TestWalkPayload:
    def test_script_is_an_expression(self):
        script = walk_script()
        assert script.startswith("((") and script.endswith("(true)).data")
        assert walk_script(tiled=False).endswith("(false)).data")
        with pytest.raises(ValueError):
            walk_script(tiled=1)

    @pytest.mark.parametrize("encode", [lambda w: w, json.dumps, lambda w: json.dumps(w).encode()])
    def test_payload_types(self, encode):
        snap = extract_from_walk(encode(_walk_dict()), tiled=False)
        assert isinstance(snap, DOMSnapshot)
        assert (snap.url, snap.title, snap.website) == ("https://example.com/", "Orders", "example.com")
        [button] = [n for n in snap.nodes if n.is_act]
        assert (button.text, button.ctx_text, button.bbox) == ("Go", "Orders", [10, 50, 80, 30])
        tiles = extract_from_walk(encode(_walk_dict()))
        assert isinstance(tiles, list) and [n.text for n in _acts(tiles)] == ["Go"]

    def test_unknown_attributes_are_dropped(self):
        walk = _walk_dict()
        walk["els"][2]["attrs"].update(backend_node_id="forged", bounding_box_rect="0,0,1,1")
        [button] = [n for n in extract_from_walk(walk, tiled=False).nodes if n.is_act]
        assert button.backend_node_id == "2"

    @pytest.mark.parametrize("change", [
        lambda w: w.pop("els"), lambda w: w.update(chunks="Go"), lambda w: w.update(chunks=[1]),
        lambda w: w.update(els={}), lambda w: w["els"].append("x"), lambda w: w.update(title=None),
        lambda w: w["els"][1].update(parent=1), lambda w: w["els"][1].update(parent=5),
        lambda w: w["els"][1].update(parent=True), lambda w: w["els"][1].update(depth=-1),
        lambda w: w["els"][1].update(t0=2, t1=1), lambda w: w["els"][1].update(t1=3),
        lambda w: w["els"][1].update(t0=-1), lambda w: w["els"][1].update(bb=[0, 0, 1]),
        lambda w: w["els"][1].update(bb=[0, 0, 1, math.nan]), lambda w: w["els"][1].update(bb=[0, 0, True, 1]),
        lambda w: w["els"][1].update(tag=""), lambda w: w["els"][1].update(tag="x" * 129),
        lambda w: w["els"][1].update(attrs={"id": 1}), lambda w: w["els"][1].update(attrs=[]),
        lambda w: w["els"][1].update(scope=-1), lambda w: w.update(chunkScopes=[0]),
        lambda w: w.update(chunkScopes=[0, "1"]), lambda w: w.update(chunks=["x" * MAX_WALK_BYTES, "Go"]),
    ])
    def test_rejects_malformed_walks(self, change):
        walk = _walk_dict()
        change(walk)
        with pytest.raises(ValueError):
            extract_from_walk(walk, tiled=False)

    @pytest.mark.parametrize("payload", [
        "", "[]", "{", '{"els": [], "chunks": [], "x": NaN}', "[" * 100000 + "]" * 100000, 42, None,
        " " * (MAX_WALK_BYTES + 1),
    ])
    def test_rejects_bad_json(self, payload):
        with pytest.raises(ValueError):
            extract_from_walk(payload)

    def test_errors_do_not_echo_payload(self):
        walk = _walk_dict()
        walk["els"][1]["tag"] = SECRET * 20
        with pytest.raises(ValueError) as exc:
            extract_from_walk(walk)
        assert SECRET not in str(exc.value)

    @pytest.mark.parametrize("kwargs", [dict(max_act=0), dict(max_act=257), dict(max_nodes=513),
                                        dict(max_tiles=0), dict(tiled=None), dict(max_act=True)])
    def test_rejects_bad_limits(self, kwargs):
        with pytest.raises(ValueError):
            extract_from_walk(_walk_dict(), **kwargs)

    @staticmethod
    def _chain(n):
        return {"els": [{"tag": "div", "attrs": {}, "parent": i - 1, "depth": i, "t0": 0, "t1": 0, "bb": None}
                        for i in range(n)], "chunks": []}

    def test_ancestry_depth_is_bounded(self):
        extract_from_walk(self._chain(MAX_WALK_DEPTH + 1), tiled=False)
        for walk in (self._chain(MAX_WALK_DEPTH + 2), self._chain(5000)):
            with pytest.raises(ValueError):
                extract_from_walk(walk, tiled=False)
        # The declared depth must match the parent chain, so it cannot hide a deep one.
        for n in (3, 2000):
            walk = self._chain(n)
            for row in walk["els"][1:]:
                row["depth"] = 1
            with pytest.raises(ValueError):
                extract_from_walk(walk, tiled=False)

    def test_chunk_count_is_bounded(self):
        walk = _walk_dict()
        walk["chunks"] += [""] * (MAX_WALK_CHUNKS - len(walk["chunks"]))
        assert len(extract_from_walk(walk, tiled=False).nodes) > 0
        walk["chunks"].append("")
        with pytest.raises(ValueError, match="text chunks"):
            extract_from_walk(walk, tiled=False)

    @pytest.mark.parametrize("value", [10 ** 400, -(10 ** 400), 10 ** 10, 2 ** 1024],
                             ids=["1e400", "-1e400", "1e10", "2^1024"])
    def test_huge_coordinates_raise_value_error(self, value):
        walk = _walk_dict()
        walk["els"][2]["bb"] = [0, value, 80, 30]
        for payload in (walk, json.dumps(walk)):
            with pytest.raises(ValueError):  # never OverflowError
                extract_from_walk(payload, tiled=False)

    def test_tile_node_cap(self):
        els = [{"tag": "body", "attrs": {}, "parent": -1, "depth": 0, "t0": 0, "t1": 40, "bb": [0, 0, 800, 2000]}]
        for i in range(40):
            els.append({"tag": "button", "attrs": {}, "parent": 0, "depth": 1, "t0": i, "t1": i + 1,
                        "bb": [0, 40 * i, 80, 30]})
        walk = {"els": els, "chunks": [f"Item {i}" for i in range(40)]}
        tiles = extract_from_walk(walk, max_act=16, max_nodes=10)
        assert [t.n_act for t in tiles] == [10, 10, 10, 10]
        assert all(len(t.nodes) <= 10 for t in tiles)
        assert len({n.backend_node_id for n in _acts(tiles)}) == 40


class TestWebKitBridgeLive:
    def _shadow_frame_page(self, page):
        page.set_content("""<h2>Main heading</h2><label for="q">Main label</label><input id="q">
            <div id="host"></div><i class="icon-trash" style="display:inline-block;width:16px;height:16px"></i>
            <iframe style="width:500px;height:200px"></iframe><button>After frame</button>""")
        page.evaluate("""() => {
            const shadow = document.querySelector('#host').attachShadow({mode:'open'});
            const frame = document.querySelector('iframe').contentDocument.body;
            for (const [root, name] of [[shadow, 'shadow'], [frame, 'frame']]) {
                root.innerHTML = '<label for="q">Label in ' + name + '</label><input id="q">' +
                    '<h2>Inside ' + name + '</h2><button>In ' + name + '</button>';
            }
        }""")

    @pytest.mark.parametrize("tiled", [False, True])
    def test_bridge_matches_playwright_capture(self, page, tiled):
        self._shadow_frame_page(page)
        payload = page.evaluate(walk_script(tiled=tiled))
        assert isinstance(payload, str)
        if tiled:
            assert extract_from_walk(payload, max_act=3) == extract_tiled_from_page(page, tile_size=3)
            assert extract_from_walk(payload) == extract_tiled_from_page(page)
        else:
            assert extract_from_walk(payload, tiled=False) == extract_from_page(page)

    def test_bridge_keeps_tree_local_scopes(self, page):
        self._shadow_frame_page(page)
        walk = json.loads(page.evaluate(walk_script()))
        assert walk["chunkScopes"] and {e.get("scope", 0) for e in walk["els"]} == {0, 1, 2}
        labels, headings = [], {}
        for tile in extract_from_walk(walk, max_act=2):
            for node in (n for n in tile.nodes if n.is_act):
                sources = [tile.nodes[s].text for s, d, r in tile.edges if d == node.node_idx and r == REL_LABEL]
                (labels.append(sources) if node.tag == "input" else headings.__setitem__(node.text, sources))
                if node.text == "After frame":
                    assert "Inside" not in node.ctx_text and "Label in" not in node.ctx_text
        assert labels == [["Main heading", "Main label"], ["Label in shadow"], ["Label in frame"]]
        assert headings["In shadow"] == ["Inside shadow"] and headings["In frame"] == ["Inside frame"]
        assert headings["After frame"] == ["Main heading"]
        # Tiled walks keep classes so icon-only controls get a readable hint.
        assert "icon trash" in [n.text for n in _acts(extract_from_walk(walk))]

    def test_check_visibility_fallback(self, page):
        page.set_content("""<style>button{display:block;width:120px;height:30px}</style>
            <button>Visible</button><button style="display:none">Display none</button>
            <button style="visibility:hidden">Visibility hidden</button>
            <button style="opacity:0">Opacity zero</button>
            <div style="opacity:0"><button>Faded parent</button></div>
            <div style="visibility:hidden"><button>Hidden parent</button></div>
            <div style="visibility:hidden"><button style="visibility:visible">Visible child</button></div>
            <button style="opacity:0.2">Translucent</button>
            <div id="host" style="opacity:0"></div><div id="open"></div>
            <iframe style="width:400px;height:200px"></iframe>""")
        page.evaluate("""() => {
            document.querySelector('#host').attachShadow({mode:'open'}).innerHTML =
                '<button style="display:block;width:90px;height:20px">Faded host</button>';
            document.querySelector('#open').attachShadow({mode:'open'}).innerHTML =
                '<button style="display:block;width:90px;height:20px">Shadow shown</button>' +
                '<button style="display:block;width:90px;height:20px;opacity:0">Shadow faded</button>';
            document.querySelector('iframe').contentDocument.body.innerHTML =
                '<button>Frame shown</button><button style="visibility:hidden">Frame hidden</button>';
        }""")

        def classify():
            snap = extract_from_walk(page.evaluate(walk_script(tiled=False)), tiled=False)
            return {n.text: n.visible for n in snap.nodes if n.is_act}

        native = classify()
        page.evaluate("""() => {
            for (const win of [window, document.querySelector('iframe').contentWindow]) {
                win.Element.prototype.checkVisibility = undefined;
            }
        }""")
        assert page.evaluate("typeof document.body.checkVisibility") == "undefined"
        fallback = classify()
        expected = {"Visible": True, "Display none": False, "Visibility hidden": False, "Opacity zero": False,
                    "Faded parent": False, "Hidden parent": False, "Visible child": True, "Translucent": True,
                    "Faded host": False, "Shadow shown": True, "Shadow faded": False,
                    "Frame shown": True, "Frame hidden": False}
        assert native == expected
        assert fallback == expected

    def test_check_visibility_fallback_follows_slots(self, page):
        page.set_content("""<style>button{display:block;width:120px;height:30px}</style>
            <div id="faded"><button>Slotted faded</button></div>
            <div id="hidden"><button>Slotted hidden</button></div>
            <div id="nested"><span><button>Nested faded</button></span></div>
            <div id="shown"><button>Slotted shown</button></div>""")
        page.evaluate("""() => {
            const wrappers = {faded: 'opacity:0', hidden: 'visibility:hidden', nested: 'opacity:0', shown: ''};
            for (const [id, style] of Object.entries(wrappers)) {
                document.getElementById(id).attachShadow({mode: 'open'}).innerHTML =
                    '<section style="' + style + '"><div><slot></slot></div></section>';
            }
        }""")

        def classify():
            snap = extract_from_walk(page.evaluate(walk_script(tiled=False)), tiled=False)
            return {n.text: n.visible for n in snap.nodes if n.is_act}

        expected = {"Slotted faded": False, "Slotted hidden": False, "Nested faded": False, "Slotted shown": True}
        assert classify() == expected
        page.evaluate("() => { Element.prototype.checkVisibility = undefined; }")
        assert page.evaluate("typeof document.body.checkVisibility") == "undefined"
        assert classify() == expected


def _el(role, frame=None, children=(), **fields):
    node = dict(fields, role=role)
    if frame is not None:
        node["frame"] = frame
    if children:
        node["children"] = list(children)
    return node


def mail_tree(rows=60, sheet=True):
    """A dense Mail-like window, offset on screen, with nested wrappers and a modal sheet."""
    ox, oy, width, height = 300.0, 120.0, 1200.0, 800.0

    def f(x, y, w, h):
        return [ox + x, oy + y, w, h]

    def text(value, frame):
        return _el("AXStaticText", frame, value=value)

    def wrap(child, depth, frame):
        for _ in range(depth):
            child = _el("AXGroup", frame, [child])
        return child

    chrome = [_el("AXButton", f(8 + 20 * i, 8, 14, 14), subrole=sub, description=desc)
              for i, (sub, desc) in enumerate([("AXCloseButton", "close button"),
                                               ("AXMinimizeButton", "minimize button"),
                                               ("AXFullScreenButton", "full screen button")])]
    toolbar = _el("AXToolbar", f(0, 28, width, 52), [
        _el("AXButton", f(80, 40, 40, 28), description="Get Mail"),
        _el("AXButton", f(130, 40, 40, 28), description="Compose"),
        _el("AXButton", f(180, 40, 40, 28), title="Reply"),
        _el("AXButton", f(230, 40, 40, 28), title="Delete"),
        _el("AXButton", f(280, 40, 40, 28), title="Archive", enabled=False),
        _el("AXPopUpButton", f(340, 40, 120, 28), title="Sort by", value="Date"),
        _el("AXTextField", f(980, 40, 200, 28), subrole="AXSearchField", placeholder="Search"),
    ])
    names = ["Inbox", "Drafts", "Sent", "Junk", "Trash", "Archive"] + [f"Folder {i}" for i in range(14)]
    outline_rows = []
    for i, name in enumerate(names):
        y = 100 + 24 * i
        cells = [_el("AXCell", f(0, y, 220, 24), [text(name, f(24, y + 2, 150, 20))])]
        if i in (0, 6):
            cells.insert(0, _el("AXDisclosureTriangle", f(4, y + 4, 16, 16), description="disclosure", value=1))
        outline_rows.append(_el("AXOutlineRow", f(0, y, 220, 24), cells, selected=i == 0))
    sidebar = _el("AXScrollArea", f(0, 80, 220, 480),
                  [_el("AXOutline", f(0, 80, 220, 480), outline_rows, description="Mailboxes")])
    header = _el("AXGroup", f(230, 80, 960, 30), [
        _el("AXButton", f(230 + 200 * i, 80, 200, 30), subrole="AXSortButton", title=t)
        for i, t in enumerate(["From", "Subject", "Date"])])
    message_rows = []
    for i in range(rows):
        y = 110 + 30 * i
        message_rows.append(_el("AXRow", f(230, y, 960, 30), [
            _el("AXCell", f(230, y, 200, 30), [text(f"Sender {i}", f(234, y + 5, 190, 20))]),
            _el("AXCell", f(430, y, 400, 30), [text(f"Subject line {i}", f(434, y + 5, 390, 20))]),
            _el("AXCell", f(830, y, 120, 30), [text(f"Dec {i % 28 + 1}", f(834, y + 5, 110, 20))]),
            _el("AXCell", f(950, y, 220, 30), [_el("AXButton", f(955, y + 3, 50, 24), title="Edit"),
                                                _el("AXButton", f(1010, y + 3, 60, 24), title="Delete")]),
        ]))
    table = _el("AXTable", f(230, 80, 960, 480), [header, *message_rows], description="Messages")
    messages = _el("AXScrollArea", f(230, 80, 960, 480), [wrap(table, 3, f(230, 80, 960, 480))])
    account = _el("AXGroup", f(230, 570, 960, 220), [
        text("Email:", f(240, 580, 80, 20)),
        _el("AXTextField", f(330, 578, 300, 24), label="Email", value="user@example.com", required=True),
        text("Password:", f(240, 610, 80, 20)),
        _el("AXSecureTextField", f(330, 608, 300, 24), title="Password", value=SECRET),
        _el("AXTextField", f(330, 638, 300, 24), subrole="AXSecureTextField", label="Confirm password",
            value=SECRET, children=[text(SECRET, f(330, 638, 300, 24))]),
        _el("AXCheckBox", f(660, 580, 200, 20), title="Remember me", value=1),
        _el("AXCheckBox", f(660, 610, 200, 20), subrole="AXSwitch", title="Sync drafts", value=0),
        _el("AXRadioGroup", f(660, 640, 300, 40), [
            _el("AXRadioButton", f(660, 640, 140, 20), title="Plain text", value=1),
            _el("AXRadioButton", f(810, 640, 140, 20), title="Rich text", value=0)]),
        _el("AXSlider", f(330, 700, 200, 20), title="Font size", value=13),
        _el("AXIncrementor", f(560, 700, 40, 20), description="Check every", value=5),
    ], title="Account Settings")
    content = _el("AXSplitGroup", f(0, 80, width, 720), [sidebar, _el("AXSplitGroup", f(220, 80, 980, 720),
                                                                       [messages, account])])
    children = [*chrome, toolbar, content]
    if sheet:
        children.append(_el("AXSheet", f(350, 28, 500, 160), [
            text("This message will be moved to the Trash.", f(370, 70, 460, 20)),
            _el("AXButton", f(620, 140, 90, 28), title="Cancel"),
            _el("AXButton", f(720, 140, 90, 28), title="Delete"),
        ], title="Remove this message?"))
    return _el("AXWindow", [ox, oy, width, height], children, title="Inbox - 60 messages",
               app="Mail", window_title="Inbox - 60 messages")


def _count(tree):
    stack, total = [tree], 0
    while stack:
        node = stack.pop()
        total += 1
        stack.extend(node.get("children", []))
    return total


def _by_text(snap):
    out = {}
    for n in snap.nodes:
        if n.is_act:
            out.setdefault(n.text, []).append(n)
    return out


class TestAXAdapter:
    def test_fixture_is_dense(self):
        assert _count(mail_tree()) > 600

    def test_snapshot_contract(self):
        snap = ax_tree_to_snapshot(mail_tree())
        assert DOMSnapshot.from_json(snap.to_json()) == snap
        assert snap.n_act <= 256 and len(snap.nodes) <= 512
        assert (snap.website, snap.title, snap.url) == ("Mail", "Inbox - 60 messages", "")
        for n in snap.nodes:
            assert len(n.flags) == 8 and len(n.geom) == 8 and all(0 <= g <= 1 for g in n.geom)
            assert n.role_id == ROLE_TO_ID[n.role]
        assert len({n.backend_node_id for n in snap.nodes}) == len(snap.nodes)
        small = ax_tree_to_snapshot(mail_tree(), max_act=20, max_nodes=40)
        assert small.n_act == 20 and len(small.nodes) <= 40

    def test_secrets_never_leave_secure_fields(self):
        tree = mail_tree()
        outputs = [ax_tree_to_snapshot(tree), *ax_tree_to_tiles(tree), *ax_tree_to_tiles(tree, tile_size=16)]
        for snap in outputs:
            assert SECRET not in snap.to_json()
        acts = _by_text(outputs[0])
        for label in ("Password", "Confirm password"):
            [field] = acts[label]
            assert (field.role, field.tag) == ("textbox", "input")
            assert field.flags[6] == 0.0
        assert SECRET not in json.dumps(_ax_walk(tree)[0])
        alias = _el("frame", [0, 0, 400, 300], [_el("password text", [10, 10, 200, 20], label="PIN", value=SECRET),
                                               _el("Edit", [10, 40, 200, 20], label="Notes", password=True,
                                                   value=SECRET)])
        snap = ax_tree_to_snapshot(alias)
        assert SECRET not in snap.to_json() and [n.text for n in snap.nodes if n.is_act] == ["PIN", "Notes"]

    def test_roles_states_and_geometry(self):
        snap = ax_tree_to_snapshot(mail_tree())
        acts = _by_text(snap)
        [email] = acts["Email user@example.com"]
        assert email.role == "textbox" and email.flags[6] == 1.0 and email.flags[7] == 1.0
        assert acts["Remember me"][0].role == "checkbox" and acts["Remember me"][0].flags[3] == 1.0
        assert acts["Sync drafts"][0].role == "switch" and acts["Sync drafts"][0].flags[3] == 0.0
        assert [n.flags[3] for n in acts["Plain text"] + acts["Rich text"]] == [1.0, 0.0]
        assert acts["Archive"][0].flags[2] == 0.0 and acts["Reply"][0].flags[2] == 1.0
        assert acts["Sort by Date"][0].role == "combobox"
        assert acts["Search"][0].role == "searchbox"
        assert acts["Font size 13"][0].role == "slider" and acts["Check every 5"][0].role == "spinbutton"
        inbox = acts["Inbox"][0]
        assert inbox.role == "option" and inbox.flags[4] == 1.0
        assert inbox.bbox == [0.0, 100.0, 220.0, 24.0]
        triangles = acts["disclosure"]
        assert len(triangles) == 2 and all(t.role == "button" and t.flags[5] == 1.0 for t in triangles)
        assert {n.role for n in snap.nodes if not n.is_act} >= {"main", "dialog", "header", "table", "row",
                                                                 "cell", "heading", "section"}
        # Rows scrolled out of the message list have no box. The window starts at the origin.
        visible = {n.ctx_text.split(" > ")[-1].split()[1] for n in acts["Edit"] if n.visible}
        assert visible == {str(i) for i in range(15)}
        assert all(n.bbox is None for n in acts["Edit"] if not n.visible)
        assert acts["close button"][0].bbox == [8.0, 8.0, 14.0, 14.0]

    def test_wrappers_collapse_and_containers_remain(self):
        walk, paths = _ax_walk(mail_tree())
        tags = [e["tag"] for e in walk["els"]]
        groups = [e for e in walk["els"] if e["tag"] == "group"]
        assert groups and all(e["attrs"].get("aria-label") for e in groups)
        assert tags.count("group") == 1  # only the titled settings group
        table = tags.index("table")
        assert tags[walk["els"][table]["parent"]] == "window"
        row = tags.index("row", table)
        assert walk["els"][row]["parent"] == table and walk["els"][row]["depth"] == 2
        assert len(paths) == len(set(paths)) == len(walk["els"])
        assert all(n["tag"] != "statictext" or walk["chunks"][n["t0"]] for n in walk["els"])

    def test_row_and_section_context(self):
        tree = mail_tree()
        for snaps in ([ax_tree_to_snapshot(tree)], ax_tree_to_tiles(tree, tile_size=32)):
            acts = [n for s in snaps for n in s.nodes if n.is_act]
            row_deletes = [n for n in acts if n.text == "Delete" and "Sender" in n.ctx_text]
            assert len(row_deletes) == 60
            assert len({n.ctx_text for n in row_deletes}) == 60
            for i, n in enumerate(sorted(row_deletes, key=lambda n: int(n.ctx_text.split("Sender ")[1].split()[0]))):
                assert f"Sender {i} Subject line {i}" in n.ctx_text and "Inbox - 60 messages" in n.ctx_text
            [toolbar] = [n for n in acts if n.text == "Delete" and n.ctx_text.startswith("Inbox - 60")
                         and "Sender" not in n.ctx_text and "Remove" not in n.ctx_text]
            [modal] = [n for n in acts if n.text == "Delete" and "Remove this message?" in n.ctx_text]
            assert "Sender" not in modal.ctx_text and "Inbox" not in modal.ctx_text
            assert "Account Settings" in next(n for n in acts if n.text == "Remember me").ctx_text
        snap = ax_tree_to_snapshot(tree)
        [modal] = [n for n in snap.nodes if n.is_act and n.text == "Delete" and "Remove" in n.ctx_text]
        sources = {snap.nodes[s].text for s, d, r in snap.edges if d == modal.node_idx and r == REL_LABEL}
        assert sources == {"Remove this message?"}
        parents = [s for s, d, r in snap.edges if d == modal.node_idx and r == 0]
        assert [snap.nodes[p].role for p in parents] == ["dialog"]

    def test_tiles_are_disjoint_and_bounded(self):
        tree = mail_tree()
        full = ax_tree_to_snapshot(tree)
        tiles = ax_tree_to_tiles(tree, tile_size=48)
        assert len(tiles) == math.ceil(full.n_act / 48) and all(t.n_act <= 48 for t in tiles)
        ids = [n.backend_node_id for n in _acts(tiles)]
        assert len(ids) == len(set(ids)) == full.n_act
        assert set(ids) == {n.backend_node_id for n in full.nodes if n.is_act}
        assert all(len(t.nodes) <= 512 and t.website == "Mail" for t in tiles)
        capped = ax_tree_to_tiles(tree, tile_size=48, max_tiles=2, max_nodes=64)
        assert len(capped) == 2 and all(len(t.nodes) <= 64 and t.n_act == 48 for t in capped)
        page, _ = _ax_page(tree)
        assert _tile_graphs(page, 48, 6) == _extract_tiles(page, 48, 6)

    @pytest.mark.parametrize("role,subrole", [
        ("axsecuretextfield", ""), ("SecureTextField", ""), (" AXSecureTextField", ""),
        ("AXTextField", "axsecuretextfield"), ("AXTextField", " AXSecureTextField "), ("ROLE_PASSWORD_TEXT", ""),
        ("PasswordBox", ""), ("AXCustomSecureField", ""), ("AXStaticText", "AXPasswordLabel"),
    ])
    def test_secure_detection_fails_closed(self, role, subrole):
        tree = _el("AXWindow", [0, 0, 400, 300], [
            _el(role, [10, 10, 200, 20], subrole=subrole, value=SECRET, children=[_el("AXStaticText", value=SECRET)]),
            _el("AXButton", [10, 40, 80, 20], title="Sign in")])
        assert SECRET not in json.dumps(_ax_walk(tree)[0])
        assert SECRET not in ax_tree_to_snapshot(tree).to_json()

    @pytest.mark.parametrize("role,subrole,expected,is_act", [
        ("AXButton", "", "button", True), ("AXMenuButton", "", "button", True),
        ("AXDisclosureTriangle", "", "button", True), ("AXPopUpButton", "", "combobox", True),
        ("AXComboBox", "", "combobox", True), ("AXIncrementor", "", "spinbutton", True),
        ("AXTextField", "", "textbox", True), ("AXTextArea", "", "textarea", True),
        ("AXSearchField", "", "searchbox", True), ("AXCheckBox", "", "checkbox", True),
        ("AXSwitch", "", "switch", True), ("AXCheckBox", "AXSwitch", "switch", True),
        ("AXRadioButton", "", "radio", True), ("AXRadioButton", "AXTabButton", "tab", True),
        ("AXMenuItem", "", "menuitem", True), ("AXMenuBarItem", "", "menuitem", True), ("AXTab", "", "tab", True),
        ("AXLink", "", "link", True), ("AXSlider", "", "slider", True), ("AXOutlineRow", "", "option", True),
        ("AXRow", "", "row", True), ("AXRow", "AXOutlineRow", "option", True), ("AXColorWell", "", "button", True),
        ("AXCell", "", "cell", False), ("AXHeading", "", "heading", False), ("AXStaticText", "", "other", False),
        ("AXImage", "", "other", False), ("AXSheet", "", "dialog", False), ("AXDialog", "", "dialog", False),
        ("AXWindow", "AXDialog", "dialog", False), ("AXToolbar", "", "header", False),
        ("AXGroup", "", "section", False), ("AXList", "", "list", False), ("AXTable", "", "table", False),
        ("AXOutline", "", "list", False), ("AXMenu", "", "list", False), ("AXRadioGroup", "", "list", False),
        ("AXWebArea", "", "article", False), ("AXScrollArea", "", "section", False),
        ("AXSplitGroup", "", "section", False),
    ])
    def test_role_mapping(self, role, subrole, expected, is_act):
        tree = _el("AXWindow", [0, 0, 400, 300], [
            _el(role, [10, 10, 120, 24], subrole=subrole, title="Target", value="Value"),
            _el("AXButton", [10, 200, 80, 20], title="Anchor")])
        page, _ = _ax_page(tree)
        assert page.els[1].attrs["backend_node_id"] == "0.0"
        assert (_role(page.els[1]), _is_interactive(page.els[1])) == (expected, is_act)

    def test_titles_stay_inside_their_container(self):
        tree = _el("AXWindow", [0, 0, 800, 600], [
            _el("AXGroup", [0, 40, 400, 100], [_el("AXButton", [0, 70, 80, 20], title="Inside")], title="Box Title"),
            _el("AXButton", [0, 200, 80, 20], title="After"),
            _el("AXSheet", [100, 0, 300, 150], [_el("AXButton", [120, 100, 80, 20], title="OK")], title="Sheet"),
            _el("AXButton", [0, 300, 80, 20], title="Last")], title="Window")
        snap = ax_tree_to_snapshot(tree)
        acts = {n.text: n for n in snap.nodes if n.is_act}
        headings = {name: {snap.nodes[s].text for s, d, r in snap.edges if d == node.node_idx and r == REL_LABEL}
                    for name, node in acts.items()}
        assert headings == {"Inside": {"Box Title"}, "After": {"Window"}, "OK": {"Sheet"}, "Last": {"Window"}}
        assert "Box Title" not in acts["After"].ctx_text and "Sheet" not in acts["Last"].ctx_text

    def test_modal_boxes_are_not_clipped_by_the_window(self):
        tree = _el("AXWindow", [0, 0, 400, 300], [
            _el("AXPopover", [350, 250, 200, 120], [_el("AXButton", [450, 340, 80, 20], title="Outside")]),
            _el("AXButton", [390, 320, 80, 20], title="Clipped")], title="Window")
        acts = {n.text: n.bbox for n in ax_tree_to_snapshot(tree).nodes if n.is_act}
        assert acts == {"Outside": [450.0, 340.0, 80.0, 20.0], "Clipped": None}

    def test_stubbed_engine_ranks_native_tiles(self, models, bundle, monkeypatch):
        class OrderScout:
            score_tiles = DOMScoutV4.score_tiles

            def score(self, record, tok):
                return torch.arange(record["n_act"], dtype=torch.float32)

        monkeypatch.setattr(engine, "DOMScoutV4", lambda *a, **kw: OrderScout())
        agent = dom_scout.DOMScout(bundle, device="cpu")
        tiles = ax_tree_to_tiles(mail_tree(), tile_size=64)
        result = agent.shortlist(tiles, "Delete the message from Sender 7", top_k=20)
        total = sum(t.n_act for t in tiles)
        assert result.n_act_slots == total and len(result.candidates) == 20
        assert len({c.act_idx for c in result.candidates}) == 20
        assert all(0 <= c.act_idx < total for c in result.candidates)
        ids = [n.backend_node_id for n in _acts(tiles)]
        assert all(ids[c.act_idx] == c.backend_node_id for c in result.candidates)
        assert 0.0 <= result.confidence <= 1.0 and type(result.suggest_full_dom) is bool
        assert result.shortlist_text.startswith("Candidate elements:") and result.compression_ratio > 0
        assert SECRET not in result.to_json()

    def test_aliases_and_generic_json(self):
        tree = _el("Window", {"x": 0, "y": 0, "width": 640, "height": 480}, [
            _el("ControlType.Button", [10, 10, 80, 24], label="OK"),
            _el("push button", [100, 10, 80, 24], label="Cancel"),
            _el("Hyperlink", [10, 50, 80, 20], label="Help"),
            _el("TreeItem", [10, 80, 120, 20], label="Documents", selected=True),
            _el("check box", [10, 110, 120, 20], label="Agree", checked=True),
            _el("ROLE_ENTRY", [10, 140, 200, 20], label="Name", value="Ada"),
            _el("Pane", [0, 200, 640, 200], [_el("Custom", [0, 200, 640, 200], [
                _el("AXGroup", [0, 220, 100, 20], actions=["AXPress"], description="Tile")])]),
            _el("AXUnknownRole", [0, 260, 100, 20], [_el("Text", [0, 260, 100, 20], label="Plain")]),
        ], title="Preferences")
        snap = ax_tree_to_snapshot(tree)
        acts = {n.text: n.role for n in snap.nodes if n.is_act}
        assert acts == {"OK": "button", "Cancel": "button", "Help": "link", "Documents": "option",
                        "Agree": "checkbox", "Name Ada": "textbox", "Tile": "section"}
        assert snap.title == "Preferences" and snap.website == ""
        walk, _ = _ax_walk(tree)
        assert [e["tag"] for e in walk["els"]].count("generic") == 0

    @pytest.mark.parametrize("tree", [
        [], {"title": "x"}, {"role": ""}, {"role": 3}, {"role": "AXButton", "title": 3},
        {"role": "AXButton", "enabled": 1}, {"role": "AXButton", "checked": "yes"},
        {"role": "AXButton", "value": math.inf}, {"role": "AXButton", "value": [1]},
        {"role": "AXButton", "frame": [0, 0, 1]}, {"role": "AXButton", "frame": [0, 0, -1, 1]},
        {"role": "AXButton", "frame": [0, 0, True, 1]}, {"role": "AXButton", "frame": {"x": 0, "y": 0}},
        {"role": "AXButton", "frame": [0, 0, math.nan, 1]}, {"role": "AXButton", "children": {}},
        {"role": "AXButton", "children": ["x"]}, {"role": "AXButton", "actions": "AXPress"},
    ])
    def test_rejects_malformed_trees(self, tree):
        with pytest.raises(ValueError):
            ax_tree_to_snapshot(tree)

    def test_rejects_cycles_depth_and_size(self):
        cyclic = {"role": "AXGroup", "children": []}
        cyclic["children"].append(cyclic)
        deep = {"role": "AXButton"}
        for _ in range(300):
            deep = {"role": "AXGroup", "children": [deep]}
        wide = {"role": "AXWindow", "children": [{"role": "AXButton"}] * MAX_AX_NODES}
        for tree in (cyclic, deep, wide):
            with pytest.raises(ValueError):
                ax_tree_to_snapshot(tree)
        for kwargs in (dict(max_act=0), dict(max_nodes=513)):
            with pytest.raises(ValueError):
                ax_tree_to_snapshot(mail_tree(rows=1), **kwargs)
        for kwargs in (dict(tile_size=0), dict(max_tiles=0), dict(max_nodes=0)):
            with pytest.raises(ValueError):
                ax_tree_to_tiles(mail_tree(rows=1), **kwargs)

    @pytest.mark.parametrize("holder", ["row", "cell"])
    def test_value_only_rows_and_cells_tell_rows_apart(self, holder):
        rows = []
        for i, order in enumerate(["Order 1001", "Order 1002"]):
            y = 40 + 30 * i
            cell = _el("AXCell", [0, y, 200, 30], value=order if holder == "cell" else None)
            rows.append(_el("AXRow", [0, y, 400, 30], [cell, _el("AXCell", [200, y, 200, 30], [
                _el("AXButton", [210, y + 3, 50, 24], title="Edit"),
                _el("AXButton", [270, y + 3, 60, 24], title="Delete")])],
                value=order if holder == "row" else None))
        rows.append(_el("AXRow", [0, 100, 400, 30], [_el("AXButton", [210, 103, 50, 24], title="Edit")],
                        value=SECRET, password=True))
        tree = _el("AXWindow", [0, 0, 400, 300], [_el("AXTable", [0, 40, 400, 200], rows)], title="Orders")
        for snaps in ([ax_tree_to_snapshot(tree)], ax_tree_to_tiles(tree, tile_size=2)):
            acts = [n for s in snaps for n in s.nodes if n.is_act]
            for text in ("Edit", "Delete"):
                ctx = [n.ctx_text for n in acts if n.text == text and "Order" in n.ctx_text]
                assert len(ctx) == len(set(ctx)) == 2
                assert "Order 1001" in ctx[0] and "Order 1002" in ctx[1]
            assert all(SECRET not in s.to_json() for s in snaps)

    @pytest.mark.parametrize("value", [10 ** 400, -(10 ** 400), 2 ** 1024], ids=["1e400", "-1e400", "2^1024"])
    def test_huge_numbers_raise_value_error(self, value):
        for node in ({"role": "AXSlider", "value": value}, {"role": "AXButton", "frame": [0, value, 10, 10]},
                     {"role": "AXButton", "frame": {"x": 0, "y": 0, "width": value, "height": 1}}):
            with pytest.raises(ValueError):  # never OverflowError
                ax_tree_to_snapshot(node)

    def test_lazy_package_exports(self):
        assert dom_scout.ax_tree_to_tiles is ax_tree_to_tiles and dom_scout.walk_script is walk_script
        assert {"ax_tree_to_snapshot", "ax_tree_to_tiles", "extract_from_walk", "walk_script"} <= set(
            dom_scout.__all__)


class _Element:
    def __init__(self, attrs, actions=()):
        self.attrs, self.actions, self.reads = attrs, list(actions), []


class _Fail:
    """An attribute read that fails with an AX error code, or raises when code is None."""

    def __init__(self, code=None):
        self.code = code


def _fake_backend(window, trusted=True):
    app = _Element({"AXFocusedWindow": window})

    def copy(element, name, _):
        element.reads.append(name)
        if name not in element.attrs:
            return -25205, None
        value = element.attrs[name]
        if isinstance(value, _Fail):
            if value.code is None:
                raise RuntimeError("PyObjC bridge error")
            return value.code, None
        return 0, value

    ax = SimpleNamespace(
        AXIsProcessTrusted=lambda: trusted, AXUIElementCreateApplication=lambda pid: app,
        AXUIElementSetMessagingTimeout=lambda element, seconds: 0, AXUIElementCopyAttributeValue=copy,
        AXUIElementCopyActionNames=lambda element, _: (0, element.actions),
        AXValueGetValue=lambda value, kind, _: (True, value), kAXValueCGPointType=1, kAXValueCGSizeType=2,
    )
    running = SimpleNamespace(localizedName=lambda: "Mail", processIdentifier=lambda: 4242)
    workspace = SimpleNamespace(frontmostApplication=lambda: running, runningApplications=lambda: [running])
    appkit = SimpleNamespace(
        NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: workspace),
        NSRunningApplication=SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: running if pid == 4242 else None),
    )
    return ax, appkit


def _frame(x, y, w, h):
    return {"AXPosition": SimpleNamespace(x=x, y=y), "AXSize": SimpleNamespace(width=w, height=h)}


class TestMacOSCapture:
    @pytest.mark.skipif(sys.platform == "darwin", reason="checks the non-macOS error")
    def test_requires_macos(self):
        with pytest.raises(RuntimeError, match="requires macOS"):
            capture_macos_ax_tree()
        with pytest.raises(RuntimeError, match="requires macOS"):
            capture_macos_ax_tree(pid=-1, app_name=3)

    def test_missing_pyobjc(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setitem(sys.modules, "AppKit", None)
        monkeypatch.setitem(sys.modules, "ApplicationServices", None)
        with pytest.raises(ImportError, match=r'dom-scout\[macos\]'):
            capture_macos_ax_tree()

    def _install(self, monkeypatch, window, trusted=True):
        ax, appkit = _fake_backend(window, trusted)
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setitem(sys.modules, "ApplicationServices", ax)
        monkeypatch.setitem(sys.modules, "AppKit", appkit)

    def _window(self):
        self.secure = _Element({"AXRole": "AXTextField", "AXSubrole": "AXSecureTextField", "AXTitle": "Password",
                                "AXValue": SECRET, "AXEnabled": True, "AXChildren": [
                                    _Element({"AXRole": "AXStaticText", "AXValue": SECRET})],
                                **_frame(110, 90, 200, 24)})
        tile = _Element({"AXRole": "AXGroup", "AXDescription": "Tile", **_frame(110, 130, 80, 80)}, ["AXPress"])
        return _Element({"AXRole": "AXWindow", "AXTitle": "Settings", **_frame(100, 50, 600, 400), "AXChildren": [
            _Element({"AXRole": "AXButton", "AXTitle": "Save", "AXEnabled": False, **_frame(110, 60, 60, 24)}),
            self.secure,
            _Element({"AXRole": "AXCheckBox", "AXTitle": "Remember", "AXValue": 1, **_frame(110, 120, 90, 20)}),
            tile,
        ]})

    def test_untrusted_process(self, monkeypatch):
        self._install(monkeypatch, self._window(), trusted=False)
        with pytest.raises(RuntimeError, match="Accessibility"):
            capture_macos_ax_tree()

    def test_fake_capture_round_trip(self, monkeypatch):
        self._install(monkeypatch, self._window())
        tree = capture_macos_ax_tree(app_name="mail")
        assert (tree["app"], tree["window_title"], tree["frame"]) == ("Mail", "Settings", [100.0, 50.0, 600.0, 400.0])
        assert "AXValue" not in self.secure.reads and "AXChildren" not in self.secure.reads
        assert SECRET not in json.dumps(tree)
        snap = ax_tree_to_snapshot(tree)
        acts = {n.text: n for n in snap.nodes if n.is_act}
        assert set(acts) == {"Save", "Password", "Remember", "Tile"}
        assert acts["Save"].flags[2] == 0.0 and acts["Remember"].flags[3] == 1.0
        assert acts["Save"].bbox == [10.0, 10.0, 60.0, 24.0]
        assert capture_macos_ax_tree(pid=4242) == tree
        assert _count(capture_macos_ax_tree(max_nodes=3)) == 3
        assert "children" not in capture_macos_ax_tree(max_depth=1)["children"][1]
        with pytest.raises(ValueError):
            capture_macos_ax_tree(pid=1)
        with pytest.raises(ValueError):
            capture_macos_ax_tree(pid=4242, app_name="Mail")

    def _capture(self, monkeypatch, *fields):
        window = _Element({"AXRole": "AXWindow", "AXTitle": "Sign in", **_frame(0, 0, 600, 400),
                           "AXChildren": list(fields)})
        self._install(monkeypatch, window)
        tree = capture_macos_ax_tree()
        snap = ax_tree_to_snapshot(tree)
        assert SECRET not in json.dumps(tree) and SECRET not in snap.to_json()
        return tree, {n.text: n for n in snap.nodes if n.is_act}

    def test_title_ui_element_never_leaks_a_secret(self, monkeypatch):
        secret_child = _Element({"AXRole": "AXStaticText", "AXValue": SECRET})
        # A secure field labelled by itself, and one labelled by its own static-text child.
        self_ref = _Element({"AXRole": "AXTextField", "AXSubrole": "AXSecureTextField", "AXValue": SECRET,
                             "AXDescription": "PIN", **_frame(10, 10, 200, 24)})
        self_ref.attrs["AXTitleUIElement"] = self_ref
        by_child = _Element({"AXRole": "AXSecureTextField", "AXValue": SECRET, "AXDescription": "Passcode",
                             "AXTitleUIElement": secret_child, "AXChildren": [secret_child],
                             **_frame(10, 40, 200, 24)})
        secret_child.attrs["AXParent"] = by_child
        # Ordinary fields labelled by a secure field, a text input and an unverifiable element.
        secure_label = _Element({"AXRole": "AXTextField", "AXSubrole": "AXSecureTextField", "AXValue": SECRET,
                                 "AXTitle": SECRET})
        input_label = _Element({"AXRole": "AXTextField", "AXValue": SECRET})
        blind_label = _Element({"AXRole": "AXStaticText", "AXSubrole": _Fail(-25200), "AXValue": SECRET})
        fields = [_Element({"AXRole": role, "AXDescription": name, "AXTitleUIElement": label,
                            **_frame(10, 70 + 30 * i, 200, 24)})
                  for i, (role, name, label) in enumerate([("AXTextField", "User", secure_label),
                                                           ("AXComboBox", "Server", input_label),
                                                           ("AXSearchField", "Find", blind_label)])]
        # A real static-text label outside the field is still read.
        label = _Element({"AXRole": "AXStaticText", "AXValue": "Password:"})
        labelled = _Element({"AXRole": "AXSecureTextField", "AXValue": SECRET, "AXTitleUIElement": label,
                             **_frame(10, 200, 200, 24)})
        _, acts = self._capture(monkeypatch, self_ref, by_child, *fields, labelled)
        assert set(acts) == {"PIN", "Passcode", "User", "Server", "Find", "Password:"}
        for element in (self_ref, by_child, secret_child, secure_label, input_label, blind_label, labelled):
            assert "AXValue" not in element.reads
        assert "AXTitle" not in secure_label.reads and "AXChildren" not in by_child.reads
        assert "AXValue" in label.reads

    @pytest.mark.parametrize("failing", ["AXSubrole", "AXRole"])
    @pytest.mark.parametrize("code", [-25200, -25202, -25204, None], ids=["failure", "invalid", "timeout", "raises"])
    def test_unreadable_role_fails_closed(self, monkeypatch, failing, code):
        # The only attribute naming the field as secure is the one that cannot be read.
        child = _Element({"AXRole": "AXStaticText", "AXValue": SECRET})
        field = _Element({"AXRole": "AXTextField", "AXValue": SECRET, "AXDescription": "Password",
                          "AXChildren": [child], **_frame(10, 10, 200, 24)})
        field.attrs[failing] = _Fail(code)
        ok = _Element({"AXRole": "AXTextField", "AXValue": "Ada", "AXDescription": "Name",
                       **_frame(10, 40, 200, 24)})
        tree, acts = self._capture(monkeypatch, field, ok)
        assert "AXValue" not in field.reads and "AXChildren" not in field.reads and not child.reads
        assert "children" not in tree["children"][0]
        # Unsupported and empty attributes are ordinary: the next field is still read.
        assert "Name Ada" in acts

    def test_huge_live_numbers_are_dropped(self, monkeypatch):
        slider = _Element({"AXRole": "AXSlider", "AXTitle": "Zoom", "AXValue": 10 ** 400,
                           "AXPosition": SimpleNamespace(x=10, y=10),
                           "AXSize": SimpleNamespace(width=10 ** 400, height=20)})
        tree, acts = self._capture(monkeypatch, slider)
        assert "value" not in tree["children"][0] and "frame" not in tree["children"][0]
        assert "Zoom" in acts


def test_real_model_zero_shot_on_native_tree():
    args, _, mode = model_config("DOM_SCOUT_TEST_V2_")
    if mode != "zoom":
        pytest.skip("Requires a v2 bundle")
    from dom_scout import DOMScout

    weights, backbone = os.environ["DOM_SCOUT_TEST_V2_WEIGHTS_DIR"], os.environ["DOM_SCOUT_TEST_V2_BACKBONE"]
    agent = DOMScout(weights, backbone=backbone, device=os.getenv("DOM_SCOUT_TEST_DEVICE", "cpu"))
    tiles = ax_tree_to_tiles(mail_tree())
    total = sum(t.n_act for t in tiles)
    for goal in ("Delete the message from Sender 7", "Turn on Sync drafts"):
        result = agent.shortlist(tiles, goal, top_k=20)
        indices = [c.act_idx for c in result.candidates]
        assert len(indices) == len(set(indices)) == 20 and all(0 <= i < total for i in indices)
        assert result.n_act_slots == total and 0.0 <= result.confidence <= 1.0
        assert type(result.suggest_full_dom) is bool and result.compression_ratio > 0
        assert all(math.isfinite(c.logit) and 0 <= c.prob <= 1 for c in result.candidates)
        assert result.shortlist_text.startswith("Candidate elements:")
        assert SECRET not in result.to_json()
