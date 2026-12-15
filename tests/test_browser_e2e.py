"""Live Chromium capture and actions, plus loopback prediction with real weights."""

import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from dom_scout.cdp import _WALK_JS, connect_and_extract, execute_action, extract_from_page, extract_tiled_from_page
from dom_scout.graph import REL_LABEL
from dom_scout.types import ShortlistResult, StepResult
from test_interfaces import MODEL_PREFIXES, _request, model_config, sidecar


@pytest.fixture(scope="class")
def chromium():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("DOM_SCOUT_TEST_CHROME"),
                                     args=["--disable-gpu", "--disable-background-networking"])
        yield browser
        browser.close()


@pytest.fixture
def page(chromium):
    page = chromium.new_page(service_workers="block")
    page.route("**/*", lambda route: route.abort())
    yield page
    page.close()


def _walk(page, tiled=False):
    capture = page.evaluate_handle(_WALK_JS, tiled)
    try:
        return json.loads(capture.evaluate("capture => capture.data"))
    finally:
        capture.dispose()


class TestLiveCapture:
    @pytest.mark.parametrize("tiled", [False, True])
    def test_plain_document_walk(self, page, tiled):
        page.set_content("""<!doctype html><title>Plain</title>
            <body style="margin:0;height:1600px">
            <button id="go" class="primary" style="position:absolute;left:12px;top:900px;
              width:120px;height:40px"> Go   now </button>
            <input style="display:none" value="old"><script>void 0</script></body>""")
        page.locator("input").evaluate("el => el.value = 'new'")
        page.evaluate("scrollTo(0, 700)")
        walk = _walk(page, tiled)
        assert walk["chunks"] == ["Go now"]
        assert all("scope" not in e for e in walk["els"])
        attrs = {"id": "go", "class": "primary"} if tiled else {"id": "go"}
        assert [(e["tag"], e["parent"], e["depth"], e["t0"], e["t1"], e["attrs"], e["bb"])
                for e in walk["els"]] == [
            ("html", -1, 0, 0, 1, {}, [0, 0, 1280, 1600]),
            ("head", 0, 1, 0, 0, {}, None),
            ("title", 1, 2, 0, 0, {}, None),
            ("body", 0, 1, 0, 1, {}, [0, 0, 1280, 1600]),
            ("button", 3, 2, 0, 1, attrs, [12, 900, 120, 40]),
            ("input", 3, 2, 1, 1, {"value": "old", "input_value": "new"}, None),
            ("script", 3, 2, 1, 1, {}, None),
        ]

    def test_shadow_order_slots_and_inaccessible_subtrees(self, page):
        page.set_content("""<div id="host"><button>Slotted</button></div>
            <div id="closed"></div>
            <iframe sandbox srcdoc="<button>Opaque</button>"></iframe>
            <iframe hidden srcdoc="<button>Hidden</button>"></iframe>
            <button>Last</button>""")
        page.evaluate("""() => {
            document.querySelector('#host').attachShadow({mode:'open'}).innerHTML =
                'Root text <slot></slot><button>Shadow</button>';
            document.querySelector('#closed').attachShadow({mode:'closed'}).innerHTML =
                '<button>Closed</button>';
        }""")
        assert page.frame_locator("iframe[sandbox]").locator("button").inner_text() == "Opaque"
        assert page.locator("iframe[sandbox]").evaluate("el => el.contentDocument === null")
        walk = _walk(page)
        assert walk["chunks"] == ["Slotted", "Root text", "Shadow", "Last"]
        host, light, slot, shadow = walk["els"][3:7]
        assert host["attrs"]["id"] == "host" and (host["t0"], host["t1"]) == (0, 3)
        assert [e["tag"] for e in (light, slot, shadow)] == ["button", "slot", "button"]
        assert all(e["parent"] == 3 and e["depth"] == 3 for e in (light, slot, shadow))
        assert [n.text for n in extract_from_page(page).nodes if n.is_act] == ["Slotted", "Shadow", "Last"]

    @pytest.mark.parametrize("tiled", [False, True])
    def test_tree_local_labels_and_headings(self, page, tiled):
        page.set_content("""<h2>Main heading</h2><label for="q">Main label</label><input id="q">
            <div id="host"></div><button>After shadow</button>
            <iframe></iframe><button>After frame</button>""")
        page.evaluate("""() => {
            const shadow = document.querySelector('#host').attachShadow({mode:'open'});
            const frame = document.querySelector('iframe').contentDocument.body;
            for (const [root, name] of [[shadow, 'shadow'], [frame, 'frame']]) {
                root.innerHTML = '<label for="q">Label in ' + name + '</label><input id="q">' +
                    '<h2>Inside ' + name + '</h2><button>In ' + name + '</button>';
            }
        }""")
        tiles = extract_tiled_from_page(page, tile_size=2) if tiled else [extract_from_page(page)]
        labels, headings = [], {}
        for tile in tiles:
            for node in tile.nodes:
                if not node.is_act:
                    continue
                sources = [tile.nodes[src].text for src, dst, rel in tile.edges
                           if dst == node.node_idx and rel == REL_LABEL]
                if node.tag == "input":
                    labels.append(sources)
                elif node.tag == "button":
                    headings[node.text] = sources
                    if node.text.startswith("After"):
                        assert "Inside" not in node.ctx_text and "Label in" not in node.ctx_text
        assert labels == [["Main heading", "Main label"], ["Label in shadow"], ["Label in frame"]]
        assert headings == {"In shadow": ["Inside shadow"], "In frame": ["Inside frame"],
                            "After shadow": ["Main heading"], "After frame": ["Main heading"]}

    @pytest.mark.parametrize("axis", ["width", "height"])
    def test_collapsed_frame_content_box(self, page, axis):
        page.set_content(f'<iframe style="{axis}:0;border:5px solid" srcdoc="<button>Inside</button>"></iframe>'
                         '<button>Outside</button>')
        assert page.frame_locator("iframe").locator("button").inner_text() == "Inside"
        assert page.locator("iframe").evaluate(
            "(el, axis) => [el['client' + axis], el['offset' + axis]]", axis.title()
        ) == [0, 10]
        assert _walk(page)["chunks"] == ["Outside"]
        assert [n.text for n in extract_from_page(page).nodes if n.is_act] == ["Outside"]

    def test_frame_scroll_borders_and_shadow_clipping(self, page):
        page.set_content("""<!doctype html><body style="height:2000px;width:2000px">
            <iframe style="position:absolute;left:200px;top:800px;border:5px solid;
                           width:300px;height:120px"></iframe>""")
        page.evaluate("""() => {
            window.scrollTo(100, 600);
            const doc = document.querySelector('iframe').contentDocument;
            doc.body.style = 'height:900px;margin:0';
            const host = doc.body.appendChild(doc.createElement('div'));
            const root = host.attachShadow({mode:'open'});
            for (const [label, x, y] of [['Above', 0, 80], ['Partial', 10, 90],
                                         ['Inside', 40, 130], ['Right', 300, 130], ['Below', 0, 220]]) {
                const button = root.appendChild(doc.createElement('button'));
                button.textContent = label;
                button.style = `position:absolute;left:${x}px;top:${y}px;width:80px;height:20px`;
            }
            doc.defaultView.scrollTo(0, 100);
        }""")
        controls = {n.text: n.bbox for n in extract_from_page(page).nodes if n.is_act}
        assert controls == {"Above": None, "Partial": [215, 795, 80, 20], "Inside": [245, 835, 80, 20],
                            "Right": None, "Below": None}

    def test_nested_frame_depth_and_offsets(self, page):
        page.set_content("<div></div>")
        page.evaluate("""() => {
            let root = document.querySelector('div').attachShadow({mode:'open'});
            for (let level = 1; level <= 5; level++) {
                const frame = root.ownerDocument.createElement('iframe');
                frame.style = 'position:absolute;left:10px;top:20px;border:2px solid;width:400px;height:300px';
                root.appendChild(frame);
                root = frame.contentDocument.body;
                root.innerHTML = '<button style="position:absolute;left:1px;top:3px;width:90px;height:20px">' +
                    level + '</button>';
            }
        }""")
        controls = [n for n in extract_from_page(page).nodes if n.is_act]
        assert [n.text for n in controls] == ["1", "2", "3", "4"]
        assert [n.bbox for n in controls] == [[12 * i + 1, 22 * i + 3, 90, 20] for i in range(1, 5)]

    @pytest.mark.parametrize("tiled", [False, True])
    def test_actions_across_documents(self, page, tiled):
        page.set_content('<main></main><div id="host"></div><iframe style="width:500px;height:120px"></iframe>')
        page.evaluate("""() => {
            const roots = [document.querySelector('main'),
                document.querySelector('#host').attachShadow({mode:'open'}),
                document.querySelector('iframe').contentDocument.body];
            for (const root of roots) {
                root.innerHTML = '<input placeholder="Query"><select aria-label="Category">' +
                    '<option>All</option><option value="b">Books</option></select><button>Go</button>';
                root.querySelector('button').onclick = e => e.target.textContent = 'Done';
            }
        }""")

        def actions():
            tiles = extract_tiled_from_page(page, tile_size=3) if tiled else [extract_from_page(page)]
            return [node for tile in tiles for node in tile.nodes if node.is_act]

        roots = [page.locator("main"), page.locator("#host"), page.frame_locator("iframe")]
        for index, root in enumerate(roots):
            for tag, action, value in (("input", "TYPE", f"query{index}"), ("select", "SELECT", "Books"),
                                       ("button", "CLICK", "")):
                nodes = actions()
                assert len({n.backend_node_id for n in nodes}) == len(nodes) == 15
                targets = [i for i, n in enumerate(nodes) if n.tag == tag]
                execute_action(page, action, targets[index], value)
            assert root.locator("input").input_value() == f"query{index}"
            assert root.locator("select").input_value() == "b"
            assert root.locator("button").inner_text() == "Done"
        options = [i for i, n in enumerate(actions()) if n.tag == "option" and n.text == "All"]
        execute_action(page, "SELECT", options[-1])
        assert roots[-1].locator("select").input_value() == "All"


class Form(BaseHTTPRequestHandler):
    def do_GET(self):
        page = b"""<!doctype html><title>Catalog</title><h1>Catalog</h1>
        <label for="query">Keyword</label><input id="query" placeholder="Search items">
        <select><option>All</option><option>Books</option></select>
        <button onclick="document.title='Done'">Search</button>"""
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)


@pytest.mark.parametrize("prefix", MODEL_PREFIXES)
def test_browser_to_prediction(prefix):
    binary = os.getenv("DOM_SCOUT_TEST_CHROME")
    if not binary:
        pytest.skip("Set DOM_SCOUT_TEST_CHROME to a dedicated test executable")
    from playwright.sync_api import sync_playwright

    python = os.getenv("DOM_SCOUT_TEST_MODEL_PYTHON", sys.executable)
    args, _, mode = model_config(prefix)
    with sidecar(python, args) as api, ThreadingHTTPServer(("127.0.0.1", 0), Form) as server:
        assert _request(api + "/health")["mode"] == mode
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        profile = tempfile.mkdtemp(prefix="dom-scout-")
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            with sync_playwright() as pw:
                context = pw.chromium.launch_persistent_context(
                    profile, executable_path=binary, headless=True, service_workers="block",
                    args=["--disable-gpu", "--disable-background-networking", "--no-first-run",
                          "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
                          "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"],
                )
                try:
                    context.route("**/*", lambda route: route.continue_()
                                  if route.request.url.startswith(origin + "/") else route.abort())
                    page = context.pages[0] if context.pages else context.new_page()
                    page.goto(origin)
                    snap = extract_from_page(page)
                    port = int((Path(profile) / "DevToolsActivePort").read_text().splitlines()[0])
                    assert 1024 <= port <= 65535
                    # A separate thread gives the second sync driver its own event loop.
                    with ThreadPoolExecutor(max_workers=1) as worker:
                        remote = worker.submit(connect_and_extract, f"http://127.0.0.1:{port}").result(30)
                    assert remote == snap
                    assert snap.title == "Catalog" and snap.n_act >= 3
                    targets = {n.tag: n for n in snap.nodes if n.is_act}
                    assert targets["button"].bbox and targets["button"].visible
                    body = {"snapshot": snap.to_dict(), "goal": "Click Search"}
                    shortlist = ShortlistResult.from_dict(_request(api + "/v1/shortlist", body))
                    assert shortlist.n_act_slots == len(shortlist.candidates) == snap.n_act
                    assert "Search" in shortlist.shortlist_text
                    if mode == "hybrid":
                        step = StepResult.from_dict(_request(api + "/v1/step", body))
                        assert step.stage1_topk == list(range(snap.n_act))
                        assert step.raw_output and step.prompt_tokens > 0
                        assert step.element in shortlist.candidates
                        assert step.action_type in {"CLICK", "SELECT", "TYPE"}
                        indices = {tag: n.act_idx for tag, n in targets.items()}
                    else:
                        assert {"scout_ms", "zoom_ms", "total_ms"} <= shortlist.timing_ms.keys()
                        tiles = extract_tiled_from_page(page, tile_size=2)
                        assert len(tiles) > 1
                        actions = [n for tile in tiles for n in tile.nodes if n.is_act]
                        assert len({n.backend_node_id for n in actions}) == len(actions)
                        indices = {n.tag: i for i, n in enumerate(actions)}
                    # Exercise known fixture targets independently of the prediction.
                    execute_action(page, "TYPE", indices["input"], "atlas")
                    execute_action(page, "SELECT", indices["select"], "Books")
                    execute_action(page, "CLICK", indices["button"])
                    assert page.locator("input").input_value() == "atlas"
                    assert page.locator("select").input_value() == "Books"
                    assert page.title() == "Done"
                finally:
                    context.close()
        finally:
            server.shutdown()
            thread.join()
            shutil.rmtree(profile)
