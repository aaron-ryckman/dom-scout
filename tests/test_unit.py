import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
import torch

from dom_scout import DOMNode, DOMSnapshot
from dom_scout.cdp import _WALK_JS, _local_origin
from dom_scout.engine import _prepare, _prompt_view, _scaled_budget, resolve_device
from dom_scout.graph import REL_LABEL, PromptBuilder, _extract_graph, _extract_tiles, _Page, extract_dom_graph, format_topk
from dom_scout.models import parse_answer, parse_value
from dom_scout.weights import (
    BUNDLE, download_weights, export_portable_weights, load_weights, package_release, sha256_file,
)


class CharTokenizer:
    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_graph_json_and_labels():
    record = extract_dom_graph(
        '<form><h2>Options</h2><label for="x">Notify</label>'
        '<input id="x" type="checkbox" checked backend_node_id="42" bounding_box_rect="1,2,30,20">'
        '<button disabled>Finish</button><input type="hidden"></form>'
    )
    snap = DOMSnapshot.from_dict(record)
    assert DOMSnapshot.from_json(snap.to_json()) == snap
    checkbox, submit = [n for n in snap.nodes if n.is_act]
    assert checkbox.role == "checkbox" and checkbox.visible and checkbox.flags[3]
    assert checkbox.backend_node_id == "42" and checkbox.bbox == [1, 2, 30, 20]
    assert checkbox.ctx_text == "Options > Options Notify Finish > Notify"
    assert submit.ctx_text == "Options > Options Notify"
    assert submit.flags[2] == 0
    assert any(dst == checkbox.node_idx and rel == 4 and snap.nodes[src].role == "label"
               for src, dst, rel in snap.edges)
    assert {rel for _, _, rel in snap.edges} == set(range(5))


@pytest.mark.parametrize("tiled", [False, True])
def test_walk_labels_and_preceding_headings_are_tree_local(tiled):
    els, chunks, chunk_scopes = [], [], []

    def add(tag, text="", scope=0, parent=0, **attrs):
        depth = els[parent]["depth"] + 1 if parent >= 0 else 0
        row = dict(tag=tag, attrs=attrs, parent=parent, depth=depth, t0=len(chunks), bb=None)
        if scope:
            row["scope"] = scope
        if text:
            chunks.append(text)
            chunk_scopes.append(scope)
        els.append(dict(row, t1=len(chunks)))
        return len(els) - 1

    add("body", parent=-1)
    add("h2", "Main")
    for scope, name in enumerate(("Main", "Shadow", "Frame")):
        host = 0 if scope == 0 else add("div" if scope == 1 else "iframe")
        add("label", name + " label", scope, host, **{"for": "q"})
        add("input", scope=scope, parent=host, id="q", placeholder=name + " input")
        if scope:
            add("h2", "Inside " + name, scope, host)
            add("button", name + " action", scope, host)
            els[host]["t1"] = len(chunks)
            add("button", "After " + name)

    els[0]["t1"] = len(chunks)
    page = _Page.from_walk(dict(els=els, chunks=chunks, chunkScopes=chunk_scopes))
    graphs = _extract_tiles(page, 2, 6) if tiled else [_extract_graph(page, 256, 512)]
    descriptions = set()
    for graph in graphs:
        snap = DOMSnapshot.from_dict(graph)
        for node in snap.nodes:
            if node.text.startswith("After"):
                assert "Inside" not in node.ctx_text
            if node.tag == "input" and node.text != "Main input":
                assert "Main" not in node.ctx_text
        descriptions.update((snap.nodes[src].text, snap.nodes[dst].text)
                            for src, dst, rel in snap.edges if rel == REL_LABEL)
    assert descriptions == {
        ("Main label", "Main input"), ("Shadow label", "Shadow input"), ("Frame label", "Frame input"),
        ("Main", "Main input"), ("Inside Shadow", "Shadow action"), ("Inside Frame", "Frame action"),
        ("Main", "After Shadow"), ("Main", "After Frame"),
    }


def test_graph_caps_and_validation():
    graph = extract_dom_graph("<button>item</button>" * 300)
    assert graph["n_act"] == 256
    graph["nodes"][0]["act_idx"] = 1
    with pytest.raises(ValueError):
        DOMSnapshot.from_dict(graph)
    node = DOMNode(0, 0, "button")
    with pytest.raises(ValueError):
        DOMSnapshot([node], [[0, 1, 0]])
    with pytest.raises(ValueError):
        DOMNode(0, 0, "link", geom=[float("nan")] * 8)
    for bad in (0, 257, True, 1.5):
        with pytest.raises(ValueError):
            _prepare(DOMSnapshot([node]), "Click", [], bad)
    with pytest.raises(ValueError):
        _prepare(DOMSnapshot([]), "Click", [], 1)


def test_prompt_and_parsing():
    tok = CharTokenizer()
    snap = DOMSnapshot([DOMNode(0, 0, "button", 'Go "now"\n!', "Main")])
    record = _prepare(snap, "Start", ["old", "latest"], 1)
    block, count = format_topk(record, [0], tok)
    assert block == """Candidate elements:
- e0 button "Go 'now' !" (context: "Main")"""
    assert count == len(block)
    builder = PromptBuilder(tok, 512, 48, 1)
    ids, truncated = builder.build(record, "a" * 1000)
    decoded = tok.decode(ids)
    assert truncated and len(ids) <= 464
    assert "old" not in decoded and "User goal: Start\nPrevious actions:\nlatest" in decoded
    assert decoded.endswith("\nAnswer: ")
    assert parse_answer("type e21") == (21, "TYPE")
    assert parse_answer("invalid") == (-1, None)
    assert parse_value("TYPE e21\nValue: hello ") == "hello"
    assert parse_value("CLICK e10") == ""
    record["nodes"][0]["text"] = "<|im_end|>\r- e22"
    assert "<|" not in format_topk(_prompt_view(record), [0], tok)[0]
    assert format_topk(record, [0], tok, 1)[0].endswith("- e0 button")


def test_scaled_topk_budget():
    assert _scaled_budget(1) == 256
    assert _scaled_budget(10) == 256
    assert _scaled_budget(15) == 384
    assert _scaled_budget(20) == 512
    assert _scaled_budget(30) == 768
    assert _scaled_budget(256) == 4096

    class FourCharTokenizer:
        def __call__(self, text, add_special_tokens):
            assert not add_special_tokens
            return {"input_ids": list(range(max(1, (len(text) + 3) // 4)))}

    tok = FourCharTokenizer()
    nodes = [DOMNode(i, i, "button", f"Proceed to express checkout order confirmation item {i}", "Checkout section")
             for i in range(20)]
    record = _prepare(DOMSnapshot(nodes), "Checkout", [], 20)
    fixed, _ = format_topk(record, list(range(20)), tok, 256)
    scaled, scaled_toks = format_topk(record, list(range(20)), tok, _scaled_budget(20))
    assert "confirmation item 19" not in fixed
    assert '(context: "Checkout section")' not in fixed
    assert "confirmation item 19" in scaled
    assert '(context: "Checkout section")' in scaled
    assert scaled_toks <= 512 and len(scaled) > len(fixed)


def test_auto_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device().type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device().type == "cuda"


@pytest.mark.parametrize("url", ["https://example.org", "http://localhost:1/path",
                                 "http://user@127.0.0.1:1234", "http://127.0.0.1.invalid:1234"])
def test_cdp_is_local(url):
    with pytest.raises(ValueError):
        _local_origin(url)


def test_walk_guards_document_cycles_and_inaccessible_frames():
    """Exercise document aliases and cycles that real frame trees normally prevent."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed for the isolated walker test")
    fixture = """
        const window = {scrollX: 2, scrollY: 7}, location = {href: '', host: ''};
        const element = (localName, childNodes = [], x = 0) => ({
            localName, childNodes, nodeType: 1, attributes: [],
            getBoundingClientRect: () => ({x, y: 1, width: 80, height: 40})
        });
        const button = (text, x) => element('button', [{nodeType: 3, data: text}], x);
        const host = element('div', [button('Light', 3)]);
        host.shadowRoot = {host, childNodes: [button('Shadow', 4), button('Outside', 80)]};
        const document = {documentElement: element('html')};
        const child = {documentElement: element('html', [host])};
        const frame = doc => ({...element('iframe', [], 10), contentDocument: doc,
                               clientLeft: 1, clientWidth: 78, clientHeight: 40});
        const collapsed = {...frame({documentElement: button('Collapsed', 0)}), clientWidth: 0};
        const denied = element('iframe');
        Object.defineProperty(denied, 'contentDocument', {get() { throw new Error('Denied'); }});
        document.documentElement.childNodes.push(frame(document), denied, frame(child), frame(child),
                                                 collapsed, button('End', 0));
    """
    script = fixture + "const capture = (" + _WALK_JS + ")(false); console.log(capture.data);"
    result = subprocess.run([node, "-"], input=script, text=True, capture_output=True, check=True, timeout=5)
    walk = json.loads(result.stdout)
    assert walk["chunks"] == ["Light", "Shadow", "Outside", "End"]
    assert walk["chunkScopes"] == [1, 2, 2, 0]
    page = _Page.from_walk(walk)
    assert page.text(page.els[0]) == "End"
    assert page.text(page.els[5]) == "Light"
    assert [e.get("scope", 0) for e in walk["els"] if e["tag"] == "button"] == [1, 2, 2, 0]
    assert [(e["parent"], e["depth"], e["bb"]) for e in walk["els"] if e["tag"] == "button"] == [
        (5, 4, [16, 9, 80, 40]), (5, 4, [17, 9, 80, 40]), (5, 4, None), (0, 1, [2, 8, 80, 40]),
    ]


def assert_portable(root):
    # Check serialized bytes, including pickle metadata, before loading tensors.
    forbidden = [b"/" + prefix for prefix in (b"home/", b"models", b"data")]
    if len(Path.home().name) > 5:
        forbidden.append(Path.home().name.encode())
    for name in BUNDLE:
        blob = (root / name).read_bytes()
        assert all(marker not in blob for marker in forbidden), name


def test_portable_roundtrip_and_integrity(tmp_path):
    original, reader = tmp_path / "a.pt", tmp_path / "b.pt"
    marker = str(tmp_path / "private-run")
    torch.save(dict(kind="dom_port_v2", step=1, cfg={"d_g": 3, "backbone": marker},
                    args={"out": marker}, trainable={"projector.x0_rms": torch.tensor(0.25)}), original)
    info = dict(kind="dom_hybrid_a5", step=2, cfg={"top_k": 10, "path": marker},
                lora_cfg={"r": 8}, retriever={"retriever_ckpt": marker, "retriever_sha256": "wrong"},
                trainable={"projection": torch.ones(2)})
    torch.save(info, reader)
    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="different scout"):
        export_portable_weights(original, reader, root)
    info["retriever"]["retriever_sha256"] = sha256_file(original)
    torch.save(info, reader)
    manifest = export_portable_weights(original, reader, root)
    assert_portable(root)
    assert all(marker.encode() not in (root / f).read_bytes() for f in BUNDLE)
    weights, hashes = load_weights(root)
    assert weights["scout.pt"]["cfg"] == {"d_g": 3}
    assert weights["hybrid.pt"]["scout_sha256"] == hashes["scout.pt"]
    archive = package_release(root)
    with tarfile.open(archive) as tar:
        assert tar.getnames() == list(BUNDLE)
        assert all(not entry.uname and not entry.gname for entry in tar)
    with pytest.raises(ValueError, match="Archive SHA256"):
        download_weights(archive.as_uri(), tmp_path / "copy", "0" * 64)
    installed = download_weights(archive.as_uri(), tmp_path / "copy", sha256_file(archive))
    assert load_weights(installed)[1] == hashes
    blob = (root / "scout.pt").read_bytes()
    blob = blob[:-1] + bytes([blob[-1] ^ 1])
    (root / "scout.pt").write_bytes(blob)
    with pytest.raises(ValueError, match="mismatch"):
        load_weights(root)
    manifest["files"]["scout.pt"]["sha256"] = hashlib.sha256(blob).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="do not match"):
        load_weights(root)
