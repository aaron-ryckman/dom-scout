"""Adapter equality and independent prediction parity with the original inference code."""

import copy
import gc
import json
import os
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dom_scout import DOMScout, DOMSnapshot, HybridDOMAgent
from dom_scout.graph import extract_dom_graph, extract_tiled_dom_graphs, format_topk
from dom_scout.models import build_zoom_sample
from dom_scout.weights import load_weights, read_manifest
from test_unit import assert_portable
from test_weights_v2 import assert_portable as assert_v2_portable


def setting(name):
    value = os.getenv("DOM_SCOUT_TEST_" + name)
    if not value:
        pytest.skip(f"Set DOM_SCOUT_TEST_{name}")
    return Path(value)


def original(name):
    return torch.load(setting(name), map_location="cpu", weights_only=True)


def legacy_bundle():
    root = setting("WEIGHTS_DIR")
    if read_manifest(root)["format"] != "dom_scout_v1":
        pytest.skip("Legacy parity requires a v1 bundle")
    return root


def test_portable_adapters():
    root = legacy_bundle()
    assert_portable(root)
    weights, digests = load_weights(root)
    for key, filename in [("ORIG_A3", "scout.pt"), ("ORIG_A5", "hybrid.pt")]:
        ck, packed = original(key), weights[filename]
        assert packed["format"] == "dom_scout_v1"
        assert all(ck[k] == packed[k] for k in ("kind", "step", "cfg"))
        assert packed["state_dict"].keys() == ck["trainable"].keys()
        for name, tensor in ck["trainable"].items():
            assert torch.equal(packed["state_dict"][name], tensor)
    assert weights["hybrid.pt"]["scout_sha256"] == digests["scout.pt"]
    assert weights["hybrid.pt"]["lora_cfg"] == original("ORIG_A5")["lora_cfg"]


def pages():
    html = '<h2>Catalog</h2><input placeholder="Search" bounding_box_rect="1,2,80,20">' + "".join(
        f'<button bounding_box_rect="4,{30 * i},80,22">Item {i}</button>' for i in range(1, 14)
    )
    yield dict(extract_dom_graph(html), goal="Find item 8", action_history=["Open catalog"])
    if os.getenv("DOM_SCOUT_TEST_PAGES"):
        with setting("PAGES").open(encoding="utf-8") as stream:
            for line in islice(stream, 3):
                yield json.loads(line)


@torch.no_grad()
def test_predictions(monkeypatch, capsys):
    backbone, weights = setting("BACKBONE"), legacy_bundle()
    ref = setting("REFERENCE")
    monkeypatch.syspath_prepend(str(ref / "mega_demo"))
    monkeypatch.syspath_prepend(str(ref))
    import mega_model_hub as hub
    import train_pruner_text as pruner

    engine = HybridDOMAgent(weights, backbone, device="cpu")
    assert engine.scout.lm.get_input_embeddings().weight is engine.reader.lm.get_input_embeddings().weight
    base = hub.Weights(SimpleNamespace(threads=4, backbone=backbone, device="cpu"))
    pointer = hub.Pointer(base, original("ORIG_A3"), "dom_port_v2")
    arm = hub.TextArm(base, original("ORIG_A5"), pointer)
    differences = []
    for page in pages():
        record = copy.deepcopy(page)
        base.prepare(record)
        expected, _, answer = arm.score(record)
        snapshot = DOMSnapshot.from_dict(page)
        goal, history = page["goal"], page.get("action_history", [])
        ranking = engine.shortlist(snapshot, goal, top_k=256, action_history=history)
        actual = torch.tensor([c.logit for c in sorted(ranking.candidates, key=lambda c: c.act_idx)])
        diff = (expected - actual).abs().max().item()
        differences.append(diff)
        assert diff < 1e-4
        assert ranking.matched_full_text_tokens == base.measure(record)["matched_text_tokens"]
        result = engine.step(snapshot, goal, history)
        assert result.stage1_topk == answer["stage1_topk"]
        assert format_topk(record, result.stage1_topk, engine.tokenizer) == pruner.format_topk(
            record, result.stage1_topk, base.tok)
        assert result.action_type == answer["action_type"]
        assert result.pred_act_idx == answer["pred_act_idx"]
        assert result.value == answer["value"]
        assert result.raw_output == answer["raw_llm_output"]
        assert result.prompt_tokens == answer["prompt_tokens"]
    if os.getenv("DOM_SCOUT_TEST_PAGES"):
        assert len(differences) == 4
    with capsys.disabled():
        print(f" A3 max_abs_diff={max(differences):.9g}, A5 exact matches={len(differences)}/{len(differences)}")


def _load_reference_adapter(model, state):
    # Training checkpoints omit the frozen backbone and Zoom's derived scale.
    result = model.load_state_dict(state, strict=False)
    assert not result.unexpected_keys
    assert not (set(result.missing_keys) & {n for n, p in model.named_parameters() if p.requires_grad})
    return model.eval()


def test_v2_portable_adapters():
    root = setting("V2_WEIGHTS_DIR")
    sources = {"scout.pt": "ORIG_SCOUT_V4", "zoom.pt": "ORIG_ZOOM_V6"}
    if os.getenv("DOM_SCOUT_TEST_ORIG_CROSS_V5"):
        sources["cross.pt"] = "ORIG_CROSS_V5"
    for key in sources.values():
        setting(key)
    assert_v2_portable(root)
    weights, digests = load_weights(root, cross="cross.pt" in sources)
    assert weights["zoom.pt"]["scout_sha256"] == digests["scout.pt"]
    for filename, key in sources.items():
        ck, packed = original(key), weights[filename]
        assert packed["format"] == "dom_scout_v2"
        assert all(ck[k] == packed[k] for k in ("kind", "step"))
        state = ck["state_dict" if filename == "cross.pt" else "trainable"]
        assert state.keys() == packed["state_dict"].keys()
        for name, tensor in state.items():
            assert torch.equal(tensor, packed["state_dict"][name])


def _reference_path(monkeypatch):
    ref = setting("V2_REFERENCE")
    monkeypatch.syspath_prepend(str(ref))
    monkeypatch.syspath_prepend(str(ref / "v2"))


def test_v2_tiling_and_zoom_layout(monkeypatch):
    _reference_path(monkeypatch)
    backbone = setting("V2_BACKBONE")
    import dom_graph_v3 as graph_ref
    import train_dom_zoom_v6 as zoom_ref

    tok = zoom_ref.load_tokenizer(str(backbone))
    html = '<h1>Available items</h1><i class="search-icon" bounding_box_rect="0,0,24,24"></i>'
    html += "".join(
        f'<button backend_node_id="{i}" bounding_box_rect="0,{i * 30},90,24">Choose option {i}</button>'
        for i in range(134)
    )
    actual = extract_tiled_dom_graphs(html, tile_size=64, tokenizer=tok)
    expected = graph_ref.extract_tiled_dom_graphs(html, tile_size=64, tokenizer=tok)
    acts = []
    for tile, ref in zip(actual, expected, strict=True):
        for key in ("tile_idx", "n_total_ranked", "n_nodes", "n_act", "edges"):
            assert tile[key] == ref[key]
        for node, original_node in zip(tile["nodes"], ref["nodes"], strict=True):
            # The SDK also exposes document coordinates for live handles.
            assert {k: node[k] for k in original_node} == original_node
            if node["is_act"]:
                acts.append(dict(node, ctx_text="section " * (node["act_idx"] % 40)))
    for count, budget in ((100, 1536), (128, 1920)):
        args = (tok, "Select an item", ["View results"], acts[:count], budget)
        assert build_zoom_sample(*args) == zoom_ref.build_zoom_sample(*args)


def _reference_v2(backbone, records, cross_backbone, budget):
    import train_dom_scout_v4 as scout_ref
    import train_dom_zoom_v6 as zoom_ref

    device = torch.device("cpu")
    tok = scout_ref.load_tokenizer(str(backbone))
    hf = scout_ref.build_backbone(str(backbone), torch.float32, device)
    # Both reference constructors attach LoRA in place. Share only frozen parameters.
    scout_hf = copy.deepcopy(hf, {id(p): p for p in hf.parameters()})
    ck = original("ORIG_SCOUT_V4")
    cfg = scout_ref.DOMPortV4Config.from_dict(ck["cfg"])
    scout = _load_reference_adapter(scout_ref.DOMScoutV4(scout_hf, cfg), ck["trainable"])
    collate = scout_ref.DOMCollatorV3(tok, cfg)
    ck = original("ORIG_ZOOM_V6")
    args = {k: ck["args"][k] for k in ("lora_r", "lora_alpha", "bidir_layers")}
    zoom = _load_reference_adapter(zoom_ref.DOMZoomV5(hf, **args), ck["trainable"])
    if cross_backbone:
        import train_dom_cross_v5 as cross_ref

        ck = original("ORIG_CROSS_V5")
        cross = cross_ref.DOMCrossEncoderV5(cross_backbone)
        cross.load_state_dict(ck["state_dict"], strict=True)
        cross.eval()
        cross_tok = cross_ref.AutoTokenizer.from_pretrained(cross_backbone)
        max_len = ck["args"]["max_len"]

    expected = []
    for rec in records:
        # The training collator consumes pre-tokenized fields from its dataset.
        sample = copy.deepcopy(rec)
        for node in sample["nodes"]:
            node["text_token_ids"] = tok.encode(node["text"], add_special_tokens=False)
            node["ctx_token_ids"] = tok.encode(node["ctx_text"], add_special_tokens=False)
        logits = scout(collate([sample]))["rel_logits"][0]
        acts = zoom_ref.act_nodes_of(rec)
        ranked = logits.argsort(descending=True, stable=True).tolist()
        cross_logits = None
        if cross_backbone:
            scores, _ = cross_ref.score_page_acts(
                cross, cross_tok, cross_ref.format_query(rec), acts, max_len, 64,
                cross_ref.make_precision("fp32"), device,
            )
            cross_logits = torch.tensor(scores)
            bids = [{"bid": str(acts[i].get("backend_node_id") or f"idx_{i}")}
                    for i in cross_logits.argsort(descending=True, stable=True).tolist()]
            ranked = zoom_ref.make_union_indices({"acts": acts, "scout_ranked": ranked}, bids, 100, 50)
        candidates = [acts[i] for i in ranked[:128]]
        item = zoom_ref.build_zoom_sample(tok, rec["goal"], rec.get("action_history", []),
                                          candidates, max_seq_toks=budget)
        out = zoom([item], device)
        expected.append((logits, acts, cross_logits, candidates, out["rel_logits"][0], out["action_logits"][0]))
    return expected


def _check_logits(actual, expected):
    assert actual.dtype == torch.float32 and actual.device.type == "cpu"
    assert actual.shape == expected.shape
    assert (actual - expected).abs().max().item() < 1e-4


@torch.no_grad()
def test_v2_predictions(monkeypatch):
    weights, backbone = setting("V2_WEIGHTS_DIR"), setting("V2_BACKBONE")
    _reference_path(monkeypatch)
    setting("ORIG_SCOUT_V4")
    setting("ORIG_ZOOM_V6")
    use_union = bool(os.getenv("DOM_SCOUT_TEST_ORIG_CROSS_V5"))
    cross_backbone = read_manifest(weights)["cross_backbone_hf_id"] if use_union else None
    budget = 1536 if use_union else 1920
    records = [dict(DOMSnapshot.from_dict(page).to_dict(), goal=page["goal"],
                    action_history=page.get("action_history", [])) for page in pages()]
    expected = _reference_v2(backbone, records, cross_backbone, budget)
    # Release the independent reference before loading the production model.
    gc.collect()
    engine = DOMScout(weights, backbone, device="cpu", precision="fp32", use_union=use_union)
    assert engine.mode == "zoom"
    assert engine.scout.lm.get_input_embeddings().weight is engine.zoom.lm.get_input_embeddings().weight
    zoom_params = dict(engine.zoom.lm.named_parameters())
    for name, parameter in engine.scout.lm.named_parameters():
        if "lora_" not in name:
            assert parameter is zoom_params[name]
    for rec, (scout, acts, cross, candidates, rel, action) in zip(records, expected, strict=True):
        goal, history = rec["goal"], rec.get("action_history", [])
        _check_logits(engine.scout.score(rec, engine.tokenizer), scout)
        if use_union:
            _check_logits(engine.cross.score(goal, history, acts, batch_size=64), cross)
        actual_rel, actual_action = engine.zoom.score(
            goal, history, candidates, engine.tokenizer, max_seq_toks=budget,
        )
        _check_logits(actual_rel, rel)
        _check_logits(actual_action, action)
