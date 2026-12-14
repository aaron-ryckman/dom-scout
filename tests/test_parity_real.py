"""Adapter equality and independent prediction parity with the original inference code."""

import copy
import json
import os
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dom_scout import DOMSnapshot, HybridDOMAgent
from dom_scout.graph import extract_dom_graph, format_topk
from dom_scout.weights import load_weights
from test_unit import assert_portable


def setting(name):
    value = os.getenv("DOM_SCOUT_TEST_" + name)
    if not value:
        pytest.skip(f"Set DOM_SCOUT_TEST_{name}")
    return Path(value)


def original(name):
    return torch.load(setting(name), map_location="cpu", weights_only=True)


def test_portable_adapters():
    root = setting("WEIGHTS_DIR")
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
    backbone, weights = setting("BACKBONE"), setting("WEIGHTS_DIR")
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
