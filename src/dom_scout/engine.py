"""Thread-safe prediction APIs. Each hybrid engine owns one frozen parameter store."""

from __future__ import annotations

import re
import threading
from time import perf_counter

import torch

from .graph import act_node_order, format_topk, matched_text_tokens
from .models import DOMPortScout, HybridTextReader, load_backbone
from .types import Candidate, DOMSnapshot, ShortlistResult, StepResult
from .weights import BACKBONE, load_weights


def resolve_device(device="auto"):
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    return torch.device(device)


def _elapsed(start):
    return round((perf_counter() - start) * 1000, 3)


def _scaled_budget(count: int, base_budget: int = 256, base_k: int = 10, max_budget: int = 4096) -> int:
    if count <= base_k:
        return base_budget
    return min(max_budget, max(base_budget, int(round(base_budget * count / base_k))))


def _prepare(snapshot, goal, action_history, top_k):
    if type(top_k) is not int or not 1 <= top_k <= 256:
        raise ValueError("top_k must be in 1..256")
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 4096:
        raise ValueError("Expected a goal of 1 to 4096 characters")
    if not isinstance(action_history, (list, tuple)) or not all(isinstance(x, str) for x in action_history):
        raise ValueError("Expected a sequence of action descriptions")
    history = list(action_history[-5:])
    if sum(map(len, history)) > 4096:
        raise ValueError("Recent history exceeds 4096 characters")
    if isinstance(snapshot, dict):
        snapshot = DOMSnapshot.from_dict(snapshot)
    if not isinstance(snapshot, DOMSnapshot) or not snapshot.n_act:
        raise ValueError("Expected a snapshot containing at least one actionable node")
    return dict(snapshot.to_dict(), goal=goal, action_history=history)


def _prompt_view(record):
    # Limit control-token and line spoofing in exported snippets. Natural-language
    # instructions can still occur in labels. Keep the trained A5 input unchanged.
    def clean(value):
        value = re.sub(r"[\x00-\x1f\x7f-\x9f\u2028-\u202e\u2066-\u2069]", " ", value)
        return value.replace("<|", "‹|").replace("|>", "|›")

    return dict(record, nodes=[
        dict(n, **{key: clean(n[key]) for key in ("text", "ctx_text", "role", "tag")})
        for n in record["nodes"]
    ])


class DOMScout:
    """Load A3 once and rank controls from snapshots or equivalent dictionaries."""

    mode = "scout"

    def __init__(self, weights_dir, backbone=BACKBONE, device="auto", precision=None):
        self.device = resolve_device(device)
        precision = precision or ("fp16" if self.device.type == "cuda" else "fp32")
        dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        if precision not in dtypes:
            raise ValueError("Expected fp16, bf16 or fp32")
        self._lock = threading.Lock()
        weights, self.weights_sha256 = load_weights(weights_dir, hybrid=self.mode == "hybrid")
        hf, self.tokenizer = load_backbone(str(backbone), self.device, dtypes[precision])
        self.scout = DOMPortScout(hf, weights["scout.pt"])
        if self.mode == "hybrid":
            self.reader = HybridTextReader(hf, weights["hybrid.pt"])

    def _rank(self, record, k):
        logits = self.scout.score(record, self.tokenizer)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite pointer scores. Try fp32 precision.")
        probs = logits.softmax(-1).tolist()
        order = act_node_order(record)

        def candidate(i):
            node = record["nodes"][order[i]]
            return Candidate(i, node["backend_node_id"], node["role"], node["text"], node["ctx_text"],
                             probs[i], float(logits[i]), bool(node["flags"][1]), node["bbox"])

        ranked = logits.topk(min(k, len(order))).indices.tolist()
        return [candidate(i) for i in ranked], sorted(ranked)

    def shortlist(self, snapshot, goal, top_k=15, action_history=()) -> ShortlistResult:
        """Return ranked candidates and a compact text view in document order."""
        start = perf_counter()
        record = _prepare(snapshot, goal, action_history, top_k)
        with self._lock:
            ranking = perf_counter()
            candidates, indices = self._rank(record, top_k)
            rank_ms = _elapsed(ranking)
            text, tokens = format_topk(_prompt_view(record), indices, self.tokenizer,
                                       _scaled_budget(len(indices)))
            full = matched_text_tokens(record, self.tokenizer)
        return ShortlistResult(candidates, text, record["n_act"], full, tokens, full / tokens,
                               {"scout_ms": rank_ms, "total_ms": _elapsed(start)})


class HybridDOMAgent(DOMScout):
    """Rank with A3 and decode the selected text with the A5 adapter."""

    mode = "hybrid"

    def step(self, snapshot, goal, action_history=(), top_k=10) -> StepResult:
        """Predict one action. An out-of-shortlist prediction has no element handle."""
        start = perf_counter()
        record = _prepare(snapshot, goal, action_history, top_k)
        with self._lock:
            ranking = perf_counter()
            candidates, indices = self._rank(record, top_k)
            rank_ms = _elapsed(ranking)
            reading = perf_counter()
            budget = _scaled_budget(len(indices), self.reader.cfg["topk_budget"],
                                    int(self.reader.cfg.get("top_k", 10)))
            text, _ = format_topk(record, indices, self.tokenizer, budget)
            action, idx, value, raw, tokens = self.reader.predict(record, text, self.tokenizer)
            read_ms = _elapsed(reading)
        element = next((c for c in candidates if c.act_idx == idx), None)
        return StepResult(action, idx, element.backend_node_id if element else None, element, value,
                          raw, candidates, tokens, {"scout_ms": rank_ms, "reader_ms": read_ms,
                                                    "total_ms": _elapsed(start)}, indices)
