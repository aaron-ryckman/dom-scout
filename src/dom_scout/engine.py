"""Thread-safe prediction APIs sharing one frozen Qwen parameter store per engine."""

from __future__ import annotations

import math
import re
import threading
from time import perf_counter

import torch

from .graph import act_node_order, format_topk, matched_text_tokens
from .models import (
    DOMPortScout, DOMScoutV4, DOMZoomV6, HybridTextReader, MiniLMCrossEncoder, load_backbone,
)
from .types import Candidate, DOMSnapshot, ShortlistResult, StepResult
from .weights import BACKBONE_V2, FORMAT_V2, load_weights, read_manifest

_DEFAULT_TOP_K = object()
CONFIDENCE_TEMPERATURE = 2.0
CONFIDENCE_FALLBACK_THRESHOLD = 0.50


def shortlist_confidence(logits: torch.Tensor, top_k: int, *, has_absent: bool = True,
                         temperature: float = CONFIDENCE_TEMPERATURE) -> float:
    """Return top-k probability mass, optionally including Zoom's absent class in the denominator."""
    return round(_shortlist_confidence_raw(logits, top_k, has_absent=has_absent, temperature=temperature), 4)


def _shortlist_confidence_raw(logits: torch.Tensor, top_k: int, *, has_absent: bool, temperature: float) -> float:
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must be finite")
    if not logits.numel() or top_k == 0:
        return 0.0
    scores = logits.float().sort(descending=True).values / temperature
    if has_absent:
        # Zoom scores are already relative to the absent logit.
        scores = torch.cat((scores, scores.new_zeros(1)))
    probs = scores.softmax(-1)
    mass = probs[:min(top_k, len(logits))].sum().item()
    return min(1.0, max(0.0, mass))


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


def make_union_indices(page, cross_ranked_bids, top_m, scout_quota):
    """Reserve the Scout quota, fill from unseen cross hits, then backfill from Scout."""
    scout = page["scout_ranked"]
    if not cross_ranked_bids:
        return scout[:top_m]
    by_id = {}
    for i, node in enumerate(page["acts"]):
        by_id.setdefault(str(node.get("backend_node_id") or f"idx_{i}"), i)
    cross = [by_id[x["bid"]] for x in cross_ranked_bids if x["bid"] in by_id]
    return list(dict.fromkeys([*scout[:scout_quota], *cross, *scout[scout_quota:]]))[:top_m]


def _ranked(logits):
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite ranking scores. Try fp32 precision.")
    return logits.argsort(descending=True, stable=True).tolist()


class DOMScout:
    """Rank controls with the bundle's default pipeline or with Scout alone."""

    mode = "scout"

    def __init__(self, weights_dir, backbone=None, device="auto", precision=None, *,
                 mode="auto", use_union=False, top_m=None):
        manifest = read_manifest(weights_dir)
        self.format = manifest["format"]
        v2 = self.format == FORMAT_V2
        if mode == "auto":
            mode = "zoom" if v2 else self.mode
        if self.mode == "hybrid":
            if v2 or mode != "hybrid":
                raise ValueError("HybridDOMAgent requires a v1 hybrid bundle")
        elif mode != "scout" and not (v2 and mode == "zoom"):
            raise ValueError("Expected scout mode, or zoom with a v2 bundle")
        if type(use_union) is not bool:
            raise ValueError("use_union must be a boolean")
        if mode != "zoom" and (use_union or top_m is not None):
            raise ValueError("Union and top_m require zoom mode")
        if top_m is not None and (type(top_m) is not int or not 1 <= top_m <= 256):
            raise ValueError("top_m must be in 1..256")
        self.mode = mode
        self.use_union = use_union
        self.top_m = top_m if top_m is not None else (100 if use_union else 128)
        self.max_seq_toks = 1536 if self.top_m <= 100 else 1920
        self.device = resolve_device(device)
        precision = precision or ("fp16" if self.device.type in ("cuda", "mps") else "fp32")
        dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
        if precision not in dtypes:
            raise ValueError("Expected fp16, bf16 or fp32")
        self._lock = threading.Lock()
        weights, self.weights_sha256 = load_weights(
            weights_dir, hybrid=self.mode == "hybrid", zoom=self.mode == "zoom", cross=use_union
        )
        backbone = backbone or manifest.get("backbone_hf_id", BACKBONE_V2)
        hf, self.tokenizer = load_backbone(str(backbone), self.device, dtypes[precision])
        self.scout = (DOMScoutV4 if v2 else DOMPortScout)(hf, weights["scout.pt"])
        if self.mode == "hybrid":
            self.reader = HybridTextReader(hf, weights["hybrid.pt"])
        elif self.mode == "zoom":
            self.zoom = DOMZoomV6(hf, weights["zoom.pt"])
            if use_union:
                self.cross = MiniLMCrossEncoder(manifest["cross_backbone_hf_id"], weights["cross.pt"],
                                                self.device, dtypes[precision])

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
        return [candidate(i) for i in ranked], sorted(ranked), logits

    def _rank_v2(self, records, top_k):
        start = perf_counter()
        acts, logits = self.scout.score_tiles(records, self.tokenizer)
        ranked = _ranked(logits)
        timing = {"scout_ms": _elapsed(start)}
        # The renderer and live capture handles use a single page-wide index.
        goal, history = records[0]["goal"], records[0]["action_history"]
        record = dict(goal=goal, action_history=history, website=records[0]["website"], n_act=len(acts),
                      nodes=[dict(n, act_idx=i) for i, n in enumerate(acts)])
        chosen = list(range(len(acts)))
        if self.mode == "zoom":
            bids = None
            if self.use_union:
                start = perf_counter()
                cross = self.cross.score(goal, history, acts)
                bids = [{"bid": str(acts[i]["backend_node_id"] or f"idx_{i}")} for i in _ranked(cross)]
                timing["cross_ms"] = _elapsed(start)
            page = {"acts": acts, "scout_ranked": ranked}
            chosen = make_union_indices(page, bids, self.top_m, self.top_m // 2)
            start = perf_counter()
            logits, _ = self.zoom.score(goal, history, [acts[i] for i in chosen], self.tokenizer,
                                        max_seq_toks=self.max_seq_toks)
            ranked = _ranked(logits)
            timing["zoom_ms"] = _elapsed(start)
        probs = logits.softmax(-1).tolist()
        candidates = []
        for local in ranked[:top_k]:
            idx = chosen[local]
            node = acts[idx]
            candidates.append(Candidate(idx, node["backend_node_id"], node["role"], node["text"],
                                        node["ctx_text"], probs[local], float(logits[local]),
                                        bool(node["flags"][1]), node["bbox"]))
        return record, candidates, timing, logits

    def shortlist(self, snapshot, goal, top_k=_DEFAULT_TOP_K, action_history=()) -> ShortlistResult:
        """Return ranked candidates and compact text in capture order. Defaults to 20 for v2, 15 for v1."""
        start = perf_counter()
        v2 = self.format == FORMAT_V2
        if top_k is _DEFAULT_TOP_K:
            top_k = 20 if v2 else 15
        snapshots = snapshot if v2 and isinstance(snapshot, list) else [snapshot]
        if not snapshots:
            raise ValueError("Expected at least one tile")
        records = [_prepare(s, goal, action_history, top_k) for s in snapshots]
        with self._lock:
            if v2:
                record, candidates, timing, logits = self._rank_v2(records, top_k)
                indices = sorted(c.act_idx for c in candidates)
            else:
                record = records[0]
                ranking = perf_counter()
                candidates, indices, logits = self._rank(record, top_k)
                timing = {"scout_ms": _elapsed(ranking)}
            zoom = v2 and self.mode == "zoom"
            raw_mass = _shortlist_confidence_raw(
                logits, len(candidates), has_absent=zoom, temperature=CONFIDENCE_TEMPERATURE if zoom else 1.0
            )
            suggest_full_dom = zoom and raw_mass < CONFIDENCE_FALLBACK_THRESHOLD
            confidence = round(raw_mass, 4)
            text, tokens = format_topk(_prompt_view(record), indices, self.tokenizer,
                                       _scaled_budget(len(indices)))
            full = matched_text_tokens(record, self.tokenizer, allow_overflow=v2)
        return ShortlistResult(candidates, text, record["n_act"], full, tokens, full / tokens,
                               {**timing, "total_ms": _elapsed(start)},
                               confidence=confidence, suggest_full_dom=suggest_full_dom)


class HybridDOMAgent(DOMScout):
    """Rank with A3 and decode the selected text with the A5 adapter."""

    mode = "hybrid"

    def step(self, snapshot, goal, action_history=(), top_k=10) -> StepResult:
        """Predict one action. An out-of-shortlist prediction has no element handle."""
        start = perf_counter()
        record = _prepare(snapshot, goal, action_history, top_k)
        with self._lock:
            ranking = perf_counter()
            candidates, indices, _ = self._rank(record, top_k)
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
