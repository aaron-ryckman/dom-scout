"""Wire types. Node positions index the graph, act_idx indexes the selectable slots."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields


class JSONRecord:
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls, payload: str):
        return cls.from_dict(json.loads(payload))

    @classmethod
    def from_dict(cls, obj: dict):
        if not isinstance(obj, dict):
            raise ValueError(f"Expected a {cls.__name__} object")
        try:
            return cls(**{f.name: obj[f.name] for f in fields(cls) if f.name in obj})
        except TypeError as exc:
            raise ValueError(f"Invalid {cls.__name__}") from exc


def _vector(values, size):
    return (isinstance(values, (list, tuple)) and len(values) == size
            and all(type(n) in (int, float) and abs(n) <= 1e9 and math.isfinite(n) for n in values))


@dataclass
class DOMNode(JSONRecord):
    node_idx: int
    act_idx: int
    role: str
    text: str = ""
    ctx_text: str = ""
    backend_node_id: str = ""
    tag: str = "other"
    role_id: int | None = None
    is_act: bool | None = None
    flags: list[float] | None = None
    geom: list[float] = field(default_factory=lambda: [0.0] * 8)
    bbox: list[float] | None = None

    def __post_init__(self):
        from .graph import ROLE_TO_ID

        if type(self.node_idx) is not int or type(self.act_idx) is not int or self.act_idx < -1:
            raise ValueError("Expected integer node and action indices")
        if not all(isinstance(s, str) and len(s) <= 2048 for s in
                   (self.role, self.tag, self.text, self.ctx_text)):
            raise ValueError("Invalid node strings")
        if type(self.backend_node_id) not in (str, int):
            raise ValueError("Invalid backend_node_id")
        self.backend_node_id = str(self.backend_node_id)
        if self.role_id is None:
            self.role_id = ROLE_TO_ID.get(self.role, 0)
        if type(self.role_id) is not int or not 0 <= self.role_id < 32:
            raise ValueError("Invalid role_id")
        if self.is_act is None:
            self.is_act = self.act_idx >= 0
        if self.is_act is not (self.act_idx >= 0):
            raise ValueError("is_act disagrees with act_idx")
        if self.flags is None:
            self.flags = [float(self.is_act), 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        if not _vector(self.flags, 8) or not _vector(self.geom, 8):
            raise ValueError("Expected eight numeric flags and geometry features")
        if self.bbox is not None and not _vector(self.bbox, 4):
            raise ValueError("Invalid bbox")

    @property
    def visible(self) -> bool:
        return bool(self.flags[1])


@dataclass
class DOMSnapshot(JSONRecord):
    nodes: list[DOMNode]
    edges: list[list[int]] = field(default_factory=list)
    website: str = ""
    url: str = ""
    title: str = ""

    def __post_init__(self):
        if not isinstance(self.nodes, list) or len(self.nodes) > 512:
            raise ValueError("Expected a list of at most 512 nodes")
        self.nodes = [n if isinstance(n, DOMNode) else DOMNode.from_dict(n) for n in self.nodes]
        if any(i != n.node_idx for i, n in enumerate(self.nodes)):
            raise ValueError("node_idx must match array position")
        if self.n_act > 256 or sorted(n.act_idx for n in self.nodes if n.is_act) != list(range(self.n_act)):
            raise ValueError("Expected contiguous act_idx from zero, with at most 256 slots")
        if not isinstance(self.edges, list) or len(self.edges) > 8192:
            raise ValueError("Invalid edges list")
        for e in self.edges:
            if (not isinstance(e, (list, tuple)) or len(e) != 3 or any(type(i) is not int for i in e)
                    or min(e[:2]) < 0 or max(e[:2]) >= len(self.nodes) or not 0 <= e[2] < 5):
                raise ValueError("Expected edge [source, destination, relation] with valid indices")
        if not all(isinstance(s, str) for s in (self.website, self.url, self.title)):
            raise ValueError("Invalid page metadata")

    @property
    def n_act(self) -> int:
        return sum(n.is_act for n in self.nodes)

    def to_dict(self) -> dict:
        return dict(asdict(self), n_act=self.n_act, n_nodes=len(self.nodes))

    @classmethod
    def from_dict(cls, obj: dict):
        result = super().from_dict(obj)
        if obj.get("n_act", result.n_act) != result.n_act or obj.get("n_nodes", len(result.nodes)) != len(result.nodes):
            raise ValueError("Snapshot counts disagree with nodes")
        return result


@dataclass
class Candidate(JSONRecord):
    act_idx: int
    backend_node_id: str
    role: str
    text: str
    ctx_text: str
    prob: float
    logit: float
    visible: bool
    bbox: list[float] | None


@dataclass
class ShortlistResult(JSONRecord):
    candidates: list[Candidate]
    shortlist_text: str
    n_act_slots: int
    matched_full_text_tokens: int
    shortlist_tokens: int
    compression_ratio: float
    timing_ms: dict[str, float]
    confidence: float | None = None
    suggest_full_dom: bool = False

    @classmethod
    def from_dict(cls, obj):
        result = super().from_dict(obj)
        result.candidates = [Candidate.from_dict(c) for c in result.candidates]
        return result


@dataclass
class StepResult(JSONRecord):
    action_type: str
    act_idx: int
    backend_node_id: str | None
    element: Candidate | None
    value: str
    raw_output: str
    candidates_top10: list[Candidate]
    prompt_tokens: int
    timing_ms: dict[str, float]
    stage1_topk: list[int]

    @property
    def pred_act_idx(self) -> int:
        return self.act_idx

    @classmethod
    def from_dict(cls, obj):
        return cls(**{**obj, "element": Candidate.from_dict(obj["element"]) if obj["element"] else None,
                      "candidates_top10": [Candidate.from_dict(c) for c in obj["candidates_top10"]]})
