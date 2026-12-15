"""Capture through a JavaScript bridge such as WKWebView, Playwright WebKit or Safari WebDriver.

Evaluate walk_script() in the page. It returns a JSON string, which
extract_from_walk() turns into the same snapshots as cdp.extract_from_page or
cdp.extract_tiled_from_page, so the same weights apply. The walk covers open
shadow roots and visible same-origin iframes. Page text in the payload is
private, untrusted data. Bridge captures carry no element handles, so
cdp.execute_action does not apply to them.
"""

from __future__ import annotations

import json
import math

from .cdp import _WALK_JS
from .graph import DEFAULT_MAX_ACT, MAX_NODES, _build_graph, _extract_graph, _Page, _rank_tiled_candidates
from .types import DOMSnapshot

MAX_WALK_BYTES = 32 * 1024 * 1024
MAX_WALK_ELEMENTS = 500_000
MAX_WALK_CHUNKS = 250_000
# Graph features follow parent chains, so the real ancestry depth is bounded, not the declared one.
MAX_WALK_DEPTH = 1024
MAX_WALK_COORD = 1e9
MAX_TAG_CHARS = 128
# Attributes the walk script records. Unknown names are dropped, never read.
WALK_ATTRS = frozenset({
    "id", "for", "name", "role", "type", "alt", "title", "placeholder", "value", "multiple", "required",
    "onclick", "tabindex", "is_clickable", "aria_role", "aria_label", "aria-label", "aria-disabled",
    "aria-checked", "aria-selected", "aria-expanded", "aria-required", "aria_disabled", "aria_checked",
    "aria_selected", "aria_expanded", "aria_required", "class", "input_checked", "input_value",
    "option_selected", "disabled",
})


def walk_script(*, tiled: bool = True) -> str:
    """Return a self-contained JavaScript expression that evaluates to the walk JSON string.

    Pass the same tiled value to extract_from_walk. Tiled walks also record CSS classes,
    which name icon-only controls.
    """
    if type(tiled) is not bool:
        raise ValueError("tiled must be a boolean")
    return f"(({_WALK_JS.strip()})({json.dumps(tiled)})).data"


def extract_from_walk(walk_payload: str | bytes | dict, *, tiled: bool = True, max_act: int = DEFAULT_MAX_ACT,
                      max_nodes: int = MAX_NODES, max_tiles: int = 6) -> DOMSnapshot | list[DOMSnapshot]:
    """Build a snapshot, or disjoint action tiles, from a walk_script() result.

    With tiled=True, max_act is the tile size and the result is a list of up to
    max_tiles snapshots. The payload is limited to 32 MiB: encoded bytes for a
    string, total string characters for a dict. It may hold at most 250,000 text
    chunks and nest 1024 levels deep. Raises ValueError on malformed input.
    """
    if type(tiled) is not bool:
        raise ValueError("tiled must be a boolean")
    if type(max_act) is not int or type(max_nodes) is not int or not 1 <= max_act <= DEFAULT_MAX_ACT \
            or not 1 <= max_nodes <= MAX_NODES:
        raise ValueError("Expected max_act in 1..256 and max_nodes in 1..512")
    if type(max_tiles) is not int or max_tiles < 1:
        raise ValueError("Expected a positive integer max_tiles")
    walk = _validate_walk(_decode(walk_payload))
    page = _Page.from_walk(walk)
    meta = {key: walk[key] for key in ("url", "title", "website")}
    if not tiled:
        return DOMSnapshot.from_dict(dict(_extract_graph(page, max_act, max_nodes), **meta))
    return [DOMSnapshot.from_dict(dict(g, **meta)) for g in _tile_graphs(page, max_act, max_tiles, max_nodes)]


def _tile_graphs(page: _Page, tile_size: int, max_tiles: int, max_nodes: int = MAX_NODES) -> list[dict]:
    """graph._extract_tiles with a node cap. Defaults give identical tiles."""
    if type(tile_size) is not int or not 1 <= tile_size <= DEFAULT_MAX_ACT:
        raise ValueError("Expected tile_size in 1..256")
    if type(max_tiles) is not int or max_tiles < 1:
        raise ValueError("Expected a positive integer max_tiles")
    if type(max_nodes) is not int or not 1 <= max_nodes <= MAX_NODES:
        raise ValueError("Expected max_nodes in 1..512")
    tile_size = min(tile_size, max_nodes)
    ranked = _rank_tiled_candidates(page)
    if not ranked:
        return [_build_graph(page, [], max_nodes, None)]
    tiles = []
    for start in range(0, min(len(ranked), tile_size * max_tiles), tile_size):
        act = sorted(ranked[start:start + tile_size], key=lambda el: el.order)
        graph = _build_graph(page, act, max_nodes, None, icon_hints=True)
        graph.update(tile_idx=len(tiles), n_total_ranked=len(ranked))
        tiles.append(graph)
    return tiles


def _decode(payload):
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        payload = payload.encode("utf-8", "surrogatepass")
    if not isinstance(payload, (bytes, bytearray)):
        raise ValueError("Expected a walk payload as a JSON string or object")
    if len(payload) > MAX_WALK_BYTES:
        raise ValueError("Walk payload exceeds 32 MiB")

    def reject_constant(_):
        raise ValueError("Invalid JSON number")

    try:
        walk = json.loads(bytes(payload).decode("utf-8"), parse_constant=reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid walk JSON") from exc
    if not isinstance(walk, dict):
        raise ValueError("Expected a walk object")
    return walk


def _index(value, low, high) -> bool:
    return type(value) is int and low <= value <= high


def _coord(value) -> bool:
    # Compare magnitude first: math.isfinite raises OverflowError on huge ints.
    return type(value) in (int, float) and abs(value) <= MAX_WALK_COORD and math.isfinite(value)


def _validate_walk(walk: dict) -> dict:
    """Copy the fields _Page.from_walk reads, after checking every index it follows."""
    els, chunks = walk.get("els"), walk.get("chunks")
    if not isinstance(els, list) or not isinstance(chunks, list):
        raise ValueError("Walk requires els and chunks lists")
    if len(els) > MAX_WALK_ELEMENTS:
        raise ValueError("Walk has too many elements")
    if len(chunks) > MAX_WALK_CHUNKS:
        raise ValueError("Walk has too many text chunks")
    budget = MAX_WALK_BYTES
    for chunk in chunks:
        if not isinstance(chunk, str):
            raise ValueError("Walk chunks must be strings")
        budget -= len(chunk)
    meta = {}
    for key in ("url", "title", "website"):
        value = walk.get(key, "")
        if not isinstance(value, str) or len(value) > 8192:
            raise ValueError("Invalid walk metadata")
        meta[key] = value
    scopes = walk.get("chunkScopes")
    if scopes is not None and (not isinstance(scopes, list) or len(scopes) != len(chunks)
                               or not all(_index(s, 0, MAX_WALK_ELEMENTS) for s in scopes)):
        raise ValueError("chunkScopes must list one scope per chunk")
    rows, depths = [], []
    for i, row in enumerate(els):
        if not isinstance(row, dict):
            raise ValueError("Walk elements must be objects")
        tag, attrs, bb = row.get("tag"), row.get("attrs"), row.get("bb")
        if not isinstance(tag, str) or not 0 < len(tag) <= MAX_TAG_CHARS:
            raise ValueError("Invalid walk element tag")
        if not isinstance(attrs, dict):
            raise ValueError("Invalid walk element attributes")
        clean = {}
        for name, value in attrs.items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise ValueError("Walk attributes must map strings to strings")
            budget -= len(name) + len(value)
            if name in WALK_ATTRS:
                clean[name] = value
        if not _index(row.get("parent"), -1, i - 1) or not _index(row.get("depth"), 0, MAX_WALK_DEPTH):
            raise ValueError("Invalid walk element parent or depth")
        # Parents precede children, so each element's real depth is known here.
        depth = 0 if row["parent"] < 0 else depths[row["parent"]] + 1
        if depth > MAX_WALK_DEPTH or depth != row["depth"]:
            raise ValueError("Invalid walk element parent or depth")
        depths.append(depth)
        if not _index(row.get("t0"), 0, len(chunks)) or not _index(row.get("t1"), row["t0"], len(chunks)):
            raise ValueError("Invalid walk element text range")
        if bb is not None and not (isinstance(bb, list) and len(bb) == 4 and all(map(_coord, bb))):
            raise ValueError("Invalid walk element box")
        scope = row.get("scope", 0)
        if not _index(scope, 0, MAX_WALK_ELEMENTS):
            raise ValueError("Invalid walk element scope")
        rows.append({"tag": tag, "attrs": clean, "parent": row["parent"], "depth": row["depth"],
                     "t0": row["t0"], "t1": row["t1"], "bb": None if bb is None else list(bb),
                     "scope": scope})
    if budget < 0:
        raise ValueError("Walk payload exceeds 32 MiB")
    result = dict(meta, els=rows, chunks=list(chunks))
    if scopes is not None:
        result["chunkScopes"] = list(scopes)
    return result
