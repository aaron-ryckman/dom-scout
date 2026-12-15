"""Semantic DOM graph extractor for single snapshots and disjoint action tiles.

Graph contract:
  nodes: kept elements in document (pre-)order; node_idx = position in that list.
  V_act: interactive nodes, act_idx contiguous 0..n_act-1 in document order.
  edges: [src, dst, rel]
    rel 0 parent          : src is the (nearest kept) parent of dst
    rel 1 child           : src is a child of dst
    rel 2 prev_sibling    : src is the previous kept sibling of dst
    rel 3 next_sibling    : src is the next kept sibling of dst
    rel 4 labelled_by_or_heading : src (a label or the nearest preceding heading) describes act node dst
  The kept tree is the induced tree over kept nodes (parent = nearest kept ancestor), which collapses
  every text-less, role-less wrapper div/span chain automatically.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections.abc import Sequence
from html.parser import HTMLParser

# The order is part of the checkpoint format.
ROLES = [
    "other", "button", "link", "textbox", "textarea", "checkbox", "radio", "combobox", "option", "tab", "menuitem",
    "switch", "slider", "spinbutton", "searchbox", "listbox", "form", "dialog", "main", "nav", "header", "footer",
    "section", "article", "table", "row", "cell", "columnheader", "heading", "label", "list", "listitem",
]
NUM_ROLES = 32
assert len(ROLES) == NUM_ROLES
ROLE_TO_ID: dict[str, int] = {r: i for i, r in enumerate(ROLES)}
ROLE_TO_ID["generic"] = 0  # alias of "other"
NUM_FLAGS = 8   # [is_act, is_visible, is_enabled, is_checked, is_selected, is_expanded, has_value, is_required]
NUM_GEOM = 8    # [x, y, w, h, area, depth_norm, sib_idx_norm, child_cnt_norm]
NUM_RELS = 5    # parent, child, prev_sibling, next_sibling, labelled_by_or_heading
REL_PARENT, REL_CHILD, REL_PREV, REL_NEXT, REL_LABEL = 0, 1, 2, 3, 4
ACTION_TO_ID = {"CLICK": 0, "TYPE": 1, "SELECT": 2}
MAX_TEXT_TOKS = 24
MAX_CTX_TOKS = 32
MAX_NODES = 512
DEFAULT_MAX_ACT = 256

# Attributes that only exist because of the annotation tooling (they mark the labelled target). Never read.
LEAK_ATTR_PREFIXES = ("data_pw_testid_buckeye", "data-pw-testid-buckeye")

TEXT_CHAR_CAP = 120
CTX_CHAR_CAP = 160

# Role mapping
ARIA_ROLE_ALIAS = {
    "menuitemcheckbox": "menuitem", "menuitemradio": "menuitem", "gridcell": "cell", "rowheader": "columnheader",
    "banner": "header", "contentinfo": "footer", "navigation": "nav", "region": "section", "alertdialog": "dialog",
    "treeitem": "option", "search": "form", "grid": "table", "treegrid": "table", "menu": "list",
    "menubar": "list", "tablist": "list", "radiogroup": "list", "group": "other", "presentation": "other",
    "none": "other", "generic": "other",
}
TAG_ROLE = {
    "a": "link", "button": "button", "textarea": "textarea", "option": "option", "form": "form", "dialog": "dialog",
    "main": "main", "nav": "nav", "header": "header", "footer": "footer", "section": "section", "article": "article",
    "table": "table", "tr": "row", "td": "cell", "th": "columnheader", "h1": "heading", "h2": "heading",
    "h3": "heading", "h4": "heading", "h5": "heading", "h6": "heading", "label": "label", "ul": "list",
    "ol": "list", "li": "listitem", "summary": "button", "details": "section", "aside": "section",
    "fieldset": "form", "caption": "heading", "legend": "label",
}
INPUT_TYPE_ROLE = {
    "checkbox": "checkbox", "radio": "radio", "search": "searchbox", "range": "slider", "number": "spinbutton",
    "submit": "button", "button": "button", "reset": "button", "image": "button", "file": "button",
}
INTERACTIVE_TAGS = {"a", "button", "input", "select", "textarea", "option"}
INTERACTIVE_ROLES = {
    "button", "link", "textbox", "checkbox", "radio", "combobox", "tab", "menuitem", "menuitemcheckbox",
    "menuitemradio", "switch", "option", "searchbox", "slider", "spinbutton", "listbox", "treeitem", "gridcell",
}
CONTAINER_ROLES = {"form", "dialog", "main", "nav", "header", "footer", "section", "article", "table", "list"}
ITEM_ROLES = {"row", "listitem", "cell", "columnheader"}
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track",
             "wbr"}
SKIP_TEXT_TAGS = {"script", "style", "noscript", "template", "head", "title"}

_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s).strip()


class _El:
    __slots__ = ("tag", "attrs", "parent", "children", "order", "depth", "t0", "t1", "bbox", "scope")

    def __init__(self, tag, attrs, parent, order, depth, t0):
        self.tag = tag
        self.attrs = attrs
        self.parent = parent
        self.children = []
        self.order = order
        self.depth = depth
        self.t0 = t0
        self.t1 = t0
        self.bbox = None
        self.scope = 0


class _TreeBuilder(HTMLParser):
    # Pin raw-text handling so results do not depend on the Python patch level: recent CPython security releases
    # treat iframe/noembed/... as CDATA and textarea/title as RCDATA, which would swallow Mind2Web's inlined
    # iframe subtrees. Mind2Web dumps are already serialized DOM trees; only script/style hold raw text.
    CDATA_CONTENT_ELEMENTS = ("script", "style")
    RCDATA_CONTENT_ELEMENTS = ()

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _El("#root", {}, None, -1, -1, 0)
        self.stack = [self.root]
        self.elements: list[_El] = []
        self.chunks: list[str] = []
        self.skip_depth = 0

    def _make(self, tag, attrs):
        clean = {}
        for k, v in attrs:
            if k.startswith(LEAK_ATTR_PREFIXES):
                continue
            clean[k] = "" if v is None else v
        parent = self.stack[-1]
        el = _El(tag, clean, parent, len(self.elements), parent.depth + 1, len(self.chunks))
        parent.children.append(el)
        self.elements.append(el)
        return el

    def handle_starttag(self, tag, attrs):
        el = self._make(tag, attrs)
        if tag in VOID_TAGS:
            el.t1 = len(self.chunks)
            return
        self.stack.append(el)
        if tag in SKIP_TEXT_TAGS:
            self.skip_depth += 1

    def handle_startendtag(self, tag, attrs):
        el = self._make(tag, attrs)
        el.t1 = len(self.chunks)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                while len(self.stack) > i:
                    el = self.stack.pop()
                    el.t1 = len(self.chunks)
                    if el.tag in SKIP_TEXT_TAGS:
                        self.skip_depth -= 1
                return

    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        s = _norm(data)
        if s:
            self.chunks.append(s)

    def finish(self):
        self.close()
        while len(self.stack) > 1:
            el = self.stack.pop()
            el.t1 = len(self.chunks)


def _parse_bbox(s):
    if not s:
        return None
    try:
        p = [float(v) for v in s.split(",")]
    except ValueError:
        return None
    if len(p) != 4 or not all(map(math.isfinite, p)):
        return None
    return p


class _Page:
    """Parsed page with cached per-element helpers."""

    @classmethod
    def from_html(cls, html: str) -> _Page:
        b = _TreeBuilder()
        b.feed(html)
        b.finish()
        for el in b.elements:
            el.bbox = _parse_bbox(el.attrs.get("bounding_box_rect"))
        return cls(b.elements, b.chunks)

    @classmethod
    def from_walk(cls, walk: dict) -> _Page:
        """Rebuild the same tree from a browser's pre-order walk."""
        root = _El("#root", {}, None, -1, -1, 0)
        elements = []
        for i, row in enumerate(walk["els"]):
            attrs = dict(row["attrs"], backend_node_id=str(i))
            parent = root if row["parent"] < 0 else elements[row["parent"]]
            el = _El(row["tag"], attrs, parent, i, row["depth"], row["t0"])
            el.scope = row.get("scope", 0)
            el.t1 = row["t1"]
            el.bbox = row["bb"]
            parent.children.append(el)
            elements.append(el)
        chunks = walk["chunks"]
        if "chunkScopes" in walk:
            # Group text by tree so ancestor snippets exclude nested frames and shadow roots.
            positions = {}
            for i, scope in enumerate(walk["chunkScopes"]):
                positions.setdefault(scope, []).append(i)
            offsets = {}
            grouped = []
            for scope, indices in positions.items():
                offsets[scope] = len(grouped)
                grouped.extend(chunks[i] for i in indices)
            for el in elements:
                indices = positions.get(el.scope, ())
                offset = offsets.get(el.scope, 0)
                el.t0 = offset + bisect_left(indices, el.t0)
                el.t1 = offset + bisect_left(indices, el.t1)
            chunks = grouped
        return cls(elements, chunks)

    def __init__(self, elements: list[_El], chunks: list[str]):
        self.els = elements
        self.chunks = chunks
        # page extent from the root-most elements with a bbox
        W, H = 0.0, 0.0
        for el in self.els[:8]:
            if el.bbox and el.bbox[2] > 0 and el.bbox[3] > 0:
                W = max(W, el.bbox[0] + el.bbox[2])
                H = max(H, el.bbox[1] + el.bbox[3])
        # height = full scrolled extent of visible content (pages run to y~8000+), so y stays informative
        for el in self.els:
            b = el.bbox
            if b and b[2] > 0 and b[3] > 0 and b[0] + b[2] > 0 and b[1] + b[3] > 0:
                H = max(H, b[1] + b[3])
        self.W = W if W > 0 else 1920.0
        self.H = H if H > 0 else 1080.0
        self.id_index = {}
        for el in self.els:
            i = el.attrs.get("id")
            if i:
                self.id_index.setdefault((el.scope, i), el)

    def label_target(self, el: _El) -> _El | None:
        if el.tag == "label":
            return self.id_index.get((el.scope, el.attrs.get("for")))
        return None

    def text(self, el, cap=TEXT_CHAR_CAP) -> str:
        out, n = [], 0
        for i in range(el.t0, el.t1):
            c = self.chunks[i]
            out.append(c)
            n += len(c) + 1
            if n > cap:
                break
        s = " ".join(out)
        return s[:cap].rstrip()

    def has_text(self, el) -> bool:
        return el.t1 > el.t0


def _visible(el) -> bool:
    b = el.bbox
    if b is None:
        return False
    x, y, w, h = b
    return w > 0 and h > 0 and x + w > 0 and y + h > 0


def _aria_role(el) -> str:
    """Explicit ARIA role (Mind2Web serializes some as `aria_role`)."""
    v = el.attrs.get("role") or el.attrs.get("aria_role") or ""
    v = v.strip().lower()
    return v.split(" ")[0] if v else ""


def _role(el) -> str:
    r = _aria_role(el)
    if r:
        r = ARIA_ROLE_ALIAS.get(r, r)
        if r in ROLE_TO_ID:
            return r
    t = el.tag
    if t == "input":
        ty = el.attrs.get("type", "text").lower()
        return INPUT_TYPE_ROLE.get(ty, "textbox")
    if t == "select":
        return "listbox" if ("multiple" in el.attrs) else "combobox"
    return TAG_ROLE.get(t, "other")


def _truthy(v) -> bool:
    return v is not None and str(v).strip().lower() in ("true", "", "1", "checked", "selected", "on")


def _is_interactive(el) -> bool:
    t = el.tag
    a = el.attrs
    if t in INTERACTIVE_TAGS:
        if t == "input" and a.get("type", "").lower() == "hidden":
            return False
        return True
    if _aria_role(el) in INTERACTIVE_ROLES:
        return True
    if "onclick" in a or "tabindex" in a:
        return True
    if a.get("is_clickable", "").lower() == "true":
        return True
    return False


def _is_semantic_interactive(el) -> bool:
    if el.tag in INTERACTIVE_TAGS:
        return True
    return _aria_role(el) in INTERACTIVE_ROLES


def _act_text(page: _Page, el) -> str:
    a = el.attrs
    t = el.tag
    if t == "select":
        lab = a.get("aria_label") or a.get("aria-label") or a.get("title") or a.get("name") or ""
        sel = ""
        for c in el.children:
            if c.tag == "option" and _truthy(c.attrs.get("option_selected", c.attrs.get("selected"))) and (
                    "option_selected" in c.attrs or "selected" in c.attrs):
                sel = page.text(c, 60)
                break
        if not sel:
            for c in el.children:
                if c.tag == "option":
                    sel = page.text(c, 60)
                    break
        return _norm(f"{lab} {sel}")[:TEXT_CHAR_CAP]
    if t in ("input", "textarea"):
        ty = a.get("type", "").lower()
        if ty in ("submit", "button", "reset") and a.get("value"):
            return _norm(a.get("value"))[:TEXT_CHAR_CAP]
        lab = (a.get("aria_label") or a.get("aria-label") or a.get("placeholder") or a.get("title")
               or a.get("alt") or a.get("name") or "")
        val = "" if ty == "password" else a.get("input_value") or ""
        s = f"{lab} {val}" if val and val != lab else lab
        return _norm(s)[:TEXT_CHAR_CAP]
    s = page.text(el)
    if s:
        return s
    for k in ("aria_label", "aria-label", "title", "alt", "placeholder", "value", "name"):
        v = a.get(k)
        if v and _norm(v):
            return _norm(v)[:TEXT_CHAR_CAP]
    # descendant image alt/title (icon buttons)
    stack = list(el.children)
    while stack:
        c = stack.pop(0)
        for k in ("aria_label", "aria-label", "alt", "title"):
            v = c.attrs.get(k)
            if v and _norm(v):
                return _norm(v)[:TEXT_CHAR_CAP]
        stack.extend(c.children)
        if len(stack) > 64:
            break
    return ""


def _flags(el, is_act: bool, visible: bool) -> list[float]:
    a = el.attrs
    enabled = not ("disabled" in a or a.get("aria_disabled", a.get("aria-disabled", "")).lower() == "true")
    checked = (a.get("input_checked", "").lower() == "true" or a.get("aria_checked", a.get("aria-checked", "")).lower()
               == "true" or "checked" in a)
    selected = (a.get("option_selected", "").lower() == "true" or a.get("aria_selected", a.get("aria-selected", ""))
                .lower() == "true" or "selected" in a)
    expanded = a.get("aria_expanded", a.get("aria-expanded", "")).lower() == "true"
    has_value = bool(_norm(a.get("input_value", "")))
    required = "required" in a or a.get("aria_required", a.get("aria-required", "")).lower() == "true"
    return [float(x) for x in (is_act, visible, enabled, checked, selected, expanded, has_value, required)]


def _clip01(v: float) -> float:
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


# Include short text items that may respond to delegated clicks, e.g. calendar cells.
EXTRA_LI_MAX_CHARS = 80
EXTRA_LEAF_MAX_CHARS = 40
EXTRA_LEAF_TAGS = frozenset({"span", "div", "p", "td", "strong", "b", "em", "i", "dt", "dd"})
INLINE_CHILD_TAGS = frozenset({"text", "b", "strong", "i", "em", "small", "sup", "sub", "u", "br", "mark", "abbr",
                               "font"})
EXTRA_TIER = 1.5


def _nested_in_semantic(el, hops_max: int = 6) -> bool:
    p = el.parent
    hops = 0
    while p is not None and p.tag != "#root" and hops < hops_max:
        if _is_semantic_interactive(p) and p.tag != "select":
            return True
        p = p.parent
        hops += 1
    return False


def _interactive_desc_flags(page: _Page) -> dict[int, bool]:
    """id(el) -> True iff some descendant of el is interactive (one reverse pre-order pass)."""
    flag: dict[int, bool] = {}
    for el in reversed(page.els):
        f = False
        for c in el.children:
            if flag.get(id(c)) or _is_interactive(c):
                f = True
                break
        flag[id(el)] = f
    return flag


def _extra_candidate(page: _Page, el, has_idesc: dict[int, bool]) -> bool:
    t = el.tag
    if t != "li" and t != "label" and t not in EXTRA_LEAF_TAGS:
        return False
    if not _visible(el) or not page.has_text(el):
        return False
    if t != "li" and t != "label" and not all(c.tag in INLINE_CHILD_TAGS for c in el.children):
        return False
    if _nested_in_semantic(el) or has_idesc.get(id(el), False):
        return False
    n = len(page.text(el, 200))
    if t == "li":
        return n <= EXTRA_LI_MAX_CHARS
    if t == "label":
        return True
    return n <= EXTRA_LEAF_MAX_CHARS


def rank_act_candidates(page: _Page) -> list[_El]:
    """Deterministic V_act candidate ranking from HTML only. Returns ALL candidates, best first.

    Candidates are interactive elements (tag / ARIA role / onclick / tabindex / is_clickable), excluding
    `<text>` pseudo-nodes. A clickable-only element nested (<= 6 hops) inside a semantic-interactive ancestor is
    redundant and skipped. Priority key: (tier, y-band, document order) with tiers
      0 visible and (semantic-interactive or has a name), 1 visible unnamed clickable-only,
      1.5 (v2) visible non-interactive short items: li (<= 80 chars), label, or an inline-only leaf
          span/div/p/td/strong/b/em/i/dt/dd (<= 40 chars); never inside a semantic-interactive ancestor
          (<= 6 hops) and never holding an interactive descendant,
      2 invisible semantic-interactive, 3 invisible clickable-only;
    y-bands of the bbox top: [0,1080), [1080,2160), [2160,4320), beyond (first screens first).
    Tuned on Mind2Web train shards only (never on the cross-website eval split).
    """
    cands = []
    has_idesc = None
    for el in page.els:
        if el.tag == "text" or el.tag in SKIP_TEXT_TAGS or el.tag in ("html", "body"):
            continue
        if not _is_interactive(el):
            if has_idesc is None:
                has_idesc = _interactive_desc_flags(page)
            if _extra_candidate(page, el, has_idesc):
                y = el.bbox[1]
                cands.append((EXTRA_TIER, (y >= 1080) + (y >= 2160) + (y >= 4320), el.order, el))
            continue
        sem = _is_semantic_interactive(el)
        vis = _visible(el)
        if not sem:
            # clickable-only node inside an interactive ancestor -> redundant
            if _nested_in_semantic(el):
                continue
        if vis:
            tier = 0 if (sem or _act_text(page, el)) else 1
            y = el.bbox[1]
            band = (y >= 1080) + (y >= 2160) + (y >= 4320)
        else:
            tier = 2 if sem else 3
            band = 4
        cands.append((tier, band, el.order, el))
    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    return [c[3] for c in cands]


def select_act(page: _Page, max_act: int) -> list[_El]:
    """Top-`max_act` of rank_act_candidates(), returned in document order (act_idx order)."""
    chosen = rank_act_candidates(page)[:max_act]
    chosen.sort(key=lambda e: e.order)
    return chosen


_INLINE_OR_ICON = INLINE_CHILD_TAGS | {"span", "svg", "img", "path", "use"}
_CLASS_SEP = re.compile(r"[-_:/\s]+")
_CLASS_NOISE = re.compile(
    r"(?:[a-z]{1,2}\d+|\d+|css|sc|jsx|mui|chakra|tw|v|c|s|is|has|js|ng|mat|ant|el|fa|bi|md|lg|sm|xl|"
    r"col|row|flex|grid|block|inline|hidden|active|hover|focus)", re.I,
)


def _readable_class_hint(el: _El) -> str:
    """Use readable CSS class tokens as a last resort for unnamed icons."""
    words = []
    for token in _CLASS_SEP.split(el.attrs.get("class", "")):
        if not 3 <= len(token) <= 24 or _CLASS_NOISE.fullmatch(token):
            continue
        if sum(c.isdigit() for c in token) >= max(2, len(token) // 2):
            continue
        if token.lower() not in words:
            words.append(token.lower())
        if len(words) == 6:
            break
    return " ".join(words)[:TEXT_CHAR_CAP]


def _tier_175(page: _Page, el: _El, has_idesc: dict[int, bool]) -> bool:
    """Widen visible candidates for tiled capture, including icon-only controls."""
    if el.tag not in {"label", "th", "li", "svg", "img", "i", "div"} or not _visible(el):
        return False
    attrs = el.attrs
    label = attrs.get("aria_label") or attrs.get("aria-label")
    width, height = el.bbox[2:]
    if el.tag == "svg" and (attrs.get("role") == "img" or label or attrs.get("title")):
        return True  # A named SVG can be a target even inside a button.
    if _nested_in_semantic(el):
        return False
    if el.tag == "label":
        return True
    if el.tag == "th":
        return page.has_text(el)
    if el.tag == "li":
        return len(page.text(el, 260)) <= 240
    if el.tag == "svg":
        return width <= 160 and height <= 80
    if el.tag == "img":
        return bool(attrs.get("alt") or attrs.get("title") or label or (width <= 200 and height <= 200))
    if el.tag == "i":
        return (width <= 64 and height <= 64) or page.has_text(el)
    if has_idesc[id(el)] or any(child.tag not in _INLINE_OR_ICON for child in el.children):
        return False
    return (0 < len(page.text(el, 100)) <= 80
            or (width <= 64 and height <= 64 and bool(attrs.get("class") or label)))


def _rank_tiled_candidates(page: _Page) -> list[_El]:
    ranked = rank_act_candidates(page)
    existing = set(ranked)
    has_idesc = _interactive_desc_flags(page)
    extra = [el for el in page.els if el not in existing and _tier_175(page, el, has_idesc)]

    # Stable sorting preserves document order within each screen band.
    def band(el):
        y = el.bbox[1]
        return (y >= 1080) + (y >= 2160) + (y >= 4320)

    split = next((i for i, el in enumerate(ranked) if not _visible(el)), len(ranked))
    return ranked[:split] + sorted(extra, key=band) + ranked[split:]


def _ctx_join(parts: list[str], own: str) -> str:
    """Join context parts with ' > ', removing the node's own text from each part and dropping repeats."""
    out = []
    for s in parts:
        if own and own in s:
            s = s.replace(own, " ")
        s = _norm(s)
        if s and s != own and s not in out:
            out.append(s)
    return _norm(" > ".join(out))[:CTX_CHAR_CAP]


def _ctx_role_ok(el) -> bool:
    r = _role(el)
    return r in CONTAINER_ROLES or r in ITEM_ROLES or r in ("heading", "label", "dialog")


def _keep_nodes(page: _Page, act: list[_El], max_nodes: int) -> tuple[list[_El], set[int]]:
    """Reserve space for actions first, then fill the remaining slots with context."""
    act_set = {id(e) for e in act}
    budget = max(0, max_nodes - len(act))

    # ---- V_ctx candidates with priority ----
    ctx_pri: dict[int, tuple] = {}
    ctx_el: dict[int, _El] = {}

    def add_ctx(el, pri):
        k = id(el)
        if k in act_set or el.tag == "#root":
            return
        if k not in ctx_pri or pri < ctx_pri[k][0]:
            ctx_pri[k] = (pri, el.order)
            ctx_el[k] = el

    headings = [el for el in page.els if _role(el) == "heading" and page.has_text(el)]
    for el in act:
        # semantic ancestors: wrapping labels, nearest row/listitem/cell, landmarks/forms/tables/lists
        p = el.parent
        first_item = True
        while p is not None and p.tag != "#root" and p.scope == el.scope:
            if _ctx_role_ok(p):
                r = _role(p)
                if r == "label":
                    add_ctx(p, 0)
                elif r in ITEM_ROLES and first_item:
                    add_ctx(p, 1)
                    first_item = False
                elif r in ITEM_ROLES:
                    add_ctx(p, 3)
                else:
                    add_ctx(p, 2)
            p = p.parent
        # immediate text-bearing siblings
        par = el.parent
        if par is not None:
            sibs = par.children
            i = sibs.index(el)
            for j in (i - 1, i + 1):
                if 0 <= j < len(sibs):
                    s = sibs[j]
                    if s.scope == el.scope and id(s) not in act_set and page.has_text(s) and not _is_interactive(s):
                        add_ctx(s, 4)
    for el in page.els:
        tgt = page.label_target(el)
        if tgt is not None and id(tgt) in act_set:
            add_ctx(el, 0)
    for el in headings:
        add_ctx(el, 3 if _visible(el) else 5)

    ctx_sorted = sorted(ctx_pri.items(), key=lambda kv: kv[1])
    ctx_keep = [ctx_el[k] for k, _ in ctx_sorted[:budget]]
    kept = sorted(list(act) + ctx_keep, key=lambda e: e.order)
    return kept, act_set


def _induced_tree(kept: list[_El], kept_idx: dict[int, int]):
    """Build parent and sibling edges between the nearest retained elements."""
    par_idx = [-1] * len(kept)
    for i, el in enumerate(kept):
        p = el.parent
        while p is not None and p.tag != "#root":
            if id(p) in kept_idx:
                par_idx[i] = kept_idx[id(p)]
                break
            p = p.parent
    children: list[list[int]] = [[] for _ in kept]
    roots = []
    for i, p in enumerate(par_idx):
        (children[p] if p >= 0 else roots).append(i)
    depth = [0] * len(kept)
    for i in range(len(kept)):  # doc order => parent before child
        if par_idx[i] >= 0:
            depth[i] = depth[par_idx[i]] + 1
    sib_idx = [0] * len(kept)
    edges: list[list[int]] = []
    for group in [roots] + children:
        for j, n in enumerate(group):
            sib_idx[n] = j
            if j > 0:
                edges.append([group[j - 1], n, REL_PREV])
                edges.append([n, group[j - 1], REL_NEXT])
    for i, p in enumerate(par_idx):
        if p >= 0:
            edges.append([p, i, REL_PARENT])
            edges.append([i, p, REL_CHILD])

    return par_idx, children, depth, sib_idx, edges


def extract_dom_graph(html: str, max_act: int = DEFAULT_MAX_ACT, max_nodes: int = MAX_NODES,
                      tokenizer=None) -> dict:
    """Build a graph from serialized HTML, optionally adding capped node token IDs.

    Plain HTML lacks layout information. To include visibility and geometry,
    supply bounding_box_rect="x,y,width,height" or use cdp.extract_from_page.
    """
    return _extract_graph(_Page.from_html(html), max_act, max_nodes, tokenizer)


def _extract_graph(page: _Page, max_act: int, max_nodes: int, tokenizer=None) -> dict:
    if not 1 <= max_act <= DEFAULT_MAX_ACT or not 1 <= max_nodes <= MAX_NODES:
        raise ValueError("Expected max_act in 1..256 and max_nodes in 1..512")
    act = select_act(page, min(max_act, max_nodes))
    return _build_graph(page, act, max_nodes, tokenizer)


def extract_tiled_dom_graphs(html: str, tile_size: int = DEFAULT_MAX_ACT, max_tiles: int = 6,
                             tokenizer=None) -> list[dict]:
    """Partition ranked controls across tiles. Each tile numbers actions in document order.

    Context nodes may recur across tiles. An empty page yields one graph with no actions.
    Supply bounding_box_rect attributes for visibility-based widening.
    """
    return _extract_tiles(_Page.from_html(html), tile_size, max_tiles, tokenizer)


def _extract_tiles(page: _Page, tile_size: int, max_tiles: int, tokenizer=None) -> list[dict]:
    if type(tile_size) is not int or not 1 <= tile_size <= DEFAULT_MAX_ACT:
        raise ValueError("Expected tile_size in 1..256")
    if type(max_tiles) is not int or max_tiles < 1:
        raise ValueError("Expected a positive integer max_tiles")
    ranked = _rank_tiled_candidates(page)
    if not ranked:
        return [_build_graph(page, [], MAX_NODES, tokenizer)]
    tiles = []
    for start in range(0, min(len(ranked), tile_size * max_tiles), tile_size):
        act = sorted(ranked[start:start + tile_size], key=lambda el: el.order)
        graph = _build_graph(page, act, MAX_NODES, tokenizer, icon_hints=True)
        graph.update(tile_idx=len(tiles), n_total_ranked=len(ranked))
        tiles.append(graph)
    return tiles


def _build_graph(page: _Page, act: list[_El], max_nodes: int, tokenizer, *, icon_hints=False) -> dict:
    kept, act_set = _keep_nodes(page, act, max_nodes)
    kept_idx = {id(e): i for i, e in enumerate(kept)}
    par_idx, children, depth, sib_idx, edges = _induced_tree(kept, kept_idx)
    label_for: dict[int, int] = {}
    for i, el in enumerate(kept):
        tgt = page.label_target(el)
        if tgt is not None and id(tgt) in kept_idx:
            label_for.setdefault(kept_idx[id(tgt)], i)

    texts = []
    for el in kept:
        if id(el) in act_set:
            text = _act_text(page, el)
            if icon_hints and not text and el.tag in ("svg", "i", "img"):
                text = _readable_class_hint(el)
            texts.append(text)
        else:
            r = _role(el)
            if r in CONTAINER_ROLES:
                a = el.attrs
                texts.append(_norm(a.get("aria_label") or a.get("aria-label") or a.get("title") or "")[:TEXT_CHAR_CAP])
            else:
                texts.append(page.text(el))

    nodes = []
    headings: dict[int, int] = {}
    act_counter = 0
    for i, el in enumerate(kept):
        last_heading = headings.get(el.scope, -1)
        is_act = id(el) in act_set
        ctx_parts = []
        own = texts[i]
        if last_heading >= 0:
            ctx_parts.append(texts[last_heading][:60])
        if is_act:
            # nearest ancestor (<= 8 hops, full DOM) whose text adds something beyond the node's own text, e.g. the
            # row holding "Flight A" for a repeated "Select" button (a cell holding only the button is skipped)
            p = el.parent
            hops = 0
            while p is not None and p.tag != "#root" and p.scope == el.scope and hops < 8:
                if (p.t1 - p.t0) > (el.t1 - el.t0):
                    snip = page.text(p, 100)
                    if _norm(snip.replace(own, " ") if own else snip):
                        ctx_parts.append(snip[:80])
                        break
                p = p.parent
                hops += 1
            lab_i = label_for.get(i)
            if lab_i is None:
                q = par_idx[i]
                while q >= 0 and kept[q].scope == el.scope:
                    if kept[q].tag == "label":
                        lab_i = q
                        break
                    q = par_idx[q]
            if lab_i is not None:
                ctx_parts.append(texts[lab_i][:60])
                edges.append([lab_i, i, REL_LABEL])
            if last_heading >= 0 and last_heading != lab_i:
                edges.append([last_heading, i, REL_LABEL])
        ctx_text = _ctx_join(ctx_parts, own)
        b = el.bbox if _visible(el) else None
        if b is not None:
            gx, gy = _clip01(b[0] / page.W), _clip01(b[1] / page.H)
            gw, gh = _clip01(b[2] / page.W), _clip01(b[3] / page.H)
            geom = [gx, gy, gw, gh, gw * gh]
        else:
            geom = [0.0, 0.0, 0.0, 0.0, 0.0]
        geom += [min(depth[i] / 20.0, 1.0), min(sib_idx[i] / 20.0, 1.0), min(len(children[i]) / 20.0, 1.0)]
        role = _role(el)
        if role == "heading" and page.has_text(el):
            headings[el.scope] = i
        nodes.append({
            "node_idx": i,
            "backend_node_id": el.attrs.get("backend_node_id", ""),
            "bbox": b,
            "is_act": is_act,
            "act_idx": act_counter if is_act else -1,
            "role_id": ROLE_TO_ID[role],
            "tag": el.tag,
            "role": role,
            "text": texts[i],
            "ctx_text": ctx_text,
            "flags": _flags(el, is_act, _visible(el)),
            "geom": [round(float(g), 6) for g in geom],
        })
        if is_act:
            act_counter += 1

    edges = sorted({tuple(e) for e in edges})
    edges = [list(e) for e in edges]
    if tokenizer is not None:
        tok_texts = tokenizer([n["text"] for n in nodes], add_special_tokens=False)["input_ids"] if nodes else []
        tok_ctx = tokenizer([n["ctx_text"] for n in nodes], add_special_tokens=False)["input_ids"] if nodes else []
        for n, t, c in zip(nodes, tok_texts, tok_ctx):
            n["text_token_ids"] = list(t[:MAX_TEXT_TOKS])
            n["ctx_token_ids"] = list(c[:MAX_CTX_TOKS])
    return {
        "n_act": act_counter,
        "n_nodes": len(nodes),
        "nodes": nodes,
        "edges": edges,
        "depth": depth,
        "parent": par_idx,
    }


# Text formatters (UIDs are literally e{act_idx} in both views)
def _q(s: str) -> str:
    return s.replace("\n", " ").replace('"', "'")


def _states(n) -> list[str]:
    f = n["flags"]
    st = []
    if f[3] > 0:
        st.append("checked")
    if f[4] > 0:
        st.append("selected")
    if f[5] > 0:
        st.append("expanded")
    if f[2] == 0:
        st.append("disabled")
    return st


# Deterministic short role names (2-4 chars). Unknown roles fall back to the first 4 chars of the role (or of the tag
# for role "other"), so the map never fails and never collides with an e<ID>.
ROLE_SHORT = {
    "link": "lnk", "button": "btn", "textbox": "inp", "searchbox": "srch", "textarea": "txta", "combobox": "cmb",
    "listbox": "lstb", "checkbox": "chk", "radio": "rad", "tab": "tab", "option": "opt", "listitem": "li",
    "label": "lbl", "menuitem": "mi", "cell": "td", "slider": "sld", "heading": "h", "spinbutton": "num",
    "switch": "sw", "list": "ul", "img": "img", "menu": "menu", "row": "row", "gridcell": "td",
}
TAG_SHORT = {"a": "a", "span": "span", "div": "div", "button": "btn", "label": "lbl", "input": "inp", "option": "opt",
             "li": "li", "td": "td", "p": "p", "select": "sel", "strong": "b", "em": "em", "b": "b", "ul": "ul",
             "i": "i", "img": "img", "textarea": "txta", "iframe": "ifr"}

PAGE_HEADER = "Website: {site}\nElements (all {n} interactive; e<ID> [role] text | context):"
FULL_CAPS = ((120, 28), (120, 0), (80, 0), (64, 0), (48, 0), (36, 0), (24, 0), (12, 0), (0, 0))
TOPK_CAPS = ((120, 160), (80, 80), (60, 40), (40, 0), (24, 0), (12, 0), (0, 0))


def act_node_order(sample: dict) -> list[int]:
    """Map each contiguous action ID to its index in the full graph."""
    order = [-1] * sample["n_act"]
    for i, node in enumerate(sample["nodes"]):
        idx = node["act_idx"]
        if idx == -1:
            continue
        if not 0 <= idx < len(order) or order[idx] != -1:
            raise ValueError("Invalid or duplicate action index")
        order[idx] = i
    if -1 in order:
        raise ValueError("Missing action index")
    return order


def format_history(history: Sequence[str], k: int) -> str:
    recent = (history or [])[-k:] if k > 0 else []
    return "\n".join(map(str, recent)) if recent else "None"


# Punctuation, whitespace, and the non-thinking chat template are part of A5's prompt.
_INSTRUCTION = (
    "You are a web navigation agent. Below is the current web page; every interactive element has an ID "
    "of the form e<number>.\n\n=== PAGE ===\n"
)
_QUESTION = (
    "\n=== END PAGE ===\n\nUser goal: {goal}\nPrevious actions:\n{history}\n\n"
    "Choose the next action. Reply with ONLY one line of the form: ACTION e<ID>\n"
    "where ACTION is CLICK, TYPE or SELECT (for example: CLICK e14)."
)
_TRUNCATED = "\n...[page truncated]"


class PromptBuilder:
    """Render a single-user chat, reserving room for the goal, history and answer."""

    def __init__(self, tok, max_ctx: int, max_new_tokens: int, max_history: int = 5):
        self.tok = tok
        self.budget = max_ctx - max_new_tokens
        self.max_history = max_history

    def render(self, content: str) -> str:
        if not getattr(self.tok, "chat_template", None):
            return content + "\nAnswer: "
        messages = [{"role": "user", "content": content}]
        try:
            return self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            # Older tokenizers do not accept the thinking control.
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def build(self, s: dict, page: str) -> tuple[list[int], bool]:
        tail = _QUESTION.format(
            goal=s["goal"], history=format_history(s.get("action_history", []), self.max_history)
        )

        def encode(body: str) -> list[int]:
            text = self.render(_INSTRUCTION + body + tail)
            return self.tok(text, add_special_tokens=False)["input_ids"]

        ids = encode(page)
        if len(ids) <= self.budget:
            return ids, False
        page_ids = self.tok(page, add_special_tokens=False)["input_ids"]
        keep = max(0, self.budget - len(encode(_TRUNCATED)) - 8)
        while True:
            ids = encode(self.tok.decode(page_ids[:keep]) + _TRUNCATED)
            if len(ids) <= self.budget or not keep:
                return ids, True
            keep = max(0, keep - max(8, len(ids) - self.budget))


def format_topk(sample: dict, act_ids: Sequence[int], tok, budget: int = 256) -> tuple[str, int]:
    """Render candidates in the supplied order. The budget is soft to retain all IDs."""
    order = act_node_order(sample)

    def line(idx: int, text_cap: int, ctx_cap: int) -> str:
        if not 0 <= idx < len(order):
            raise ValueError("Candidate index outside snapshot")
        node = sample["nodes"][order[idx]]
        role = node.get("role", "other")
        if role == "other":
            role = node.get("tag", "other")
        text = _q(node.get("text", ""))[:text_cap]
        ctx = _q(node.get("ctx_text", ""))[:ctx_cap]
        states = _states(node)
        result = f"- e{idx} {role}"
        if text:
            result += f' "{text}"'
        if states:
            result += " [" + ", ".join(states) + "]"
        if ctx:
            result += f' (context: "{ctx}")'
        return result

    for tc, cc in TOPK_CAPS:
        lines = [line(idx, tc, cc) for idx in act_ids]
        block = "\n".join(["Candidate elements:", *lines])
        count = len(tok(block, add_special_tokens=False)["input_ids"])
        if count <= budget:
            break
    return block, count


def _compact_line(idx: int, node: dict, tc: int, cc: int) -> str:
    role = node.get("role") or "other"
    if role == "other":
        tag = (node.get("tag") or "el").lower()
        short = TAG_SHORT.get(tag, tag[:4])
    else:
        short = ROLE_SHORT.get(role, role[:4])
    states = _states(node)
    if node["flags"][1] == 0:
        states.insert(0, "hidden")
    label = " ".join([short, *states])
    line = f"e{idx} [{label}]"
    text = _norm(node.get("text", ""))[:tc].rstrip()
    ctx = _norm(node.get("ctx_text", ""))[:cc].rstrip() if not text else ""
    if text:
        return f"{line} {text}"
    return f"{line} | {ctx}" if ctx else line


def matched_text_tokens(record: dict, tok, *, allow_overflow=False) -> int:
    """Measure the compact all-actions baseline, excluding the chat wrapper.

    Select the first character limits that fit the evaluation prompt budget.
    Keep every action, even if the last rendering exceeds the soft 6144-token cap.
    """
    order = act_node_order(record)
    header = PAGE_HEADER.format(site=record.get("website") or "?", n=len(order))
    builder = PromptBuilder(tok, 8192, 48)
    for tc, cc in FULL_CAPS:
        lines = [_compact_line(i, record["nodes"][j], tc, cc) for i, j in enumerate(order)]
        page = "\n".join([header, *lines])
        ids, truncated = builder.build(record, page)
        if not truncated and len(ids) <= 6144:
            break
    if truncated and not allow_overflow:
        raise ValueError("All-actions baseline exceeds reader context")
    return len(tok(page, add_special_tokens=False)["input_ids"])
