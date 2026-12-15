"""Synchronous Playwright capture and explicit actions on the latest snapshot.

Capture runs on any Playwright Page: Chromium, WebKit or Firefox. Without
Element.checkVisibility (WebKit before Safari 17.4), visibility falls back to
computed display, visibility and opacity. For WKWebView or Safari WebDriver,
see dom_scout.webkit. CDP discovery and connect_and_extract need Chromium.

Capture walks the main document, open shadow roots and visible same-origin
iframes up to four levels deep. Closed shadow roots and cross-origin frames
are skipped. Backend IDs are walk positions valid for one capture. A prediction
never triggers an action on its own.
"""

from __future__ import annotations

import json
import re
from contextlib import ExitStack, closing
from http.client import HTTPConnection, HTTPException
from urllib.parse import urlsplit

from .graph import DEFAULT_MAX_ACT, MAX_NODES, _extract_graph, _extract_tiles, _Page
from .types import DOMSnapshot


# Live properties override the original HTML. Pass only attributes the model
# reads and keep element references in a JSHandle, outside the serialized graph.
_WALK_JS = r"""
(tiled) => {
  const skipTags = new Set(['script','style','noscript','template','head','title']);
  const textTypes = new Set(['text','search','email','url','tel','number','date',
                             'datetime-local','month','week','time','color','']);
  const fields = new Set([
    'id','for','name','role','type','alt','title','placeholder','value','multiple',
    'required','onclick','tabindex','is_clickable','aria_role','aria_label','aria-label',
    'aria-disabled','aria-checked','aria-selected','aria-expanded','aria-required',
    'aria_disabled','aria_checked','aria_selected','aria_expanded','aria_required'
  ]);
  if (tiled) fields.add('class');
  const sx = window.scrollX, sy = window.scrollY;
  const els = [], refs = [], chunks = [], chunkScopes = [];
  const seenDocs = new Set([document]);
  let nextScope = 0;
  // Bound additional subtrees without truncating the main light DOM.
  let extraLeft = 100000;
  // WebKit before Safari 17.4 lacks checkVisibility. Approximate it with
  // computed styles, including transparent ancestors in the same document.
  // Ancestors follow the flat tree: a slotted element's parent is its slot.
  // Without a style API, keep treating the element as visible.
  const faded = new Map();
  function styleOf(el) {
    const view = (el.ownerDocument && el.ownerDocument.defaultView) || window;
    return typeof view.getComputedStyle === 'function' ? view.getComputedStyle(el) : null;
  }
  function transparent(el) {
    if (!el || el.nodeType !== 1) return false;
    if (faded.has(el)) return faded.get(el);
    const style = styleOf(el);
    const root = typeof el.getRootNode === 'function' ? el.getRootNode() : null;
    const parent = el.assignedSlot || el.parentElement || (root && root.host) || null;
    const result = (style !== null && parseFloat(style.opacity) <= 0) || transparent(parent);
    faded.set(el, result);
    return result;
  }
  function styleVisible(el) {
    const style = styleOf(el);
    return style === null || (style.display !== 'none' && style.visibility !== 'hidden' &&
      style.visibility !== 'collapse' && !transparent(el));
  }
  function walkChildren(root, parent, depth, skip, frame, scope) {
    for (const c of root.childNodes) {
      if (scope && !extraLeft) break;
      if (c.nodeType === 3 && !skip) {
        const s = c.data.replace(/\s+/g, ' ').trim();
        if (s) {
          chunks.push(s);
          chunkScopes.push(scope);
        }
      } else if (c.nodeType === 1) {
        walk(c, parent, depth, skip, frame, scope);
      }
    }
  }
  function walk(el, parent, depth, skip, frame, scope) {
    if (scope) {
      if (!extraLeft || depth > 1024) return;
      --extraLeft;
    }
    const tag = el.localName, attrs = {};
    for (const a of el.attributes) {
      if (!fields.has(a.name)) continue;
      if (a.name === 'value' && (el.type === 'password' || el.type === 'hidden')) continue;
      attrs[a.name] = a.value.slice(0, 300);
    }
    if (tag === 'input' || tag === 'textarea') {
      const ty = (el.type || '').toLowerCase();
      if (ty === 'checkbox' || ty === 'radio') attrs.input_checked = String(el.checked);
      else if ((tag === 'textarea' || textTypes.has(ty)) && el.value) attrs.input_value = el.value;
    }
    if (tag === 'option') attrs.option_selected = String(el.selected);
    if (el.disabled === true) attrs.disabled = '';
    let bb = null, r;
    if (!skip) {
      r = el.getBoundingClientRect();
      const x = frame.ox + r.x, y = frame.oy + r.y;
      if (r.width > 0 && r.height > 0 &&
          (frame.depth === 0 || (
            Math.max(x, frame.left) < Math.min(x + r.width, frame.right) &&
            Math.max(y, frame.top) < Math.min(y + r.height, frame.bottom))) &&
          (typeof el.checkVisibility === 'function'
            ? el.checkVisibility({opacityProperty: true, visibilityProperty: true})
            : styleVisible(el))) {
        bb = [x + sx, y + sy, r.width, r.height];
      }
    }
    const i = els.length;
    els.push({tag, attrs, parent, depth, t0: chunks.length, t1: 0, bb});
    if (scope !== 0) els[i].scope = scope;
    refs.push(el);
    skip = skip || skipTags.has(tag);
    walkChildren(el, i, depth + 1, skip, frame, scope);
    // Slotted elements were already visited as light DOM children.
    const shadow = el.shadowRoot;
    if (shadow && shadow.host === el) {
      walkChildren(shadow, i, depth + 1, skip, frame, ++nextScope);
    }
    if (tag === 'iframe' && !skip && bb !== null && frame.depth < 4) {
      const fw = el.clientWidth, fh = el.clientHeight;
      let doc = null;
      if (fw > 0 && fh > 0) {
        try { doc = el.contentDocument; } catch (_) {}
      }
      if (doc && doc.documentElement && !seenDocs.has(doc)) {
        seenDocs.add(doc);
        const fx = frame.ox + r.x + (el.clientLeft || 0);
        const fy = frame.oy + r.y + (el.clientTop || 0);
        // Intersect nested content boxes in top viewport coordinates.
        walk(doc.documentElement, i, depth + 1, false, {
          ox: fx, oy: fy, depth: frame.depth + 1,
          left: Math.max(frame.left, fx), top: Math.max(frame.top, fy),
          right: Math.min(frame.right, fx + fw), bottom: Math.min(frame.bottom, fy + fh)
        }, ++nextScope);
      }
    }
    els[i].t1 = chunks.length;
  }
  walk(document.documentElement, -1, 0, false, {
    ox: 0, oy: 0, depth: 0, left: -Infinity, top: -Infinity, right: Infinity, bottom: Infinity
  }, 0);
  const data = JSON.stringify({els, chunks, chunkScopes: nextScope ? chunkScopes : undefined,
                               url: location.href, title: document.title, website: location.host});
  return {data, refs};
}
"""


def extract_from_page(page, max_act: int = DEFAULT_MAX_ACT, max_nodes: int = MAX_NODES) -> DOMSnapshot:
    """Snapshot a synchronous Playwright page with document-space [x, y, w, h] boxes.

    Works with Chromium, WebKit and Firefox pages. The returned text can include form contents. Treat snapshots as private,
    untrusted data. Each capture replaces the handles used by execute_action.
    """
    return _capture(page, lambda tree: [_extract_graph(tree, max_act, max_nodes)], tiled=False)[0]


def extract_tiled_from_page(page, tile_size: int = DEFAULT_MAX_ACT, max_tiles: int = 6) -> list[DOMSnapshot]:
    """Build disjoint action tiles from a single walk of a synchronous Playwright page.

    Works with Chromium, WebKit and Firefox pages. For execute_action use the shortlist's global act_idx, counting across tiles
    in capture order. Each tile's own action indices start at zero.
    """
    return _capture(page, lambda tree: _extract_tiles(tree, tile_size, max_tiles), tiled=True)


def _capture(page, build_graphs, *, tiled: bool) -> list[DOMSnapshot]:
    old = getattr(page, "_dom_scout_targets", None)
    if old is not None:
        page._dom_scout_targets = None
        old.dispose()

    capture = page.evaluate_handle(_WALK_JS, tiled)
    try:
        walk = json.loads(capture.evaluate("capture => capture.data"))
        snapshots = []
        for record in build_graphs(_Page.from_walk(walk)):
            record.update(url=walk["url"], title=walk["title"], website=walk["website"])
            snapshots.append(DOMSnapshot.from_dict(record))
        indices = [int(n.backend_node_id) for snapshot in snapshots for n in snapshot.nodes if n.is_act]
        page._dom_scout_targets = capture.evaluate_handle(
            "(capture, indices) => indices.map(i => capture.refs[i])", indices
        )
        page._dom_scout_target_count = len(indices)
        return snapshots
    finally:
        capture.dispose()


def _local_origin(cdp_url: str) -> tuple[str, int]:
    if not isinstance(cdp_url, str):
        raise ValueError("Expected a local CDP URL")
    parsed = urlsplit(cdp_url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username is not None or not parsed.port or parsed.path not in {"", "/"}
            or parsed.query or parsed.fragment):
        raise ValueError("Expected a loopback CDP origin such as http://127.0.0.1:9222")
    return ("::1" if parsed.hostname == "::1" else "127.0.0.1"), parsed.port


def _resolve_endpoint(host: str, port: int) -> str:
    """Resolve a loopback browser endpoint without accepting redirects or proxy settings."""
    with closing(HTTPConnection(host, port, timeout=5)) as conn:
        conn.request("GET", "/json/version")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("CDP discovery failed")
        info = json.loads(response.read(65536))
    # Pin the connection to the requested origin, even if the advertised
    # debugger URL points elsewhere.
    ws = info.get("webSocketDebuggerUrl") if isinstance(info, dict) else None
    path = urlsplit(ws).path if isinstance(ws, str) else ""
    if not re.fullmatch(r"/devtools/browser/[a-zA-Z0-9_-]+", path):
        raise ValueError("Invalid CDP browser endpoint")
    authority = "[::1]" if host == "::1" else host
    return f"ws://{authority}:{port}{path}"


def connect_and_extract(cdp_url: str, *, page_index: int = -1, tiled: bool = False) -> DOMSnapshot | list[DOMSnapshot]:
    """Capture an existing local Chromium tab, defaulting to the last open page.

    Use only a trusted, dedicated debug browser. Disconnect after capture and
    leave its pages open. For actions, use extract_from_page on your own Page.
    """
    host, port = _local_origin(cdp_url)
    try:
        from playwright.sync_api import Error as PlaywrightError, sync_playwright
    except ImportError as exc:
        raise ImportError("Install dom-scout[browser] for CDP extraction") from exc
    try:
        endpoint = _resolve_endpoint(host, port)
        with sync_playwright() as pw:
            browser = pw.chromium.connect_over_cdp(endpoint, timeout=10000)
            try:
                pages = [page for context in browser.contexts for page in context.pages]
                if not -len(pages) <= page_index < len(pages):
                    raise ValueError("No open page at that index")
                if tiled:
                    return extract_tiled_from_page(pages[page_index])
                return extract_from_page(pages[page_index])
            finally:
                browser.close()
    except (HTTPException, OSError, PlaywrightError) as exc:
        raise ValueError("Cannot capture the local CDP page") from exc


def execute_action(page, action_type: str, act_idx: int, value: str = "", timeout_ms: int = 3000) -> None:
    """Execute one reviewed action against the latest capture on the same Page.

    Raises on stale or invisible targets. Never pass unreviewed predictions to
    this helper. Re-extract after each action and after navigating.
    """
    action = action_type.upper()
    if action not in {"CLICK", "TYPE", "SELECT"}:
        raise ValueError("Expected CLICK, TYPE or SELECT")
    targets = getattr(page, "_dom_scout_targets", None)
    count = getattr(page, "_dom_scout_target_count", DEFAULT_MAX_ACT)
    if targets is None or type(act_idx) is not int or not 0 <= act_idx < count:
        raise ValueError("Expected a target from a live capture on this page")
    with ExitStack() as handles:
        handle = targets.get_property(str(act_idx))
        handles.callback(handle.dispose)
        target = handle.as_element()
        if target is None:
            raise ValueError("Missing or stale target")
        # The walk creates handles in the main frame. Playwright hit-tests
        # clicks in the handle's frame, so adopt the exact node in its owner.
        if not target.evaluate("el => el.ownerDocument === document"):
            owner = target.owner_frame()
            if owner is None or owner == page.main_frame:
                raise ValueError("Missing or stale target")
            local = owner.evaluate_handle("el => el", target)
            handles.callback(local.dispose)
            target = local.as_element()
        if target is None or not target.evaluate("el => el.isConnected && el.ownerDocument === document"):
            raise ValueError("Missing or stale target")
        tag = target.evaluate("el => el.localName")
        if tag == "option" and action in {"SELECT", "CLICK"}:
            parent = target.evaluate_handle("el => el.closest('select')")
            handles.callback(parent.dispose)
            select = parent.as_element()
            if select is None or not select.is_visible():
                raise ValueError("Option has no visible select control")
            select.select_option(element=target, timeout=timeout_ms)
        elif not target.is_visible():
            raise ValueError("Target is hidden")
        elif action == "TYPE":
            target.fill(value, timeout=timeout_ms)
        elif action == "SELECT" and tag == "select":
            label = target.evaluate("(el, v) => Array.from(el.options).some(o => o.label === v)", value)
            if label:
                target.select_option(label=value, timeout=timeout_ms)
            else:
                target.select_option(value=value, timeout=timeout_ms)
        else:
            target.click(timeout=timeout_ms)
