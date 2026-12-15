"""Native accessibility trees as DOM snapshots: macOS AXUIElement, Windows UIA and AT-SPI.

Experimental pilot. The weights were trained on web pages only, so expect lower
accuracy than on the web until they are fine-tuned on native traces. Use
suggest_full_dom to route uncertain screens to a screenshot fallback.

Input schema, one JSON object per element. Unknown keys are ignored.

  role          str, required. A macOS AX role ("AXButton"), a Windows UIA control
                type ("Button", "ControlType.Edit") or an AT-SPI role ("push button").
                Unknown roles become generic nodes.
  subrole       str. macOS subrole, e.g. "AXSecureTextField", "AXSwitch", "AXTabButton".
  title         str. Visible title. Static text may carry its text in value instead.
  label         str. Explicit accessible name, e.g. a field's label.
  description   str. Accessibility description, e.g. an icon button's name.
  value         str | number | bool. Never read for secure or password fields.
  placeholder, help, identifier   str. help is the tooltip.
  enabled, focused, selected, expanded, required, visible, password   bool.
  checked       bool | "mixed". Defaults from a numeric value on checkboxes,
                switches and radio buttons (0, 1, 2 = mixed).
  actions       list[str]. "AXPress", "press", "click" or "invoke" makes any role clickable.
  frame         [x, y, w, h] or {"x", "y", "width", "height"}, in screen points.
  children      list of elements.
  app, window_title   str, on the root only: the snapshot's website and title.

Boxes are rebased so the first framed element (normally the window) starts at
(0, 0). Elements outside their window or scroll area have no box. Titled windows,
sheets, dialogs and groups get a synthetic heading spanning the top 28 points of
the container, so their title reaches the context of the controls inside, and
not of controls after the container. Any role or subrole containing "secure" or
"password" is treated as a secure field.
Controls carry their names as labels, not text, so a control's context comes
from the static text of its row or section, and from the values of rows and
cells, rather than from sibling controls. Live capture never reads the value or
children of an element whose role or subrole it cannot read.
Unlabelled, non-interactive groups, scroll areas and split groups are collapsed.
backend_node_id is the element's child-index path from the root, e.g. "0.2.5".
"""

from __future__ import annotations

import math
import re
import sys

from .graph import DEFAULT_MAX_ACT, MAX_NODES, _extract_graph, _Page
from .types import DOMSnapshot
from .webkit import _tile_graphs

MAX_AX_NODES = 20_000
MAX_AX_DEPTH = 256
MAX_AX_CHARS = 300
TITLE_STRIP = 28.0

# kind -> (tag, role attribute). The role attribute selects the graph role and interactivity.
_KINDS = {
    "button": ("button", "button"), "popup": ("popupbutton", "combobox"), "checkbox": ("checkbox", "checkbox"),
    "switch": ("switch", "switch"), "radio": ("radio", "radio"), "menuitem": ("menuitem", "menuitem"),
    "tab": ("tab", "tab"), "link": ("a", "link"), "item": ("row", "option"), "row": ("row", "row"),
    "textfield": ("input", "textbox"), "secure": ("input", "textbox"), "search": ("input", "searchbox"),
    "combobox": ("input", "combobox"), "textarea": ("textarea", ""), "spin": ("input", "spinbutton"),
    "slider": ("input", "slider"), "cell": ("cell", "cell"), "columnheader": ("columnheader", "columnheader"),
    "heading": ("heading", "heading"), "text": ("statictext", ""), "image": ("image", ""),
    "window": ("window", "main"), "sheet": ("sheet", "dialog"), "dialog": ("dialog", "dialog"),
    "toolbar": ("toolbar", "header"), "list": ("list", "list"), "table": ("table", "table"),
    "webarea": ("webarea", "article"), "group": ("group", "section"), "other": ("generic", ""),
}
_ACT = {"button", "popup", "checkbox", "switch", "radio", "menuitem", "tab", "link", "item"}
_FIELD_TYPES = {"textfield": "text", "secure": "password", "search": "search", "combobox": "text",
                "textarea": "", "spin": "number", "slider": "range"}
_CHECKABLE = {"checkbox", "switch", "radio"}
_MODAL = {"sheet", "dialog"}
_TITLED = {"window", "sheet", "dialog", "group"}
_TEXT = {"text", "heading", "other", "columnheader"}
_CLIPS = {"window", "sheet", "dialog"}
_PRESS = {"axpress", "press", "click", "invoke", "activate"}

_MAC_ROLES = {
    "AXButton": "button", "AXPopUpButton": "popup", "AXMenuButton": "button", "AXDisclosureTriangle": "button",
    "AXIncrementor": "spin", "AXStepper": "spin", "AXTextField": "textfield", "AXSecureTextField": "secure",
    "AXTextArea": "textarea", "AXSearchField": "search", "AXComboBox": "combobox", "AXCheckBox": "checkbox",
    "AXSwitch": "switch", "AXRadioButton": "radio", "AXMenuItem": "menuitem", "AXMenuBarItem": "menuitem",
    "AXTab": "tab", "AXRadioGroup": "list", "AXTabGroup": "list", "AXLink": "link", "AXRow": "row",
    "AXOutlineRow": "item", "AXCell": "cell", "AXSlider": "slider", "AXHeading": "heading",
    "AXStaticText": "text", "AXImage": "image", "AXWindow": "window", "AXSheet": "sheet", "AXDialog": "dialog",
    "AXPopover": "dialog", "AXToolbar": "toolbar", "AXGroup": "group", "AXScrollArea": "group",
    "AXSplitGroup": "group", "AXList": "list", "AXTable": "table", "AXOutline": "list", "AXBrowser": "list",
    "AXGrid": "table", "AXMenu": "list", "AXMenuBar": "list", "AXWebArea": "webarea", "AXColorWell": "button",
    "AXDateField": "textfield", "AXApplication": "group", "AXColumn": "group", "AXLayoutArea": "group",
    "AXLayoutItem": "group", "AXSplitter": "group", "AXScrollBar": "group", "AXValueIndicator": "group",
    "AXMatte": "group", "AXRuler": "group", "AXDrawer": "group", "AXUnknown": "group", "AXHelpTag": "text",
}
_MAC_SUBROLES = {
    "AXSecureTextField": "secure", "AXSwitch": "switch", "AXTabButton": "tab", "AXSearchField": "search",
    "AXOutlineRow": "item", "AXDialog": "dialog", "AXSystemDialog": "dialog", "AXToggle": "checkbox",
}
# Windows UIA control types and AT-SPI role names, lowercased without separators.
_ALIASES = {
    "button": "button", "pushbutton": "button", "splitbutton": "button", "togglebutton": "button",
    "checkbox": "checkbox", "checkmenuitem": "menuitem", "radiobutton": "radio", "radiomenuitem": "menuitem",
    "combobox": "combobox", "edit": "textfield", "entry": "textfield", "textbox": "textfield",
    "passwordtext": "secure", "password": "secure", "passwordbox": "secure", "searchbox": "search",
    "hyperlink": "link", "link": "link", "listitem": "item", "treeitem": "item", "menuitem": "menuitem",
    "slider": "slider", "spinner": "spin", "spinbutton": "spin", "tabitem": "tab", "pagetab": "tab",
    "tab": "list", "pagetablist": "list", "switch": "switch", "toggleswitch": "switch",
    "text": "text", "label": "text", "statictext": "text", "paragraph": "text", "tooltip": "text",
    "heading": "heading", "headeritem": "columnheader", "columnheader": "columnheader",
    "tablecolumnheader": "columnheader", "rowheader": "columnheader", "image": "image", "icon": "image",
    "window": "window", "frame": "window", "dialog": "dialog", "alert": "dialog", "filechooser": "dialog",
    "toolbar": "toolbar", "appbar": "toolbar", "group": "group", "pane": "group", "panel": "group",
    "filler": "group", "scrollpane": "group", "splitpane": "group", "viewport": "group", "custom": "group",
    "section": "group", "form": "group", "list": "list", "listbox": "list", "tree": "list", "menu": "list",
    "menubar": "list", "table": "table", "datagrid": "table", "treetable": "table", "calendar": "table",
    "dataitem": "row", "tablerow": "row", "tablecell": "cell", "document": "webarea",
    "documentweb": "webarea", "documentframe": "webarea",
}
_MAC_ROLE_KEYS = {role[2:].lower(): kind for role, kind in _MAC_ROLES.items()}
_MAC_SUBROLE_KEYS = {role[2:].lower(): kind for role, kind in _MAC_SUBROLES.items()}
_SCROLLERS = {"axscrollarea", "scrollarea", "scrollpane", "scrollviewer", "viewport"}
_READABLE_ID = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{2,63}")
_STRINGS = ("role", "subrole", "title", "label", "description", "placeholder", "help", "identifier",
            "app", "window_title")
_FLAGS = ("enabled", "focused", "selected", "expanded", "required", "visible", "password")


def ax_tree_to_snapshot(tree: dict, *, max_act: int = DEFAULT_MAX_ACT, max_nodes: int = MAX_NODES) -> DOMSnapshot:
    """Convert a native accessibility tree into one snapshot with at most max_act actions."""
    if type(max_act) is not int or type(max_nodes) is not int or not 1 <= max_act <= DEFAULT_MAX_ACT \
            or not 1 <= max_nodes <= MAX_NODES:
        raise ValueError("Expected max_act in 1..256 and max_nodes in 1..512")
    page, meta = _ax_page(tree)
    return DOMSnapshot.from_dict(dict(_extract_graph(page, max_act, max_nodes), **meta))


def ax_tree_to_tiles(tree: dict, *, tile_size: int = DEFAULT_MAX_ACT, max_tiles: int = 6,
                     max_nodes: int = MAX_NODES) -> list[DOMSnapshot]:
    """Convert a native accessibility tree into disjoint action tiles for DOMScout.shortlist."""
    if type(tile_size) is not int or not 1 <= tile_size <= DEFAULT_MAX_ACT:
        raise ValueError("Expected tile_size in 1..256")
    if type(max_tiles) is not int or max_tiles < 1:
        raise ValueError("Expected a positive integer max_tiles")
    if type(max_nodes) is not int or not 1 <= max_nodes <= MAX_NODES:
        raise ValueError("Expected max_nodes in 1..512")
    page, meta = _ax_page(tree)
    return [DOMSnapshot.from_dict(dict(g, **meta)) for g in _tile_graphs(page, tile_size, max_tiles, max_nodes)]


def _ax_page(tree: dict) -> tuple[_Page, dict]:
    walk, paths = _ax_walk(tree)
    page = _Page.from_walk(walk)
    for el, path in zip(page.els, paths):
        el.attrs["backend_node_id"] = path
    return page, {key: walk[key] for key in ("url", "title", "website")}


def _text(value) -> str:
    return " ".join(value.split())[:MAX_AX_CHARS] if isinstance(value, str) else ""


def _finite(value, limit: float = 1e7) -> bool:
    """Bounded real number. PyObjC bridges NSNumber to int and float subclasses."""
    # Compare magnitude first: math.isfinite raises OverflowError on huge ints.
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= limit \
        and math.isfinite(value)


def _number(value) -> bool:
    return type(value) in (int, float) and _finite(value)


def _frame(frame):
    if frame is None:
        return None
    if isinstance(frame, dict):
        frame = [frame.get(k) for k in ("x", "y", "width", "height")]
    if not isinstance(frame, (list, tuple)) or len(frame) != 4 or not all(map(_number, frame)) \
            or frame[2] < 0 or frame[3] < 0:
        raise ValueError("AX frame must be [x, y, w, h] with finite numbers and nonnegative size")
    return [float(v) for v in frame]


def _key(role: str) -> str:
    key = role.strip()
    for prefix in ("ControlType.", "UIA_", "ATSPI_ROLE_", "ROLE_"):
        if key.startswith(prefix):
            key = key[len(prefix):]
    if key.endswith("ControlTypeId"):
        key = key[:-len("ControlTypeId")]
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _kind(role: str, subrole: str) -> str:
    if subrole.strip() in _MAC_SUBROLES:
        return _MAC_SUBROLES[subrole.strip()]
    if role.strip() in _MAC_ROLES:
        return _MAC_ROLES[role.strip()]
    sub, key = _key(subrole), _key(role)
    if sub.startswith("ax") and sub[2:] in _MAC_SUBROLE_KEYS:
        return _MAC_SUBROLE_KEYS[sub[2:]]
    if key in _ALIASES:
        return _ALIASES[key]
    if key.startswith("ax") and key[2:] in _MAC_ROLE_KEYS:
        return _MAC_ROLE_KEYS[key[2:]]
    return _MAC_ROLE_KEYS.get(key, "other")


def _secure(role: str, subrole: str) -> bool:
    """Fail closed: any role or subrole naming a secure or password field hides its value."""
    return any(word in _key(name) for name in (role, subrole) for word in ("secure", "password"))


def _read(node: dict) -> dict:
    """Validate one element and return its normalized fields."""
    if not isinstance(node, dict):
        raise ValueError("AX elements must be objects")
    out = {}
    for key in _STRINGS:
        value = node.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError("AX text fields must be strings")
        out[key] = value or ""
    if not out["role"].strip() or len(out["role"]) > 128:
        raise ValueError("AX elements require a role")
    for key in _FLAGS:
        value = node.get(key)
        if value is not None and type(value) is not bool:
            raise ValueError("AX state fields must be booleans")
        out[key] = value
    checked = node.get("checked")
    if checked is not None and type(checked) is not bool and checked != "mixed":
        raise ValueError("AX checked must be a boolean or 'mixed'")
    value = node.get("value")
    if value is not None and not isinstance(value, str) and type(value) is not bool and not _number(value):
        raise ValueError("AX value must be a string, finite number or boolean")
    actions = node.get("actions")
    actions = [] if actions is None else actions
    if not isinstance(actions, list) or len(actions) > 64 or not all(isinstance(a, str) for a in actions):
        raise ValueError("AX actions must be a list of strings")
    children = node.get("children")
    children = [] if children is None else children
    if not isinstance(children, list):
        raise ValueError("AX children must be a list")
    kind = _kind(out["role"], out["subrole"])
    secure = kind == "secure" or out["password"] is True or _secure(out["role"], out["subrole"])
    if secure:
        kind, value, children = "secure", None, []
    if kind in _CHECKABLE and checked is None and (type(value) is bool or value in (0, 1, 2)):
        checked = "mixed" if value == 2 and type(value) is not bool else bool(value)
    if out["role"] == "AXDisclosureTriangle" and out["expanded"] is None and value in (0, 1):
        out["expanded"] = bool(value)
    pressable = any(a.lower() in _PRESS for a in actions)
    out.update(kind=kind, checked=checked, value=value, children=children, pressable=pressable,
               frame=_frame(node.get("frame")),
               clips=kind in _CLIPS or _key(out["role"]) in _SCROLLERS)
    return out


def _name(n: dict) -> str:
    return _text(n["title"]) or _text(n["label"]) or _text(n["description"])


def _value_text(n: dict) -> str:
    value = n["value"]
    if isinstance(value, str):
        return _text(value)
    if _number(value):
        return format(value, "g")
    return ""


def _ax_walk(tree: dict) -> tuple[dict, list[str]]:
    """Lower an AX tree to the browser walk format, returning the walk and each element's path."""
    if not isinstance(tree, dict):
        raise ValueError("Expected an AX tree object")
    # Pre-order validation. Parents always precede their children.
    nodes, stack = [], [(tree, -1, 0, "0")]
    while stack:
        node, parent, depth, path = stack.pop()
        if len(nodes) >= MAX_AX_NODES:
            raise ValueError("AX tree exceeds 20000 elements")
        if depth > MAX_AX_DEPTH:
            raise ValueError("AX tree exceeds 256 levels")
        n = _read(node)
        n.update(parent=parent, path=path, kids=[])
        index = len(nodes)
        nodes.append(n)
        if parent >= 0:
            nodes[parent]["kids"].append(index)
        for i in range(len(n["children"]) - 1, -1, -1):
            stack.append((n["children"][i], index, depth + 1, f"{path}.{i}"))

    # Rows that hold their own controls are context; other rows are selectable.
    inner = [False] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        n = nodes[i]
        n["act"] = (n["kind"] in _ACT or n["kind"] in _FIELD_TYPES or n["pressable"]
                    or (n["kind"] == "row" and not inner[i]))
        if n["parent"] >= 0 and (n["act"] or inner[i]):
            inner[n["parent"]] = True

    origin = next((n["frame"][:2] for n in nodes if n["frame"]), [0.0, 0.0])
    root = nodes[0]
    title = _text(root["window_title"]) or (_name(root) if root["kind"] in _TITLED - {"group"} else "")
    walk = {"els": [], "chunks": [], "chunkScopes": [], "url": "", "title": title, "website": _text(root["app"])}
    paths, scopes = [], [0]
    inf = math.inf
    # Each stack entry: (node index, emitted parent, depth, clip rect, hidden, scope) or an exit marker.
    stack = [(0, -1, 0, (-inf, -inf, inf, inf), False, 0)]
    while stack:
        entry = stack.pop()
        if entry[0] == "exit":
            walk["els"][entry[1]]["t1"] = len(walk["chunks"])
            continue
        i, parent, depth, clip, hidden, scope = entry
        n = nodes[i]
        kind = n["kind"]
        hidden = hidden or n["visible"] is False
        if kind in _MODAL:
            # Sheets and popovers can extend past their parent window.
            clip = (-inf, -inf, inf, inf)
        box = None
        if n["frame"]:
            x, y = n["frame"][0] - origin[0], n["frame"][1] - origin[1]
            w, h = n["frame"][2:]
            if (not hidden and w > 0 and h > 0 and max(x, clip[0]) < min(x + w, clip[2])
                    and max(y, clip[1]) < min(y + h, clip[3])):
                box = [x, y, w, h]
            if n["clips"]:
                clip = (max(clip[0], x), max(clip[1], y), min(clip[2], x + w), min(clip[3], y + h))
        name = _name(n)
        # Controls carry their names as labels, so ancestor text stays row and section content.
        own = ""
        if kind in _TEXT:
            own = (_value_text(n) if kind == "text" else "") or name or _value_text(n)
        elif kind in ("row", "cell"):
            # A value-only row or cell is still the text that tells its rows apart.
            value = _value_text(n)
            own = " ".join(s for s in (name, value if value != name else "") if s)
        collapse = (not n["act"] and not name and not own and i != 0
                    and (kind in ("group", "other") or (kind in ("text", "image") and not n["kids"])))
        child_parent, child_depth = parent, depth
        if not collapse:
            # Modals and titled groups are separate trees, so their titles stop at their edges.
            if i != 0 and (kind in _MODAL or (kind == "group" and name)):
                scope = len(scopes)
                scopes.append(scope)
            index = len(walk["els"])
            child_parent, child_depth = index, depth + 1
            walk["els"].append(_element(n, name, parent, depth, len(walk["chunks"]), box, scope))
            paths.append(n["path"])
            stack.append(("exit", index))
            if kind in _TITLED and name:
                strip = None if box is None else [box[0], box[1], box[2], min(box[3], TITLE_STRIP)]
                walk["els"].append({"tag": "heading", "attrs": {"role": "heading"}, "parent": index,
                                    "depth": depth + 1, "t0": len(walk["chunks"]), "t1": len(walk["chunks"]) + 1,
                                    "bb": strip, "scope": scope})
                paths.append(n["path"] + ".title")
                walk["chunks"].append(name)
                walk["chunkScopes"].append(scope)
            if own:
                walk["chunks"].append(own)
                walk["chunkScopes"].append(scope)
        for k in reversed(n["kids"]):
            stack.append((k, child_parent, child_depth, clip, hidden, scope))
    if len(scopes) == 1:
        del walk["chunkScopes"]
    return walk, paths


def _element(n: dict, name: str, parent: int, depth: int, t0: int, box, scope: int) -> dict:
    kind = n["kind"]
    tag, role = _KINDS[kind]
    attrs = {"role": role} if role else {}
    if kind == "row" and n["act"]:
        attrs["is_clickable"] = "true"
    elif n["pressable"] and kind not in _ACT and kind not in _FIELD_TYPES:
        attrs["is_clickable"] = "true"
    if kind in _FIELD_TYPES:
        if _FIELD_TYPES[kind]:
            attrs["type"] = _FIELD_TYPES[kind]
        label = _text(n["label"]) or _text(n["title"]) or _text(n["description"])
        if label:
            attrs["aria-label"] = label
        if n["placeholder"]:
            attrs["placeholder"] = _text(n["placeholder"])
        if kind != "secure" and _value_text(n):
            attrs["input_value"] = _value_text(n)
    elif kind == "popup":
        label = " ".join(s for s in (name, _value_text(n)) if s)
        if label:
            attrs["aria-label"] = label
    elif name:
        attrs["aria-label"] = name
        if kind == "image":
            attrs["alt"] = name
    if n["help"]:
        attrs["title"] = _text(n["help"])
    if _READABLE_ID.fullmatch(n["identifier"]) and not n["identifier"].startswith("_NS"):
        attrs["name"] = n["identifier"]
    if n["enabled"] is False:
        attrs["disabled"] = ""
    if n["checked"] is not None:
        attrs["aria-checked"] = "mixed" if n["checked"] == "mixed" else str(n["checked"]).lower()
    for key in ("selected", "expanded", "required"):
        if n[key] is not None:
            attrs["aria-" + key] = str(n[key]).lower()
    row = {"tag": tag, "attrs": attrs, "parent": parent, "depth": depth, "t0": t0, "t1": t0, "bb": box}
    if scope:
        row["scope"] = scope
    return row


def capture_macos_ax_tree(*, pid: int | None = None, app_name: str | None = None, max_depth: int = 24,
                          max_nodes: int = 4000) -> dict:
    """Capture the focused window of a running macOS app as an AX tree for ax_tree_to_tiles.

    Defaults to the frontmost app. Requires PyObjC and Accessibility permission for
    this process. Never reads the value or children of secure text fields, or of
    elements whose role or subrole cannot be read. The returned text is private,
    untrusted data.
    """
    if sys.platform != "darwin":
        raise RuntimeError("Native AX capture requires macOS")
    if pid is not None and app_name is not None:
        raise ValueError("Pass pid or app_name, not both")
    if pid is not None and (type(pid) is not int or pid <= 0):
        raise ValueError("pid must be a positive integer")
    if app_name is not None and (not isinstance(app_name, str) or not app_name.strip()):
        raise ValueError("app_name must be a nonempty string")
    if type(max_depth) is not int or not 1 <= max_depth <= MAX_AX_DEPTH:
        raise ValueError("max_depth must be in 1..256")
    if type(max_nodes) is not int or not 1 <= max_nodes <= MAX_AX_NODES:
        raise ValueError("max_nodes must be in 1..20000")
    try:
        import AppKit
        import ApplicationServices as ax
    except ImportError as exc:
        raise ImportError('Install PyObjC for native capture: pip install "dom-scout[macos]"') from exc
    if not ax.AXIsProcessTrusted():
        raise RuntimeError("Grant this process Accessibility access in System Settings > "
                           "Privacy & Security > Accessibility")
    workspace = AppKit.NSWorkspace.sharedWorkspace()
    if pid is not None:
        app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    elif app_name is not None:
        wanted = app_name.strip().casefold()
        app = next((a for a in workspace.runningApplications()
                    if str(a.localizedName() or "").casefold() == wanted), None)
    else:
        app = workspace.frontmostApplication()
    if app is None:
        raise ValueError("No matching running application")
    element = ax.AXUIElementCreateApplication(app.processIdentifier())
    ax.AXUIElementSetMessagingTimeout(element, 2.0)
    windows = _attr(ax, element, "AXWindows") or []
    window = _attr(ax, element, "AXFocusedWindow") or _attr(ax, element, "AXMainWindow") \
        or (windows[0] if len(windows) else None)
    if window is None:
        raise RuntimeError("The application has no accessible window")
    tree = _capture(ax, window, max_depth, max_nodes)
    tree["app"] = str(app.localizedName() or "")[:MAX_AX_CHARS]
    tree["window_title"] = tree.get("title", "")
    return tree


def _attr(ax, element, name):
    try:
        error, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    except Exception:  # PyObjC raises for unsupported attribute types on some elements.
        return None
    return value if error == 0 else None


# kAXErrorAttributeUnsupported and kAXErrorNoValue: the element has no such attribute or no value for it.
_AX_ABSENT = (-25205, -25212)


def _checked_attr(ax, element, name) -> tuple[bool, object]:
    """Return (known, value). known is False when the read failed for any other reason."""
    try:
        error, value = ax.AXUIElementCopyAttributeValue(element, name, None)
    except Exception:
        return False, None
    if error == 0:
        return True, value
    return error in _AX_ABSENT, None


def _checked_role(ax, element) -> tuple[bool, str, str]:
    """Return (known, role, subrole). Fails closed: any unexpected read error leaves known False."""
    known_role, role = _checked_attr(ax, element, "AXRole")
    known_sub, subrole = _checked_attr(ax, element, "AXSubrole")
    known = known_role and known_sub and (role is None or isinstance(role, str)) \
        and (subrole is None or isinstance(subrole, str))
    return known, str(role) if isinstance(role, str) else "", str(subrole) if isinstance(subrole, str) else ""


def _same(a, b) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)  # Expected to use CFEqual for PyObjC AXUIElementRefs.
    except Exception:
        return True


def _inside(ax, node, ancestor) -> bool:
    """Whether node is ancestor or lies below it. An unreadable or overlong chain counts as inside."""
    for _ in range(MAX_AX_DEPTH):
        if _same(node, ancestor):
            return True
        known, node = _checked_attr(ax, node, "AXParent")
        if not known:
            return True
        if node is None:
            return False
    return True


def _point(ax, value, kind, default):
    if value is None:
        return None
    ok, result = ax.AXValueGetValue(value, getattr(ax, kind, default), None)
    return result if ok else None


# Text inputs hold user data, so they are never read as another field's label.
_TEXT_INPUT_ROLES = {"AXTextField", "AXTextArea", "AXSecureTextField", "AXComboBox", "AXSearchField"}
_FIELD_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "AXIncrementor", "AXSlider",
                "AXPopUpButton", "AXDateField"}
_SELF_INTERACTIVE = {"AXButton", "AXPopUpButton", "AXMenuButton", "AXDisclosureTriangle", "AXCheckBox",
                     "AXRadioButton", "AXMenuItem", "AXMenuBarItem", "AXLink", "AXOutlineRow", "AXSlider",
                     "AXIncrementor", "AXTextField", "AXTextArea", "AXSearchField", "AXComboBox",
                     "AXSecureTextField", "AXColorWell"}


def _capture(ax, root, max_depth: int, max_nodes: int) -> dict:
    out = {}
    stack, count = [(root, out, 0)], 0
    while stack:
        element, node, depth = stack.pop()
        count += 1
        known, role, subrole = _checked_role(ax, element)
        node["role"] = role or "AXUnknown"
        if subrole:
            node["subrole"] = subrole
        secure = _secure(node["role"], subrole)
        # Fail closed: if the role or subrole could not be read, the element may be a secure field.
        # Neither its value nor its children are read.
        blind = secure or not known
        for key, name in (("title", "AXTitle"), ("description", "AXDescription"),
                          ("placeholder", "AXPlaceholderValue"), ("help", "AXHelp"),
                          ("identifier", "AXIdentifier")):
            value = _attr(ax, element, name)
            if isinstance(value, str) and value:
                node[key] = str(value)[:MAX_AX_CHARS]
        for key, name in (("enabled", "AXEnabled"), ("focused", "AXFocused"), ("selected", "AXSelected"),
                          ("expanded", "AXExpanded"), ("required", "AXRequired")):
            value = _attr(ax, element, name)
            if isinstance(value, (bool, int)) and value in (0, 1):
                node[key] = bool(value)
        if secure:
            node["password"] = True
        elif not blind:
            # Secure and unverified elements never reach this read.
            value = _attr(ax, element, "AXValue")
            if isinstance(value, str):
                node["value"] = str(value)[:MAX_AX_CHARS]
            elif isinstance(value, bool):
                node["value"] = bool(value)
            elif _finite(value):
                node["value"] = int(value) if isinstance(value, int) else float(value)
        if node["role"] in _FIELD_ROLES or secure:
            label = _label_text(ax, element, guarded=blind)
            if label:
                node["label"] = label
        position = _point(ax, _attr(ax, element, "AXPosition"), "kAXValueCGPointType", 1)
        size = _point(ax, _attr(ax, element, "AXSize"), "kAXValueCGSizeType", 2)
        if position is not None and size is not None:
            frame = [getattr(position, "x", None), getattr(position, "y", None),
                     getattr(size, "width", None), getattr(size, "height", None)]
            if all(map(_finite, frame)) and frame[2] >= 0 and frame[3] >= 0:
                node["frame"] = [float(v) for v in frame]
        if node["role"] not in _SELF_INTERACTIVE:
            try:
                error, actions = ax.AXUIElementCopyActionNames(element, None)
            except Exception:
                error, actions = 1, None
            if error == 0 and actions and "AXPress" in actions:
                node["actions"] = ["AXPress"]
        if blind or depth >= max_depth:
            continue
        children = _attr(ax, element, "AXChildren") or []
        kept = []
        for child in children:
            if count + len(stack) + len(kept) >= max_nodes:
                break
            kept.append(child)
        if kept:
            node["children"] = [{} for _ in kept]
            for child, slot in zip(reversed(kept), reversed(node["children"])):
                stack.append((child, slot, depth + 1))
    return out


def _label_text(ax, element, *, guarded: bool) -> str:
    """Read a field's label through AXTitleUIElement without reading any field's value.

    The label must be another element whose role is readable, not secure and not a
    text input. Only static text gives its AXValue. With guarded set (secure or
    unverified fields), a label inside the field itself is ignored.
    """
    label = _attr(ax, element, "AXTitleUIElement")
    if label is None or _same(label, element):
        return ""
    known, role, subrole = _checked_role(ax, label)
    if not known or not role or _secure(role, subrole) or role in _TEXT_INPUT_ROLES \
            or _kind(role, subrole) in _FIELD_TYPES:
        return ""
    if guarded and _inside(ax, label, element):
        return ""
    names = ("AXValue", "AXTitle", "AXDescription") if role == "AXStaticText" else ("AXTitle", "AXDescription")
    for name in names:
        text = _attr(ax, label, name)
        if isinstance(text, str) and text.strip():
            return str(text)[:MAX_AX_CHARS]
    return ""
