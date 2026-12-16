"""Prepare a report preview across an open shadow root and two same-origin frames."""

import json
import sys
from html import escape

if __package__:
    from ._cookbook import DemoScout, browser_page, example_parser, html_tiles, load_scout
else:
    from _cookbook import DemoScout, browser_page, example_parser, html_tiles, load_scout

from dom_scout.cdp import execute_action, extract_tiled_from_page

TITLE = '<input aria-label="Report title" bounding_box_rect="8,8,180,24">'
TOTALS = """<label><input type="checkbox" aria-label="Include totals"
    bounding_box_rect="16,48,18,18">Include totals</label>"""
PREVIEW = """<button bounding_box_rect="24,90,120,30">Preview report</button>"""
INNER = PREVIEW + """<output></output><script>
document.querySelector("button").onclick = () => {
  const root = top.document.querySelector("report-options").shadowRoot;
  const title = root.querySelector("input").value;
  const totals = parent.document.querySelector("input").checked;
  document.querySelector("output").textContent = title + (totals ? " with totals" : "");
};
</script>"""
OUTER = TOTALS + f'<iframe style="display:block" srcdoc="{escape(INNER)}"></iframe>'
FIXTURE = f"""<report-options></report-options>
<script>
document.querySelector("report-options").attachShadow({{mode:"open"}}).innerHTML = '{TITLE}';
</script>
<iframe style="display:block;width:400px;height:220px" srcdoc="{escape(OUTER)}"></iframe>"""

# Only the workflow supplies action types and values. Page text is untrusted.
STEPS = [
    ("TYPE", "textbox", "Report title", "Quarterly review"),
    ("CLICK", "checkbox", "Include totals", ""),
    ("CLICK", "button", "Preview report", ""),
]


def offline_tiles(step):
    # Replay serialized, expanded HTML after each change. Static extraction
    # cannot run the component script or load an iframe's srcdoc.
    title = TITLE.replace("<input", f'<input input_value="{STEPS[0][3]}"') if step else TITLE
    totals = TOTALS.replace("<input", "<input checked") if step >= 2 else TOTALS
    return html_tiles(f"<report-options>{title}</report-options>"
                      f"<iframe>{totals}<iframe>{PREVIEW}</iframe></iframe>")


def run_workflow(scout, page=None, *, review=True) -> dict:
    history, steps = [], []
    for index, (action, role, label, value) in enumerate(STEPS):
        # Each capture replaces all handles. Keep descriptions, never old IDs.
        tiles = extract_tiled_from_page(page) if page is not None else offline_tiles(index)
        nodes = [n for tile in tiles for n in tile.nodes if n.is_act]
        if not nodes:
            raise LookupError("No controls found")
        result = scout.shortlist(tiles, label, top_k=3, action_history=history.copy())
        if result.suggest_full_dom or not result.candidates:
            raise LookupError(f"Review the page manually for {label}")
        # A nearby button can rank above a checkbox whose label appears in its context.
        # Require membership in the shortlist AND a unique match across the capture.
        matches = [i for i, n in enumerate(nodes) if n.visible and (n.role, n.text) == (role, label)]
        if len(matches) != 1 or not nodes[matches[0]].flags[2]:
            raise LookupError(f"Expected a unique, enabled {role} named {label}")
        for rank, target in enumerate(result.candidates, 1):
            if target.act_idx == matches[0]:
                break
        else:
            raise LookupError(f"{label} was outside the shortlist")
        if role == "checkbox" and nodes[target.act_idx].flags[3]:
            raise LookupError("Include totals is already checked. Refusing to toggle it off")

        step = {"action": action, "target": label, "act_idx": target.act_idx, "rank": rank,
                "confidence": result.confidence, "action_history": history.copy()}
        if page is not None:
            if review:
                print(json.dumps(dict(step, value=value, bbox=target.bbox)), file=sys.stderr)
                print("Type yes to execute this step on your test page.", file=sys.stderr)
                if sys.stdin.readline().strip() != "yes":
                    raise LookupError("Workflow stopped before this action")
            execute_action(page, action, target.act_idx, value)
        steps.append(step)
        history.append(f"{action} {label}")
    return {"mode": "offline replay" if page is None else "live", "steps": steps}


def main():
    parser = example_parser(__doc__)
    parser.add_argument("--url", help="Trusted test page matching STEPS. Review each action before execution")
    args = parser.parse_args()
    if args.demo:
        if args.url:
            parser.error("--url requires --weights-dir")
        print(json.dumps(run_workflow(DemoScout()), indent=2))
        return

    scout = load_scout(args.weights_dir)
    with browser_page() as page:
        if args.url:
            page.goto(args.url)
        else:
            page.set_content(FIXTURE)
        try:
            report = run_workflow(scout, page, review=bool(args.url))
        except LookupError as exc:
            parser.exit(1, f"{exc}\n")
        if not args.url:
            report["preview"] = page.frame_locator("iframe").frame_locator("iframe").locator("output").inner_text()
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
