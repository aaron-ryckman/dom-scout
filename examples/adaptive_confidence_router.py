"""Choose how much evidence to send downstream, keeping fallback HTML local."""

import json

if __package__:
    from ._cookbook import DemoScout, example_parser, html_tiles, load_scout
else:
    from _cookbook import DemoScout, example_parser, html_tiles, load_scout

from dom_scout import ShortlistResult


def route(result: ShortlistResult, full_dom: str) -> tuple[str, str]:
    """Return the destination and its untrusted input. Thresholds are policy choices."""
    # The SDK sets its flag before rounding confidence. Give the flag priority.
    if (result.suggest_full_dom or result.confidence is None or result.confidence < 0.50
            or not result.candidates):
        return "full_dom", full_dom
    if result.confidence >= 0.85:
        # Top-20 mass alone can't tell us if the first ten cover the goal.
        # Keep the larger budget if much of the control probability is in the tail.
        first = result.candidates[:10]
        if sum(c.prob for c in first) >= 0.8:
            controls = [{"id": c.act_idx, "role": c.role, "label": c.text} for c in first]
            return "small_model", json.dumps(controls)
    return "planner", result.shortlist_text


def scenarios():
    form = """<form><input aria-label="Report title" bounding_box_rect="0,0,200,30">
        <button bounding_box_rect="0,40,120,30">Save draft</button>
        <button bounding_box_rect="140,40,80,30">Cancel</button></form>"""
    yield "form", "Save draft", form, 0.96
    rows = "".join(
        f'<tr><td>Draft {i}</td><td><button bounding_box_rect="120,{i*32},80,28">Open</button></td></tr>'
        for i in range(1, 26)
    )
    yield "table", "Open the revised draft", f"<table>{rows}</table>", 0.65
    canvas = '<canvas></canvas><button bounding_box_rect="0,0,90,30">Zoom in</button>'
    yield "canvas", "Select the northern region", canvas, 0.18


def main():
    args = example_parser(__doc__).parse_args()
    scout = None if args.demo else load_scout(args.weights_dir)
    report = []
    for page, goal, html, mass in scenarios():
        engine = DemoScout(mass) if args.demo else scout
        result = engine.shortlist(html_tiles(html), goal, top_k=20)
        destination, payload = route(result, html)
        report.append(dict(page=page, goal=goal, confidence=result.confidence,
                           suggest_full_dom=result.suggest_full_dom, destination=destination,
                           budget={"small_model": "Top-10", "planner": "Top-20",
                                   "full_dom": "full HTML"}[destination],
                           payload_bytes=len(payload.encode())))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
