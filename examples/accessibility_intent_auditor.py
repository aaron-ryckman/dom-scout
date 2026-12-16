"""Check whether a user intent surfaces its expected control in the top three."""

import argparse
import json
from pathlib import Path

if __package__:
    from ._cookbook import DemoScout, browser_page, example_parser, html_tiles, load_scout
else:
    from _cookbook import DemoScout, browser_page, example_parser, html_tiles, load_scout

from dom_scout.cdp import extract_tiled_from_page
from dom_scout.graph import INTERACTIVE_ROLES, REL_LABEL


HTML = """
<h2>Billing</h2>
<button bounding_box_rect="8,36,168,30">Cancel subscription</button>
<table>
  <tr><td>Latest invoice</td><td><button bounding_box_rect="176,80,100,30">Download</button></td></tr>
  <tr><td>Previous invoice</td><td><button bounding_box_rect="176,115,100,30">Download</button></td></tr>
</table>
<button bounding_box_rect="8,160,130,30">Filter by region</button>
<button bounding_box_rect="146,160,120,30">Filter by date</button>
<button bounding_box_rect="274,160,140,30">Filter by amount</button>
<button bounding_box_rect="422,160,80,30">State</button>
<button bounding_box_rect="478,8,24,24">
  <svg width="12" height="12"><path stroke="currentColor" d="M0 0L12 12M0 12L12 0"/></svg>
</button>
"""
INTENTS = [
    ("Cancel subscription", "Cancel subscription"),
    ("Download latest invoice", "Download"),
    ("Filter by status", "State"),
    ("Close the billing panel", ""),
]


def normalize(text):
    return " ".join(text.casefold().split())


def control_labels(tiles, visible_only):
    """Index approximate control labels by page-wide action ID across tiles."""
    offset = 0
    for tile in tiles:
        labels = {dst: tile.nodes[src].text for src, dst, rel in tile.edges
                  if rel == REL_LABEL and tile.nodes[src].role == "label"}
        for node in tile.nodes:
            if not node.is_act or (visible_only and not node.visible):
                continue
            # Tiled capture can also rank plain text, headings and icons.
            if node.role in INTERACTIVE_ROLES or node.role in {"textarea", "spinbutton"}:
                yield offset + node.act_idx, normalize(node.text or labels.get(node.node_idx, ""))
        offset += tile.n_act


def audit(scout, tiles, intents, *, visible_only=False):
    """Discoverability heuristic. A browser accessibility audit is still needed."""
    labels = dict(control_labels(tiles, visible_only))
    rows = []
    for goal, expected in intents:
        # Check collisions across the capture, even beyond the returned shortlist.
        matches = {idx for idx, label in labels.items() if label == normalize(expected)}
        issues = []
        rank = confidence = None
        if not matches:
            issues.append("target missing")
        else:
            if len(matches) > 1:
                issues.append("duplicate label")
            if not expected.strip():
                issues.append("unlabeled control")
            result = scout.shortlist(tiles, goal, top_k=20)
            rank = next((i for i, c in enumerate(result.candidates, 1) if c.act_idx in matches), None)
            confidence = result.confidence  # Probability mass of the entire shortlist.
            if rank is None:
                issues.append("outside top 20")
            elif rank > 3:
                issues.append("low rank")
            if result.suggest_full_dom or confidence is None or confidence < 0.7:
                issues.append("low confidence")
        rows.append(dict(intent=goal, expected=expected, rank=rank, confidence=confidence, issues=issues))
    return rows


def parse_intent(value):
    goal, sep, label = value.partition("=")
    if not goal.strip():
        raise argparse.ArgumentTypeError("Provide a nonempty goal")
    return goal.strip(), (label if sep else goal).strip()


def main():
    parser = example_parser(__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--html", type=Path, help="Static HTML file (layout is unknown)")
    source.add_argument("--url", help="Capture visible controls in Chromium")
    parser.add_argument("--intent", action="append", type=parse_intent, metavar="GOAL[=LABEL]",
                        help="Repeat for each task. Use GOAL= to check unnamed controls.")
    parser.add_argument("--fail-on-findings", action="store_true", help="Exit 1 on any finding")
    args = parser.parse_args()
    if args.demo and args.url:
        parser.error("--url requires --weights-dir")
    if (args.html or args.url) and not args.intent:
        parser.error("Supply --intent for your page")

    if args.url:
        with browser_page() as page:
            page.goto(args.url)
            tiles = extract_tiled_from_page(page)
    else:
        tiles = html_tiles(args.html.read_text(encoding="utf-8") if args.html else HTML)
    scout = DemoScout() if args.demo else load_scout(args.weights_dir)
    rows = audit(scout, tiles, args.intent or INTENTS, visible_only=bool(args.url))
    print(json.dumps(rows, indent=2))
    return int(args.fail_on_findings and any(row["issues"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
