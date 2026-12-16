"""Recover a broken test locator by intent and print a reviewable repair."""

import json
from xml.etree import ElementTree

if __package__:
    from ._cookbook import DemoScout, browser_page, example_parser, html_tiles, load_scout
else:
    from _cookbook import DemoScout, browser_page, example_parser, html_tiles, load_scout

from dom_scout import ShortlistResult
from dom_scout.cdp import extract_tiled_from_page

TEST_ID = "export-statement"
SELECTOR = f'[data-testid="{TEST_ID}"]'
GOAL = "Click to download the latest invoice as a PDF"
BEFORE = """<section><h2>Billing</h2>
  <button data-testid="export-statement">Export statement</button>
</section>"""
AFTER = """<section><h2>Billing</h2>
  <button bounding_box_rect="8,42,120,30">Update card</button>
  <button bounding_box_rect="140,42,180,30" data-testid="invoice-pdf">Download invoice PDF</button>
</section>"""


def repair_selector(old_selector: str, result: ShortlistResult) -> dict:
    # Confidence measures mass across the returned set. Request only one
    # candidate so a long list of plausible matches cannot justify a repair.
    if (result.suggest_full_dom or (result.confidence or 0) < 0.7
            or len(result.candidates) != 1):
        raise LookupError("Review the page manually before replacing this selector")
    target = result.candidates[0]
    if not target.visible or not target.text.strip() or target.role not in {"button", "link", "textbox"}:
        raise LookupError("No visible, named control suitable for a role locator")
    return {
        "old_selector": old_selector,
        "healed_control": {"role": target.role, "name": target.text, "act_idx": target.act_idx},
        "suggested_replacement": f"page.get_by_role({target.role!r}, name={target.text!r}, exact=True)",
        "confidence": result.confidence,
    }


def scout_locate(page, scout, selector: str, goal: str):
    """Call after page readiness. Return (Playwright locator, optional repair) without clicking."""
    original = page.locator(selector)
    count = original.count()
    if count == 1 and original.is_visible():
        return original, None
    if count:
        raise LookupError("Original selector is hidden or ambiguous")

    tiles = extract_tiled_from_page(page)
    if not any(tile.n_act for tile in tiles):
        raise LookupError("No controls available to repair this selector")
    repair = repair_selector(selector, scout.shortlist(tiles, goal, top_k=1))
    control = repair["healed_control"]
    # Scout text can differ from the accessible name. Check the actual locator.
    healed = page.get_by_role(control["role"], name=control["name"], exact=True)
    if healed.count() != 1 or not healed.is_visible() or not healed.is_enabled():
        raise LookupError("Replacement does not identify a unique, visible, enabled control")
    return healed, repair


def demo() -> dict:
    # The XML-compatible fixtures let us check the test ID without a browser.
    path = f'.//*[@data-testid="{TEST_ID}"]'
    if len(ElementTree.fromstring(BEFORE).findall(path)) != 1 or ElementTree.fromstring(AFTER).findall(path):
        raise AssertionError("Expected the original test ID to disappear")
    result = DemoScout().shortlist(html_tiles(AFTER), GOAL, top_k=1)
    return repair_selector(SELECTOR, result)


def main():
    parser = example_parser(__doc__)
    parser.add_argument("--url", help="Inspect a test page instead of the refactored billing fixture")
    parser.add_argument("--selector", default=SELECTOR)
    parser.add_argument("--goal", default=GOAL)
    args = parser.parse_args()
    if args.demo:
        if args.url or args.selector != SELECTOR or args.goal != GOAL:
            parser.error("Custom targets require --weights-dir")
        print(json.dumps(demo(), indent=2))
        return

    scout = load_scout(args.weights_dir)
    with browser_page() as page:
        if args.url:
            page.goto(args.url)
        else:
            page.set_content(AFTER)
        try:
            _, repair = scout_locate(page, scout, args.selector, args.goal)
        except LookupError as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(repair or {"unchanged": args.selector}, indent=2))


if __name__ == "__main__":
    main()
