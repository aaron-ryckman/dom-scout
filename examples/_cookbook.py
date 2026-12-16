"""Shared setup and a deterministic stand-in for ranking, never used with weights."""

import argparse
import re
import sys
from contextlib import contextmanager
from pathlib import Path

# Support direct execution from a source checkout without installing torch.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dom_scout import Candidate, DOMSnapshot, ShortlistResult
from dom_scout.graph import extract_tiled_dom_graphs


def example_parser(description):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="offline fixture with simulated scores")
    mode.add_argument("--weights-dir", type=Path, help="local v2 bundle for real inference")
    return parser


def load_scout(weights_dir):
    from dom_scout import DOMScout

    return DOMScout(weights_dir, mode="zoom")


def html_tiles(html):
    return [DOMSnapshot.from_dict(graph) for graph in extract_tiled_dom_graphs(html)]


@contextmanager
def browser_page():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            yield browser.new_page()
        finally:
            browser.close()


class DemoScout:
    """Rank real graph nodes by label overlap. Confidence is a fixture input."""

    def __init__(self, confidence=0.96):
        self.confidence = confidence

    def shortlist(self, snapshot, goal, top_k=20, action_history=()):
        tiles = [snapshot] if isinstance(snapshot, DOMSnapshot) else snapshot
        nodes = [n for tile in tiles for n in tile.nodes if n.is_act]
        words = set(re.findall(r"\w+", goal.casefold()))

        def score(node):
            label = node.text.casefold()
            return 1 + len(words.intersection(re.findall(r"\w+", label))) + (label == goal.casefold())

        # Enumerate before sorting to preserve page-wide action IDs across tiles.
        scores = [score(n) for n in nodes]
        total = sum(scores)
        order = sorted(range(len(nodes)), key=scores.__getitem__, reverse=True)
        candidates = []
        for i in order[:top_k]:
            node = nodes[i]
            candidates.append(Candidate(i, node.backend_node_id, node.role, node.text, node.ctx_text,
                                        scores[i] / total, float(scores[i]), node.visible, node.bbox))
        text = "\n".join(f"e{c.act_idx} {c.role} {c.text}" for c in candidates)
        # Word counts are proxies only. Live runs use the SDK tokenizer.
        full = sum(2 + len(n.text.split()) for n in nodes)
        short = len(text.split())
        return ShortlistResult(candidates, text, len(nodes), full, short, full / max(1, short),
                               {}, self.confidence, self.confidence < 0.5)
