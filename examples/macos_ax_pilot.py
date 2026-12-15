"""Rank native macOS controls with the web-trained weights. Experimental, zero-shot.

Examples:
  python examples/macos_ax_pilot.py --ax-json window.json
  python examples/macos_ax_pilot.py --app "System Settings" --dump window.json
  python examples/macos_ax_pilot.py --ax-json window.json --weights-dir ./weights --goal "Turn on Wi-Fi"

Live capture needs macOS, pip install "dom-scout[macos]" and Accessibility
permission for the terminal. Without --weights-dir the script prints tile
statistics and the first controls of each tile. Captured text is private,
untrusted data, so keep dumps local.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dom_scout.ax import ax_tree_to_tiles, capture_macos_ax_tree


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ax-json", type=Path, help="AX tree JSON file (schema in dom_scout.ax)")
    source.add_argument("--app", help="capture the focused window of this running app (macOS)")
    source.add_argument("--pid", type=int, help="capture the focused window of this process (macOS)")
    parser.add_argument("--dump", type=Path, help="write the captured AX tree to this JSON file")
    parser.add_argument("--goal", default="", help="task to rank controls for")
    parser.add_argument("--weights-dir", help="v2 weights bundle; omit for a dry run")
    parser.add_argument("--backbone", help="override the bundle's Hugging Face backbone id")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--max-tiles", type=int, default=6)
    args = parser.parse_args(argv)

    if args.ax_json:
        tree = json.loads(args.ax_json.read_text(encoding="utf-8"))
    else:
        try:
            tree = capture_macos_ax_tree(pid=args.pid, app_name=args.app)
        except (ImportError, RuntimeError, ValueError) as exc:
            parser.exit(1, f"Capture failed: {exc}\n")
        if args.dump:
            args.dump.write_text(json.dumps(tree, ensure_ascii=False, indent=1), encoding="utf-8")
    tiles = ax_tree_to_tiles(tree, tile_size=args.tile_size, max_tiles=args.max_tiles)
    acts = [node for tile in tiles for node in tile.nodes if node.is_act]
    print(f"{tiles[0].website or 'app'}: {tiles[0].title!r}")
    print(f"tiles={len(tiles)} controls={len(acts)} nodes={sum(len(t.nodes) for t in tiles)} "
          f"visible={sum(n.visible for n in acts)}")

    if not acts:
        print("No controls found.")
        return 0
    if not args.weights_dir:
        for i, tile in enumerate(tiles):
            controls = [n for n in tile.nodes if n.is_act]
            print(f"\ntile {i}: {len(controls)} controls, {len(tile.nodes)} nodes")
            for node in controls[:12]:
                print(f"  {node.role:<10} {node.text[:40]!r:<44} {node.ctx_text[:60]!r}")
        return 0
    if not args.goal.strip():
        parser.error("--goal is required with --weights-dir")

    from dom_scout import DOMScout

    agent = DOMScout(args.weights_dir, backbone=args.backbone, device=args.device)
    result = agent.shortlist(tiles, args.goal, top_k=min(args.top_k, len(acts)))
    print(f"\nconfidence={result.confidence} suggest_full_dom={result.suggest_full_dom} "
          f"compression={result.compression_ratio:.1f}x "
          f"({result.matched_full_text_tokens} -> {result.shortlist_tokens} tokens)")
    if result.suggest_full_dom:
        print("Low confidence: give the downstream agent a screenshot or the full tree.")
    for rank, c in enumerate(result.candidates, 1):
        print(f"{rank:>3}. e{c.act_idx:<4} p={c.prob:.3f} {c.role:<10} {c.text[:40]!r} | {c.ctx_text[:60]!r} "
              f"[{c.backend_node_id}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
