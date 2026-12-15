"""Local DOM ranking and next-action prediction."""

from .types import Candidate, DOMNode, DOMSnapshot, ShortlistResult, StepResult

__version__ = "0.2.2"
__all__ = [
    "Candidate", "DOMNode", "DOMSnapshot", "DOMScout", "HybridDOMAgent",
    "ShortlistResult", "StepResult", "__version__",
    "ax_tree_to_snapshot", "ax_tree_to_tiles", "extract_from_walk", "walk_script",
]
_LAZY = {
    "DOMScout": "engine", "HybridDOMAgent": "engine",
    "ax_tree_to_snapshot": "ax", "ax_tree_to_tiles": "ax",
    "extract_from_walk": "webkit", "walk_script": "webkit",
}


def __getattr__(name):
    # Browser-only clients can capture snapshots without importing torch.
    if name in _LAZY:
        from importlib import import_module
        return getattr(import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(name)
