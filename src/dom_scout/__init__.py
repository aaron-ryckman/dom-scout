"""Local DOM ranking and next-action prediction."""

from .types import Candidate, DOMNode, DOMSnapshot, ShortlistResult, StepResult

__version__ = "0.2.2"
__all__ = [
    "Candidate", "DOMNode", "DOMSnapshot", "DOMScout", "HybridDOMAgent",
    "ShortlistResult", "StepResult", "__version__",
]


def __getattr__(name):
    # Browser-only clients can capture snapshots without importing torch.
    if name in ("DOMScout", "HybridDOMAgent"):
        from . import engine
        return getattr(engine, name)
    raise AttributeError(name)
