"""Isolated DeepEval evaluation package for CRAG + Self-RAG."""

from .evaluator import (
    compare_initial_vs_final,
    evaluate_batch,
    evaluate_single,
)

__all__ = [
    "evaluate_single",
    "evaluate_batch",
    "compare_initial_vs_final",
]
