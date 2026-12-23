"""Custom GEval metrics for CRAG Correction and Self-RAG Reflection."""

from __future__ import annotations

from typing import Any

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams


def build_crag_correction_metric(model: Any, threshold: float = 0.5) -> GEval:
    """Evaluate CRAG document grading, query rewriting, web fallback, and context gain."""
    return GEval(
        name="CRAG Correction Effectiveness",
        criteria=(
            "Evaluate how effectively the Corrective RAG (CRAG) pipeline handled retrieval: "
            "1) whether the document relevance grading decision matched the initial retrieved context, "
            "2) whether query rewriting produced a focused search query when fallback was needed, "
            "3) whether triggering or skipping web search fallback was appropriate, and "
            "4) whether the final context improved upon the initial context."
        ),
        evaluation_steps=[
            "Inspect the user input and the CRAG trace details in the context.",
            "Check if initial retrieval relevance grading was accurate.",
            "If web fallback was triggered, verify the rewritten query was relevant and improved the final context; if skipped, verify initial context was already sufficient.",
            "Score from 0 to 1 based on overall CRAG correction effectiveness.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
            LLMTestCaseParams.CONTEXT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model=model,
        threshold=threshold,
        async_mode=False,
    )


def build_self_rag_reflection_metric(model: Any, threshold: float = 0.5) -> GEval:
    """Evaluate Self-RAG groundedness, quality checks, regeneration gain, and retry bounds."""
    return GEval(
        name="Self-RAG Reflection Effectiveness",
        criteria=(
            "Evaluate how effectively the Self-RAG reflection loop operated: "
            "1) whether groundedness/hallucination detection was accurate against the context, "
            "2) whether answer-quality evaluation aligned with the user's question, "
            "3) whether any regeneration improved the final answer over the initial draft, and "
            "4) whether retry limits were respected."
        ),
        evaluation_steps=[
            "Inspect the question, retrieved context, Self-RAG reflection trace, initial answer, and final answer.",
            "Verify groundedness and answer-quality verdicts match the evidence.",
            "Confirm retries stayed within max_retries and improved or preserved answer quality.",
            "Score from 0 to 1 based on overall Self-RAG reflection effectiveness.",
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
            LLMTestCaseParams.CONTEXT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model=model,
        threshold=threshold,
        async_mode=False,
    )
