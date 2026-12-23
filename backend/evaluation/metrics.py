"""Standard DeepEval RAG metric builders."""

from __future__ import annotations

from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)


def build_standard_metrics(
    model: Any,
    *,
    has_expected_output: bool,
    has_retrieval_context: bool,
    threshold: float = 0.5,
) -> list[Any]:
    """
    Build standard DeepEval RAG metrics compatible with the supplied inputs.

    - AnswerRelevancyMetric: always included.
    - FaithfulnessMetric & ContextualRelevancyMetric: require retrieval_context.
    - ContextualPrecisionMetric & ContextualRecallMetric: require both
      retrieval_context and a genuine expected_output (never fabricated).
    """
    metrics: list[Any] = []

    if has_retrieval_context:
        metrics.append(
            FaithfulnessMetric(
                threshold=threshold,
                model=model,
                include_reason=True,
                async_mode=False,
            )
        )

    metrics.append(
        AnswerRelevancyMetric(
            threshold=threshold,
            model=model,
            include_reason=True,
            async_mode=False,
        )
    )

    if has_retrieval_context:
        metrics.append(
            ContextualRelevancyMetric(
                threshold=threshold,
                model=model,
                include_reason=True,
                async_mode=False,
            )
        )

    if has_retrieval_context and has_expected_output:
        metrics.append(
            ContextualPrecisionMetric(
                threshold=threshold,
                model=model,
                include_reason=True,
                async_mode=False,
            )
        )
        metrics.append(
            ContextualRecallMetric(
                threshold=threshold,
                model=model,
                include_reason=True,
                async_mode=False,
            )
        )

    return metrics
