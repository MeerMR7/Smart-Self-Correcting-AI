"""Core DeepEval execution engine: single, initial-vs-final comparison, and batch."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase

from .config import get_eval_judge, get_eval_settings
from .custom_metrics import (
    build_crag_correction_metric,
    build_self_rag_reflection_metric,
)
from .dataset import EvalDatasetCase, load_dataset
from .metrics import build_standard_metrics
from .report import build_batch_summary, export_json_report


def _measure_metric(metric: Any, test_case: LLMTestCase) -> dict[str, Any]:
    name = getattr(metric, "name", None) or metric.__class__.__name__
    threshold = float(getattr(metric, "threshold", 0.5))
    try:
        metric.measure(test_case)
        score = float(metric.score) if metric.score is not None else 0.0
        return {
            "name": name,
            "score": round(score, 4),
            "threshold": threshold,
            "passed": bool(metric.success),
            "reason": getattr(metric, "reason", None),
            "status": "ok",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "name": name,
            "score": 0.0,
            "threshold": threshold,
            "passed": False,
            "reason": f"Metric execution failed: {exc}",
            "status": "error",
        }


def _format_trace_context(
    *,
    crag_trace: Optional[dict[str, Any]] = None,
    self_rag_trace: Optional[dict[str, Any]] = None,
    initial_answer: Optional[str] = None,
    final_answer: Optional[str] = None,
) -> list[str]:
    entries: list[str] = []
    if crag_trace:
        entries.append(
            "CRAG Trace: "
            f"grade={crag_trace.get('grade')}, "
            f"web_search_used={crag_trace.get('web_search_used')}, "
            f"rewritten_query={crag_trace.get('rewritten_query')!r}, "
            f"initial_docs={crag_trace.get('initial_doc_count')}, "
            f"final_docs={crag_trace.get('final_doc_count')}"
        )
    if self_rag_trace:
        entries.append(
            "Self-RAG Trace: "
            f"groundedness={self_rag_trace.get('groundedness')}, "
            f"answer_quality={self_rag_trace.get('answer_quality')}, "
            f"retry_count={self_rag_trace.get('retry_count')}, "
            f"max_retries={self_rag_trace.get('max_retries')}"
        )
    if initial_answer is not None and final_answer is not None:
        entries.append(f"Initial Answer: {initial_answer[:500]}")
        entries.append(f"Final Answer: {final_answer[:500]}")
    return entries


def compare_initial_vs_final(
    *,
    query: str,
    initial_answer: str,
    final_answer: str,
    retrieval_context: list[str],
    model: Optional[Any] = None,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Compare initial and final answers under identical Faithfulness and AnswerRelevancy conditions."""
    if not query.strip() or not initial_answer.strip() or not final_answer.strip():
        raise ValueError("query, initial_answer, and final_answer must be non-empty.")

    cfg = get_eval_settings()
    judge = model or get_eval_judge()
    thresh = cfg.threshold if threshold is None else threshold
    clean_ctx = [c for c in retrieval_context if c and c.strip()]

    relevancy_metric = AnswerRelevancyMetric(
        threshold=thresh, model=judge, include_reason=True, async_mode=False
    )
    faithfulness_metric = (
        FaithfulnessMetric(
            threshold=thresh, model=judge, include_reason=True, async_mode=False
        )
        if clean_ctx
        else None
    )

    init_case = LLMTestCase(
        input=query,
        actual_output=initial_answer,
        retrieval_context=clean_ctx,
    )
    final_case = LLMTestCase(
        input=query,
        actual_output=final_answer,
        retrieval_context=clean_ctx,
    )

    init_rel = _measure_metric(relevancy_metric, init_case)["score"]
    final_rel = _measure_metric(relevancy_metric, final_case)["score"]

    init_faith = (
        _measure_metric(faithfulness_metric, init_case)["score"]
        if faithfulness_metric is not None
        else None
    )
    final_faith = (
        _measure_metric(faithfulness_metric, final_case)["score"]
        if faithfulness_metric is not None
        else None
    )

    return {
        "initial_faithfulness": init_faith,
        "final_faithfulness": final_faith,
        "faithfulness_delta": (
            round(final_faith - init_faith, 4)
            if init_faith is not None and final_faith is not None
            else None
        ),
        "initial_answer_relevancy": init_rel,
        "final_answer_relevancy": final_rel,
        "answer_relevancy_delta": round(final_rel - init_rel, 4),
    }


def evaluate_single(
    *,
    query: str,
    answer: str,
    retrieval_context: Optional[list[str]] = None,
    expected_output: Optional[str] = None,
    initial_answer: Optional[str] = None,
    crag_trace: Optional[dict[str, Any]] = None,
    self_rag_trace: Optional[dict[str, Any]] = None,
    include_custom_metrics: bool = False,
    model: Optional[Any] = None,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Evaluate a single query/answer pair using DeepEval metrics."""
    if not query or not query.strip():
        raise ValueError("query must not be empty.")
    if not answer or not answer.strip():
        raise ValueError("answer must not be empty.")

    cfg = get_eval_settings()
    judge = model or get_eval_judge()
    thresh = cfg.threshold if threshold is None else threshold

    clean_ctx = [c for c in (retrieval_context or []) if c and c.strip()]
    clean_expected = expected_output.strip() if expected_output and expected_output.strip() else None

    trace_ctx = _format_trace_context(
        crag_trace=crag_trace,
        self_rag_trace=self_rag_trace,
        initial_answer=initial_answer,
        final_answer=answer,
    )

    test_case = LLMTestCase(
        input=query.strip(),
        actual_output=answer.strip(),
        retrieval_context=clean_ctx,
        expected_output=clean_expected,
        context=trace_ctx or None,
    )

    metrics = build_standard_metrics(
        judge,
        has_expected_output=clean_expected is not None,
        has_retrieval_context=len(clean_ctx) > 0,
        threshold=thresh,
    )

    if include_custom_metrics:
        if crag_trace is not None:
            metrics.append(build_crag_correction_metric(judge, threshold=thresh))
        if self_rag_trace is not None:
            metrics.append(build_self_rag_reflection_metric(judge, threshold=thresh))

    results = [_measure_metric(m, test_case) for m in metrics]
    has_errors = any(r["status"] == "error" for r in results)
    overall_passed = bool(results) and all(r["passed"] for r in results) and not has_errors

    comparison = None
    if initial_answer and initial_answer.strip():
        comparison = compare_initial_vs_final(
            query=query.strip(),
            initial_answer=initial_answer.strip(),
            final_answer=answer.strip(),
            retrieval_context=clean_ctx,
            model=judge,
            threshold=thresh,
        )

    return {
        "query": query.strip(),
        "answer": answer.strip(),
        "metrics": results,
        "overall_passed": overall_passed,
        "status": "error" if has_errors else "ok",
        "comparison": comparison,
    }


def evaluate_batch(
    *,
    dataset_path: Optional[str] = None,
    cases: Optional[list[EvalDatasetCase]] = None,
    categories: Optional[list[str]] = None,
    limit: Optional[int] = None,
    include_custom_metrics: bool = False,
    save_report: bool = True,
    report_path: Optional[str] = None,
    max_workers: Optional[int] = None,
    model: Optional[Any] = None,
    pipeline_runner: Optional[Callable[[str], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run DeepEval across a dataset with bounded concurrency and optional JSON report export."""
    cfg = get_eval_settings()
    judge = model or get_eval_judge()
    workers = max(1, min(max_workers or cfg.max_workers, 8))

    loaded_cases = cases if cases is not None else load_dataset(
        dataset_path, categories=categories, limit=limit
    )
    if not loaded_cases:
        raise ValueError("No evaluation cases found to execute.")

    def _run_case(idx: int, case: EvalDatasetCase) -> tuple[int, dict[str, Any]]:
        try:
            if pipeline_runner is not None:
                run_out = pipeline_runner(case.input)
                answer = run_out["answer"]
                ctx = run_out.get("retrieval_context") or case.context
                init_ans = run_out.get("initial_answer")
                crag_tr = run_out.get("crag_trace")
                self_tr = run_out.get("self_rag_trace")
            else:
                answer = case.actual_output or case.expected_output or ""
                if not answer:
                    raise ValueError(
                        "Case has no actual_output or expected_output and no pipeline_runner was supplied."
                    )
                ctx = case.context
                init_ans = None
                crag_tr = None
                self_tr = None

            res = evaluate_single(
                query=case.input,
                answer=answer,
                retrieval_context=ctx,
                expected_output=case.expected_output,
                initial_answer=init_ans,
                crag_trace=crag_tr,
                self_rag_trace=self_tr,
                include_custom_metrics=include_custom_metrics,
                model=judge,
            )
            res["category"] = case.category
            return idx, res
        except Exception as exc:  # noqa: BLE001
            return idx, {
                "query": case.input,
                "answer": "",
                "category": case.category,
                "metrics": [],
                "overall_passed": False,
                "status": "error",
                "error": str(exc),
                "comparison": None,
            }

    ordered: list[Optional[dict[str, Any]]] = [None] * len(loaded_cases)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_case, i, c) for i, c in enumerate(loaded_cases)]
        for fut in as_completed(futures):
            idx, item = fut.result()
            ordered[idx] = item

    case_results = [r for r in ordered if r is not None]
    summary = build_batch_summary(case_results)

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "cases": case_results,
    }

    saved_path = export_json_report(payload, report_path) if save_report else None
    if saved_path:
        payload["report_path"] = saved_path

    return payload
