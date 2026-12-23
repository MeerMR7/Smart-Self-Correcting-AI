"""Unit, concurrency, and regression tests for DeepEval integration."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from deepeval.models import DeepEvalBaseLLM
from evaluation.custom_metrics import (
    build_crag_correction_metric,
    build_self_rag_reflection_metric,
)
from evaluation.dataset import load_dataset
from evaluation.evaluator import (
    compare_initial_vs_final,
    evaluate_batch,
    evaluate_single,
)
from evaluation.metrics import build_standard_metrics
from main import app


class FakeJudge(DeepEvalBaseLLM):
    """Deterministic offline judge returning valid DeepEval JSON schemas."""

    def __init__(self) -> None:
        self.calls = 0

    def load_model(self):
        return self

    def generate(self, prompt: str, schema=None) -> str:
        self.calls += 1
        return json.dumps({"score": 0.9, "reason": "Mocked judge pass."})

    async def a_generate(self, prompt: str, schema=None) -> str:
        return self.generate(prompt, schema=schema)

    def get_model_name(self) -> str:
        return "fake-judge"


def _fake_measure_factory(score_map: dict[str, float] | None = None, fail_names: set[str] | None = None):
    scores = score_map or {}
    fails = fail_names or set()

    def _measure(metric, test_case):
        name = getattr(metric, "name", None) or metric.__class__.__name__
        if name in fails:
            raise RuntimeError(f"Simulated judge error in {name}")
        val = scores.get(name, 0.85)
        metric.score = val
        metric.success = val >= float(getattr(metric, "threshold", 0.5))
        metric.reason = f"Mocked evaluation for {name}"
        return val

    return _measure


class TestDeepEvalIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.judge = FakeJudge()

    def test_dataset_has_30_cases_and_required_categories(self) -> None:
        cases = load_dataset()
        self.assertEqual(len(cases), 30)
        cats = {c.category for c in cases}
        for required in (
            "relevant_retrieval",
            "irrelevant_retrieval",
            "empty_context",
            "hallucination_prone",
            "web_fallback",
            "no_web_fallback",
            "answer_relevance",
        ):
            self.assertIn(required, cats)

    def test_standard_metrics_skip_reference_dependent_when_expected_missing(self) -> None:
        metrics = build_standard_metrics(
            self.judge, has_expected_output=False, has_retrieval_context=True
        )
        names = [m.__class__.__name__ for m in metrics]
        self.assertEqual(
            names,
            ["FaithfulnessMetric", "AnswerRelevancyMetric", "ContextualRelevancyMetric"],
        )

    def test_standard_metrics_include_all_five_with_expected_and_context(self) -> None:
        metrics = build_standard_metrics(
            self.judge, has_expected_output=True, has_retrieval_context=True
        )
        names = [m.__class__.__name__ for m in metrics]
        self.assertEqual(
            names,
            [
                "FaithfulnessMetric",
                "AnswerRelevancyMetric",
                "ContextualRelevancyMetric",
                "ContextualPrecisionMetric",
                "ContextualRecallMetric",
            ],
        )

    def test_empty_retrieval_context_runs_only_answer_relevancy(self) -> None:
        with patch("evaluation.evaluator._measure_metric") as mock_m:
            mock_m.side_effect = lambda m, tc: {
                "name": m.__class__.__name__,
                "score": 0.9,
                "threshold": 0.5,
                "passed": True,
                "reason": "Relevant",
                "status": "ok",
            }
            res = evaluate_single(
                query="What is CRAG?",
                answer="CRAG is Corrective RAG.",
                retrieval_context=[],
                model=self.judge,
            )
        self.assertEqual([m["name"] for m in res["metrics"]], ["AnswerRelevancyMetric"])
        self.assertTrue(res["overall_passed"])

    def test_faithfulness_answer_relevancy_and_contextual_relevancy(self) -> None:
        fake_measure = _fake_measure_factory(
            {
                "FaithfulnessMetric": 0.95,
                "AnswerRelevancyMetric": 0.9,
                "ContextualRelevancyMetric": 0.85,
            }
        )
        with patch("deepeval.metrics.FaithfulnessMetric.measure", autospec=True, side_effect=fake_measure), \
             patch("deepeval.metrics.AnswerRelevancyMetric.measure", autospec=True, side_effect=fake_measure), \
             patch("deepeval.metrics.ContextualRelevancyMetric.measure", autospec=True, side_effect=fake_measure):
            res = evaluate_single(
                query="What is CRAG?",
                answer="CRAG grades retrieved documents before generation.",
                retrieval_context=["CRAG grades retrieved documents for relevance before generation."],
                model=self.judge,
            )
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["overall_passed"])
        self.assertEqual(len(res["metrics"]), 3)

    def test_invalid_evaluation_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_single(query="  ", answer="ok", model=self.judge)
        with self.assertRaises(ValueError):
            evaluate_single(query="What is CRAG?", answer="", model=self.judge)

        client = TestClient(app)
        resp = client.post("/api/evaluate", json={"query": "", "answer": "ok"})
        self.assertEqual(resp.status_code, 422)
        resp_get = client.get("/api/evaluate", params={"query": "  ", "answer": "ok"})
        self.assertIn(resp_get.status_code, (400, 500))

    def test_crag_and_self_rag_custom_geval_metrics(self) -> None:
        crag_m = build_crag_correction_metric(self.judge)
        self_m = build_self_rag_reflection_metric(self.judge)
        self.assertEqual(crag_m.name, "CRAG Correction Effectiveness")
        self.assertEqual(self_m.name, "Self-RAG Reflection Effectiveness")

        fake_measure = _fake_measure_factory()
        with patch("deepeval.metrics.FaithfulnessMetric.measure", autospec=True, side_effect=fake_measure), \
             patch("deepeval.metrics.AnswerRelevancyMetric.measure", autospec=True, side_effect=fake_measure), \
             patch("deepeval.metrics.ContextualRelevancyMetric.measure", autospec=True, side_effect=fake_measure), \
             patch("deepeval.metrics.GEval.measure", autospec=True, side_effect=fake_measure):
            res = evaluate_single(
                query="Who won the 2024 Nobel Prize in Physics?",
                answer="John Hopfield and Geoffrey Hinton won it.",
                retrieval_context=["Hopfield and Hinton won the 2024 Nobel Prize in Physics."],
                crag_trace={"grade": "no", "web_search_used": True, "rewritten_query": "2024 Nobel Prize Physics"},
                self_rag_trace={"groundedness": "yes", "answer_quality": "yes", "retry_count": 0, "max_retries": 2},
                include_custom_metrics=True,
                model=self.judge,
            )
        names = [m["name"] for m in res["metrics"]]
        self.assertIn("CRAG Correction Effectiveness", names)
        self.assertIn("Self-RAG Reflection Effectiveness", names)

    def test_initial_vs_final_comparison(self) -> None:
        def _measure(metric, test_case):
            name = metric.__class__.__name__
            is_final = "Hopfield" in test_case.actual_output
            val = 0.95 if is_final else 0.45
            metric.score = val
            metric.success = val >= 0.5
            metric.reason = name
            return val

        with patch("deepeval.metrics.FaithfulnessMetric.measure", autospec=True, side_effect=_measure), \
             patch("deepeval.metrics.AnswerRelevancyMetric.measure", autospec=True, side_effect=_measure):
            comp = compare_initial_vs_final(
                query="Who won?",
                initial_answer="Maybe someone.",
                final_answer="John Hopfield and Geoffrey Hinton.",
                retrieval_context=["John Hopfield and Geoffrey Hinton won."],
                model=self.judge,
            )
        self.assertEqual(comp["initial_faithfulness"], 0.45)
        self.assertEqual(comp["final_faithfulness"], 0.95)
        self.assertEqual(comp["faithfulness_delta"], 0.5)
        self.assertEqual(comp["answer_relevancy_delta"], 0.5)

    def test_metric_error_is_not_masked_as_success(self) -> None:
        fake_measure = _fake_measure_factory(fail_names={"FaithfulnessMetric"})
        with patch("deepeval.metrics.FaithfulnessMetric.measure", autospec=True, side_effect=fake_measure), \
             patch("deepeval.metrics.AnswerRelevancyMetric.measure", autospec=True, side_effect=fake_measure), \
             patch("deepeval.metrics.ContextualRelevancyMetric.measure", autospec=True, side_effect=fake_measure):
            res = evaluate_single(
                query="What is CRAG?",
                answer="CRAG is Corrective RAG.",
                retrieval_context=["CRAG is Corrective RAG."],
                model=self.judge,
            )
        self.assertEqual(res["status"], "error")
        self.assertFalse(res["overall_passed"])
        faith = next(m for m in res["metrics"] if m["name"] == "FaithfulnessMetric")
        self.assertFalse(faith["passed"])
        self.assertEqual(faith["status"], "error")

    def test_batch_evaluation_and_report_export(self) -> None:
        fake_measure = _fake_measure_factory()
        with tempfile.TemporaryDirectory() as tmpdir:
            report_file = os.path.join(tmpdir, "batch.json")
            with patch("deepeval.metrics.FaithfulnessMetric.measure", autospec=True, side_effect=fake_measure), \
                 patch("deepeval.metrics.AnswerRelevancyMetric.measure", autospec=True, side_effect=fake_measure), \
                 patch("deepeval.metrics.ContextualRelevancyMetric.measure", autospec=True, side_effect=fake_measure), \
                 patch("deepeval.metrics.ContextualPrecisionMetric.measure", autospec=True, side_effect=fake_measure), \
                 patch("deepeval.metrics.ContextualRecallMetric.measure", autospec=True, side_effect=fake_measure):
                report = evaluate_batch(
                    limit=4,
                    save_report=True,
                    report_path=report_file,
                    max_workers=2,
                    model=self.judge,
                )
            self.assertEqual(report["summary"]["total_cases"], 4)
            self.assertTrue(os.path.exists(report_file))

    def test_concurrent_api_evaluations(self) -> None:
        client = TestClient(app)
        fake_result = {
            "query": "What is CRAG?",
            "answer": "CRAG is Corrective RAG.",
            "metrics": [
                {
                    "name": "AnswerRelevancyMetric",
                    "score": 0.9,
                    "threshold": 0.5,
                    "passed": True,
                    "reason": "ok",
                    "status": "ok",
                }
            ],
            "overall_passed": True,
            "status": "ok",
            "comparison": None,
        }

        def _call(i: int):
            return client.post(
                "/api/evaluate",
                json={"query": f"Q{i}", "answer": f"A{i}", "retrieval_context": ["ctx"]},
            )

        with patch("evaluation.evaluator.evaluate_single", return_value=fake_result):
            with ThreadPoolExecutor(max_workers=4) as pool:
                responses = list(pool.map(_call, range(6)))
        self.assertTrue(all(r.status_code == 200 for r in responses))

    def test_chat_and_streaming_do_not_invoke_deepeval(self) -> None:
        client = TestClient(app)
        with patch("evaluation.evaluator.evaluate_single", side_effect=AssertionError("DeepEval must not run during chat!")):
            r_chat = client.post("/api/chat", json={"query": "hello"})
            self.assertEqual(r_chat.status_code, 200)
            with client.stream("POST", "/api/chat/stream", json={"query": "hello"}) as r_stream:
                self.assertEqual(r_stream.status_code, 200)
                self.assertIn("event: done", "".join(r_stream.iter_text()))


if __name__ == "__main__":
    unittest.main()
