"""Aggregate report builder and JSON exporter for batch evaluations."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Optional

DEFAULT_REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")


def build_batch_summary(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-metric and per-category aggregates without mutating inputs."""
    metric_scores: dict[str, list[float]] = defaultdict(list)
    metric_passes: dict[str, list[bool]] = defaultdict(list)
    category_passes: dict[str, list[bool]] = defaultdict(list)

    passed_cases = 0
    error_cases = 0

    for item in case_results:
        status = item.get("status", "ok")
        if status == "error":
            error_cases += 1
        overall = bool(item.get("overall_passed", False))
        if overall:
            passed_cases += 1
        category = item.get("category", "general")
        category_passes[category].append(overall)

        for m in item.get("metrics", []):
            name = m["name"]
            if m.get("status") != "error":
                metric_scores[name].append(float(m.get("score", 0.0)))
            metric_passes[name].append(bool(m.get("passed", False)))

    total_cases = len(case_results)
    metrics_summary = {}
    for name, passes in metric_passes.items():
        scores = metric_scores.get(name, [])
        metrics_summary[name] = {
            "count": len(passes),
            "passed": sum(1 for p in passes if p),
            "pass_rate": round(sum(1 for p in passes if p) / len(passes), 4) if passes else 0.0,
            "avg_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        }

    categories_summary = {
        cat: {
            "total": len(vals),
            "passed": sum(1 for v in vals if v),
            "pass_rate": round(sum(1 for v in vals if v) / len(vals), 4) if vals else 0.0,
        }
        for cat, vals in category_passes.items()
    }

    return {
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": total_cases - passed_cases,
        "error_cases": error_cases,
        "pass_rate": round(passed_cases / total_cases, 4) if total_cases else 0.0,
        "metrics": metrics_summary,
        "categories": categories_summary,
    }


def export_json_report(
    report_data: dict[str, Any],
    output_path: Optional[str] = None,
) -> str:
    """Write a batch evaluation report to disk and return the saved file path."""
    if output_path:
        target = output_path
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    else:
        os.makedirs(DEFAULT_REPORTS_DIR, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        target = os.path.join(DEFAULT_REPORTS_DIR, f"eval-report-{stamp}.json")

    with open(target, "w", encoding="utf-8") as fh:
        json.dump(report_data, fh, indent=2)

    return target
