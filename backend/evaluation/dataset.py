"""JSONL dataset loader for DeepEval batch evaluation."""

from __future__ import annotations

import json
import os
from typing import Optional

from pydantic import BaseModel, Field

DEFAULT_DATASET_PATH = os.path.join(os.path.dirname(__file__), "dataset.jsonl")


class EvalDatasetCase(BaseModel):
    input: str = Field(..., min_length=1)
    expected_output: Optional[str] = None
    context: list[str] = Field(default_factory=list)
    category: str = Field(default="general")
    actual_output: Optional[str] = None


def load_dataset(
    path: Optional[str] = None,
    *,
    categories: Optional[list[str]] = None,
    limit: Optional[int] = None,
) -> list[EvalDatasetCase]:
    """Load and validate evaluation test cases from a JSONL file."""
    resolved = path or DEFAULT_DATASET_PATH
    if not os.path.exists(resolved):
        raise FileNotFoundError(f"Evaluation dataset not found: {resolved}")

    allowed = {c.strip().lower() for c in categories} if categories else None
    cases: list[EvalDatasetCase] = []

    with open(resolved, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {resolved}: {exc}") from exc

            case = EvalDatasetCase(**data)
            if allowed and case.category.strip().lower() not in allowed:
                continue
            cases.append(case)
            if limit is not None and len(cases) >= limit:
                break

    return cases
