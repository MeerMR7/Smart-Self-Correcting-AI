"""
models.py
---------
Typed Pydantic models shared across the FastAPI routes and the LangGraph
state machine.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# /api/chat
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's question")
    thread_id: Optional[str] = Field(
        default=None, description="Optional conversation/session id"
    )


class SourceDocument(BaseModel):
    content: str
    source: str
    score: Optional[float] = None
    origin: Literal["vectorstore", "web"] = "vectorstore"


class GraphStep(BaseModel):
    """A single step emitted while the LangGraph workflow runs, used to
    drive the frontend's real-time execution status bar."""

    node: str
    label: str
    status: Literal["running", "done", "warning", "error"] = "done"
    detail: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDocument] = Field(default_factory=list)
    steps: list[GraphStep] = Field(default_factory=list)
    used_web_search: bool = False
    self_rag_retries: int = 0
    hallucination_flagged: bool = False


# ---------------------------------------------------------------------------
# /api/ingest
# ---------------------------------------------------------------------------
class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_name: str = Field(default="manual-input")


class IngestResponse(BaseModel):
    chunks_added: int
    source_name: str
    total_vectors: int


# ---------------------------------------------------------------------------
# /api/evaluate
# ---------------------------------------------------------------------------
class EvaluationMetric(BaseModel):
    name: str
    score: float
    threshold: float
    passed: bool
    reason: Optional[str] = None


class EvaluationResponse(BaseModel):
    query: str
    answer: str
    metrics: list[EvaluationMetric]
    overall_passed: bool


# ---------------------------------------------------------------------------
# Internal LangGraph state
# ---------------------------------------------------------------------------
class GraphState(BaseModel):
    """The mutable state object threaded through every LangGraph node."""

    model_config = {"arbitrary_types_allowed": True}

    query: str
    original_query: str = ""
    chat_history: list[dict[str, str]] = Field(default_factory=list)
    documents: list[dict[str, Any]] = Field(default_factory=list)
    grade: Optional[Literal["yes", "no"]] = None
    web_search_used: bool = False
    rewritten_query: Optional[str] = None
    answer: str = ""
    groundedness: Optional[Literal["yes", "no"]] = None
    answer_quality: Optional[Literal["yes", "no"]] = None
    retry_count: int = 0
    max_retries: int = 2
    steps: list[GraphStep] = Field(default_factory=list)
