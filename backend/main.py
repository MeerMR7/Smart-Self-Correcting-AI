"""
main.py
-------
FastAPI application entrypoint. Exposes:

  POST /api/chat      -> run the CRAG + Self-RAG LangGraph pipeline
  POST /api/ingest     -> chunk + embed + persist text/files into FAISS
  GET  /api/evaluate   -> run DeepEval metrics against the last (or a
                            supplied) query/answer pair
  GET  /api/health     -> basic liveness/config check
"""

from __future__ import annotations

import io
import re

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Body
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings
from graph import run_graph
from models import (
    ChatRequest,
    ChatResponse,
    EvaluationMetric,
    EvaluationResponse,
    GraphStep,
    IngestResponse,
)
from nodes import to_source_documents
from retriever import vector_store_manager
from storage import (
    init_db,
    create_conversation,
    list_conversations,
    get_messages,
    delete_conversation,
    add_message,
)

settings = get_settings()
_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hii|hey|heya|hello|helo|yo|sup|good morning|good afternoon|good evening|greetings)[\s!.,]*$",
    re.IGNORECASE,
)
_GREETING_RESPONSE = (
    "Hi! I'm the **Smart Self-Correcting AI** — ask me a real question and "
    "I'll retrieve context, grade its relevance, fall back to web search if "
    "needed, and run a Self-RAG reflection pass before answering."
)
app = FastAPI(
    title="Smart Self-Correcting AI QA System",
    description="Corrective RAG (CRAG) + Self-RAG over LangGraph, FAISS, and Groq/OpenAI.",
    version="1.0.0",
)

# initialize sqlite storage
init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        settings.frontend_origin,
        "http://localhost:3000",
        "https://smart-self-correcting-ai.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory record of the last chat exchange, used by /api/evaluate when no
# explicit query/answer is supplied.
_last_exchange: dict = {}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "web_search_enabled": bool(settings.tavily_api_key),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    # persist the user's message if a thread id was provided
    if request.thread_id is not None:
        try:
            add_message(int(request.thread_id), "user", request.query)
        except Exception:
            # non-fatal — proceed even if storage fails
            pass

    if _GREETING_PATTERN.match(request.query):
        return ChatResponse(
            answer=_GREETING_RESPONSE,
            sources=[],
            steps=[
                GraphStep(
                    node="greeting",
                    label="Detected greeting — skipping full pipeline",
                    status="done",
                )
            ],
            used_web_search=False,
            self_rag_retries=0,
            hallucination_flagged=False,
        )

    try:
        final_state = run_graph(request.query)
    except RuntimeError as exc:
        # e.g. missing API key for the configured provider
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    hallucination_flagged = (
        final_state.groundedness == "no" or final_state.answer_quality == "no"
    )

    response = ChatResponse(
        answer=final_state.answer,
        sources=to_source_documents(final_state),
        steps=final_state.steps,
        used_web_search=final_state.web_search_used,
        self_rag_retries=final_state.retry_count,
        hallucination_flagged=hallucination_flagged,
    )

    # persist assistant reply if part of a conversation
    if request.thread_id is not None:
        try:
            add_message(int(request.thread_id), "assistant", final_state.answer)
        except Exception:
            pass

    _last_exchange["query"] = request.query
    _last_exchange["answer"] = final_state.answer
    _last_exchange["context"] = [d["content"] for d in final_state.documents]

    return response


@app.post("/api/conversations")
def create_conv(payload: dict | None = Body(default=None)):
    """Create a new conversation and return its id."""
    title = None
    if isinstance(payload, dict):
        title = payload.get("title")
    try:
        cid = create_conversation(title)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"id": cid}


@app.get("/api/conversations")
def list_convs():
    return list_conversations()


@app.get("/api/conversations/{id}")
def get_conv(id: int):
    msgs = get_messages(id)
    return {"id": id, "messages": msgs}


@app.delete("/api/conversations/{id}")
def delete_conv(id: int):
    try:
        delete_conversation(id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"status": "ok"}


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest(
    text: str | None = Form(default=None),
    source_name: str | None = Form(default=None),
    file: UploadFile | None = File(default=None),
):
    if not text and not file:
        raise HTTPException(
            status_code=400, detail="Provide either `text` or a `file` to ingest."
        )

    resolved_source = source_name or (file.filename if file else "manual-input")
    content = text or ""

    if file is not None:
        raw = await file.read()
        if file.filename and file.filename.lower().endswith(".pdf"):
            content += _extract_pdf_text(raw)
        else:
            content += raw.decode("utf-8", errors="ignore")

    if not content.strip():
        raise HTTPException(status_code=400, detail="No extractable text content found.")

    chunks_added, total_vectors = vector_store_manager.ingest_text(
        content, resolved_source
    )

    return IngestResponse(
        chunks_added=chunks_added,
        source_name=resolved_source,
        total_vectors=total_vectors,
    )


def _extract_pdf_text(raw_bytes: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


@app.get("/api/evaluate", response_model=EvaluationResponse)
def evaluate(query: str | None = None, answer: str | None = None):
    """
    Runs DeepEval metrics (Faithfulness, Answer Relevancy, Context Precision)
    against either the supplied query/answer or the most recent /api/chat
    exchange.
    """
    eval_query = query or _last_exchange.get("query")
    eval_answer = answer or _last_exchange.get("answer")
    context = _last_exchange.get("context", [])

    if not eval_query or not eval_answer:
        raise HTTPException(
            status_code=400,
            detail=(
                "No prior /api/chat exchange found and no query/answer "
                "supplied. Call /api/chat first or pass ?query=&answer=."
            ),
        )

    try:
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            FaithfulnessMetric,
        )
        from deepeval.test_case import LLMTestCase
    except ImportError as exc:  # pragma: no cover
        raise HTTPException(
            status_code=500,
            detail=f"DeepEval is not installed correctly: {exc}",
        ) from exc

    test_case = LLMTestCase(
        input=eval_query,
        actual_output=eval_answer,
        retrieval_context=context or [eval_answer],
        expected_output=eval_answer,  # no ground truth available in this demo
    )

    metric_defs = [
        FaithfulnessMetric(threshold=0.5),
        AnswerRelevancyMetric(threshold=0.5),
        ContextualPrecisionMetric(threshold=0.5),
    ]

    results: list[EvaluationMetric] = []
    for metric in metric_defs:
        try:
            metric.measure(test_case)
            results.append(
                EvaluationMetric(
                    name=metric.__class__.__name__,
                    score=float(metric.score or 0.0),
                    threshold=metric.threshold,
                    passed=bool(metric.success),
                    reason=getattr(metric, "reason", None),
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                EvaluationMetric(
                    name=metric.__class__.__name__,
                    score=0.0,
                    threshold=metric.threshold,
                    passed=False,
                    reason=f"Metric failed to run: {exc}",
                )
            )

    return EvaluationResponse(
        query=eval_query,
        answer=eval_answer,
        metrics=results,
        overall_passed=all(m.passed for m in results),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)