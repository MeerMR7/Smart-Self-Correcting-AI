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
import json
import re
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from config import get_llm, get_settings, is_valid_api_key
from graph import run_graph, run_graph_stream
from models import (
    BatchEvaluationRequest,
    ChatRequest,
    ChatResponse,
    EvaluationRequest,
    EvaluationResponse,
    GraphStep,
    IngestResponse,
)
from nodes import to_source_documents
from retriever import vector_store_manager
from storage import (
    init_db,
    create_conversation,
    conversation_exists,
    get_conversation_title,
    update_conversation_title,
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
_ACK_PATTERN = re.compile(
    r"^\s*(ok|okay|k|kk|alright|alrighty|all right|sure|fine|cool|great|nice|awesome|perfect|got it|sounds good|understood|thanks|thank you|thx|ty|bye|goodbye|see you|np|no problem)[\s!.,]*$",
    re.IGNORECASE,
)
_GREETING_RESPONSE = (
    "Hi! I'm the **Smart Self-Correcting AI** — ask me a real question and "
    "I'll retrieve context, grade its relevance, fall back to web search if "
    "needed, and run a Self-RAG reflection pass before answering."
)
_ACK_RESPONSE = (
    "Got it! Let me know whenever you have another question or want to ingest a document."
)
def _warmup_models() -> None:
    """Preload FAISS + embeddings and LLM client in the background on startup."""
    try:
        vector_store_manager._load_or_init()
    except Exception:
        pass
    try:
        get_llm(temperature=0.0)
        get_llm(temperature=0.1)
    except Exception:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_warmup_models, daemon=True).start()
    yield


app = FastAPI(
    title="Smart Self-Correcting AI QA System",
    description="Corrective RAG (CRAG) + Self-RAG over LangGraph, FAISS, and Groq/OpenAI.",
    version="1.0.0",
    lifespan=lifespan,
)

# initialize sqlite storage
init_db()

_configured_origins = [
    origin.strip().rstrip("/")
    for origin in settings.frontend_origin.split(",")
    if origin.strip()
]
_allowed_origins = list(
    dict.fromkeys(
        [
            *_configured_origins,
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3001",
            "https://smart-self-correcting-ai.vercel.app",
        ]
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory record of the last chat exchange, used by /api/evaluate when no
# explicit query/answer is supplied.
_last_exchange: dict = {}


@app.get("/api/health")
def health():
    llm_key = (
        settings.openai_api_key
        if settings.llm_provider == "openai"
        else settings.groq_api_key
    )
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_configured": is_valid_api_key(llm_key),
        "embedding_provider": settings.embedding_provider,
        "web_search_enabled": is_valid_api_key(settings.tavily_api_key),
    }


def _load_history_and_auto_title(thread_id: str | None, query: str) -> list[dict[str, str]]:
    """Fetch prior messages for follow-up context and auto-title 'New Chat' threads."""
    if thread_id is None:
        return []
    try:
        cid = int(thread_id)
        msgs = get_messages(cid)
        history = [{"role": m["role"], "content": m["content"]} for m in msgs[-6:]]
        if not _conversational_fast_reply(query):
            current_title = get_conversation_title(cid)
            if not current_title or current_title == "New Chat":
                clean = " ".join(query.strip().split())
                new_title = f"{clean[:45]}..." if len(clean) > 48 else clean
                if new_title:
                    update_conversation_title(cid, new_title)
        return history
    except Exception:
        return []


def _conversational_fast_reply(query: str) -> tuple[str, str] | None:
    """Return (node_name, reply_text) for greetings or short acknowledgments."""
    if _GREETING_PATTERN.match(query):
        return ("greeting", _GREETING_RESPONSE)
    if _ACK_PATTERN.match(query):
        return ("acknowledgment", _ACK_RESPONSE)
    return None


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    chat_history = _load_history_and_auto_title(request.thread_id, request.query)

    # persist the user's message if a thread id was provided
    if request.thread_id is not None:
        try:
            add_message(int(request.thread_id), "user", request.query)
        except Exception:
            # non-fatal — proceed even if storage fails
            pass

    fast_reply = _conversational_fast_reply(request.query)
    if fast_reply is not None:
        node_name, reply_text = fast_reply
        if request.thread_id is not None:
            try:
                add_message(int(request.thread_id), "assistant", reply_text)
            except Exception:
                pass
        return ChatResponse(
            answer=reply_text,
            sources=[],
            steps=[
                GraphStep(
                    node=node_name,
                    label=f"Detected {node_name} — skipping full pipeline",
                    status="done",
                )
            ],
            used_web_search=False,
            self_rag_retries=0,
            hallucination_flagged=False,
        )

    try:
        final_state = run_graph(request.query, chat_history=chat_history)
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


def _sse_line(event: str, payload: object) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    chat_history = _load_history_and_auto_title(request.thread_id, request.query)

    if request.thread_id is not None:
        try:
            add_message(int(request.thread_id), "user", request.query)
        except Exception:
            pass

    def event_generator():
        fast_reply = _conversational_fast_reply(request.query)
        if fast_reply is not None:
            node_name, reply_text = fast_reply
            if request.thread_id is not None:
                try:
                    add_message(int(request.thread_id), "assistant", reply_text)
                except Exception:
                    pass
            step = GraphStep(
                node=node_name,
                label=f"Detected {node_name} — skipping full pipeline",
                status="done",
            )
            yield _sse_line("step", step.model_dump())
            yield _sse_line("token", {"token": reply_text})
            yield _sse_line(
                "done",
                ChatResponse(
                    answer=reply_text,
                    sources=[],
                    steps=[step],
                    used_web_search=False,
                    self_rag_retries=0,
                    hallucination_flagged=False,
                ).model_dump(),
            )
            return

        final_state = None
        persisted = False
        try:
            for evt in run_graph_stream(request.query, chat_history=chat_history):
                if evt["event"] == "done":
                    final_state = evt["data"]
                else:
                    yield _sse_line(evt["event"], evt["data"])

            if final_state is None:
                yield _sse_line("error", {"detail": "Pipeline did not produce a final state."})
                return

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

            if request.thread_id is not None:
                try:
                    add_message(int(request.thread_id), "assistant", final_state.answer)
                    persisted = True
                except Exception:
                    pass

            _last_exchange["query"] = request.query
            _last_exchange["answer"] = final_state.answer
            _last_exchange["context"] = [d["content"] for d in final_state.documents]

            yield _sse_line("done", response.model_dump())
        except Exception as exc:
            yield _sse_line("error", {"detail": str(exc)})
        finally:
            if (
                not persisted
                and request.thread_id is not None
                and final_state is not None
                and final_state.answer
            ):
                try:
                    add_message(int(request.thread_id), "assistant", final_state.answer)
                except Exception:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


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
    if not conversation_exists(id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    msgs = get_messages(id)
    return {"id": id, "messages": msgs}


@app.delete("/api/conversations/{id}")
def delete_conv(id: int):
    try:
        deleted = delete_conversation(id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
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
            try:
                extracted = _extract_pdf_text(raw)
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Failed to parse PDF file: {exc}"
                ) from exc
        else:
            extracted = raw.decode("utf-8", errors="ignore")
        content = f"{content}\n\n{extracted}" if content.strip() else extracted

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
def evaluate(
    query: str | None = None,
    answer: str | None = None,
    expected_output: str | None = None,
):
    """
    Runs DeepEval metrics against either the supplied query/answer or the
    most recent /api/chat exchange (without fabricating ground truth).
    """
    eval_query = query or _last_exchange.get("query")
    eval_answer = answer or _last_exchange.get("answer")
    context = _last_exchange.get("context", []) if not (query and answer) else []

    if not eval_query or not eval_answer:
        raise HTTPException(
            status_code=400,
            detail=(
                "No prior /api/chat exchange found and no query/answer "
                "supplied. Call /api/chat first or pass ?query=&answer=."
            ),
        )

    try:
        from evaluation.evaluator import evaluate_single

        result = evaluate_single(
            query=eval_query,
            answer=eval_answer,
            retrieval_context=context,
            expected_output=expected_output,
        )
        return EvaluationResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/evaluate", response_model=EvaluationResponse)
def evaluate_post(request: EvaluationRequest):
    """Run DeepEval metrics on explicit evaluation inputs."""
    try:
        from evaluation.evaluator import evaluate_single

        result = evaluate_single(
            query=request.query,
            answer=request.answer,
            retrieval_context=request.retrieval_context,
            expected_output=request.expected_output,
            initial_answer=request.initial_answer,
            crag_trace=request.crag_trace,
            self_rag_trace=request.self_rag_trace,
            include_custom_metrics=request.include_custom_metrics,
            threshold=request.threshold,
        )
        return EvaluationResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/evaluate/batch")
def evaluate_batch_endpoint(request: BatchEvaluationRequest):
    """Run DeepEval batch evaluation against the JSONL dataset."""
    try:
        from evaluation.evaluator import evaluate_batch

        return evaluate_batch(
            dataset_path=request.dataset_path,
            categories=request.categories,
            limit=request.limit,
            include_custom_metrics=request.include_custom_metrics,
            save_report=request.save_report,
            max_workers=request.max_workers,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)