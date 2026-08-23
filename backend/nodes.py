"""
nodes.py
--------
All LangGraph node implementations: retrieval, relevance grading, query
rewriting, web search (Tavily), answer generation, and the Self-RAG
reflection checks (groundedness + answer quality).

Each node takes and returns a `GraphState` (see models.py) and appends a
`GraphStep` describing what it did, so the frontend can render a live
execution trace.
"""

from __future__ import annotations

import json
import re

from config import get_llm, get_settings
from models import GraphState, GraphStep, SourceDocument


def _extract_json(text: str) -> dict:
    """Best-effort extraction of a JSON object from an LLM response, since
    models occasionally wrap JSON in prose or markdown fences."""
    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


# ---------------------------------------------------------------------------
# 1. Retrieval node
# ---------------------------------------------------------------------------
def retrieve_node(state: GraphState) -> GraphState:
    from retriever import vector_store_manager

    docs = vector_store_manager.retrieve(state.query)
    state.documents = docs
    state.steps.append(
        GraphStep(
            node="retrieve",
            label="Retrieving from FAISS vector store",
            status="done",
            detail=f"Found {len(docs)} candidate chunk(s).",
        )
    )
    return state


# ---------------------------------------------------------------------------
# 2. Grading node — is retrieved context relevant to the query?
# ---------------------------------------------------------------------------
GRADE_SYSTEM_PROMPT = """You are a strict relevance grader for a retrieval \
system. Given a user question and a set of retrieved document chunks, \
decide whether the chunks contain enough relevant information to answer \
the question.

Respond ONLY with a JSON object of the form:
{"grade": "yes" | "no", "reason": "<one short sentence>"}
"""


def grade_documents_node(state: GraphState) -> GraphState:
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm(temperature=0.0)

    if not state.documents:
        state.grade = "no"
        state.steps.append(
            GraphStep(
                node="grade_documents",
                label="Grading document relevance",
                status="warning",
                detail="No documents retrieved — treating as irrelevant.",
            )
        )
        return state

    context_block = "\n\n".join(
        f"[{i+1}] {d['content']}" for i, d in enumerate(state.documents)
    )
    avg_score = sum(d.get("score") or 0 for d in state.documents) / len(
        state.documents
    )

    messages = [
        SystemMessage(content=GRADE_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Question: {state.query}\n\nRetrieved chunks:\n{context_block}"
        ),
    ]
    response = llm.invoke(messages)
    parsed = _extract_json(response.content)
    llm_grade = parsed.get("grade", "no")
    reason = parsed.get("reason", "")

    # Trust the LLM's semantic judgment — it has actually read the document
    # content, which is a more reliable relevance signal than the raw
    # similarity/distance score. avg_score is still surfaced in the trace
    # below for visibility, but no longer silently overrides the verdict.
    final_grade = llm_grade if llm_grade in ("yes", "no") else "no"

    state.grade = final_grade  # type: ignore[assignment]
    state.steps.append(
        GraphStep(
            node="grade_documents",
            label="Grading document relevance",
            status="done" if final_grade == "yes" else "warning",
            detail=f"LLM grade={llm_grade}, avg_score={avg_score:.2f} → {final_grade}. {reason}",
        )
    )
    return state


# ---------------------------------------------------------------------------
# 3. Query rewrite node (CRAG loop)
# ---------------------------------------------------------------------------
REWRITE_SYSTEM_PROMPT = """You rewrite user questions into concise, \
keyword-rich web search queries that will surface the most relevant, \
up-to-date results. Respond with ONLY the rewritten query, no quotes, \
no explanation."""


def rewrite_query_node(state: GraphState) -> GraphState:
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm(temperature=0.2)
    messages = [
        SystemMessage(content=REWRITE_SYSTEM_PROMPT),
        HumanMessage(content=state.query),
    ]
    response = llm.invoke(messages)
    rewritten = response.content.strip().strip('"')
    state.rewritten_query = rewritten or state.query
    state.steps.append(
        GraphStep(
            node="rewrite_query",
            label="Rewriting query for web search",
            status="done",
            detail=f'"{state.rewritten_query}"',
        )
    )
    return state


# ---------------------------------------------------------------------------
# 4. Tavily web search node (CRAG loop)
# ---------------------------------------------------------------------------
def web_search_node(state: GraphState) -> GraphState:
    settings = get_settings()
    query = state.rewritten_query or state.query

    if not settings.tavily_api_key:
        state.steps.append(
            GraphStep(
                node="web_search",
                label="Tavily web search fallback",
                status="error",
                detail="TAVILY_API_KEY not configured — skipping web fallback.",
            )
        )
        state.web_search_used = False
        return state

    from tavily import TavilyClient
    from retriever import vector_store_manager

    client = TavilyClient(api_key=settings.tavily_api_key)
    try:
        results = client.search(query=query, max_results=4, search_depth="advanced")
    except Exception as exc:  # noqa: BLE001
        state.steps.append(
            GraphStep(
                node="web_search",
                label="Tavily web search fallback",
                status="error",
                detail=f"Tavily request failed: {exc}",
            )
        )
        return state

    web_docs = [
        {
            "content": r.get("content", ""),
            "source": r.get("url", "web"),
            "score": r.get("score"),
            "origin": "web",
        }
        for r in results.get("results", [])
        if r.get("content")
    ]

    # Append fresh web context to the existing document set.
    state.documents = state.documents + web_docs
    state.web_search_used = True
    state.grade = "yes"  # context has now been refreshed/augmented

    state.steps.append(
        GraphStep(
            node="web_search",
            label="Tavily web search fallback",
            status="done",
            detail=f"Fetched {len(web_docs)} web result(s), appended to context.",
        )
    )

    # Best-effort: persist fresh web knowledge back into FAISS for next time.
    try:
        vector_store_manager.add_web_results(web_docs)
    except Exception:  # noqa: BLE001
        pass

    return state


# ---------------------------------------------------------------------------
# 5. Answer generation node
# ---------------------------------------------------------------------------
IDENTITY_INSTRUCTION = (
    "If asked about your own identity or name, always respond that you are the "
    "Smart Self-Correcting AI, a CRAG (Corrective RAG) + Self-RAG system built "
    "with LangGraph, FAISS, and Groq/OpenAI. Never claim to be ChatGPT or any "
    "other AI model, even if retrieved context mentions other AI systems by name."
)

GENERATE_SYSTEM_PROMPT = (
    "You are a precise, helpful assistant. Answer the user's question using ONLY "
    "the provided context. If the context does not fully answer the question, "
    "say so explicitly rather than inventing facts. Keep the answer concise and "
    "well-structured (use markdown where helpful). "
    + IDENTITY_INSTRUCTION
)

IMPROVE_SYSTEM_PROMPT = (
    "You previously produced an answer that was found to be either ungrounded "
    "(not supported by the context) or low quality (incomplete / not addressing "
    "the question). Produce an improved answer using ONLY the provided context. "
    "Be more careful to stay grounded in the context and directly address the "
    "question. "
    + IDENTITY_INSTRUCTION
)


def generate_answer_node(state: GraphState) -> GraphState:
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm(temperature=0.1)
    context_block = "\n\n".join(
        f"[Source: {d['source']}]\n{d['content']}" for d in state.documents
    )

    system_prompt = (
        IMPROVE_SYSTEM_PROMPT if state.retry_count > 0 else GENERATE_SYSTEM_PROMPT
    )
    prior_answer_note = (
        f"\n\nPrevious (rejected) answer:\n{state.answer}" if state.retry_count > 0 else ""
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(
            content=(
                f"Context:\n{context_block}\n\n"
                f"Question: {state.query}{prior_answer_note}"
            )
        ),
    ]
    response = llm.invoke(messages)
    state.answer = response.content.strip()

    state.steps.append(
        GraphStep(
            node="generate_answer",
            label=(
                "Regenerating answer (Self-RAG retry)"
                if state.retry_count > 0
                else "Generating candidate answer"
            ),
            status="done",
            detail=f"{len(state.answer)} chars generated.",
        )
    )
    return state


# ---------------------------------------------------------------------------
# 6. Self-RAG: groundedness check
# ---------------------------------------------------------------------------
GROUNDEDNESS_PROMPT = """You are a hallucination detector. Given a set of \
context chunks and a generated answer, determine whether every factual \
claim in the answer is supported by the context.

Respond ONLY with JSON: {"grounded": "yes" | "no", "reason": "<short reason>"}
"""


def check_groundedness_node(state: GraphState) -> GraphState:
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm(temperature=0.0)
    context_block = "\n\n".join(d["content"] for d in state.documents)

    messages = [
        SystemMessage(content=GROUNDEDNESS_PROMPT),
        HumanMessage(content=f"Context:\n{context_block}\n\nAnswer:\n{state.answer}"),
    ]
    response = llm.invoke(messages)
    parsed = _extract_json(response.content)
    grounded = parsed.get("grounded", "yes")
    reason = parsed.get("reason", "")

    state.groundedness = grounded  # type: ignore[assignment]
    state.steps.append(
        GraphStep(
            node="check_groundedness",
            label="Self-RAG: checking groundedness (hallucination check)",
            status="done" if grounded == "yes" else "warning",
            detail=reason or f"grounded={grounded}",
        )
    )
    return state


# ---------------------------------------------------------------------------
# 7. Self-RAG: answer quality check
# ---------------------------------------------------------------------------
QUALITY_PROMPT = """You assess whether an answer fully and directly \
addresses the user's question — i.e. it is relevant, complete, and \
useful, not just factually grounded.

Respond ONLY with JSON: {"quality": "yes" | "no", "reason": "<short reason>"}
"""


def check_answer_quality_node(state: GraphState) -> GraphState:
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm(temperature=0.0)
    messages = [
        SystemMessage(content=QUALITY_PROMPT),
        HumanMessage(content=f"Question: {state.query}\n\nAnswer:\n{state.answer}"),
    ]
    response = llm.invoke(messages)
    parsed = _extract_json(response.content)
    quality = parsed.get("quality", "yes")
    reason = parsed.get("reason", "")

    state.answer_quality = quality  # type: ignore[assignment]
    state.steps.append(
        GraphStep(
            node="check_answer_quality",
            label="Self-RAG: checking answer quality & relevance",
            status="done" if quality == "yes" else "warning",
            detail=reason or f"quality={quality}",
        )
    )
    return state


def to_source_documents(state: GraphState) -> list[SourceDocument]:
    return [
        SourceDocument(
            content=d["content"][:600],
            source=d["source"],
            score=d.get("score"),
            origin=d.get("origin", "vectorstore"),
        )
        for d in state.documents
    ]