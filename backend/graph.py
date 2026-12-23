"""
graph.py
--------
Wires together the LangGraph state machine implementing:

  1. Vector retrieval
  2. LLM relevance grading
       -> yes: go straight to generation
       -> no:  CRAG loop (rewrite query -> Tavily web search -> refresh context)
  3. Answer generation
  4. Self-RAG reflection loop
       - groundedness check (hallucination detection)
       - answer quality check
       -> both pass: emit final answer
       -> either fails: regenerate (bounded by max_self_rag_retries)

The graph operates over the Pydantic `GraphState` model (see models.py).
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from config import get_settings
from models import GraphState
from nodes import (
    generate_answer_node,
    grade_documents_node,
    retrieve_node,
    rewrite_query_node,
    run_parallel_reflection,
    stream_generate_answer,
    to_source_documents,
    web_search_node,
)


# ---------------------------------------------------------------------------
# Conditional edge functions
# ---------------------------------------------------------------------------
def route_after_grading(state: GraphState) -> str:
    return "generate_answer" if state.grade == "yes" else "rewrite_query"


def route_after_reflection(state: GraphState) -> str:
    settings = get_settings()
    passed = state.groundedness == "yes" and state.answer_quality == "yes"

    if passed:
        return "end"

    if state.retry_count >= settings.max_self_rag_retries:
        # Exhausted retries — emit best-effort answer with a caveat handled
        # by the caller (main.py flags hallucination_flagged=True).
        return "end"

    return "retry"


def bump_retry(state: GraphState) -> GraphState:
    state.retry_count += 1
    return state


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("reflect", run_parallel_reflection)
    workflow.add_node("bump_retry", bump_retry)

    workflow.set_entry_point("retrieve")

    workflow.add_edge("retrieve", "grade_documents")

    # CRAG branch
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
        },
    )
    workflow.add_edge("rewrite_query", "web_search")
    workflow.add_edge("web_search", "generate_answer")

    # Self-RAG reflection branch (parallel groundedness + quality)
    workflow.add_edge("generate_answer", "reflect")
    workflow.add_conditional_edges(
        "reflect",
        route_after_reflection,
        {
            "end": END,
            "retry": "bump_retry",
        },
    )
    workflow.add_edge("bump_retry", "generate_answer")

    return workflow.compile()


# Compiled once at import time and reused across requests.
crag_self_rag_graph = build_graph()


def run_graph(
    query: str, chat_history: list[dict[str, str]] | None = None
) -> GraphState:
    settings = get_settings()
    initial_state = GraphState(
        query=query,
        original_query=query,
        chat_history=chat_history or [],
        max_retries=settings.max_self_rag_retries,
    )
    final_state_dict = crag_self_rag_graph.invoke(initial_state)
    return GraphState(**final_state_dict)


def run_graph_stream(
    query: str, chat_history: list[dict[str, str]] | None = None
):
    """Execute the CRAG + Self-RAG pipeline while yielding step, source,
    token, retry, and completion events for SSE streaming."""
    settings = get_settings()
    state = GraphState(
        query=query,
        original_query=query,
        chat_history=chat_history or [],
        max_retries=settings.max_self_rag_retries,
    )

    state = retrieve_node(state)
    yield {"event": "step", "data": state.steps[-1].model_dump()}

    state = grade_documents_node(state)
    yield {"event": "step", "data": state.steps[-1].model_dump()}

    if state.grade != "yes":
        state = rewrite_query_node(state)
        yield {"event": "step", "data": state.steps[-1].model_dump()}
        state = web_search_node(state)
        yield {"event": "step", "data": state.steps[-1].model_dump()}

    yield {
        "event": "sources",
        "data": [s.model_dump() for s in to_source_documents(state)],
    }

    while True:
        for token in stream_generate_answer(state):
            yield {"event": "token", "data": {"token": token}}
        yield {"event": "step", "data": state.steps[-1].model_dump()}

        prev_steps = len(state.steps)
        state = run_parallel_reflection(state)
        for step in state.steps[prev_steps:]:
            yield {"event": "step", "data": step.model_dump()}

        passed = state.groundedness == "yes" and state.answer_quality == "yes"
        if passed or state.retry_count >= settings.max_self_rag_retries:
            break

        state = bump_retry(state)
        yield {"event": "retry", "data": {"retry_count": state.retry_count}}

    yield {"event": "done", "data": state}
