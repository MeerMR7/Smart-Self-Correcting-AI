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
    check_answer_quality_node,
    check_groundedness_node,
    generate_answer_node,
    grade_documents_node,
    retrieve_node,
    rewrite_query_node,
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
    workflow.add_node("check_groundedness", check_groundedness_node)
    workflow.add_node("check_answer_quality", check_answer_quality_node)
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

    # Self-RAG reflection branch
    workflow.add_edge("generate_answer", "check_groundedness")
    workflow.add_edge("check_groundedness", "check_answer_quality")
    workflow.add_conditional_edges(
        "check_answer_quality",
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


def run_graph(query: str) -> GraphState:
    settings = get_settings()
    initial_state = GraphState(
        query=query,
        original_query=query,
        max_retries=settings.max_self_rag_retries,
    )
    final_state_dict = crag_self_rag_graph.invoke(initial_state)
    return GraphState(**final_state_dict)
