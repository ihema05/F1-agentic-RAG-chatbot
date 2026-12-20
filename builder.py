"""Assemble the LangGraph StateGraph and compile it with a checkpointer.

    START -> router --(conditional)--> general | refuse | clarify* | plan_queries
    clarify* -> plan_queries -> retrieve -> grade_documents
    grade_documents --(conditional)--> generate | rewrite | give_up
    rewrite -> retrieve                                  (self-correction cycle)
    generate -> check_answer --(conditional)--> rewrite | review* | finalize
    review* --(conditional)--> generate (rejected) | END
    (* = HITL interrupt points)
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from src.config import settings
from src.graph import edges
from src.graph.nodes import (
    check_answer_node,
    clarify_node,
    finalize_node,
    general_node,
    generate_node,
    give_up_node,
    grade_documents_node,
    plan_queries_node,
    refuse_node,
    retrieve_node,
    review_node,
    rewrite_node,
    router_node,
)
from src.graph.state import GraphState


def build_workflow() -> StateGraph:
    g = StateGraph(GraphState)

    g.add_node("router", router_node)
    g.add_node("clarify", clarify_node)
    g.add_node("plan_queries", plan_queries_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade_documents", grade_documents_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("generate", generate_node)
    g.add_node("check_answer", check_answer_node)
    g.add_node("review", review_node)
    g.add_node("finalize", finalize_node)
    g.add_node("general", general_node)
    g.add_node("refuse", refuse_node)
    g.add_node("give_up", give_up_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        edges.route_after_router,
        {"general": "general", "refuse": "refuse", "clarify": "clarify", "plan_queries": "plan_queries"},
    )
    g.add_edge("clarify", "plan_queries")
    g.add_edge("plan_queries", "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges(
        "grade_documents",
        edges.route_after_grade,
        {"generate": "generate", "rewrite": "rewrite", "give_up": "give_up"},
    )
    g.add_edge("rewrite", "retrieve")  # the cycle
    g.add_edge("generate", "check_answer")
    g.add_conditional_edges(
        "check_answer",
        edges.route_after_check,
        {"rewrite": "rewrite", "review": "review", "finalize": "finalize"},
    )
    g.add_conditional_edges("review", edges.route_after_review, {"generate": "generate", "end": END})

    for terminal in ("general", "refuse", "give_up", "finalize"):
        g.add_edge(terminal, END)
    return g


def sqlite_checkpointer(path: Path | None = None) -> SqliteSaver:
    """Persistent checkpointer: paused runs survive an app restart."""
    path = path or settings.checkpoint_db
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: Streamlit may call the graph from different threads.
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile the graph. Defaults to an in-memory checkpointer (tests, scripts)."""
    return build_workflow().compile(checkpointer=checkpointer or InMemorySaver())


def export_mermaid(path: Path) -> str:
    text = build_workflow().compile().get_graph().draw_mermaid()
    path.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "docs" / "graph.mmd"
    print(export_mermaid(out))
    print(f"\nSaved to {out}")
