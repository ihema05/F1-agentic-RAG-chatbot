"""LangGraph state schema.

Everything here must be JSON-serialisable (plain dicts / lists / str / int) because
the SQLite checkpointer persists the state at every step; that is what lets a run
pause at an interrupt() and resume later.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

Route = Literal["domain", "general", "out_of_scope"]
Complexity = Literal["simple", "complex"]
# The four data sources (one Chroma collection each), or "all" to search every one.
Source = Literal["fia_rules", "teams_drivers", "history", "cars_circuits", "all"]


class TraceEvent(TypedDict, total=False):
    node: str  # which node produced the event
    summary: str  # one-line, human-readable description shown in the UI
    ms: int  # time the node took
    data: dict  # node-specific details (scores, queries, ...)


class GraphState(TypedDict, total=False):
    # ---- input -----------------------------------------------------------
    question: str  # the user's message for this turn
    chat_history: list[dict]  # previous turns: [{"role": "user"|"assistant", "content": str}]

    # ---- router output ---------------------------------------------------
    route: Route
    complexity: Complexity
    source: Source  # which collection (data source) to search
    needs_clarification: bool
    clarifying_question: str
    router_reason: str

    # ---- HITL ------------------------------------------------------------
    clarification: str  # the human's answer to the clarifying question
    review_rounds: int
    review_feedback: str  # reviewer's feedback when they reject a draft
    review_action: str  # approve | edit | reject

    # ---- retrieval + self-correction loop --------------------------------
    search_queries: list[str]  # current queries sent to the vector store
    query_history: list[list[str]]  # every set of queries tried
    documents: list[dict]  # retrieved (re-ranked) chunks, with citation metadata
    relevant_documents: list[dict]  # chunks that passed the evaluator
    grade: dict  # evaluator verdict for the current documents
    retries: int  # number of rewrite -> re-retrieve cycles so far

    # ---- generation ------------------------------------------------------
    answer: str  # draft = LLM answer body + "Sources:" footer added by code
    context_docs: list[dict]  # passages in the order they were numbered [1..n] in the prompt
    answer_check: dict  # rule-based check of the generated answer
    final_answer: str
    status: str  # answered | refused | general | gave_up

    # ---- observability (appended by every node, shown in the UI) --------
    trace: Annotated[list[TraceEvent], operator.add]


def initial_state(question: str, chat_history: list[dict] | None = None) -> GraphState:
    """A fresh per-turn state (each user turn runs on its own thread)."""
    return GraphState(
        question=question,
        chat_history=chat_history or [],
        clarification="",
        review_rounds=0,
        review_feedback="",
        search_queries=[],
        query_history=[],
        documents=[],
        relevant_documents=[],
        retries=0,
        answer="",
        final_answer="",
        trace=[],
    )
