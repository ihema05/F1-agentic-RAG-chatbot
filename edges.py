"""Conditional-edge functions. Each one inspects the state and returns the name
of the next node (the keys of the mappings in builder.py)."""
from __future__ import annotations

from src import config
from src.graph.state import GraphState


def route_after_router(state: GraphState) -> str:
    """Intent routing: domain -> retrieval path, general -> direct answer,
    out_of_scope -> refusal. Vague domain questions go to the clarification HITL first."""
    route = state.get("route", "domain")
    if route == "general":
        return "general"
    if route == "out_of_scope":
        return "refuse"
    if state.get("needs_clarification"):
        return "clarify"
    return "plan_queries"


def route_after_grade(state: GraphState) -> str:
    """Self-correction: good documents -> generate; otherwise rewrite and retry,
    until MAX_RETRIES is reached -> give up (abstain)."""
    if state.get("grade", {}).get("passed"):
        return "generate"
    if state.get("retries", 0) < config.settings.max_retries:
        return "rewrite"
    return "give_up"


def route_after_check(state: GraphState) -> str:
    """Second evaluator: a bad answer also triggers a retry while retries remain.
    When retries are exhausted the draft still goes to review (the reviewer sees the
    failed check) or is delivered as-is."""
    check = state.get("answer_check", {})
    if not check.get("ok", False) and state.get("retries", 0) < config.settings.max_retries:
        return "rewrite"
    return "review" if config.settings.enable_review else "finalize"


def route_after_review(state: GraphState) -> str:
    """Rejected drafts are regenerated with the reviewer's feedback (bounded by
    MAX_REVIEW_ROUNDS inside review_node); approve/edit end the run."""
    if state.get("review_action") == "reject" and not state.get("final_answer"):
        return "generate"
    return "end"
