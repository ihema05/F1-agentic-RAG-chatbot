"""Human-in-the-loop nodes using LangGraph interrupt().

interrupt() saves the state through the checkpointer and pauses the run. The UI
resumes it with graph.invoke(Command(resume=value), config). On resume LangGraph
re-executes the node from the top and interrupt() returns `value`, so code before
interrupt() must be side-effect free (it is: it only builds the payload).
"""
from __future__ import annotations

from langgraph.types import interrupt

from src import config
from src.citations import cite_label
from src.graph.nodes._common import event, timed
from src.graph.state import GraphState


@timed
def clarify_node(state: GraphState) -> dict:
    """HITL point 1: ask the user to clarify a vague question BEFORE retrieval."""
    reply = interrupt(
        {
            "type": "clarification",
            "question": state.get("clarifying_question", ""),
            "original_question": state["question"],
        }
    )
    text = (reply.get("clarification", "") if isinstance(reply, dict) else str(reply or "")).strip()
    return {
        "clarification": text,
        "trace": [event("clarify", f"resumed with clarification: {text[:80]!r}" if text else "resumed without clarification", clarification=text)],
    }


@timed
def review_node(state: GraphState) -> dict:
    """HITL point 2: the "race engineer" (human reviewer) approves, edits or rejects the
    draft BEFORE delivery, because rules are reissued often and stats must be exact."""
    rounds = state.get("review_rounds", 0)
    decision = interrupt(
        {
            "type": "review",
            "question": state["question"],
            "draft": state.get("answer", ""),
            "sources": [
                {"n": i + 1, "source": d["source"], "heading": d.get("heading", ""), "url": d.get("url", ""),
                 "cite": cite_label(d)}
                for i, d in enumerate(state.get("context_docs", []))
            ],
            "answer_check": state.get("answer_check", {}),
            "round": rounds + 1,
            "max_rounds": config.settings.max_review_rounds,
        }
    )
    if not isinstance(decision, dict):
        decision = {"action": str(decision)}
    action = str(decision.get("action", "approve")).lower()

    if action == "edit":
        edited = str(decision.get("answer", "")).strip() or state.get("answer", "")
        return {
            "review_action": "edit",
            "final_answer": edited,
            "status": "answered",
            "trace": [event("review", "resumed: reviewer EDITED the answer", action="edit")],
        }
    if action == "reject":
        feedback = str(decision.get("feedback", "")).strip()
        rounds += 1
        if rounds >= config.settings.max_review_rounds:
            return {
                "review_action": "reject",
                "review_rounds": rounds,
                "final_answer": "Sorry, I couldn't get this one right from my sources. Try asking it in a different way.",
                "status": "rejected",
                "trace": [event("review", "resumed: reviewer REJECTED; review limit reached", action="reject", feedback=feedback)],
            }
        return {
            "review_action": "reject",
            "review_rounds": rounds,
            "review_feedback": feedback,
            "trace": [event("review", f"resumed: reviewer REJECTED (round {rounds}); regenerating", action="reject", feedback=feedback)],
        }
    return {
        "review_action": "approve",
        "final_answer": state.get("answer", ""),
        "status": "answered",
        "trace": [event("review", "resumed: reviewer APPROVED the answer", action="approve")],
    }
