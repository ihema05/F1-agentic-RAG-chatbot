"""Non-retrieval paths and terminal nodes: general conversation, out-of-scope
refusal, give-up after max retries, and finalize."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.graph.nodes._common import event, timed
from src.graph.state import GraphState
from src.llm import get_fast_llm, message_text
from src.prompts.generation import GENERAL_SYSTEM, IDK_ANSWER, REFUSAL_TEMPLATE


@timed
def general_node(state: GraphState) -> dict:
    """Direct answer without retrieval (small talk, questions about JARVIS)."""
    messages = [SystemMessage(content=GENERAL_SYSTEM)]
    for turn in (state.get("chat_history") or [])[-4:]:
        cls = HumanMessage if turn.get("role") == "user" else AIMessage
        messages.append(cls(content=str(turn.get("content", ""))))
    messages.append(HumanMessage(content=state["question"]))
    answer = message_text(get_fast_llm().invoke(messages)).strip()
    return {"final_answer": answer, "status": "general", "trace": [event("general", "answered directly (no retrieval)")]}


@timed
def refuse_node(state: GraphState) -> dict:
    """Polite refusal for out-of-scope requests (template, no LLM call)."""
    return {"final_answer": REFUSAL_TEMPLATE, "status": "refused", "trace": [event("refuse", "out of scope: polite refusal")]}


@timed
def give_up_node(state: GraphState) -> dict:
    """Retries exhausted without relevant documents: abstain instead of guessing."""
    tried = [q[:80] for queries in state.get("query_history", []) for q in queries]
    answer = f"{IDK_ANSWER} I searched {len(tried)} time(s) but found no passage relevant enough to answer reliably."
    return {
        "final_answer": answer,
        "status": "gave_up",
        "trace": [event("give_up", f"stopped after {state.get('retries', 0)} retries: abstained", tried=tried)],
    }


@timed
def finalize_node(state: GraphState) -> dict:
    """Deliver the draft when human review is disabled."""
    return {
        "final_answer": state.get("answer", ""),
        "status": "answered",
        "trace": [event("finalize", "answer delivered (review disabled)")],
    }
