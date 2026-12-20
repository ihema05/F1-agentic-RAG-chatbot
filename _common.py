"""Small helpers shared by the nodes."""
from __future__ import annotations

import functools
import time
from typing import Callable

from src.graph.state import GraphState


def timed(func: Callable[[GraphState], dict]) -> Callable[[GraphState], dict]:
    """Measure a node and write the elapsed milliseconds into its trace event(s)."""

    @functools.wraps(func)
    def wrapper(state: GraphState) -> dict:
        start = time.perf_counter()
        update = func(state)
        elapsed = int((time.perf_counter() - start) * 1000)
        for event in update.get("trace", []):
            event.setdefault("ms", elapsed)
        return update

    return wrapper


def event(node: str, summary: str, **data) -> dict:
    return {"node": node, "summary": summary, "data": data}


def effective_question(state: GraphState) -> str:
    """The user's question plus any clarification they gave at the HITL pause."""
    question = state.get("question", "")
    clarification = (state.get("clarification") or "").strip()
    if clarification:
        return f"{question}\n(Additional details from the user: {clarification})"
    return question


def format_history(history: list[dict] | None, max_turns: int = 4) -> str:
    if not history:
        return "(none)"
    lines = []
    for turn in history[-max_turns:]:
        content = str(turn.get("content", "")).replace("\n", " ")
        lines.append(f"{turn.get('role', 'user')}: {content[:300]}")
    return "\n".join(lines)
