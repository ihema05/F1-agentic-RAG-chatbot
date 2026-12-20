"""Thin wrapper around the compiled graph used by the UI, the CLI and evaluation.

It streams node updates (so callers can show progress live), detects interrupts
(HITL pauses) and resumes them with Command(resume=...).
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from langgraph.types import Command

from src.graph.state import initial_state


@dataclass
class RunResult:
    thread_id: str
    state: dict
    interrupt: dict | None = None  # payload of the pending interrupt, if paused
    events: list[dict] = field(default_factory=list)  # trace events produced in this call
    seconds: float = 0.0  # wall time of this call (excludes time spent waiting for a human)

    @property
    def paused(self) -> bool:
        return self.interrupt is not None


def new_thread_id(prefix: str = "turn") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def _stream(graph, payload: Any, config: dict, on_event: Callable[[dict], None] | None) -> Iterator[dict]:
    for chunk in graph.stream(payload, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__" or not isinstance(update, dict):
                continue
            for ev in update.get("trace", []) or []:
                if on_event:
                    on_event(ev)
                yield ev


def _finish(graph, config: dict, events: list[dict], started: float) -> RunResult:
    snapshot = graph.get_state(config)
    pending = snapshot.interrupts[0].value if snapshot.interrupts else None
    return RunResult(
        thread_id=config["configurable"]["thread_id"],
        state=dict(snapshot.values),
        interrupt=pending,
        events=events,
        seconds=time.perf_counter() - started,
    )


def start(graph, question: str, chat_history: list[dict] | None = None, thread_id: str | None = None,
          on_event: Callable[[dict], None] | None = None) -> RunResult:
    config = {"configurable": {"thread_id": thread_id or new_thread_id()}}
    started = time.perf_counter()
    events = list(_stream(graph, initial_state(question, chat_history), config, on_event))
    return _finish(graph, config, events, started)


def resume(graph, thread_id: str, value: Any, on_event: Callable[[dict], None] | None = None) -> RunResult:
    config = {"configurable": {"thread_id": thread_id}}
    started = time.perf_counter()
    events = list(_stream(graph, Command(resume=value), config, on_event))
    return _finish(graph, config, events, started)
