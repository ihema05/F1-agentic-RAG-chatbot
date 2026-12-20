"""Test fixtures: a scripted fake LLM and a fake retriever, so the graph logic
(routing, self-correction loop, HITL interrupts/resume, citations) can be tested
without Ollama and without the vector store."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402

# question substring -> router output
ROUTES = {
    "hi jarvis": {"route": "general"},
    "who are you": {"route": "general"},
    "champions league": {"route": "out_of_scope"},
    "homework": {"route": "out_of_scope"},
    "python function": {"route": "out_of_scope"},
    "is that legal": {"route": "domain", "source": "all", "needs_clarification": True,
                      "clarifying_question": "Which part of the car or which session do you mean?"},
    "best driver": {"route": "domain", "source": "all", "needs_clarification": True,
                    "clarifying_question": "All-time or this season, and by which measure?"},
    "how many points do you get": {"route": "domain", "source": "all", "needs_clarification": True,
                                   "clarifying_question": "For a Grand Prix or a sprint, and in which era?"},
    "points": {"route": "domain", "complexity": "simple", "source": "fia_rules"},
    "drives for": {"route": "domain", "complexity": "simple", "source": "teams_drivers"},
    "compare": {"route": "domain", "complexity": "complex", "source": "all"},
    "bad source": {"route": "domain", "source": "tutorial"},  # invalid source -> "all"
}


class FakeLLM:
    """Answers according to which system prompt it receives."""

    def __init__(self):
        self.calls: list[str] = []

    def invoke(self, messages):
        system = messages[0].content
        user = messages[-1].content
        if "router of" in system:
            self.calls.append("router")
            question = user.split("Latest user message:")[-1].lower()
            for key, value in ROUTES.items():
                if key in question:
                    out = {"complexity": "simple", "source": "all", "needs_clarification": False,
                           "clarifying_question": "", "reason": "test"} | value
                    return AIMessage(content=json.dumps(out))
            return AIMessage(content="not json at all")  # exercises the fallback
        if "split a user's question" in system:
            self.calls.append("decompose")
            return AIMessage(content='{"queries": ["Lewis Hamilton titles", "Michael Schumacher titles"]}')
        if "improve search queries" in system:
            self.calls.append("rewrite")
            return AIMessage(content='```json\n{"query": "rewritten query"}\n```')
        if "could appear in a Wikipedia article" in system:
            self.calls.append("hyde")
            return AIMessage(content="Formula One passage about something.")
        if "Answer using ONLY the numbered passages" in system:
            self.calls.append("generate")
            if "Mention the sprint" in user:
                return AIMessage(content="A sprint win scores 8 points [1].")
            if "drives for" in user.lower():
                return AIMessage(content="Lewis Hamilton drives for Ferrari [1].")
            return AIMessage(content="The race winner scores 25 points [1].")
        if "small talk" in system:
            self.calls.append("general")
            return AIMessage(content="Hi, I'm JARVIS! Ask me anything about Formula 1.")
        raise AssertionError(f"Unexpected prompt: {system[:80]}")


def fake_retrieve(queries, rerank_query, section=None, **_):
    text = " ".join(rerank_query if isinstance(rerank_query, list) else [rerank_query]).lower()
    score = 0.9 if any(w in text for w in ("points", "drives for", "hamilton", "car", "session", "titles")) else 0.1
    if "drives for" in text:
        return [
            {"chunk_id": f"wiki/Lewis_Hamilton#Ferrari::{i}", "text": f"Hamilton passage {i}",
             "doc_id": "wiki/Lewis_Hamilton", "doc_type": "wikipedia", "collection": "teams_drivers",
             "source": "Wikipedia: Lewis Hamilton", "title": "Lewis Hamilton", "heading": "Ferrari",
             "section_key": "wiki/Lewis_Hamilton#Ferrari", "url": "https://en.wikipedia.org/wiki/Lewis_Hamilton#Ferrari",
             "downloaded": "2026-12-19", "dense_distance": 0.5, "query": queries[0],
             "relevance": round(score - i * 0.01, 4)}
            for i in range(4)
        ]
    return [
        {"chunk_id": f"fia/B#b7::{i}", "text": f"Points passage {i} for {queries[0][:30]}",
         "doc_id": "fia/B", "doc_type": "fia", "collection": "fia_rules",
         "source": "FIA 2026 F1 Regulations – Section B (Sporting)", "title": "Section B – Sporting",
         "heading": "B7 POINTS", "article": "B7", "page": 31, "issue": 9, "issue_date": "2026-10-01",
         "section_key": "fia/B#b7", "url": "https://www.fia.com/x.pdf#page=31", "downloaded": "2026-12-19",
         "dense_distance": 0.5, "query": queries[0], "relevance": round(score - i * 0.01, 4)}
        for i in range(4)
    ]


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM()
    import src.graph.nodes.direct as direct
    import src.graph.nodes.generate as generate
    import src.graph.nodes.retrieval as retrieval
    import src.graph.nodes.rewrite as rewrite
    import src.graph.nodes.router as router

    for module in (router, retrieval, rewrite, direct):
        monkeypatch.setattr(module, "get_fast_llm", lambda *a, **k: llm)
    monkeypatch.setattr(generate, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(retrieval, "retrieve", fake_retrieve)
    return llm


@pytest.fixture
def set_settings(monkeypatch):
    def _set(**changes):
        monkeypatch.setattr(config, "settings", dataclasses.replace(config.settings, **changes))
    return _set
