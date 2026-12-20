"""End-to-end graph tests with the fake LLM/retriever (no Ollama needed)."""
from __future__ import annotations

import pytest

from src.citations import split_sources
from src.graph import runner
from src.graph.builder import build_graph, sqlite_checkpointer


def nodes(result):
    return [e["node"] for e in result.state["trace"]]


@pytest.mark.parametrize("question", ["Who won the Champions League?", "Solve my calculus homework",
                                      "Write a Python function to sort a list"])
def test_off_topic_is_refused_without_retrieval(fake_llm, set_settings, question):
    set_settings(enable_review=True)
    r = runner.start(build_graph(), question)
    assert r.state["route"] == "out_of_scope"
    assert r.state["status"] == "refused"
    assert nodes(r) == ["router", "refuse"]
    assert "Formula 1" in r.state["final_answer"]


@pytest.mark.parametrize("question", ["hi JARVIS", "who are you?"])
def test_small_talk_answers_directly(fake_llm, question):
    r = runner.start(build_graph(), question)
    assert r.state["route"] == "general"
    assert nodes(r) == ["router", "general"]
    assert "JARVIS" in r.state["final_answer"]


def test_router_falls_back_to_domain_on_bad_json(fake_llm, set_settings):
    set_settings(enable_review=False)
    r = runner.start(build_graph(), "something the fake router cannot parse")
    assert r.state["route"] == "domain"
    assert r.state["trace"][0]["data"]["fallback"] is True


def test_invalid_source_becomes_all(fake_llm, set_settings):
    set_settings(enable_review=False)
    r = runner.start(build_graph(), "bad source question")
    assert r.state["trace"][0]["data"]["source"] == "all"


def test_rules_question_routes_to_fia_and_pauses_for_race_engineer(fake_llm, set_settings):
    set_settings(enable_review=True)
    graph = build_graph()
    r = runner.start(graph, "How many points does the race winner get?")
    assert r.state["source"] == "fia_rules"
    assert r.paused and r.interrupt["type"] == "review"
    body, footer = split_sources(r.interrupt["draft"])
    assert body.endswith("[1].")
    # Citation added by code: FIA section, article and issue + date.
    assert "Section B (Sporting), Article B7" in footer and "Iss 09 (2026-10-01)" in footer
    assert r.interrupt["sources"][0]["cite"].startswith("FIA 2026 F1 Regulations")
    assert nodes(r) == ["router", "plan_queries", "retrieve", "grade_documents", "generate", "check_answer"]

    r2 = runner.resume(graph, r.thread_id, {"action": "approve"})
    assert not r2.paused
    assert r2.state["status"] == "answered"
    assert r2.state["final_answer"] == r.interrupt["draft"]


def test_changing_fact_gets_as_of_download_date(fake_llm, set_settings):
    set_settings(enable_review=False)
    r = runner.start(build_graph(), "Who drives for Ferrari now? Which team does Hamilton drive for?")
    assert r.state["source"] == "teams_drivers"
    answer = r.state["final_answer"]
    assert answer.startswith("As of 2026-12-19")
    assert "Wikipedia – “Lewis Hamilton” § Ferrari (as of 2026-12-19)" in answer


@pytest.mark.parametrize("question,clarification", [
    ("Is that legal?", "the front wing during qualifying"),
    ("Who's the best driver?", "all-time, by number of titles"),
    ("How many points do you get?", "a sprint race in 2026"),
])
def test_vague_question_asks_one_clarifying_question_before_retrieval(fake_llm, set_settings, question, clarification):
    set_settings(enable_review=True, enable_clarification=True)
    graph = build_graph()
    r = runner.start(graph, question)
    assert r.paused and r.interrupt["type"] == "clarification"
    assert r.interrupt["question"].endswith("?")
    assert "retrieve" not in nodes(r)  # paused BEFORE retrieval

    r2 = runner.resume(graph, r.thread_id, {"clarification": clarification})
    assert r2.paused and r2.interrupt["type"] == "review"
    assert r2.state["clarification"] == clarification

    r3 = runner.resume(graph, r.thread_id, {"action": "edit", "answer": "Edited by the race engineer."})
    assert r3.state["final_answer"] == "Edited by the race engineer."


def test_self_correction_loop_retries_then_gives_up(fake_llm, set_settings):
    set_settings(max_retries=2, enable_review=False)
    r = runner.start(build_graph(), "How many points for pole position?")  # fake docs score 0.9
    assert r.state["status"] == "answered"

    set_settings(max_retries=2, relevance_threshold=0.99)  # now nothing passes
    r = runner.start(build_graph(), "How many points for pole position?")
    seq = nodes(r)
    assert seq.count("retrieve") == 3  # first try + 2 retries
    assert seq.count("rewrite") == 2
    assert seq[-1] == "give_up"
    strategies = [e["data"]["strategy"] for e in r.state["trace"] if e["node"] == "rewrite"]
    assert strategies == ["rewrite", "hyde"]
    assert r.state["source"] == "all"  # widened from fia_rules to all 4 collections after the first failure


def test_complex_question_is_decomposed(fake_llm, set_settings):
    set_settings(enable_review=False)
    r = runner.start(build_graph(), "Compare Hamilton's and Schumacher's titles")
    plan = next(e for e in r.state["trace"] if e["node"] == "plan_queries")
    assert plan["data"]["queries"] == ["Lewis Hamilton titles", "Michael Schumacher titles"]


def test_reject_regenerates_with_feedback(fake_llm, set_settings):
    set_settings(enable_review=True, max_review_rounds=2)
    graph = build_graph()
    r = runner.start(graph, "How many points does a win give?")
    r2 = runner.resume(graph, r.thread_id, {"action": "reject", "feedback": "Mention the sprint"})
    assert r2.paused and r2.interrupt["type"] == "review" and r2.interrupt["round"] == 2
    assert split_sources(r2.interrupt["draft"])[0] == "A sprint win scores 8 points [1]."
    r3 = runner.resume(graph, r.thread_id, {"action": "reject", "feedback": "still no"})
    assert r3.state["status"] == "rejected"


def test_paused_run_survives_restart_with_sqlite(fake_llm, set_settings, tmp_path):
    set_settings(enable_review=True)
    db = tmp_path / "cp.sqlite"
    r = runner.start(build_graph(sqlite_checkpointer(db)), "How many points does a win give?")
    assert r.paused
    # A brand-new graph + connection, as after restarting the app:
    r2 = runner.resume(build_graph(sqlite_checkpointer(db)), r.thread_id, {"action": "approve"})
    assert r2.state["status"] == "answered"
