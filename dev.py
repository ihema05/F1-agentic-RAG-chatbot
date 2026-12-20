"""Developer Mode dashboard (only visible when Developer Mode is on in Settings).

Everything shown comes from the real backend: settings, the ingest statistics, the
LangGraph trace stored with each answer (route, retries, per-node latency, prompt, raw
reply, retrieved passages with relevance scores), LLM token usage, and the error and
feedback logs. API keys are never displayed: only whether one is configured.
"""
from __future__ import annotations

import json
import os

import streamlit as st

from src.config import COLLECTIONS, settings
from src.llm import resolve_model
from ui.components import graph_dot, passage_label, render_trace
from ui.telemetry import read_log


def _ingest_stats() -> dict:
    try:
        return json.loads((settings.chroma_dir / "ingest_stats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _turns(messages: list[dict], pending: dict | None) -> list[tuple[str, dict]]:
    """(label, record) for every assistant answer of the open chat, newest first."""
    turns = []
    question = ""
    for m in messages:
        if m["role"] == "user":
            question = m["content"]
        elif m.get("meta"):
            turns.append((m["meta"].get("question") or question, {"meta": m["meta"], "answer": m["content"]}))
    if pending:
        state = pending["state"]
        turns.append((pending["question"] + "  (waiting for rating)", {
            "meta": {"route": state.get("route"), "complexity": state.get("complexity"), "source": state.get("source"),
                     "retries": state.get("retries", 0), "status": "paused", "trace": state.get("trace", []),
                     "sources": state.get("context_docs", []), "cited": state.get("answer_check", {}).get("cited", []),
                     "seconds": pending.get("seconds", 0), "hitl_log": pending.get("hitl_log", []),
                     "usage": pending.get("usage", {})},
            "answer": pending["interrupt"].get("draft", ""),
        }))
    return list(reversed(turns))


def _overview() -> None:
    stats = _ingest_stats()
    corpus = stats.get("corpus", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chunks indexed", stats.get("chunks", "?"))
    c2.metric("Corpus (pages)", corpus.get("total_pages_estimate", "?"))
    c3.metric("Wikipedia articles", corpus.get("wikipedia_articles", "?"))
    c4.metric("FIA sections", corpus.get("fia_documents", "?"))

    left, right = st.columns(2)
    with left:
        st.markdown("##### AI models")
        provider = settings.llm_provider
        key_state = "configured" if os.getenv("GROQ_API_KEY") else "missing"
        st.markdown(
            f"- **Provider:** `{provider}`" + (f" (API key {key_state})" if provider == "groq" else "") + "\n"
            f"- **Answers:** `{resolve_model()}`\n"
            f"- **Routing / rewriting:** `{resolve_model(settings.fast_llm_model)}`\n"
            f"- **Judge (eval):** `{resolve_model(settings.judge_model, settings.judge_provider)}`\n"
            f"- **Embeddings:** `{settings.embedding_provider}:{settings.embedding_model}`\n"
            f"- **Re-ranker:** `{settings.reranker_model}`"
        )
    with right:
        st.markdown("##### RAG pipeline")
        per = stats.get("chunks_per_collection", {})
        index_ok = (settings.chroma_dir / "chroma.sqlite3").exists()
        st.markdown(
            f"- **Vector store:** {'🟢 ready' if index_ok else '🔴 not built (run ingestion)'}\n"
            + "".join(f"- `{c}`: {per.get(c, 0)} chunks\n" for c in COLLECTIONS)
            + f"- **Search:** dense top-{settings.fetch_k} + BM25 {'on' if settings.use_bm25 else 'off'} → re-rank → top-{settings.top_k}\n"
            f"- **Context:** {settings.context_chars} chars/passage, {settings.context_total_chars} total\n"
            f"- **Self-correction:** relevance ≥ {settings.relevance_threshold}, max {settings.max_retries} retries\n"
            f"- **HITL:** clarification {'on' if settings.enable_clarification else 'off'}, "
            f"answer review {'on' if settings.enable_review else 'off'} (max {settings.max_review_rounds} rounds)"
        )
    if corpus:
        st.caption("FIA issues: " + ", ".join(f"{k} {v}" for k, v in sorted(corpus.get("fia_issues", {}).items()))
                   + " · Wikipedia downloaded " + ", ".join(corpus.get("wikipedia_downloaded", [])))


def _response(record: dict) -> None:
    meta = record["meta"]
    trace = meta.get("trace", [])
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Route", meta.get("route") or "?")
    c2.metric("Data source", meta.get("source") or "-")
    c3.metric("Retries", meta.get("retries", 0))
    c4.metric("Latency", f"{meta.get('seconds', 0):.1f}s")
    usage = meta.get("usage") or {}
    total_tokens = sum(u.get("total_tokens", 0) for u in usage.values())
    c5.metric("Tokens", total_tokens if usage else "n/a")

    st.markdown("##### Latency per node")
    per_node: dict[str, float] = {}
    for ev in trace:
        per_node[ev["node"]] = per_node.get(ev["node"], 0) + (ev.get("ms") or 0) / 1000
    if per_node:
        st.bar_chart(per_node, horizontal=True, color="#E10600", height=260)

    st.markdown("##### Token usage")
    if usage:
        st.dataframe([{"model": m, **u} for m, u in usage.items()], hide_index=True, width="stretch")
    else:
        st.caption("Not reported for this answer (local model, cached answer, or answered before tracking was added).")

    gen = next((e for e in reversed(trace) if e["node"] == "generate"), None)
    st.markdown("##### Prompt & response inspection")
    if gen and gen.get("data", {}).get("prompt"):
        with st.expander("Prompt sent to the answer model"):
            st.code(gen["data"]["prompt"], language=None, wrap_lines=True)
        with st.expander("Raw model reply (before the Sources footer)"):
            st.code(gen["data"].get("raw_reply", ""), language=None, wrap_lines=True)
    else:
        st.caption("No generation step for this answer (small talk, refusal, or stored before inspection was added).")
    router = next((e for e in trace if e["node"] == "router"), None)
    if router:
        with st.expander("Router decision (JSON)"):
            st.json(router.get("data", {}))

    st.markdown("##### Steps")
    render_trace(trace, meta.get("hitl_log"))


def _retrieval(record: dict) -> None:
    meta = record["meta"]
    trace = meta.get("trace", [])
    attempts = [e for e in trace if e["node"] == "retrieve"]
    if not attempts:
        st.caption("This answer did not use retrieval.")
        return
    for e in attempts:
        data = e.get("data", {})
        st.markdown(f"**Attempt {data.get('attempt')}** · collection `{data.get('source')}` · queries: {data.get('queries')}")
        hits = data.get("hits", [])
        if hits:
            st.dataframe(hits, hide_index=True, width="stretch")
    grades = [e for e in trace if e["node"] == "grade_documents"]
    for g in grades:
        st.caption("Evaluator: " + g.get("summary", ""))
    docs = meta.get("sources") or []
    if docs:
        st.markdown("##### Passages given to the model")
        cited = set(meta.get("cited") or [])
        st.dataframe(
            [{"#": i, "cited": i in cited, "relevance": d.get("relevance"), "collection": d.get("collection"),
              "source": passage_label(d)} for i, d in enumerate(docs, start=1)],
            hide_index=True, width="stretch",
        )
        for i, d in enumerate(docs, start=1):
            with st.expander(f"[{i}] {passage_label(d)}"):
                st.write(d.get("context") or d.get("text", ""))


def render_dashboard(messages: list[dict], pending: dict | None, edges, last_path: list[str], theme: str) -> None:
    st.markdown("## 🛠 Developer dashboard")
    st.caption("Only you can see this (Developer Mode). Turn it off in Settings to return to the normal user experience.")
    turns = _turns(messages, pending)
    tabs = st.tabs(["Overview", "Response", "Retrieval", "Workflow", "Errors", "Feedback"])
    with tabs[0]:
        _overview()
    record = None
    if turns:
        labels = [q[:90] or "(answer)" for q, _ in turns]
        choice = st.session_state.get("dev_turn", 0)
        choice = min(choice, len(turns) - 1)
        record = turns[choice][1]
    with tabs[1]:
        if turns:
            st.session_state.dev_turn = st.selectbox("Answer to inspect (open chat)", range(len(turns)),
                                                     format_func=lambda i: labels[i], key="dev_turn_select")
            _response(turns[st.session_state.dev_turn][1])
        else:
            st.caption("Ask JARVIS something in this chat to inspect the response here.")
    with tabs[2]:
        if record:
            _retrieval(turns[st.session_state.get("dev_turn", 0)][1])
        else:
            st.caption("No answer in the open chat yet.")
    with tabs[3]:
        paused_at = None
        if pending:
            paused_at = "clarify" if pending["interrupt"]["type"] == "clarification" else "review"
        st.graphviz_chart(graph_dot(edges, last_path, paused_at, theme), width="stretch")
        st.caption("Red = path of the latest turn · yellow = paused for the user (HITL) · dashed = conditional edge")
    with tabs[4]:
        errors = read_log("errors.jsonl")
        if not errors:
            st.caption("No errors logged. 🎉")
        for e in errors:
            with st.expander(f"{e['time']} · {e['type']} · {e['where']}"):
                st.write(e.get("message", ""))
                if e.get("question"):
                    st.caption(f"Question: {e['question']}")
                st.code(e.get("traceback", ""), language=None)
    with tabs[5]:
        feedback = read_log("feedback.jsonl")
        if not feedback:
            st.caption("No 👍 / 👎 recorded yet.")
        else:
            ups = sum(1 for f in feedback if f["rating"] == "up")
            st.metric("Liked answers", f"{ups}/{len(feedback)}")
            st.dataframe(feedback, hide_index=True, width="stretch")
