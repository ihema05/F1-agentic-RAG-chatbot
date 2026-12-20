"""JARVIS: Formula 1 assistant (Streamlit UI).

User mode is a simple chat: collapsible sidebar (brand, New chat, chat history, Settings),
a welcome screen with four suggestion cards, Markdown answers with source chips, copy /
regenerate / 👍 👎 under every answer, and a thinking indicator while the agent works.

The LangGraph agent is unchanged underneath:
  * a vague question pauses the graph at `clarify` (HITL #1): JARVIS asks one question and
    the user's next message resumes the run;
  * every answer pauses at `review` (HITL #2): 👍 approves it, 👎 rejects it and the graph
    regenerates with the user's reason; asking a new question counts as 👍.
Paused runs live in the SQLite checkpointer and in the chat history, so they survive restarts.

Developer Mode (Settings) adds a separate dashboard with model / RAG status, latency, tokens,
prompts, retrieval scores, the live workflow graph, errors and feedback records.

Run:  streamlit run ui/app.py      (or double-click run_jarvis.bat)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.config import settings  # noqa: E402
from src.graph import runner  # noqa: E402
from src.graph.builder import build_graph, sqlite_checkpointer  # noqa: E402
from ui.components import (  # noqa: E402
    copy_button,
    friendly_step,
    inject_css,
    marker,
    render_body,
    sidebar_brand,
    sync_native_theme,
    thinking,
    welcome_header,
)
from ui.history import delete_chat, group_label, list_chats, load_chat, new_chat_id, save_chat  # noqa: E402
from ui.prefs import apply_prefs, load_prefs, save_prefs  # noqa: E402
from ui.telemetry import log_error, log_feedback, track_usage  # noqa: E402

st.set_page_config(page_title="JARVIS · Formula 1 assistant", page_icon="🏁", layout="wide",
                   initial_sidebar_state="auto")  # open on desktop, collapsed on phones

BOT_AVATAR = ":material/sports_motorsports:"
SUGGESTIONS = [
    ("📜", "Explain an F1 rule", [
        "How many points does a Grand Prix winner get?",
        "How does a sprint weekend work?",
        "What is the cost cap for F1 teams?",
        "What happens under parc fermé conditions?",
    ]),
    ("👤", "Tell me about a driver", [
        "Who are the Ferrari drivers in 2026?",
        "Tell me about Lando Norris's career",
        "How many titles has Lewis Hamilton won?",
        "Who is the youngest driver on the 2026 grid?",
    ]),
    ("🏆", "Explore F1 history", [
        "Who won the 2026 World Championship?",
        "Who won the 1988 championship?",
        "Which driver has the most race wins?",
        "When was the first Formula 1 race?",
    ]),
    ("🏎️", "Compare F1 cars", [
        "How is the 2026 car different from the 2025 car?",
        "What does the MGU-K do?",
        "How does active aerodynamics work in 2026?",
        "How fast does a Formula 1 car go?",
    ]),
]


# --------------------------------------------------------------------------- resources & state
@st.cache_resource(show_spinner="Starting JARVIS...")
def get_graph():
    graph = build_graph(sqlite_checkpointer())
    from src.retrieval.retriever import retrieve  # warm up models + keyword index

    try:
        retrieve(["warm up"], "warm up")
    except Exception as exc:  # noqa: BLE001 - shown in Developer Mode, the chat still loads
        log_error("startup warm-up", exc)
    return graph


@st.cache_data
def graph_edges() -> list[tuple[str, str, bool]]:
    g = get_graph().get_graph()
    return [(e.source, e.target, bool(e.conditional)) for e in g.edges]


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("messages", [])
    ss.setdefault("pending", None)      # paused run waiting for the user (HITL)
    ss.setdefault("last_path", [])
    ss.setdefault("queued", None)       # question chosen from a suggestion card
    ss.setdefault("chat_id", new_chat_id())
    ss.prefs = load_prefs()
    ss.setdefault("view", "intro" if ss.prefs.get("intro", True) else "chat")  # intro | chat | dev
    ss.setdefault("error", None)        # last failed request, for the "Try again" card
    ss.setdefault("regen", False)       # question to answer again
    apply_prefs(ss.prefs)


def persist() -> None:
    save_chat(st.session_state.chat_id, st.session_state.messages, st.session_state.pending)


def open_chat(chat_id: str) -> None:
    chat = load_chat(chat_id)
    if chat:
        ss = st.session_state
        ss.chat_id, ss.messages, ss.pending = chat_id, chat.get("messages", []), chat.get("pending")
        ss.last_path, ss.error, ss.view = [], None, "chat"


def start_new_chat() -> None:
    ss = st.session_state
    ss.chat_id, ss.messages, ss.pending, ss.last_path, ss.error, ss.view = new_chat_id(), [], None, [], None, "chat"


def history_for_graph(messages: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in messages[-6:]]


def meta_from_state(state: dict, seconds: float, hitl_log: list[str], usage: dict) -> dict:
    return {
        "route": state.get("route"), "complexity": state.get("complexity"), "source": state.get("source"),
        "retries": state.get("retries", 0), "max_retries": settings.max_retries, "status": state.get("status"),
        "trace": state.get("trace", []),
        "sources": state.get("context_docs", []) if state.get("route") == "domain" else [],
        "cited": state.get("answer_check", {}).get("cited", []),
        "seconds": seconds, "hitl_log": hitl_log, "usage": usage,
    }


def _merge_usage(a: dict, b: dict) -> dict:
    out = {m: dict(v) for m, v in (a or {}).items()}
    for model, data in (b or {}).items():
        cur = out.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        for k in cur:
            cur[k] += data.get(k, 0)
    return out


def resolved_question(question: str, state: dict) -> str:
    """The question as actually answered (with the user's clarification), used by Regenerate."""
    clar = (state.get("clarification") or "").strip()
    return f"{question} ({clar})" if clar else question


def handle_result(result, question: str, seconds: float, hitl_log: list[str], usage: dict) -> None:
    st.session_state.last_path = ["__start__"] + [e["node"] for e in result.state.get("trace", [])]
    if result.paused:
        kind = result.interrupt["type"]
        st.session_state.pending = {
            "thread_id": result.thread_id, "interrupt": result.interrupt, "question": question,
            "seconds": seconds, "state": result.state, "usage": usage,
            "hitl_log": hitl_log + [f"⏸️ **Paused** at `{'clarify' if kind == 'clarification' else 'review'}` waiting for {kind}"],
        }
    else:
        st.session_state.last_path.append("__end__")
        st.session_state.pending = None
        st.session_state.messages.append({
            "role": "assistant", "content": result.state.get("final_answer", ""),
            "meta": {**meta_from_state(result.state, seconds, hitl_log, usage),
                     "question": resolved_question(question, result.state)},
        })
    persist()


# --------------------------------------------------------------------------- running the agent
def _run(call, placeholder):
    """Run one graph call with the thinking indicator and token tracking. Returns (result, usage)."""
    placeholder.markdown(thinking(), unsafe_allow_html=True)
    with track_usage() as usage:
        result = call(lambda ev: placeholder.markdown(thinking(friendly_step(ev)), unsafe_allow_html=True))
    placeholder.empty()
    return result, usage


def ask(question: str, show_user: bool = True, clarify: bool = True) -> None:
    ss = st.session_state
    history = history_for_graph(ss.messages)
    if show_user:
        ss.messages.append({"role": "user", "content": question})
        persist()
        with st.chat_message("user"):
            marker("user")
            st.markdown(question)
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        placeholder = st.empty()
        try:
            if clarify:
                result, usage = _run(lambda cb: runner.start(get_graph(), question, history, on_event=cb), placeholder)
            else:  # Regenerate: the question was already settled, don't ask a clarifying question again
                apply_prefs({**ss.prefs, "clarify": False})
                try:
                    result, usage = _run(lambda cb: runner.start(get_graph(), question, history, on_event=cb),
                                         placeholder)
                finally:
                    apply_prefs(ss.prefs)
        except Exception as exc:  # noqa: BLE001 - user sees a friendly card, developer sees the log
            placeholder.empty()
            log_error("ask", exc, question)
            ss.error = {"question": question, "kind": "ask"}
            st.rerun()
    ss.error = None
    handle_result(result, question, result.seconds, [], usage)
    st.rerun()


def resume(value, log_line: str, user_text: str | None = None, rerun: bool = True, quiet: bool = False) -> None:
    ss = st.session_state
    pending = ss.pending
    if user_text:
        ss.messages.append({"role": "user", "content": user_text})
        persist()
        with st.chat_message("user"):
            marker("user")
            st.markdown(user_text)
    box = st.empty() if quiet else st.chat_message("assistant", avatar=BOT_AVATAR)
    with box:
        placeholder = st.empty()
        try:
            result, usage = _run(lambda cb: runner.resume(get_graph(), pending["thread_id"], value, on_event=cb), placeholder)
        except Exception as exc:  # noqa: BLE001
            placeholder.empty()
            log_error("resume", exc, pending.get("question", ""))
            ss.error = {"question": pending.get("question", ""), "kind": "resume"}
            ss.pending = None
            persist()
            st.rerun()
    handle_result(result, pending["question"], pending["seconds"] + result.seconds,
                  pending["hitl_log"] + [f"▶️ **Resumed**: {log_line}"], _merge_usage(pending.get("usage"), usage))
    if rerun:
        st.rerun()


def regenerate() -> None:
    """Answer the last question again from scratch (a new run of the agent)."""
    ss = st.session_state
    question = None
    if ss.pending:  # drop the unrated draft
        question = resolved_question(ss.pending["question"], ss.pending.get("state", {}))
        ss.pending = None
    elif ss.messages and ss.messages[-1]["role"] == "assistant":
        msg = ss.messages.pop()
        question = (msg.get("meta") or {}).get("question")
    if not question:
        question = next((m["content"] for m in reversed(ss.messages) if m["role"] == "user"), None)
    persist()
    ss.regen = question


# --------------------------------------------------------------------------- settings
@st.dialog("Settings", width="medium")
def settings_dialog() -> None:
    prefs = dict(st.session_state.prefs)
    st.markdown("##### Appearance")
    theme = st.segmented_control("Theme", ["Dark", "Light"], default=prefs["theme"].title(), required=True,
                                 label_visibility="collapsed")
    st.markdown("##### Chat")
    show_sources = st.toggle("Show sources under answers", value=prefs["show_sources"])
    clarify = st.toggle("Ask me a quick question when my question is unclear", value=prefs["clarify"],
                        help="For example, “Who's the best driver?” → “All-time or this season?”")
    intro = st.toggle("Show the welcome page when JARVIS opens", value=prefs.get("intro", True))
    st.markdown("##### Developer")
    developer = st.toggle("Developer Mode", value=prefs["developer_mode"],
                          help="Adds a technical dashboard: models, RAG pipeline, latency, tokens, prompts, logs.")
    st.markdown("##### About JARVIS")
    st.caption(
        "JARVIS answers questions about Formula 1 using the official FIA 2026 Formula 1 Regulations and "
        "English Wikipedia. Every answer lists its sources; facts that change (drivers, standings, records) "
        "are dated with the day the data was downloaded. Built with LangChain and LangGraph by team JARVIS."
    )
    if st.button("Open the welcome page", icon=":material/flag:", type="tertiary"):
        st.session_state.view = "intro"
        st.rerun()
    if st.button("Save", type="primary", width="stretch"):
        new = {"theme": (theme or "Dark").lower(), "show_sources": show_sources, "clarify": clarify,
               "developer_mode": developer, "intro": intro}
        save_prefs(new)
        st.session_state.prefs = new
        if not developer:
            st.session_state.view = "chat"
        st.rerun()


# --------------------------------------------------------------------------- sidebar
def sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        sidebar_brand()
        if st.button("New chat", icon=":material/edit_square:", type="primary", width="stretch"):
            start_new_chat()
            st.rerun()

        chats = list_chats()
        group = None
        if not chats:
            st.markdown('<div class="side-label">Chats</div><div class="empty">No conversations yet.</div>',
                        unsafe_allow_html=True)
        for chat in chats:
            label = group_label(chat["updated"])
            if label != group:
                group = label
                st.markdown(f'<div class="side-label">{group}</div>', unsafe_allow_html=True)
            current = chat["id"] == ss.chat_id
            if current:
                st.markdown(f"<style>.st-key-open-{chat['id']} button {{background: var(--panel2) !important;"
                            f"box-shadow: inset 3px 0 0 var(--red) !important;}}</style>", unsafe_allow_html=True)
            c_open, c_del = st.columns([7, 1], gap=None, vertical_alignment="center")
            with c_open:
                title = ("● " if chat["paused"] else "") + chat["title"]
                if st.button(title, key=f"open-{chat['id']}", width="stretch", help=chat["title"]):
                    open_chat(chat["id"])
                    st.rerun()
            with c_del:
                if st.button("", key=f"del-{chat['id']}", icon=":material/delete:", type="tertiary",
                             help="Delete conversation"):
                    delete_chat(chat["id"])
                    if current:
                        start_new_chat()
                    st.rerun()

        st.markdown('<div style="height:1.2rem"></div>', unsafe_allow_html=True)
        if ss.prefs["developer_mode"]:
            dev = ss.view == "dev"
            if st.button("Back to chat" if dev else "Developer dashboard", width="stretch", type="tertiary",
                         icon=":material/chat:" if dev else ":material/developer_mode:"):
                ss.view = "chat" if dev else "dev"
                st.rerun()
        if st.button("Settings", icon=":material/settings:", type="tertiary", width="stretch"):
            settings_dialog()


# --------------------------------------------------------------------------- chat view
def render_welcome() -> None:
    welcome_header()
    rows = [SUGGESTIONS[:2], SUGGESTIONS[2:]]
    for r, row in enumerate(rows):
        cols = st.columns(2, gap="small")
        for c, (icon, title, questions) in enumerate(row):
            i = r * 2 + c
            with cols[c], st.container(key=f"card-{i}"):
                with st.popover(f"{icon}  {title}", width="stretch"):
                    st.caption("Pick a question")
                    for j, q in enumerate(questions):
                        if st.button(q, key=f"sq-{i}-{j}", width="stretch"):
                            st.session_state.queued = q
                            st.rerun()


def _record_feedback(idx: int) -> None:
    ss = st.session_state
    value = ss.get(f"fb-{ss.chat_id}-{idx}")
    msg = ss.messages[idx]
    question = next((m["content"] for m in reversed(ss.messages[:idx]) if m["role"] == "user"), "")
    if value is None:
        return
    msg.setdefault("meta", {})["rating"] = value
    log_feedback(ss.chat_id, question, msg["content"], "up" if value == 1 else "down")
    persist()
    st.toast("Thanks for the feedback!" if value == 1 else "Thanks, we'll use this to improve JARVIS.", icon="🏁")


def action_row(body: str, key: str, feedback_key: str | None = None, default=None, on_change=None, args=(),
               can_regen: bool = False):
    """copy · regenerate · 👍 👎 — returns the feedback value (for the unrated draft)."""
    cols = st.columns([1.4, .7, 1.6, 8], gap=None, vertical_alignment="center")
    with cols[0]:
        copy_button(body, key)
    with cols[1]:
        if can_regen and st.button("", key=f"regen-{key}", icon=":material/refresh:", type="tertiary",
                                   help="Regenerate response"):
            regenerate()
            st.rerun()
    with cols[2]:
        if feedback_key:
            if on_change:
                st.feedback("thumbs", key=feedback_key, default=default, on_change=on_change, args=args)
                return None
            return st.feedback("thumbs", key=feedback_key)
    return None


def render_messages() -> None:
    ss = st.session_state
    show_sources = ss.prefs["show_sources"]
    last_bot = max((i for i, m in enumerate(ss.messages) if m["role"] == "assistant"), default=-1)
    for idx, m in enumerate(ss.messages):
        if m["role"] == "user":
            with st.chat_message("user"):
                marker("user")
                st.markdown(m["content"])
            continue
        with st.chat_message("assistant", avatar=BOT_AVATAR):
            marker("bot")
            meta = m.get("meta") or {}
            body = render_body(m["content"], meta.get("sources"), show_sources)
            action_row(body, f"{ss.chat_id}-{idx}", feedback_key=f"fb-{ss.chat_id}-{idx}",
                       default=meta.get("rating"), on_change=_record_feedback, args=(idx,),
                       can_regen=idx == last_bot and not ss.pending)


def render_pending() -> None:
    ss = st.session_state
    pending = ss.pending
    payload = pending["interrupt"]
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        marker("bot")
        if payload["type"] == "clarification":
            st.markdown(f'<div class="ask-card">{payload["question"]}</div>', unsafe_allow_html=True)
            st.caption("Reply below and I'll search with that.")
            return
        docs = pending["state"].get("context_docs", [])
        body = render_body(payload["draft"], docs, ss.prefs["show_sources"])
        key = f"{pending['thread_id']}-{payload['round']}"
        rating = action_row(body, key, feedback_key=f"rate-{key}", can_regen=True)
        if rating == 1:
            log_feedback(ss.chat_id, pending["question"], payload["draft"], "up")
            resume({"action": "approve"}, "user liked the answer (👍)")
        elif rating == 0:
            with st.form(f"why-{key}", border=False):
                reason = st.text_input("What was wrong?", placeholder="Optional, e.g. “it missed some teams”",
                                       label_visibility="collapsed")
                c1, c2, _ = st.columns([1.3, 1, 4])
                again = c1.form_submit_button("Try again", type="primary", icon=":material/refresh:")
                keep = c2.form_submit_button("Keep it")
            if again:
                fb = reason.strip() or "The user disliked this answer. Make it more accurate and complete."
                log_feedback(ss.chat_id, pending["question"], payload["draft"], "down", reason.strip())
                resume({"action": "reject", "feedback": fb}, f"user disliked the answer (👎): “{fb}”")
            elif keep:
                log_feedback(ss.chat_id, pending["question"], payload["draft"], "down", reason.strip())
                resume({"action": "approve"}, "user kept the answer after 👎")


def render_error() -> None:
    err = st.session_state.error
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        marker("bot")
        st.markdown('<div class="err-card"><b>Something went wrong while answering.</b><br>'
                    "It may be a network problem or the AI service is busy. Please try again.</div>",
                    unsafe_allow_html=True)
        if st.button("Try again", icon=":material/refresh:", key="retry"):
            st.session_state.error = None
            if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                st.session_state.messages.pop()  # ask() adds it again
            st.session_state.queued = err["question"]
            st.rerun()


# --------------------------------------------------------------------------- main
def main() -> None:
    init_state()
    ss = st.session_state
    dev_view = ss.view == "dev" and ss.prefs["developer_mode"]
    intro_view = ss.view == "intro"
    if sync_native_theme(ss.prefs["theme"]):
        st.rerun()  # the browser picks up Streamlit's theme at the start of a run
    inject_css(ss.prefs["theme"], wide=dev_view or intro_view)
    if intro_view:
        from ui.landing import render_landing

        def go_chat():
            ss.view = "chat"
            st.rerun()

        def go_ask(question):
            start_new_chat()
            ss.queued = question
            st.rerun()

        render_landing(go_chat, go_ask)
        return
    sidebar()

    if dev_view:
        from ui.dev import render_dashboard

        render_dashboard(ss.messages, ss.pending, graph_edges(), ss.last_path, ss.prefs["theme"])
        return

    get_graph()  # load models before the first question (cached)
    if not ss.messages and not ss.pending and not ss.error and not ss.queued:
        render_welcome()
    render_messages()
    if ss.pending:
        render_pending()
    if ss.error:
        render_error()

    if ss.regen:
        question, ss.regen = ss.regen, False
        if isinstance(question, str):
            ask(question, show_user=False, clarify=False)

    pending = ss.pending
    clarifying = bool(pending and pending["interrupt"]["type"] == "clarification")
    text = st.chat_input("Reply to JARVIS..." if clarifying else "Ask JARVIS anything about Formula 1...")
    from_card = False
    if not text and ss.queued:
        text, ss.queued, from_card = ss.queued, None, True
    if not text:
        return
    if clarifying and not from_card:
        resume({"clarification": text}, f"clarification = “{text}”", user_text=text)
        return
    if pending and not clarifying:  # a new question while an answer is unrated counts as 👍
        ss.pending = pending  # keep for resume()
        resume({"action": "approve"}, "auto-approved: user asked a new question", rerun=False, quiet=True)
    elif pending:
        ss.pending = None
        persist()
    ask(text)


main()
