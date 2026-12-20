"""Unit tests for pure functions (no models, no network)."""
from __future__ import annotations

import pytest

from eval.metrics import mrr, precision_at_k, recall_at_k
from scripts.download_fia import parse_fia_title, parse_listing, pick_latest
from src.citations import apply_as_of, cite_label, format_sources, is_time_sensitive, split_sources
from src.config import COLLECTIONS
from src.graph.nodes.evaluator import check_answer
from src.graph.nodes.generate import order_for_long_context
from src.ingestion.chunker import _split_anchor
from src.ingestion.loader import url_for
from src.ingestion.sources import wikipedia_articles
from src.llm import parse_json
from src.prompts.generation import IDK_ANSWER


# ---------------------------------------------------------------- lecture metrics / ordering
def test_lecture_slide_19_example():
    # relevant = {c4, c9}; retrieved = [c2, c4, c7, c1, c9]
    retrieved, relevant = ["c2", "c4", "c7", "c1", "c9"], {"c4", "c9"}
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert recall_at_k(retrieved, relevant, 5) == 1.0
    assert precision_at_k(retrieved, relevant, 5) == 0.4
    assert mrr(retrieved, relevant) == 0.5


def test_lost_in_the_middle_order():
    docs = [{"relevance": s, "id": i} for i, s in enumerate([0.9, 0.8, 0.7, 0.6, 0.5], start=1)]
    assert [d["id"] for d in order_for_long_context(docs)] == [1, 3, 5, 4, 2]


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json("nothing")


# ---------------------------------------------------------------- answer check + citations
FIA_DOC = {"doc_type": "fia", "source": "FIA 2026 F1 Regulations – Section B (Sporting)", "article": "B7",
           "issue": 9, "issue_date": "2026-10-01", "page": 31, "heading": "B7 POINTS"}
WIKI_DOC = {"doc_type": "wikipedia", "title": "Lando Norris", "heading": "Formula One career",
            "downloaded": "2026-12-19"}


def test_check_answer_rules():
    assert check_answer("Use X [1] and Y [2].", 2)["ok"]
    assert check_answer("No citation here.", 2)["problems"] == ["no citations"]
    assert check_answer("Bad [5].", 2)["invalid"] == [5]
    assert check_answer(IDK_ANSWER, 3)["abstained"]


def test_sources_footer_does_not_count_as_a_citation():
    answer = "No citation in the body." + format_sources([FIA_DOC], [])
    assert "[1]" in answer
    assert check_answer(answer, 1)["problems"] == ["no citations"]


def test_cite_labels():
    assert cite_label(FIA_DOC) == "FIA 2026 F1 Regulations – Section B (Sporting), Article B7 – Iss 09 (2026-10-01), p. 31"
    assert cite_label(WIKI_DOC) == "Wikipedia – “Lando Norris” § Formula One career (as of 2026-12-19)"
    body, footer = split_sources("Answer [2]." + format_sources([FIA_DOC, WIKI_DOC], [2]))
    assert body == "Answer [2]." and footer.startswith("[2] Wikipedia")


def test_as_of_only_for_changing_wikipedia_facts():
    assert is_time_sensitive("Who is the current champion?")
    assert is_time_sensitive("Which driver has the most wins?")
    assert not is_time_sensitive("What does DRS stand for?")
    body, added = apply_as_of("Norris drives for McLaren [1].", "Who drives for McLaren now?", [WIKI_DOC], [1])
    assert added and body.startswith("As of 2026-12-19")
    assert not apply_as_of("As of 2026-12-19, X [1].", "current grid?", [WIKI_DOC], [1])[1]  # model did it
    assert not apply_as_of("25 points [1].", "How many points now?", [FIA_DOC], [1])[1]  # FIA: issue in footer


# ---------------------------------------------------------------- anchors / URLs
def test_anchor_and_url():
    assert _split_anchor("Formula One career { #Formula_One_career }") == ("Formula One career", "Formula_One_career")
    assert _split_anchor("B6.4 Free practice { #b6-4 }") == ("B6.4 Free practice", "b6-4")
    wiki = {"doc_type": "wikipedia", "url": "https://en.wikipedia.org/wiki/Lando_Norris"}
    assert url_for(wiki, "Career") == "https://en.wikipedia.org/wiki/Lando_Norris#Career"
    fia = {"doc_type": "fia", "url": "https://www.fia.com/b.pdf"}
    assert url_for(fia, "b6-4", page=12) == "https://www.fia.com/b.pdf#page=12"


# ---------------------------------------------------------------- FIA listing parsing
REAL_TITLES = [
    ("FIA 2026 F1 Regulations - Section A [General Provisions] - Iss 03 - 2026-06-25", "A", 3, "2026-06-25"),
    ("FIA 2026 F1 Regulations - Section B [Sporting] - Iss03 - 2025-07-31", "B", 3, "2025-07-31"),
    ("FIA 2026 F1 Regulations - Section B [Sporting] – Iss01- 2024-10-17", "B", 1, "2024-10-17"),
    ("FIA 2026 F1 Regulations - Section D [Financial Regulations - F1 Teams] Iss 04 - 2025-12-10", "D", 4, "2025-12-10"),
    ("FIA 2026 F1 Regulations - Section E [Financial – PU Manufacturers] - Iss 07 - 2026-10-19", "E", 7, "2026-10-19"),
    ("fia_2026_f1_regulations_-_section_b_sporting_-_iss_08_-_2026-08-05_7.pdf", "B", 8, "2026-08-05"),
    ("fia_2026_formula_1_regulations_-_section_c_technical_-_iss10_-_2024-12-11.pdf", "C", 10, "2024-12-11"),
    ("fia_2026_f1_regulations_-_section_d_financial_-f1_teams_-_iss01_-_2024-10-17.pdf", "D", 1, "2024-10-17"),
    ("https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_d_financial_regulations_-_f1_teams_iss_04_-_2025-12-10_0.pdf",
     "D", 4, "2025-12-10"),
]


@pytest.mark.parametrize("text,section,issue,issue_date", REAL_TITLES)
def test_parse_fia_titles_and_file_names(text, section, issue, issue_date):
    info = parse_fia_title(text)
    assert info and info["season"] == 2026
    assert (info["section"], info["issue"], info["issue_date"]) == (section, issue, issue_date)


def test_listing_picks_latest_issue_of_requested_season():
    html = """<ul>
      <li><a href="/system/files/documents/fia_2027_f1_regulations_-_section_b_sporting_-_iss_02_-_2026-12-10.pdf">
          FIA 2027 F1 Regulations - Section B [Sporting] - Iss 02 - 2026-12-10</a></li>
      <li><a href="/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_09_-_2026-10-01.pdf">
          FIA 2026 F1 Regulations - Section B [Sporting] - Iss 09 - 2026-10-01</a></li>
      <li><a href="/system/files/documents/fia_2026_f1_regulations_-_section_b_sporting_-_iss_08_-_2026-08-05_7.pdf">
          FIA 2026 F1 Regulations - Section B [Sporting] - Iss 08 - 2026-08-05</a></li>
      <li><a href="/sites/default/files/fia_2026_f1_regulations_-_section_c_technical_-_iss11_-_2025-02-26.pdf">
          FIA 2026 F1 Regulations - Section C [Technical] - Iss11 - 2025-02-26</a></li>
      <li><a href="/system/files/documents/fia_2026_f1_regulations_-_section_c_technical_-_iss_21_-_2026-10-19.pdf">
          FIA 2026 F1 Regulations - Section C [Technical] - Iss 21 - 2026-10-19</a></li>
      <li><a href="/news/something">Not a PDF</a></li></ul>"""
    entries = parse_listing(html, "https://www.fia.com/regulation/category/110")
    assert len(entries) == 5
    best = pick_latest(entries, 2026, ["A", "B", "C"])
    assert best["B"]["issue"] == 9 and best["B"]["url"].startswith("https://www.fia.com/system/files/")
    assert best["C"]["issue"] == 21 and best["C"]["issue_date"] == "2026-10-19"
    assert "A" not in best  # not on this page


# ---------------------------------------------------------------- sources.yaml
def test_sources_config_is_valid():
    articles = {a.title: a for a in wikipedia_articles()}
    assert "2026 Formula One World Championship" in articles  # {season} filled in
    assert set(articles["2026 Formula One World Championship"].collections) == {"history", "teams_drivers"}
    assert all(set(a.collections) <= set(COLLECTIONS) for a in articles.values())
    for required in ["Formula One", "History of Formula One", "Formula One car", "Formula One engines",
                     "Formula One regulations", "List of Formula One World Drivers' Champions",
                     "List of Formula One World Constructors' Champions", "List of Formula One circuits",
                     "List of Formula One driver records"]:
        assert required in articles
    assert len(articles) >= 40  # + 11 teams and 22 drivers


# ---------------------------------------------------------------- hybrid search + widening
def test_bm25_finds_exact_year():
    from src.retrieval.bm25 import BM25Index

    texts = ["Season: 1987; Driver: Nelson Piquet", "Season: 1988; Driver: Ayrton Senna", "Power unit and MGU-K"]
    index = BM25Index(["a", "b", "c"], texts, [{}, {}, {}])
    assert index.search("Who won the 1988 championship?", 1)[0][0] == 1


def test_merge_overlap_removes_shared_text():
    from src.retrieval.retriever import _merge_overlap

    a = "Points: 1st 25, 2nd 18, 3rd 15, 4th 12, 5th 10"
    b = "2nd 18, 3rd 15, 4th 12, 5th 10, 6th 8, 7th 6"
    assert _merge_overlap(a, b) == "Points: 1st 25, 2nd 18, 3rd 15, 4th 12, 5th 10, 6th 8, 7th 6"


# ---------------------------------------------------------------- chat history
def test_chat_history_roundtrip(tmp_path, monkeypatch):
    from datetime import datetime

    import ui.history as h

    monkeypatch.setattr(h, "CHATS_DIR", tmp_path)
    h.save_chat("c1", [], None)  # empty chats are not stored
    assert h.list_chats() == []
    msgs = [{"role": "user", "content": "How many teams are in F1?"}, {"role": "assistant", "content": "11 [1]."}]
    h.save_chat("c1", msgs, None)
    h.save_chat("c2", [{"role": "user", "content": "Is that legal?"}], {"question": "Is that legal?", "thread_id": "t"})
    chats = h.list_chats()
    assert [c["title"] for c in chats] == ["Is that legal?", "How many teams are in F1?"]
    assert chats[0]["paused"] and not chats[1]["paused"]
    assert h.load_chat("c1")["messages"] == msgs
    h.delete_chat("c1")
    assert [c["id"] for c in h.list_chats()] == ["c2"]
    now = datetime(2026, 12, 19, 18, 0)
    assert h.group_label("2026-12-19T09:00:00", now) == "Today"
    assert h.group_label("2026-12-18T23:00:00", now) == "Yesterday"
    assert h.group_label("2026-12-14T10:00:00", now) == "Previous 7 days"
    assert h.group_label("2026-10-01T10:00:00", now) == "Older"


# ---------------------------------------------------------------- UI settings & telemetry
def test_prefs_roundtrip_and_clarification_switch(tmp_path, monkeypatch):
    import src.config as config
    import ui.prefs as prefs

    monkeypatch.setattr(prefs, "PREFS_FILE", tmp_path / "ui_settings.json")
    monkeypatch.setattr(config, "settings", config.settings)
    assert prefs.load_prefs() == prefs.DEFAULTS                       # no file yet -> defaults
    prefs.save_prefs({**prefs.DEFAULTS, "theme": "light", "clarify": False, "unknown": 1})
    loaded = prefs.load_prefs()
    assert loaded["theme"] == "light" and "unknown" not in loaded
    assert config.settings.enable_clarification is False               # applied to the backend
    prefs.apply_prefs({**loaded, "clarify": True})
    assert config.settings.enable_clarification is True


def test_telemetry_masks_secrets_and_reads_newest_first(tmp_path, monkeypatch):
    import ui.telemetry as t

    monkeypatch.setattr(t, "LOG_DIR", tmp_path)
    try:
        raise RuntimeError("401 invalid key gsk_ABCDEFGHIJKLMNOPQRST for request")
    except RuntimeError as exc:
        t.log_error("ask", exc, "q1")
    t.log_feedback("c1", "q2", "answer", "down", "missed teams")
    t.log_feedback("c1", "q3", "answer", "up")
    raw = (tmp_path / "errors.jsonl").read_text(encoding="utf-8")
    assert "gsk_ABCDEFGH" not in raw and "gsk_****" in raw
    fb = t.read_log("feedback.jsonl")
    assert [r["question"] for r in fb] == ["q3", "q2"] and fb[1]["reason"] == "missed teams"
    assert t.read_log("missing.jsonl") == []


def test_track_usage_collects_tokens_per_model():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    from ui.telemetry import track_usage

    msg = AIMessage(content="hi", usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                    response_metadata={"model_name": "openai/gpt-oss-120b"})
    llm = GenericFakeChatModel(messages=iter([msg, msg]))
    with track_usage() as usage:
        llm.invoke("a")
        llm.invoke("b")
    assert usage == {"openai/gpt-oss-120b": {"input_tokens": 20, "output_tokens": 4, "total_tokens": 24}}
