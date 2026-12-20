"""Citation labels, the "Sources" footer and the "as of <date>" rule.

The LLM cites passages as [1], [2] ... . Everything that must be exact (which FIA
section/article and issue, which Wikipedia article and when it was downloaded) is
added by code, not by the 3B model, so it is always present and always correct:

  answer body (LLM)  +  "Sources:" footer (code)

For questions about things that change (standings, current drivers, records ...)
the answer must say "as of <download date>". The prompt asks the model to do it;
if it forgets, ``apply_as_of`` adds it.
"""
from __future__ import annotations

import re

SOURCES_MARKER = "\n\n---\nSources:\n"

_TIME_SENSITIVE = re.compile(
    r"\b(current(ly)?|now|today|this (year|season)|latest|reigning|defending|lead(s|ing)?|standings?|"
    r"so far|still|at the moment|who drives|drives for|driving for|drivers|team-?mates?|team principal|team boss|line-?up|grid|"
    r"record|most|fastest|youngest|oldest|how many (wins|titles|championships|poles|podiums|races|points)|"
    r"20[2-9]\d)\b",
    re.IGNORECASE,
)


def is_time_sensitive(question: str) -> bool:
    return bool(_TIME_SENSITIVE.search(question or ""))


def _issue(doc: dict) -> str:
    issue = doc.get("issue")
    try:
        issue = f"{int(issue):02d}"
    except (TypeError, ValueError):
        issue = str(issue or "?")
    return f"Iss {issue} ({doc.get('issue_date', '?')})"


def context_header(doc: dict) -> str:
    """Short header shown to the LLM above each numbered passage."""
    if doc.get("doc_type") == "fia":
        article = f", Art. {doc['article']}" if doc.get("article") else ""
        return f"{doc.get('source', 'FIA regulations')}{article}, {_issue(doc)}"
    heading = doc.get("heading", "")
    title = doc.get("title", "")
    where = f"{title} > {heading}" if heading and heading != title else title
    return f"Wikipedia: {where}, as of {doc.get('downloaded', '?')}"


def cite_label(doc: dict) -> str:
    """Full citation used in the Sources footer, the reviewer view and the UI."""
    if doc.get("doc_type") == "fia":
        article = f", Article {doc['article']}" if doc.get("article") else f", {doc.get('heading', '')}"
        page = f", p. {doc['page']}" if doc.get("page") else ""
        return f"{doc.get('source', 'FIA regulations')}{article} – {_issue(doc)}{page}"
    heading = doc.get("heading", "")
    title = doc.get("title", "")
    section = f" § {heading}" if heading and heading != title else ""
    return f"Wikipedia – “{title}”{section} (as of {doc.get('downloaded', '?')})"


def format_sources(docs: list[dict], cited: list[int]) -> str:
    numbers = [n for n in cited if 1 <= n <= len(docs)] or list(range(1, len(docs) + 1))
    lines = [f"[{n}] {cite_label(docs[n - 1])}" for n in numbers]
    return SOURCES_MARKER + "\n".join(lines) if lines else ""


def split_sources(answer: str) -> tuple[str, str]:
    """(body, footer) - the footer is everything after SOURCES_MARKER."""
    if SOURCES_MARKER in answer:
        body, footer = answer.split(SOURCES_MARKER, 1)
        return body.strip(), footer.strip()
    return answer.strip(), ""


def as_of_date(docs: list[dict], cited: list[int]) -> str:
    used = [docs[n - 1] for n in cited if 1 <= n <= len(docs)] or docs
    dates = [d.get("downloaded", "") for d in used if d.get("doc_type") == "wikipedia" and d.get("downloaded")]
    return max(dates) if dates else ""


def apply_as_of(body: str, question: str, docs: list[dict], cited: list[int]) -> tuple[str, bool]:
    """Prefix "As of <date>" when a changeable fact comes from Wikipedia and the model
    did not date it itself. Returns (body, added)."""
    date = as_of_date(docs, cited)
    if not date or not is_time_sensitive(question) or "as of" in body.lower():
        return body, False
    if body.lstrip().startswith(("-", "*", "|", "1.", "#")):  # a list or table: put the date on its own line
        return f"As of {date}:\n\n{body}", True
    return f"As of {date}: {body}", True
