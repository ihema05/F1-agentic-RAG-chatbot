"""Load the downloaded F1 corpus into LangChain Documents.

Two kinds of source, both described by a manifest written by the download scripts:
  data/corpus/fia/manifest.json        FIA regulation PDFs (one per section A-E)
  data/corpus/wikipedia/manifest.json  Wikipedia article HTML

Every Document carries the metadata needed later for routing and citations:
  collection   which of the 4 data sources it belongs to (one Document per collection
               if an article is listed under several)
  doc_id       stable id, "fia/B" or "wiki/Lando_Norris" (used in chunk ids / eval labels)
  doc_type     "fia" | "wikipedia"
  source       human-readable citation label
  url          PDF or article URL
  issue, issue_date        (FIA)  e.g. 9, "2026-10-01"
  downloaded               date the file was downloaded (the "as of" date for Wikipedia)
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document

from src.config import settings
from src.ingestion.sources import wikipedia_config

FIA_DIR = "fia"
WIKI_DIR = "wikipedia"
CHARS_PER_PAGE = 3000  # rough size of one printed page, used to report the corpus size


def _manifest(folder: str) -> list[dict]:
    path = settings.corpus_dir / folder / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def fia_label(entry: dict) -> str:
    return f"FIA {entry['season']} F1 Regulations – Section {entry['section']} ({entry['section_name']})"


def load_fia_documents() -> list[Document]:
    from src.ingestion.fia_pdf import extract_pages, pdf_to_markdown

    documents = []
    for entry in _manifest(FIA_DIR):
        path = settings.corpus_dir / FIA_DIR / entry["file"]
        heading = f"Section {entry['section']} – {entry['section_name']}"
        markdown, anchor_pages = pdf_to_markdown(extract_pages(path), entry["section"], heading)
        documents.append(
            Document(
                page_content=markdown,
                metadata={
                    "doc_id": entry["doc_id"],
                    "doc_type": "fia",
                    "collection": entry.get("collection", "fia_rules"),
                    "source": fia_label(entry),
                    "title": heading,
                    "url": entry.get("url", ""),
                    "section_letter": entry["section"],
                    "issue": int(entry["issue"]),
                    "issue_date": entry["issue_date"],
                    "downloaded": entry.get("downloaded", ""),
                    "pdf_pages": int(entry.get("pages", 0)),
                    # str, not dict: Chroma metadata must be scalar. Popped by the chunker.
                    "anchor_pages": json.dumps(anchor_pages),
                },
            )
        )
    return documents


def load_wikipedia_documents() -> list[Document]:
    from src.ingestion.wiki_html import html_to_markdown

    cfg = wikipedia_config()
    documents = []
    for entry in _manifest(WIKI_DIR):
        path = settings.corpus_dir / WIKI_DIR / "html" / entry["file"]
        if not path.exists():
            continue
        title = entry.get("resolved_title") or entry["title"]
        markdown = html_to_markdown(
            path.read_text(encoding="utf-8"), title, cfg["skip_sections"], entry.get("max_chars") or cfg["max_chars"]
        )
        for collection in entry["collections"]:
            documents.append(
                Document(
                    page_content=markdown,
                    metadata={
                        "doc_id": entry["doc_id"],
                        "doc_type": "wikipedia",
                        "collection": collection,
                        "source": f"Wikipedia: {title}",
                        "title": title,
                        "url": entry["url"],
                        "revid": int(entry.get("revid") or 0),
                        "downloaded": entry.get("downloaded", ""),
                    },
                )
            )
    return documents


def load_documents() -> list[Document]:
    documents = load_fia_documents() + load_wikipedia_documents()
    if not documents:
        raise FileNotFoundError(
            f"No corpus found in {settings.corpus_dir}. Run: python -m scripts.download_corpus"
        )
    return documents


def url_for(metadata: dict, anchor: str = "", page: int | None = None) -> str:
    """Link to the exact place: Wikipedia section anchor, or PDF page (#page=N)."""
    base = metadata.get("url", "")
    if not base:
        return ""
    if metadata.get("doc_type") == "fia":
        return f"{base}#page={page}" if page else base
    return f"{base}#{anchor}" if anchor else base


def corpus_report(documents: list[Document]) -> dict:
    """Size of the corpus in (estimated) pages, counting each source document once."""
    unique = {d.metadata["doc_id"]: d for d in documents}
    fia_pages = sum(d.metadata.get("pdf_pages", 0) or len(d.page_content) // CHARS_PER_PAGE
                    for d in unique.values() if d.metadata["doc_type"] == "fia")
    wiki_chars = sum(len(d.page_content) for d in unique.values() if d.metadata["doc_type"] == "wikipedia")
    wiki_pages = round(wiki_chars / CHARS_PER_PAGE)
    return {
        "fia_documents": sum(1 for d in unique.values() if d.metadata["doc_type"] == "fia"),
        "fia_pages": fia_pages,
        "wikipedia_articles": sum(1 for d in unique.values() if d.metadata["doc_type"] == "wikipedia"),
        "wikipedia_pages_estimate": wiki_pages,
        "total_pages_estimate": fia_pages + wiki_pages,
        "fia_issues": {d.metadata["section_letter"]: f"Iss {d.metadata['issue']:02d} ({d.metadata['issue_date']})"
                       for d in unique.values() if d.metadata["doc_type"] == "fia"},
        "wikipedia_downloaded": sorted({d.metadata.get("downloaded", "") for d in unique.values()
                                        if d.metadata["doc_type"] == "wikipedia"}),
    }
