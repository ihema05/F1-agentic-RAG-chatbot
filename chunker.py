"""Chunking: document-structure split (Markdown headings) + recursive character split
with overlap inside each section (lecture slide 13: "document structure" and
"recursive character" strategies).

Both sources are converted to Markdown first (FIA: one heading per article,
Wikipedia: one heading per article section), so the same chunker handles both.

Every chunk gets:
  * a breadcrumb prefix "Document > Heading > Subheading" so it is self-explanatory,
  * ``section_key`` = "<doc_id>#<anchor>" used for gold labels in evaluation,
  * ``article`` (FIA only), e.g. "B6.4", and ``page`` where that article starts,
  * a URL to the exact place (Wikipedia section anchor, or PDF "#page=N"),
  * a deterministic ``chunk_id``.
"""
from __future__ import annotations

import json
import re

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from src.config import settings
from src.ingestion.loader import url_for

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]
_ANCHOR = re.compile(r"\s*\{\s*#([^}\s]+)\s*\}\s*$")
_ARTICLE = re.compile(r"^([A-F]\d{1,2}(?:\.\d{1,3})*)\b")


def _split_anchor(heading: str) -> tuple[str, str]:
    """'Formula One career { #Formula_One_career }' -> ('Formula One career', 'Formula_One_career')."""
    match = _ANCHOR.search(heading)
    if not match:
        return heading.strip(), ""
    return heading[: match.start()].strip(), match.group(1)


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap

    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS, strip_headers=True)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )

    chunks: list[Document] = []
    for doc in documents:
        metadata = dict(doc.metadata)
        anchor_pages = json.loads(metadata.pop("anchor_pages", "{}") or "{}")
        sections = header_splitter.split_text(doc.page_content)
        per_key_counter: dict[str, int] = {}
        for section in sections:
            names, anchor = [], ""
            for level in ("h1", "h2", "h3"):
                if level in section.metadata:
                    name, level_anchor = _split_anchor(section.metadata[level])
                    names.append(name)
                    anchor = level_anchor or anchor
            breadcrumb = " > ".join(names) if names else metadata["title"]
            doc_id = metadata["doc_id"]
            section_key = f"{doc_id}#{anchor}" if anchor else doc_id
            heading = names[-1] if names else metadata["title"]
            extra: dict = {}
            if metadata.get("doc_type") == "fia":
                article = _ARTICLE.match(heading)
                extra["article"] = article.group(1) if article else ""
                extra["page"] = int(anchor_pages.get(anchor, 0))

            for piece in text_splitter.split_text(section.page_content):
                if len(piece.strip()) < 40:  # drop near-empty fragments
                    continue
                index = per_key_counter.get(section_key, 0)
                per_key_counter[section_key] = index + 1
                chunks.append(
                    Document(
                        page_content=f"[{breadcrumb}]\n{piece.strip()}",
                        metadata={
                            **metadata,
                            **extra,
                            "heading": heading,
                            "breadcrumb": breadcrumb,
                            "section_key": section_key,
                            "url": url_for(metadata, anchor, extra.get("page")),
                            "chunk_id": f"{section_key}::{index}",
                        },
                    )
                )
    return chunks
