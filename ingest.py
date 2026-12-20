"""Ingestion CLI: load FIA PDFs + Wikipedia articles -> chunk -> embed -> 4 Chroma collections.

Usage:
    python -m src.ingestion.ingest              # build the index
    python -m src.ingestion.ingest --stats      # only print corpus / chunk statistics
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from src.config import settings
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import corpus_report, load_documents

MAX_PAGES = 1000  # course guideline for the corpus size


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the JARVIS F1 vector store")
    parser.add_argument("--stats", action="store_true", help="print statistics without embedding")
    args = parser.parse_args()

    t0 = time.perf_counter()
    documents = load_documents()
    chunks = chunk_documents(documents)
    lengths = sorted(len(c.page_content) for c in chunks)
    stats = {
        "corpus": corpus_report(documents),
        "documents": len(documents),
        "chunks": len(chunks),
        "chunks_per_collection": dict(Counter(c.metadata["collection"] for c in chunks)),
        "chunk_chars_median": lengths[len(lengths) // 2],
        "chunk_chars_max": lengths[-1],
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": f"{settings.embedding_provider}:{settings.embedding_model}",
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if stats["corpus"]["total_pages_estimate"] > MAX_PAGES:
        print(f"WARNING: corpus is about {stats['corpus']['total_pages_estimate']} pages (> {MAX_PAGES}). "
              "Lower max_chars or remove articles in config/sources.yaml.")
    if args.stats:
        return

    from src.ingestion.vectorstore import build_vectorstore  # heavy import, only when needed

    print(f"Embedding {len(chunks)} chunks with {settings.embedding_provider}:{settings.embedding_model} (CPU) ...")
    build_vectorstore(chunks)
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    (settings.chroma_dir / "ingest_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done in {stats['seconds']} s. Index saved to {settings.chroma_dir}")


if __name__ == "__main__":
    main()
