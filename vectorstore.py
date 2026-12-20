"""Embeddings + Chroma vector store (build and load).

One Chroma collection per data source (fia_rules, teams_drivers, history,
cars_circuits), all in the same persist directory. The router picks the collection;
"all" searches the four of them.

Each record stores the three parts from lecture slide 12: the vector (search),
the text (for the prompt) and metadata (filters + citations).
"""
from __future__ import annotations

import math
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import COLLECTIONS, settings


class PrefixedOllamaEmbeddings(Embeddings):
    """nomic-embed-text via Ollama. nomic was trained with task prefixes
    ("search_document: " / "search_query: "); using them improves retrieval.
    Vectors are L2-normalised so Chroma's L2 distance maps to cosine similarity."""

    def __init__(self, model: str, base_url: str):
        from langchain_ollama import OllamaEmbeddings

        self._inner = OllamaEmbeddings(model=model, base_url=base_url)
        self._prefix = "nomic" in model

    @staticmethod
    def _normalise(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts = [f"search_document: {t}" for t in texts] if self._prefix else texts
        return [self._normalise(v) for v in self._inner.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        text = f"search_query: {text}" if self._prefix else text
        return self._normalise(self._inner.embed_query(text))


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    if settings.embedding_provider.lower() == "ollama":
        return PrefixedOllamaEmbeddings(settings.embedding_model, settings.ollama_base_url)
    from langchain_huggingface import HuggingFaceEmbeddings

    # normalize -> dot product == cosine similarity
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def collection_name(collection: str) -> str:
    return f"{settings.collection_prefix}{collection}"


@lru_cache(maxsize=len(COLLECTIONS))
def get_vectorstore(collection: str) -> Chroma:
    if collection not in COLLECTIONS:
        raise ValueError(f"Unknown collection '{collection}'. Use one of {COLLECTIONS}.")
    if not settings.chroma_dir.exists():
        raise FileNotFoundError(
            f"Vector store not found at {settings.chroma_dir}. Run: python -m src.ingestion.ingest"
        )
    return Chroma(
        collection_name=collection_name(collection),
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def build_vectorstore(chunks: list[Document], batch_size: int = 64) -> dict[str, int]:
    """(Re)create every collection from scratch. Returns chunks per collection."""
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for collection in COLLECTIONS:
        items = [c for c in chunks if c.metadata["collection"] == collection]
        store = Chroma(
            collection_name=collection_name(collection),
            embedding_function=get_embeddings(),
            persist_directory=str(settings.chroma_dir),
        )
        store.reset_collection()  # deletes old records so re-ingesting is idempotent
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            store.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
            print(f"  [{collection}] embedded {min(start + batch_size, len(items))}/{len(items)} chunks", flush=True)
        counts[collection] = len(items)
    get_vectorstore.cache_clear()
    return counts
