"""Central configuration, read from environment variables (.env).

Every tunable number in the system lives here so experiments only need a .env change.
Which documents are downloaded is configured separately in config/sources.yaml.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "true" if default else "false").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # ---- LLM -------------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))  # ollama | groq
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen2.5:3b"))
    # Smaller/faster model for routing, query rewriting and decomposition.
    fast_llm_model: str = field(default_factory=lambda: _env("FAST_LLM_MODEL", _env("LLM_MODEL", "qwen2.5:3b")))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    llm_num_ctx: int = field(default_factory=lambda: _env_int("LLM_NUM_CTX", 4096))
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.0))
    # Groq free tier: on "429 Too Many Requests" the client waits and retries this many times.
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 5))
    # LLM used as the judge in eval/ (defaults to the main model).
    judge_provider: str = field(default_factory=lambda: _env("JUDGE_PROVIDER", _env("LLM_PROVIDER", "ollama")))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", _env("LLM_MODEL", "qwen2.5:3b")))

    # ---- Embeddings / vector store ---------------------------------------
    # ollama: nomic-embed-text (137M params, 8k-token window, runs on CPU through Ollama).
    # huggingface: e.g. sentence-transformers/all-MiniLM-L6-v2 (only reads the first
    #              256 tokens of a chunk, so use CHUNK_SIZE <= 1000 with it).
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "ollama"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "nomic-embed-text"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    chroma_dir: Path = field(default_factory=lambda: PROJECT_ROOT / _env("CHROMA_DIR", "data/chroma"))
    # One Chroma collection per data source: <prefix><name>, e.g. jarvis_fia_rules.
    collection_prefix: str = field(default_factory=lambda: _env("COLLECTION_PREFIX", "jarvis_"))
    corpus_dir: Path = field(default_factory=lambda: PROJECT_ROOT / _env("CORPUS_DIR", "data/corpus"))
    sources_file: Path = field(default_factory=lambda: PROJECT_ROOT / _env("SOURCES_FILE", "config/sources.yaml"))

    # ---- Chunking (characters; ~4 chars per token) -------------------------
    # 1,800 chars ~ 450 tokens (target 400-800 tokens), 200 chars overlap ~ 11%.
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 1800))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 200))

    # ---- Retrieval --------------------------------------------------------
    fetch_k: int = field(default_factory=lambda: _env_int("FETCH_K", 20))  # dense candidates per query
    # Passages sent to the LLM. A cloud LLM (Groq) has a large context window, so it gets more
    # passages and each passage is widened to its whole section (the full table / FIA article).
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5 if _env("LLM_PROVIDER", "ollama") == "groq" else 4))
    # Max characters per passage after widening it to its section; 0 = no widening (small local LLM).
    context_chars: int = field(default_factory=lambda: _env_int(
        "CONTEXT_CHARS", 4500 if _env("LLM_PROVIDER", "ollama") == "groq" else 0))
    use_reranker: bool = field(default_factory=lambda: _env_bool("USE_RERANKER", True))
    # Total context budget (chars) across all passages: keeps each answer inside Groq's free
    # tokens-per-minute limit (~16,000 chars is about 4,000 tokens).
    context_total_chars: int = field(default_factory=lambda: _env_int("CONTEXT_TOTAL_CHARS", 16000))
    use_bm25: bool = field(default_factory=lambda: _env_bool("USE_BM25", True))  # hybrid keyword search

    # ---- Self-correction loop --------------------------------------------
    relevance_threshold: float = field(default_factory=lambda: _env_float("RELEVANCE_THRESHOLD", 0.5))
    min_relevant_docs: int = field(default_factory=lambda: _env_int("MIN_RELEVANT_DOCS", 1))
    max_retries: int = field(default_factory=lambda: _env_int("MAX_RETRIES", 2))

    # ---- Human in the loop -----------------------------------------------
    enable_clarification: bool = field(default_factory=lambda: _env_bool("ENABLE_CLARIFICATION", True))
    enable_review: bool = field(default_factory=lambda: _env_bool("ENABLE_REVIEW", True))
    max_review_rounds: int = field(default_factory=lambda: _env_int("MAX_REVIEW_ROUNDS", 2))
    checkpoint_db: Path = field(default_factory=lambda: PROJECT_ROOT / _env("CHECKPOINT_DB", "data/checkpoints.sqlite"))


# The four data sources (= Chroma collections) the router chooses between.
COLLECTIONS: tuple[str, ...] = ("fia_rules", "teams_drivers", "history", "cars_circuits")

settings = Settings()
