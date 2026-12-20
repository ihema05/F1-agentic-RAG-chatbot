"""Read config/sources.yaml (which FIA sections and Wikipedia articles to use).

Shared by the download scripts and the loader, so both agree on titles and on
which collection(s) each document belongs to.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from src.config import COLLECTIONS, settings


@dataclass
class WikiArticle:
    title: str  # title as written in the config ("{season}" already filled in)
    collections: list[str] = field(default_factory=list)
    max_chars: int = 45000


@lru_cache(maxsize=4)
def load_sources(path: Path | None = None) -> dict:
    path = path or settings.sources_file
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    data.setdefault("season", 2026)
    data.setdefault("fia", {})
    data.setdefault("wikipedia", {})
    return data


def season(path: Path | None = None) -> int:
    return int(load_sources(path)["season"])


def fia_config(path: Path | None = None) -> dict:
    cfg = dict(load_sources(path)["fia"])
    cfg.setdefault("collection", "fia_rules")
    cfg.setdefault("sections", {})
    cfg["sections"] = {str(k).upper(): str(v) for k, v in cfg["sections"].items()}
    return cfg


def wikipedia_config(path: Path | None = None) -> dict:
    cfg = dict(load_sources(path)["wikipedia"])
    cfg.setdefault("api_url", "https://en.wikipedia.org/w/api.php")
    cfg.setdefault("user_agent", "JARVIS-F1-RAG/1.0 (course project)")
    cfg.setdefault("max_chars", 45000)
    cfg.setdefault("skip_sections", [])
    cfg.setdefault("articles", {})
    return cfg


def wikipedia_articles(path: Path | None = None) -> list[WikiArticle]:
    """One entry per unique title, with every collection it was listed under."""
    cfg = wikipedia_config(path)
    year = season(path)
    by_title: dict[str, WikiArticle] = {}
    for collection, entries in (cfg["articles"] or {}).items():
        if collection not in COLLECTIONS:
            raise ValueError(f"Unknown collection '{collection}' in sources.yaml. Use one of {COLLECTIONS}.")
        for entry in entries or []:
            if isinstance(entry, dict):
                title, max_chars = str(entry["title"]), int(entry.get("max_chars", cfg["max_chars"]))
            else:
                title, max_chars = str(entry), int(cfg["max_chars"])
            title = title.replace("{season}", str(year)).strip()
            article = by_title.setdefault(title, WikiArticle(title=title, max_chars=max_chars))
            article.max_chars = max(article.max_chars, max_chars)
            if collection not in article.collections:
                article.collections.append(collection)
    return list(by_title.values())
