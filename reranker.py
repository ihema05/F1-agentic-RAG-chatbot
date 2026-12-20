"""Cross-encoder re-ranker (lecture slide 16/17: retrieve broadly, re-score jointly, keep the best).

ms-marco cross-encoders output raw logits; we map them to 0-1 with a sigmoid so a
single, interpretable RELEVANCE_THRESHOLD can be used by the evaluator node.
"""
from __future__ import annotations

import math
from functools import lru_cache

from src.config import settings


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.reranker_model, device="cpu")


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def relevance_scores(query: str, passages: list[str]) -> list[float]:
    """Probability-like relevance of each passage to the query (0-1)."""
    if not passages:
        return []
    logits = _cross_encoder().predict([(query, p) for p in passages], show_progress_bar=False)
    return [sigmoid(float(v)) for v in logits]
