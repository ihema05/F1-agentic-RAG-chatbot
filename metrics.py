"""Retrieval metrics from lecture slide 19.

Gold labels are *source sections* ("<doc_id>#<anchor>", e.g. "fia/B#b6-4" or
"wiki/Lando_Norris#Formula_One_career"), not chunk ids, so the
labels stay valid when CHUNK_SIZE/CHUNK_OVERLAP change (you can tune chunking with
Recall@k as the lecture suggests). A retrieved chunk counts as relevant if its
section is in the gold set.

retrieved: list of section keys, one per retrieved chunk, in rank order (may repeat).
relevant:  set of gold section keys.
"""
from __future__ import annotations


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Of all relevant sections, how many appear in the top k."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Of the top k retrieved items, how many are relevant."""
    if k <= 0:
        return 0.0
    return sum(1 for item in retrieved[:k] if item in relevant) / k


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant item (0 if none). Averaged over questions = MRR."""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
    return round(ordered[index], 3)
