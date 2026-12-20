"""Keyword (BM25) search over each collection, used next to dense search (hybrid retrieval).

Dense embeddings miss exact tokens: a year ("1988"), a car number, an article number
("B6.4") or a word the question shares with the regulations ("points", "parc ferme").
BM25 catches those. The index is built in memory from the chunks already stored in Chroma
(no extra files, no extra dependency) the first time a collection is searched.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
STOPWORDS = set("""a an and are as at be by can did do does for from had has have how i in is it its
me my of on or that the their them they this to was were what when where which who whom why will with
you your about into than then there these those also any all much many""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, ids: list[str], texts: list[str], metadatas: list[dict], k1: float = 1.5, b: float = 0.75):
        self.ids, self.texts, self.metadatas = ids, texts, metadatas
        self.k1, self.b = k1, b
        self.tf: list[Counter] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        lengths = []
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self.tf.append(counts)
            lengths.append(sum(counts.values()))
            for term in counts:
                self.postings[term].append(i)
        self.lengths = lengths
        self.avg_len = (sum(lengths) / len(lengths)) if lengths else 1.0
        n = len(texts)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in self.postings[term]:
                tf = self.tf[i][term]
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]


@lru_cache(maxsize=8)
def get_bm25(collection: str) -> BM25Index:
    from src.ingestion.vectorstore import get_vectorstore

    got = get_vectorstore(collection).get(include=["documents", "metadatas"])
    return BM25Index(got.get("ids", []), got.get("documents", []), got.get("metadatas", []))
