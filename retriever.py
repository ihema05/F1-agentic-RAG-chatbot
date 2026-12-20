"""Hybrid two-stage retrieval: dense top-FETCH_K + keyword (BM25) top-FETCH_K from the Chroma
collection the router chose (or from all four), then cross-encoder re-ranking against the
user's question, then the best passages are widened to their whole section.

Returns plain dicts (JSON-serialisable) so they can live in the LangGraph state
and be saved by the SQLite checkpointer.
"""
from __future__ import annotations

from src.config import COLLECTIONS, settings
from src.ingestion.vectorstore import get_embeddings, get_vectorstore
from src.retrieval.reranker import relevance_scores

# Metadata copied from the vector store into each retrieved passage (for citations / UI).
_META_KEYS = ("doc_id", "doc_type", "collection", "source", "title", "section_key", "heading", "url",
              "article", "page", "issue", "issue_date", "downloaded")


def _to_dict(doc, distance: float, query: str) -> dict:
    item = {"chunk_id": doc.metadata["chunk_id"], "text": doc.page_content}
    for key in _META_KEYS:
        if key in doc.metadata:
            item[key] = doc.metadata[key]
    item["dense_distance"] = round(float(distance), 4)
    item["query"] = query
    return item


def _merge_overlap(a: str, b: str, max_overlap: int = 400) -> str:
    """Join two consecutive chunks, dropping the text they share (chunk overlap)."""
    for size in range(min(max_overlap, len(a), len(b)), 20, -1):
        if a.endswith(b[:size]):
            return a + b[size:]
    return a + "\n" + b


def _strip_breadcrumb(text: str) -> str:
    return text.split("\n", 1)[1] if text.startswith("[") and "\n" in text else text


def expand_to_section(docs: list[dict], max_chars: int) -> list[dict]:
    """Small-to-big retrieval: chunks are small so search and re-ranking are precise, but the
    LLM gets the surrounding section (whole table, whole FIA article), centred on the hit and
    capped at max_chars. Two hits from the same section become one passage."""
    if max_chars <= 0:
        return docs
    seen: set[tuple[str, str]] = set()
    out = []
    for doc in docs:
        key = (doc.get("collection", ""), doc.get("section_key", ""))
        if key in seen:
            continue
        seen.add(key)
        try:
            got = get_vectorstore(doc["collection"]).get(where={"section_key": doc["section_key"]})
        except Exception:  # noqa: BLE001 - widening is best-effort
            out.append(doc)
            continue
        pieces = sorted(
            zip(got.get("ids", []), got.get("documents", [])),
            key=lambda p: int(p[0].rsplit("::", 1)[-1]) if p[0].rsplit("::", 1)[-1].isdigit() else 0,
        )
        ids = [p[0] for p in pieces]
        if doc["chunk_id"] not in ids:
            out.append(doc)
            continue
        hit = ids.index(doc["chunk_id"])
        lo = hi = hit
        text = doc["text"]
        # grow the window around the hit, alternating after / before, until the cap
        while True:
            grew = False
            if hi + 1 < len(pieces):
                candidate = _merge_overlap(text, _strip_breadcrumb(pieces[hi + 1][1]))
                if len(candidate) <= max_chars:
                    text, hi, grew = candidate, hi + 1, True
            if lo - 1 >= 0:
                prev = pieces[lo - 1][1]
                candidate = _merge_overlap(prev, _strip_breadcrumb(text))
                if len(candidate) <= max_chars:
                    text, lo, grew = candidate, lo - 1, True
            if not grew:
                break
        out.append({**doc, "context": text, "context_chunks": hi - lo + 1})
    return out


def collections_for(source: str | None) -> list[str]:
    return [source] if source in COLLECTIONS else list(COLLECTIONS)


def dense_search(query: str, k: int, collection: str | None = None) -> list[dict]:
    """Stage 1: dense retrieval. collection=None or 'all' searches every collection
    (the query is embedded once) and keeps the k closest chunks overall."""
    targets = collections_for(collection)
    vector = get_embeddings().embed_query(query)
    per_collection = k if len(targets) == 1 else max(5, k // 2)
    docs: list[dict] = []
    for name in targets:
        store = get_vectorstore(name)
        for doc, distance in store.similarity_search_by_vector_with_relevance_scores(vector, k=per_collection):
            docs.append(_to_dict(doc, distance, query))
    docs.sort(key=lambda d: d["dense_distance"])
    unique: dict[str, dict] = {}
    for d in docs:  # an article indexed in two collections appears twice: keep it once
        unique.setdefault(d["chunk_id"], d)
    return list(unique.values())[:k]


def keyword_search(query: str, k: int, collection: str | None = None) -> list[dict]:
    """Stage 1b: BM25 keyword search (exact years, numbers, article ids, rule words)."""
    from types import SimpleNamespace

    from src.retrieval.bm25 import get_bm25

    hits = []
    for name in collections_for(collection):
        index = get_bm25(name)
        for i, score in index.search(query, k):
            doc = SimpleNamespace(page_content=index.texts[i], metadata=index.metadatas[i])
            item = _to_dict(doc, 2.0, query)  # no dense distance: worst value
            item["bm25"] = round(score, 3)
            hits.append(item)
    hits.sort(key=lambda d: d["bm25"], reverse=True)
    unique: dict[str, dict] = {}
    for d in hits:
        unique.setdefault(d["chunk_id"], d)
    return list(unique.values())[:k]


def retrieve(
    queries: list[str],
    rerank_query: str | list[str],
    section: str | None = None,
    fetch_k: int | None = None,
    top_k: int | None = None,
    use_reranker: bool | None = None,
    expand: bool = True,
) -> list[dict]:
    """Retrieve for one or more search queries, merge, de-duplicate and re-rank.

    section: the data source chosen by the router (a collection name or "all").
    rerank_query is what candidates are scored against: the user's question, plus
    optionally short rewritten queries. A chunk's relevance is its best score over
    them. (ms-marco cross-encoders score vague, conversational questions very low
    even for the right passage, so a rewrite in regulation/encyclopedia wording must
    also count.) Long HyDE passages are only used for searching, never for scoring.
    """
    rerank_queries = [rerank_query] if isinstance(rerank_query, str) else list(rerank_query)
    fetch_k = fetch_k or settings.fetch_k
    top_k = top_k or settings.top_k
    use_reranker = settings.use_reranker if use_reranker is None else use_reranker

    merged: dict[str, dict] = {}
    for q in queries:
        found = [dense_search(q, fetch_k, section)]
        if settings.use_bm25 and len(q.split()) <= 40:  # not for long HyDE passages
            found.append(keyword_search(q, fetch_k, section))
        for results in found:
            for rank, doc in enumerate(results):
                current = merged.get(doc["chunk_id"])
                if current is None or rank < current["dense_rank"]:
                    doc["dense_rank"] = rank
                    merged[doc["chunk_id"]] = {**(current or {}), **doc} if current else doc
    candidates = sorted(merged.values(), key=lambda d: (d["dense_rank"], d["dense_distance"]))

    if use_reranker:
        texts = [d["text"] for d in candidates]
        per_query = [relevance_scores(q, texts) for q in rerank_queries]
        for i, doc in enumerate(candidates):
            best = max(range(len(rerank_queries)), key=lambda j: per_query[j][i])
            doc["relevance"] = round(per_query[best][i], 4)
            doc["scored_against"] = rerank_queries[best][:120]
        candidates.sort(key=lambda d: d["relevance"], reverse=True)
    else:
        # Without a re-ranker, use cosine similarity. Chroma's default distance is squared L2;
        # for unit-normalised vectors d = 2 - 2*cos, so cos = 1 - d/2.
        for doc in candidates:
            doc["relevance"] = round(1.0 - doc["dense_distance"] / 2.0, 4)
    if settings.context_chars > 0:
        # one passage per section: the best chunk stands for its section, which is widened anyway
        best: dict[tuple, dict] = {}
        for d in candidates:
            best.setdefault((d.get("collection"), d.get("section_key")), d)
        top = list(best.values())[:top_k]
    else:
        top = candidates[:top_k]
    if not expand:
        return top
    widened, used = [], 0
    for d in expand_to_section(top, settings.context_chars):
        size = len(d.get("context") or d["text"])
        if widened and used + size > settings.context_total_chars:
            break  # keep the best passages within the total budget
        widened.append(d)
        used += size
    return widened
