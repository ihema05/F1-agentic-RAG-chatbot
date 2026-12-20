"""Query planning and retrieval nodes."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src import config
from src.graph.nodes._common import effective_question, event, timed
from src.graph.state import GraphState
from src.llm import get_fast_llm, message_text, parse_json
from src.prompts.queries import DECOMPOSE_SYSTEM, DECOMPOSE_USER
from src.retrieval.retriever import retrieve


def decompose(question: str, max_queries: int = 3) -> list[str]:
    messages = [SystemMessage(content=DECOMPOSE_SYSTEM), HumanMessage(content=DECOMPOSE_USER.format(question=question))]
    try:
        data = parse_json(message_text(get_fast_llm(json_mode=True).invoke(messages)))
        queries = [str(q).strip() for q in data.get("queries", []) if str(q).strip()]
    except (ValueError, TypeError):
        queries = []
    return queries[:max_queries] or [question]


@timed
def plan_queries_node(state: GraphState) -> dict:
    """Simple question -> search with it directly. Complex -> split into sub-queries."""
    question = effective_question(state)
    if state.get("complexity") == "complex":
        queries = decompose(question)
        summary = f"complex question split into {len(queries)} sub-queries"
    elif state.get("clarification"):
        # Question + clarification -> one standalone search query.
        queries = decompose(question, max_queries=1)
        summary = "clarified question condensed into a search query"
    else:
        queries = [question]
        summary = "simple question: single search query"
    return {
        "search_queries": queries,
        "query_history": [queries],
        "trace": [event("plan_queries", summary, queries=queries)],
    }


def _interleave(lists: list[list[dict]], limit: int) -> list[dict]:
    """Round-robin merge so every sub-query contributes its best passages."""
    seen, merged = set(), []
    for position in range(max((len(x) for x in lists), default=0)):
        for docs in lists:
            if position < len(docs) and docs[position]["chunk_id"] not in seen:
                seen.add(docs[position]["chunk_id"])
                merged.append(docs[position])
    return merged[:limit]


@timed
def retrieve_node(state: GraphState) -> dict:
    question = effective_question(state)
    queries = state.get("search_queries") or [question]
    source = state.get("source", "all")

    if len(queries) > 1:
        # Decomposed question: re-rank each sub-query against itself, then interleave.
        per_query = [retrieve([q], rerank_query=q, section=source) for q in queries]
        docs = _interleave(per_query, limit=max(config.settings.top_k, len(queries) * 2))
    else:
        # Score against the user's question AND every short query tried so far
        # (rewrites, condensed clarifications). HyDE passages (long) are excluded.
        tried = [q for qs in state.get("query_history", []) for q in qs]
        short = [q for q in dict.fromkeys(tried + queries) if q != question and len(q.split()) <= 30]
        docs = retrieve(queries, rerank_query=[question] + short, section=source)

    attempt = state.get("retries", 0) + 1
    return {
        "documents": docs,
        "trace": [
            event(
                "retrieve",
                f"attempt {attempt}: {len(docs)} chunks from collection '{source}'",
                attempt=attempt,
                source=source,
                queries=queries,
                hits=[{"chunk_id": d["chunk_id"], "relevance": d["relevance"]} for d in docs],
            )
        ],
    }
