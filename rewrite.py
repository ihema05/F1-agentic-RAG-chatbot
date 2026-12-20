"""Query refinement node (the back-edge of the self-correction cycle).

Retry 1: LLM rewrite into FIA / Wikipedia vocabulary + widen the search to all 4 collections.
Retry 2+: HyDE (Gao et al., 2022, lecture slide 16): draft a hypothetical passage
          and search with it.
The retry counter is incremented here; edges.py stops the loop at MAX_RETRIES.
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.graph.nodes._common import effective_question, event, timed
from src.graph.state import GraphState
from src.llm import get_fast_llm, message_text, parse_json
from src.prompts.queries import HYDE_SYSTEM, HYDE_USER, REWRITE_SYSTEM, REWRITE_USER


def rewrite_query(question: str, tried: list[str], headings: list[str]) -> str:
    messages = [
        SystemMessage(content=REWRITE_SYSTEM),
        HumanMessage(content=REWRITE_USER.format(question=question, tried=tried, headings=headings or "(none)")),
    ]
    try:
        data = parse_json(message_text(get_fast_llm(json_mode=True).invoke(messages)))
        query = str(data.get("query", "")).strip()
    except (ValueError, TypeError):
        query = ""
    return query or question


def hyde_passage(question: str) -> str:
    messages = [SystemMessage(content=HYDE_SYSTEM), HumanMessage(content=HYDE_USER.format(question=question))]
    text = message_text(get_fast_llm().invoke(messages)).strip()
    return text or question


@timed
def rewrite_node(state: GraphState) -> dict:
    retries = state.get("retries", 0) + 1
    question = effective_question(state)
    tried = [q for queries in state.get("query_history", []) for q in queries]
    headings = [d.get("heading", "") for d in state.get("documents", [])][:4]
    reason = "documents below threshold" if not state.get("grade", {}).get("passed", True) else "answer check failed"

    if retries == 1:
        strategy = "rewrite"
        queries = [rewrite_query(question, tried, headings)]
    else:
        strategy = "hyde"
        queries = [hyde_passage(question)]

    previous_source = state.get("source", "all")
    return {
        "retries": retries,
        "search_queries": queries,
        "query_history": state.get("query_history", []) + [queries],
        "source": "all",  # widen the data source after a failure
        "trace": [
            event(
                "rewrite",
                f"retry {retries} ({strategy}) because {reason}; source {previous_source} -> all",
                retry=retries,
                strategy=strategy,
                reason=reason,
                new_queries=queries,
            )
        ],
    }
