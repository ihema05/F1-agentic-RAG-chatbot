"""Evaluator nodes of the self-correction loop.

grade_documents_node: grades every retrieved chunk with the cross-encoder relevance
    score (0-1) against RELEVANCE_THRESHOLD. Fast and deterministic on a CPU, unlike
    asking a small LLM to grade each chunk.
check_answer_node: rule-based checks on the generated answer body (citations present
    and valid, no abstention although relevant documents were found). The "Sources:"
    footer added by code is ignored, so it cannot hide a missing citation.
"""
from __future__ import annotations

import re

from src import config
from src.citations import split_sources
from src.graph.nodes._common import event, timed
from src.graph.state import GraphState
from src.prompts.generation import IDK_ANSWER

CITATION = re.compile(r"\[(\d+)\]")


@timed
def grade_documents_node(state: GraphState) -> dict:
    docs = state.get("documents", [])
    threshold = config.settings.relevance_threshold
    relevant = [d for d in docs if d.get("relevance", 0.0) >= threshold]
    passed = len(relevant) >= config.settings.min_relevant_docs
    best = max((d.get("relevance", 0.0) for d in docs), default=0.0)
    grade = {
        "passed": passed,
        "threshold": threshold,
        "relevant": len(relevant),
        "total": len(docs),
        "best_score": round(best, 4),
        "scores": [round(d.get("relevance", 0.0), 4) for d in docs],
    }
    verdict = "PASS" if passed else "FAIL"
    return {
        "grade": grade,
        "relevant_documents": relevant,
        "trace": [
            event(
                "grade_documents",
                f"{verdict}: {len(relevant)}/{len(docs)} chunks >= {threshold} (best {best:.2f})",
                **grade,
            )
        ],
    }


def check_answer(answer: str, n_context: int) -> dict:
    answer, _footer = split_sources(answer)
    cited = sorted({int(n) for n in CITATION.findall(answer)})
    invalid = [n for n in cited if n < 1 or n > n_context]
    abstained = IDK_ANSWER.lower().rstrip(".") in answer.lower()
    problems = []
    if abstained:
        problems.append("model abstained although relevant chunks were found")
    if not abstained and not cited:
        problems.append("no citations")
    if invalid:
        problems.append(f"citations out of range: {invalid}")
    return {"ok": not problems, "cited": cited, "invalid": invalid, "abstained": abstained, "problems": problems}


@timed
def check_answer_node(state: GraphState) -> dict:
    result = check_answer(state.get("answer", ""), len(state.get("context_docs", [])))
    summary = "answer OK (cited " + ", ".join(f"[{n}]" for n in result["cited"]) + ")" if result["ok"] else "answer FAILED: " + "; ".join(result["problems"])
    return {"answer_check": result, "trace": [event("check_answer", summary, **result)]}
