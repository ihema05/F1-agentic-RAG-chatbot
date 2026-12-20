"""LLM-as-judge for generation metrics (lecture slide 20).

faithfulness  = claims supported by the retrieved context / all claims in the answer
groundedness  = citation accuracy: share of [n] citations whose passage n actually
                supports the sentence that cites it
citation_coverage = share of answer sentences that carry at least one citation

The "Sources:" footer that code appends to every answer is removed before judging
(it is not a claim made by the model).

Every individual verdict is returned (and saved by run_eval.py) so a human can
spot-check a sample and report judge agreement, as the lecture recommends
("LLM-as-judge calibrated against human labels").
"""
from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from src.citations import split_sources
from src.llm import get_judge_llm, message_text, parse_json
from src.prompts.judge import CLAIMS_SYSTEM, CLAIMS_USER, SUPPORT_SYSTEM, SUPPORT_USER

CITATION = re.compile(r"\[(\d+)\]")
CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)


def _ask(system: str, user: str) -> dict:
    return parse_json(message_text(get_judge_llm().invoke([SystemMessage(content=system), HumanMessage(content=user)])))


def extract_claims(answer: str) -> list[str]:
    try:
        claims = _ask(CLAIMS_SYSTEM, CLAIMS_USER.format(answer=CODE_BLOCK.sub(" ", answer))).get("claims", [])
    except (ValueError, TypeError):
        return []
    return [str(c).strip() for c in claims if str(c).strip()]


def is_supported(claim: str, context: str) -> tuple[bool | None, str]:
    try:
        data = _ask(SUPPORT_SYSTEM, SUPPORT_USER.format(context=context, claim=claim))
    except (ValueError, TypeError) as exc:
        return None, f"judge error: {exc.__class__.__name__}"
    value = data.get("supported")
    if isinstance(value, str):
        value = value.strip().lower() == "true"
    return (bool(value) if value is not None else None), str(data.get("reason", ""))


def _context_text(docs: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {d.get('context') or d['text']}" for i, d in enumerate(docs, start=1))


def faithfulness(answer: str, docs: list[dict]) -> dict:
    answer, _ = split_sources(answer)
    claims = extract_claims(answer)
    context = _context_text(docs)
    verdicts = []
    for claim in claims:
        supported, reason = is_supported(claim, context)
        verdicts.append({"claim": claim, "supported": supported, "reason": reason})
    judged = [v for v in verdicts if v["supported"] is not None]
    score = sum(v["supported"] for v in judged) / len(judged) if judged else None
    return {"score": score, "n_claims": len(claims), "verdicts": verdicts}


def split_sentences(answer: str) -> list[str]:
    text = CODE_BLOCK.sub(" ", answer)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z`*(\-])|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def groundedness(answer: str, docs: list[dict]) -> dict:
    answer, _ = split_sources(answer)
    sentences = split_sentences(answer)
    checks = []
    for sentence in sentences:
        for n in sorted({int(x) for x in CITATION.findall(sentence)}):
            if 1 <= n <= len(docs):
                doc = docs[n - 1]
                supported, reason = is_supported(CITATION.sub("", sentence).strip(), doc.get("context") or doc["text"])
            else:
                supported, reason = False, "citation number out of range"
            checks.append({"sentence": sentence, "citation": n, "supported": supported, "reason": reason})
    judged = [c for c in checks if c["supported"] is not None]
    cited_sentences = sum(1 for s in sentences if CITATION.search(s))
    return {
        "score": sum(c["supported"] for c in judged) / len(judged) if judged else None,
        "n_citations": len(checks),
        "citation_coverage": cited_sentences / len(sentences) if sentences else None,
        "checks": checks,
    }
