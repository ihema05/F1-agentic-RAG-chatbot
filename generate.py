"""Grounded answer generation (lecture slide 15 template + slide 17 ordering).

After the LLM call, code adds what must be exact: the "Sources:" footer (FIA
section/article + issue, or Wikipedia article + download date) and, for facts that
change, an "As of <date>" prefix if the model left it out (src/citations.py)."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.citations import apply_as_of, context_header, format_sources
from src.graph.nodes._common import effective_question, event, timed
from src.graph.nodes.evaluator import CITATION
from src.graph.state import GraphState
from src.llm import get_llm, message_text
from src.prompts.generation import GROUNDED_SYSTEM, GROUNDED_USER, IDK_ANSWER, REVIEWER_FEEDBACK


def order_for_long_context(docs: list[dict]) -> list[dict]:
    """'Lost in the middle' fix: best chunks at the start AND end.
    Input sorted best-first [1,2,3,4,5] -> [1,3,5,4,2]."""
    ranked = sorted(docs, key=lambda d: d.get("relevance", 0.0), reverse=True)
    front, back = ranked[0::2], ranked[1::2]
    return front + back[::-1]


def format_context(docs: list[dict]) -> str:
    blocks = []
    for i, d in enumerate(docs, start=1):
        blocks.append(f"[{i}] ({context_header(d)})\n{d.get('context') or d['text']}")
    return "\n\n".join(blocks)


@timed
def generate_node(state: GraphState) -> dict:
    docs = order_for_long_context(state.get("relevant_documents") or state.get("documents", []))
    feedback = state.get("review_feedback", "")
    messages = [
        SystemMessage(content=GROUNDED_SYSTEM),
        HumanMessage(
            content=GROUNDED_USER.format(
                context=format_context(docs),
                question=effective_question(state),
                feedback=REVIEWER_FEEDBACK.format(feedback=feedback) if feedback else "",
            )
        ),
    ]
    body = message_text(get_llm().invoke(messages)).strip()
    raw_reply = body
    added_as_of = False
    if IDK_ANSWER.lower().rstrip(".") in body.lower():
        answer = body  # abstained: no sources to list
    else:
        cited = sorted({int(n) for n in CITATION.findall(body)})
        body, added_as_of = apply_as_of(body, effective_question(state), docs, cited)
        answer = body + format_sources(docs, cited)
    note = " (with reviewer feedback)" if feedback else ""
    note += "; added 'as of' date" if added_as_of else ""
    return {
        "answer": answer,
        "context_docs": docs,
        "trace": [event("generate", f"draft answer from {len(docs)} passages{note}", n_passages=len(docs),
                        chars=len(answer), added_as_of=added_as_of,
                        # for Developer Mode: the exact prompt and the model's raw reply
                        prompt=(messages[0].content + "\n\n" + messages[1].content)[:20000],
                        raw_reply=raw_reply[:6000])],
    }
