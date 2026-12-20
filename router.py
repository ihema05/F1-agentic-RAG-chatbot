"""Router node: classifies intent (domain / general / out-of-scope), complexity,
required data source (one of the 4 collections) and whether clarification is needed."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src import config
from src.config import COLLECTIONS
from src.graph.nodes._common import event, format_history, timed
from src.graph.state import GraphState
from src.llm import get_fast_llm, message_text, parse_json
from src.prompts.router import ROUTER_SYSTEM, ROUTER_USER

ROUTES = {"domain", "general", "out_of_scope"}
COMPLEXITIES = {"simple", "complex"}
SOURCES = set(COLLECTIONS) | {"all"}


def classify(question: str, history: list[dict] | None = None) -> dict:
    """Call the LLM router and validate its JSON. Falls back to domain retrieval
    (the safest path: the grounding prompt can still say "I don't know")."""
    messages = [
        SystemMessage(content=ROUTER_SYSTEM),
        HumanMessage(content=ROUTER_USER.format(history=format_history(history), question=question)),
    ]
    try:
        raw = parse_json(message_text(get_fast_llm(json_mode=True).invoke(messages)))
        fallback = False
    except (ValueError, TypeError) as exc:
        raw, fallback = {"reason": f"router output could not be parsed ({exc.__class__.__name__})"}, True

    route = str(raw.get("route", "domain")).strip().lower()
    complexity = str(raw.get("complexity", "simple")).strip().lower()
    source = str(raw.get("source", "all")).strip().lower()
    needs = raw.get("needs_clarification", False)
    needs = needs if isinstance(needs, bool) else str(needs).lower() == "true"
    return {
        "route": route if route in ROUTES else "domain",
        "complexity": complexity if complexity in COMPLEXITIES else "simple",
        "source": source if source in SOURCES else "all",
        "needs_clarification": bool(needs) and route == "domain",
        "clarifying_question": str(raw.get("clarifying_question", "") or "").strip(),
        "reason": str(raw.get("reason", "")).strip(),
        "fallback": fallback,
    }


@timed
def router_node(state: GraphState) -> dict:
    result = classify(state["question"], state.get("chat_history"))
    needs = result["needs_clarification"] and config.settings.enable_clarification
    if needs and not result["clarifying_question"]:
        result["clarifying_question"] = "Could you be more specific (which driver, team, season, session or part of the car)?"
    summary = f"route={result['route']}"
    if result["route"] == "domain":
        summary += f", complexity={result['complexity']}, source={result['source']}"
        if needs:
            summary += ", needs clarification"
    return {
        "route": result["route"],
        "complexity": result["complexity"],
        "source": result["source"],
        "needs_clarification": needs,
        "clarifying_question": result["clarifying_question"] if needs else "",
        "router_reason": result["reason"],
        "trace": [event("router", summary, **result)],
    }
