"""LLM factory. Local Ollama, or Groq (free cloud API, needs GROQ_API_KEY in .env)."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from src.config import settings

# Groq retires models from time to time (the Llama 3.x models left the free tier in 2026).
# An old name in .env is mapped to its current replacement so the app keeps working.
GROQ_REPLACEMENTS = {
    "llama-3.1-8b-instant": "openai/gpt-oss-20b",
    "llama3-8b-8192": "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile": "openai/gpt-oss-120b",
    "llama3-70b-8192": "openai/gpt-oss-120b",
}


def resolve_model(model: str | None = None, provider: str | None = None) -> str:
    """The model name that is really called (after Groq replacements)."""
    provider = (provider or settings.llm_provider).lower()
    model = model or settings.llm_model
    return GROQ_REPLACEMENTS.get(model, model) if provider == "groq" else model


@lru_cache(maxsize=8)
def get_llm(model: str | None = None, provider: str | None = None, json_mode: bool = False) -> BaseChatModel:
    """Return a chat model. json_mode=True asks the backend to emit a single JSON object."""
    provider = (provider or settings.llm_provider).lower()
    model = model or settings.llm_model

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = dict(
            model=model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            num_ctx=settings.llm_num_ctx,
        )
        if json_mode:
            kwargs["format"] = "json"
        return ChatOllama(**kwargs)

    if provider == "groq":
        from langchain_groq import ChatGroq

        # GROQ_API_KEY is read from the environment (.env is loaded by src/config.py).
        model = GROQ_REPLACEMENTS.get(model, model)
        kwargs = dict(model=model, temperature=settings.llm_temperature, max_retries=settings.llm_max_retries)
        if json_mode:
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
        return ChatGroq(**kwargs)

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use 'ollama' or 'groq'.")


def get_fast_llm(json_mode: bool = False) -> BaseChatModel:
    return get_llm(model=settings.fast_llm_model, json_mode=json_mode)


def get_judge_llm(json_mode: bool = True) -> BaseChatModel:
    return get_llm(model=settings.judge_model, provider=settings.judge_provider, json_mode=json_mode)


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences or extra text.

    Small local models sometimes wrap JSON in ```json fences or add a sentence;
    we take the outermost {...} block. Raises ValueError if nothing parses.
    """
    text = text.strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK.search(text)
    if match:
        value = json.loads(match.group(0))
        if isinstance(value, dict):
            return value
    raise ValueError(f"Model did not return a JSON object: {text[:200]!r}")


def message_text(message: Any) -> str:
    """Plain text of an LLM response (works for AIMessage or str)."""
    content = getattr(message, "content", message)
    if isinstance(content, list):  # some providers return content blocks
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return str(content)
