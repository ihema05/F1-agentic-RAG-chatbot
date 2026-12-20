"""Developer-Mode telemetry: token usage, errors and user feedback.

Everything is written as JSON lines under data/logs/ on this computer only.
Nothing here ever records API keys or other secrets: errors are stored as the exception
type + message, with anything that looks like a key masked.
"""
from __future__ import annotations

import json
import re
import traceback
from contextlib import contextmanager
from datetime import datetime

from src.config import settings

LOG_DIR = settings.chroma_dir.parent / "logs"
_SECRET = re.compile(r"(gsk_|sk-|hf_)[A-Za-z0-9_\-]{8,}")


def _mask(text: str) -> str:
    return _SECRET.sub(lambda m: m.group(1) + "****", text)


def _append(name: str, record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
    with (LOG_DIR / name).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_log(name: str, limit: int = 200) -> list[dict]:
    path = LOG_DIR / name
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return list(reversed(rows))  # newest first


def log_error(where: str, exc: BaseException, question: str = "") -> None:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-6:])
    _append("errors.jsonl", {"where": where, "type": type(exc).__name__, "message": _mask(str(exc))[:2000],
                             "question": question[:300], "traceback": _mask(tb)[:6000]})


def log_feedback(chat_id: str, question: str, answer: str, rating: str, reason: str = "") -> None:
    _append("feedback.jsonl", {"chat_id": chat_id, "question": question[:300], "rating": rating,
                               "reason": reason[:500], "answer": answer[:800]})


@contextmanager
def track_usage():
    """Collect LLM token usage (per model) for everything run inside the block.
    Yields a dict that is filled when the block ends: {model: {input_tokens, output_tokens, total_tokens}}."""
    from langchain_core.callbacks import get_usage_metadata_callback

    usage: dict = {}
    with get_usage_metadata_callback() as cb:
        try:
            yield usage
        finally:
            for model, data in (cb.usage_metadata or {}).items():
                usage[model] = {k: data.get(k, 0) for k in ("input_tokens", "output_tokens", "total_tokens")}
