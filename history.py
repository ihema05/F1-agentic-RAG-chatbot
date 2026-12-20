"""Chat history: every conversation is saved as one JSON file in data/chats/.

A conversation keeps its messages (with route, sources and trace) and, if a run is paused
for the race engineer or a clarification, the paused step too. Opening an old chat from the
sidebar therefore also resumes a paused run: the graph state itself lives in the SQLite
checkpointer, under the thread id stored here.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from src.config import settings

CHATS_DIR = settings.chroma_dir.parent / "chats"


def new_chat_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def _path(chat_id: str) -> Path:
    return CHATS_DIR / f"{chat_id}.json"


def save_chat(chat_id: str, messages: list[dict], pending: dict | None) -> None:
    if not messages and not pending:
        return  # never store empty chats
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    first_user = next((m["content"] for m in messages if m["role"] == "user"), None)
    title = first_user or (pending or {}).get("question") or "New conversation"
    old = load_chat(chat_id) or {}
    record = {
        "id": chat_id,
        "title": " ".join(title.split())[:80],
        "created": old.get("created") or datetime.now().isoformat(timespec="seconds"),
        "updated": datetime.now().isoformat(timespec="microseconds"),
        "messages": messages,
        "pending": pending,
    }
    _path(chat_id).write_text(json.dumps(record, ensure_ascii=False, default=str), encoding="utf-8")


def load_chat(chat_id: str) -> dict | None:
    try:
        return json.loads(_path(chat_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def delete_chat(chat_id: str) -> None:
    try:
        _path(chat_id).unlink()
    except OSError:
        pass


def list_chats() -> list[dict]:
    """[{id, title, updated, paused}] newest first (messages not loaded)."""
    chats = []
    if not CHATS_DIR.exists():
        return chats
    for path in CHATS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        chats.append({"id": data["id"], "title": data.get("title", "Untitled"),
                      "updated": data.get("updated", ""), "paused": bool(data.get("pending"))})
    return sorted(chats, key=lambda c: c["updated"], reverse=True)


def group_label(updated: str, now: datetime | None = None) -> str:
    """Today / Yesterday / Previous 7 days / Previous 30 days / Older."""
    now = now or datetime.now()
    try:
        when = datetime.fromisoformat(updated)
    except ValueError:
        return "Older"
    days = (now.date() - when.date()).days
    if days <= 0:
        return "Today"
    if days == 1:
        return "Yesterday"
    if days < 7:
        return "Previous 7 days"
    if days < 30:
        return "Previous 30 days"
    return "Older"

