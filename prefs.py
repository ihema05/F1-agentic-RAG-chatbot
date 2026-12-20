"""User settings (Settings dialog), saved in data/ui_settings.json on this computer."""
from __future__ import annotations

import dataclasses
import json

from src import config

PREFS_FILE = config.settings.chroma_dir.parent / "ui_settings.json"
DEFAULTS = {
    "theme": "dark",            # dark | light
    "show_sources": True,       # list sources under answers
    "clarify": True,            # ask one question when a question is vague (HITL clarification)
    "developer_mode": False,    # technical dashboard for the developer
    "intro": True,              # show the welcome page when JARVIS opens
}


def load_prefs() -> dict:
    try:
        data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return {**DEFAULTS, **{k: v for k, v in data.items() if k in DEFAULTS}}


def save_prefs(prefs: dict) -> None:
    PREFS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PREFS_FILE.write_text(json.dumps(prefs, indent=2), encoding="utf-8")
    apply_prefs(prefs)


def apply_prefs(prefs: dict) -> None:
    """Settings the backend reads at run time."""
    if config.settings.enable_clarification != prefs["clarify"]:
        config.settings = dataclasses.replace(config.settings, enable_clarification=prefs["clarify"])
