"""Bounded per-session state shared by the pages."""

from __future__ import annotations

from typing import MutableMapping

# Older entries are dropped so one long session cannot grow memory without bound.
MAX_HISTORY_ENTRIES = 50


def append_history(state: MutableMapping, record: dict,
                   limit: int = MAX_HISTORY_ENTRIES) -> None:
    history = state.get("history")
    if not isinstance(history, list):
        history = []
    history.append(record)
    if len(history) > limit:
        del history[: len(history) - limit]
    state["history"] = history
