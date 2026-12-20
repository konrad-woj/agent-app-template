"""Append the recalled user-memory block (set by memory_recall) to a node's human message."""

from collections.abc import Mapping
from typing import Any

from app.prompts.loader import render_human


def with_user_memory(text: str, state: Mapping[str, Any]) -> str:
    """Return ``text`` plus the memory block, or ``text`` unchanged when there is no memory."""
    memory = (state.get("memory_context") or "").strip()
    if not memory:
        return text
    return text + render_human("memory", "context", memory=memory)
