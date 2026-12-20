"""Backends on langgraph's BaseStore: full_history (ceiling control) and vector.

Both log every observation under ``("memory", "obs", user_id)``. In the app the
store is an AsyncPostgresStore (pgvector for the vector index) on the same
database as the checkpointer; the bench uses an InMemoryStore.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from langgraph.store.base import BaseStore

from app.memory.base import MemoryItem, MemoryRecall, Observation


def obs_namespace(user_id: str) -> tuple[str, ...]:
    return ("memory", "obs", user_id)


def _item(value: dict) -> MemoryItem:
    at = datetime.fromisoformat(value["at"])
    return MemoryItem(text=f"[{at.date().isoformat()}] {value['text']}", kind="observation", valid_from=at)


class _ObservationLog:
    name = "base"

    def __init__(self, store: BaseStore, *, recall_k: int, max_chars: int) -> None:
        self.store = store
        self.recall_k = recall_k
        self.max_chars = max_chars

    async def observe(self, obs: Observation) -> None:
        await self.store.aput(
            obs_namespace(obs.user_id),
            uuid.uuid4().hex,
            {"text": obs.text, "at": obs.at.isoformat(), "session_id": obs.session_id, "role": obs.role},
            index=self._index_fields(),
        )

    def _index_fields(self) -> list[str] | Literal[False]:
        return False

    async def end_session(self, user_id: str, session_id: str, at: datetime) -> None:
        return None

    async def reset(self, user_id: str) -> None:
        ns = obs_namespace(user_id)
        while items := await self.store.asearch(ns, limit=500):
            for it in items:
                await self.store.adelete(ns, it.key)

    async def aclose(self) -> None:
        return None

    async def _all(self, user_id: str, at: datetime) -> list[dict]:
        out: list[dict] = []
        offset = 0
        while page := await self.store.asearch(obs_namespace(user_id), limit=500, offset=offset):
            out.extend(it.value for it in page)
            offset += len(page)
        return [v for v in out if datetime.fromisoformat(v["at"]) <= at]


class FullHistoryMemory(_ObservationLog):
    """Control: every past user message, newest kept when the context cap is hit."""

    name = "full_history"

    async def recall(self, user_id: str, query: str, at: datetime, session_id: str | None = None) -> MemoryRecall:
        values = sorted(await self._all(user_id, at), key=lambda v: v["at"], reverse=True)
        recall = MemoryRecall.from_items(
            [_item(v) for v in values], self.max_chars, header="Earlier messages from this user (newest first):"
        )
        return recall


class VectorMemory(_ObservationLog):
    """Semantic search over past user messages (pgvector in the app)."""

    name = "vector"

    def _index_fields(self) -> list[str] | Literal[False]:
        return ["text"]

    async def recall(self, user_id: str, query: str, at: datetime, session_id: str | None = None) -> MemoryRecall:
        hits = await self.store.asearch(obs_namespace(user_id), query=query, limit=self.recall_k * 2)
        values = [h.value for h in hits if datetime.fromisoformat(h.value["at"]) <= at][: self.recall_k]
        values.sort(key=lambda v: v["at"], reverse=True)
        return MemoryRecall.from_items(
            [_item(v) for v in values], self.max_chars, header="Related earlier messages from this user:"
        )
