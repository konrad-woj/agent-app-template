"""LangMem: LangChain's long-term memory SDK on a langgraph BaseStore.

An LLM-driven memory manager reads each message, then inserts, updates or
deletes free-text memories in ``("memories", user_id)``. Recall is semantic
search over those memories. This is the open-source counterpart of the
long-term memory store in LangSmith Deployment, which uses the same BaseStore
API.

LangMem has no notion of time: the manager decides on its own whether a new
message overrides an old memory. Messages are prefixed with their date so the
manager at least sees when they were said.
"""

from __future__ import annotations

from datetime import datetime

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.store.base import BaseStore

from app.memory.base import MemoryItem, MemoryRecall, Observation

_INSTRUCTIONS = (
    "You maintain memories about a user of a workplace research assistant. Keep facts and preferences "
    "that should change how future answers are written: language, format, length, tone, sources, audience, "
    "role, current projects and recurring tasks. Each message starts with the date it was sent. Note whether "
    "a preference was stated as permanent, as temporary, or was only implied once. Update or remove memories "
    "that newer messages contradict."
)


def memories_namespace(user_id: str) -> tuple[str, ...]:
    return ("memories", user_id)


class LangMemMemory:
    name = "langmem"

    def __init__(self, store: BaseStore, llm: BaseChatModel, *, recall_k: int, max_chars: int) -> None:
        from langmem import create_memory_store_manager

        self.store = store
        self.recall_k = recall_k
        self.max_chars = max_chars
        self.manager = create_memory_store_manager(
            llm,
            instructions=_INSTRUCTIONS,
            enable_inserts=True,
            enable_deletes=True,
            namespace=("memories", "{langgraph_user_id}"),
            store=store,
        )

    async def observe(self, obs: Observation) -> None:
        if obs.role != "user":
            return
        await self.manager.ainvoke(
            {"messages": [HumanMessage(content=f"[{obs.at.date().isoformat()}] {obs.text}")], "max_steps": 1},
            config={"configurable": {"langgraph_user_id": obs.user_id}},
        )

    async def end_session(self, user_id: str, session_id: str, at: datetime) -> None:
        return None

    async def recall(self, user_id: str, query: str, at: datetime, session_id: str | None = None) -> MemoryRecall:
        hits = await self.store.asearch(memories_namespace(user_id), query=query, limit=self.recall_k)
        items = []
        for h in hits:
            content = h.value.get("content")
            text = content.get("content") if isinstance(content, dict) else content
            if text:
                items.append(MemoryItem(text=str(text), kind="memory"))
        return MemoryRecall.from_items(items, self.max_chars, header="Memories about this user:")

    async def reset(self, user_id: str) -> None:
        ns = memories_namespace(user_id)
        while items := await self.store.asearch(ns, limit=500):
            for it in items:
                await self.store.adelete(ns, it.key)

    async def aclose(self) -> None:
        return None
