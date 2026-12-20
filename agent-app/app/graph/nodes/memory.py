"""memory_recall and memory_write nodes (Phase 8).

Only added to the graph when a memory backend other than "none" is configured
(see workflow._build_graph). Both nodes are best-effort: a slow or failing
backend is logged and skipped, never dead-lettered, because an answer without
memory is still a correct answer.

  input_guard → memory_recall → planner → … → output_guard → memory_write → END

Memory is keyed by ``user_id`` (from ChatRequest.user_id), not thread_id: that
is the point of long-term memory. The thread id is passed as the session id,
which the consolidation backend uses to scope one-off preferences to the
conversation they came from.
"""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime

from langchain_core.runnables import RunnableConfig
from logger import get_logger

from app.config import settings
from app.graph.nodes._messages import get_turn_question
from app.memory.base import MemoryBackend, Observation

logger = get_logger(__name__)

_SKIP_WRITE_STATUSES = frozenset({"blocked", "aborted", "dead_lettered"})


def _thread_id(config: RunnableConfig) -> str:
    return str((config.get("configurable") or {}).get("thread_id") or "")


def make_memory_recall_node(memory: MemoryBackend) -> Callable:
    """Return a node that sets ``memory_context`` for the planner, writer and reflection."""

    async def memory_recall(state: "AgentState", config: RunnableConfig) -> dict:  # type: ignore[name-defined]  # noqa: F821
        user_id = state.get("user_id")
        if not user_id:
            return {"memory_context": ""}
        try:
            recall = await asyncio.wait_for(
                memory.recall(user_id, get_turn_question(state), datetime.now(UTC), session_id=_thread_id(config)),
                timeout=settings.memory_timeout_seconds,
            )
        except Exception as exc:
            logger.warning("memory.recall_failed", backend=memory.name, error=type(exc).__name__, detail=str(exc))
            return {"memory_context": ""}
        logger.info("memory.recalled", backend=memory.name, item_count=len(recall.items), chars=len(recall.rendered))
        return {"memory_context": recall.rendered}

    return memory_recall


def make_memory_write_node(memory: MemoryBackend) -> Callable:
    """Return a node that records this turn's (sanitised) user question."""

    async def memory_write(state: "AgentState", config: RunnableConfig) -> dict:  # type: ignore[name-defined]  # noqa: F821
        user_id = state.get("user_id")
        question = get_turn_question(state)
        if not user_id or not question or state.get("status") in _SKIP_WRITE_STATUSES:
            return {}
        obs = Observation(user_id=user_id, text=question, at=datetime.now(UTC), session_id=_thread_id(config))
        try:
            await asyncio.wait_for(memory.observe(obs), timeout=settings.memory_timeout_seconds)
        except Exception as exc:
            logger.warning("memory.write_failed", backend=memory.name, error=type(exc).__name__, detail=str(exc))
        return {}

    return memory_write
