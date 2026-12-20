"""Cognee: knowledge graph built in batches with cognify().

Messages are buffered per user and added at end_session, then cognify() builds
or extends the user's graph (one dataset per user). Recall uses
GRAPH_COMPLETION with ``only_context=True``: the agent gets the graph context
Cognee retrieved, not an answer pre-written by the extraction model (see
konrad-woj/agentic-memory-eval#3 for why that matters).

Cognee has no per-fact validity time, so each message is prefixed with its
date. Not a project extra (it forces transformers<5 on the lockfile); run with
    uv run --with "cognee>=1.6" python evals/run.py memory_bench_cognee
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from typing import Any

from app.config import settings
from app.memory.base import MemoryItem, MemoryRecall, Observation

_LOCAL_KEY = "no-key"


def _dataset(user_id: str) -> str:
    return "user_" + re.sub(r"[^A-Za-z0-9_]", "_", user_id)


def flatten_results(results: Any) -> list[str]:
    """Unwrap Cognee's per-dataset dicts / chunk dicts / strings into plain lines."""
    out: list[str] = []

    def walk(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, str):
            out.extend(line.strip() for line in item.splitlines() if line.strip())
        elif isinstance(item, dict):
            for key in ("search_result", "context_result", "text", "context"):
                if key in item:
                    walk(item[key])
                    return
            out.append(str(item))
        elif isinstance(item, list | tuple):
            for x in item:
                walk(x)
        elif hasattr(item, "search_result"):
            walk(item.search_result)
        else:
            out.append(str(item))

    walk(results)
    return out


class CogneeMemory:
    name = "cognee"

    def __init__(self, *, recall_k: int, max_chars: int) -> None:
        import cognee  # type: ignore[import-not-found]  # overlay install, see module docstring

        self.cognee = cognee
        self.recall_k = recall_k
        self.max_chars = max_chars
        self._buffer: dict[str, list[str]] = defaultdict(list)
        cognee.config.set_llm_config(
            {
                "llm_provider": "custom",
                "llm_model": settings.memory_llm_model or settings.llm_model,
                "llm_endpoint": settings.llm_base_url,
                "llm_api_key": settings.llm_api_key or _LOCAL_KEY,
            }
        )
        cognee.config.set_embedding_config(
            {
                "embedding_provider": "openai",
                "embedding_model": settings.embedding_model,
                "embedding_endpoint": settings.embedding_base_url,
                "embedding_api_key": _LOCAL_KEY,
                "embedding_dimensions": settings.embedding_dims,
            }
        )

    async def observe(self, obs: Observation) -> None:
        if obs.role == "user":
            self._buffer[obs.user_id].append(f"[{obs.at.date().isoformat()}] User said: {obs.text}")

    async def end_session(self, user_id: str, session_id: str, at: datetime) -> None:
        texts = self._buffer.pop(user_id, [])
        if not texts:
            return
        dataset = _dataset(user_id)
        await self.cognee.add(texts, dataset_name=dataset)
        await self.cognee.cognify(datasets=[dataset])

    async def recall(self, user_id: str, query: str, at: datetime, session_id: str | None = None) -> MemoryRecall:
        from cognee import SearchType  # type: ignore[import-not-found]

        pending = [MemoryItem(text=t, kind="session") for t in self._buffer.get(user_id, [])]
        try:
            results = await self.cognee.search(
                query_text=query,
                query_type=SearchType.GRAPH_COMPLETION,
                datasets=[_dataset(user_id)],
                top_k=self.recall_k,
                only_context=True,
            )
        except Exception as exc:  # a user with no dataset yet raises; anything else is logged by the caller
            if "not found" not in str(exc).lower() and "no data" not in str(exc).lower():
                raise
            results = []
        items = [MemoryItem(text=line, kind="graph") for line in flatten_results(results)]
        return MemoryRecall.from_items(pending + items, self.max_chars, header="Context about this user:")

    async def reset(self, user_id: str) -> None:
        self._buffer.pop(user_id, None)
        try:
            await self.cognee.forget(dataset=_dataset(user_id))
        except Exception as exc:
            if "not found" not in str(exc).lower():
                raise

    async def aclose(self) -> None:
        return None
