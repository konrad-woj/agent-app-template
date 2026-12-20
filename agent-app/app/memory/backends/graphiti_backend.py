"""Graphiti (Zep's open-source temporal knowledge graph) on FalkorDB.

Each user message becomes an episode with its real timestamp. Graphiti's LLM
extracts entities and facts, and when a new fact contradicts an old one it sets
the old edge's ``invalid_at`` instead of deleting it (bi-temporal model). Recall
is Graphiti's hybrid search (BM25 + vector, RRF), restricted to the user's
``group_id``, minus facts that were invalid at ``at``.

Local setup: an OpenAI-compatible LLM endpoint with JSON output (the app's
AGENT_LLM_* settings), an embeddings endpoint (AGENT_EMBEDDING_*), and FalkorDB,
either embedded (AGENT_GRAPH_DB_PATH=./.graphiti.db, no Docker) or a server:
    docker run -p 6379:6379 falkordb/falkordb
No API key is needed for local endpoints: a placeholder is sent.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime

from app.config import settings
from app.memory.base import MemoryItem, MemoryRecall, Observation

# graphiti-core sends anonymous usage events to PostHog unless this is false; user memory stays local.
os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")

_LOCAL_KEY = "no-key"


def _group_id(user_id: str) -> str:
    # Graphiti allows only letters, digits, dashes and underscores in group ids.
    return re.sub(r"[^A-Za-z0-9_-]", "_", user_id)


def _aware(d: datetime) -> datetime:
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def _strip_provider(model: str) -> str:
    # LiteLLM ids carry a provider prefix ("openai/<model>"); the OpenAI client wants the bare name.
    return model.split("/", 1)[1] if model.startswith("openai/") else model


class GraphitiMemory:
    name = "graphiti"

    def __init__(self, *, recall_k: int, max_chars: int) -> None:
        from graphiti_core import Graphiti
        from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
        from graphiti_core.driver.falkordb_driver import FalkorDriver
        from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
        from graphiti_core.llm_client.config import LLMConfig
        from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

        self.recall_k = recall_k
        self.max_chars = max_chars
        model = _strip_provider(settings.memory_llm_model or settings.llm_model)
        llm_config = LLMConfig(
            api_key=settings.llm_api_key or _LOCAL_KEY,
            model=model,
            small_model=model,
            base_url=settings.llm_base_url or None,
            temperature=0.0,
        )
        embedder = OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                api_key=_LOCAL_KEY,
                embedding_model=_strip_provider(settings.embedding_model),
                embedding_dim=settings.embedding_dims,
                base_url=settings.embedding_base_url,
            )
        )
        if settings.graph_db_path:
            # Embedded FalkorDB (falkordblite): a local file, no server.
            from redislite.async_falkordb_client import AsyncFalkorDB

            driver = FalkorDriver(falkor_db=AsyncFalkorDB(settings.graph_db_path))  # type: ignore[arg-type]
        else:
            driver = FalkorDriver(host=settings.graph_db_host, port=settings.graph_db_port)
        self.graphiti = Graphiti(
            graph_driver=driver,
            llm_client=OpenAIGenericClient(config=llm_config),
            embedder=embedder,
            # Constructed because Graphiti requires one; the default search() recipe (RRF) never calls it.
            cross_encoder=OpenAIRerankerClient(config=llm_config),
        )
        self._ready = False

    async def _ensure_ready(self) -> None:
        if not self._ready:
            await self.graphiti.build_indices_and_constraints()
            self._ready = True

    async def observe(self, obs: Observation) -> None:
        if obs.role != "user":
            return
        from graphiti_core.nodes import EpisodeType

        await self._ensure_ready()
        await self.graphiti.add_episode(
            name=f"{obs.session_id}",
            episode_body=f"User: {obs.text}",
            source_description="message from the user to the research assistant",
            reference_time=_aware(obs.at),
            source=EpisodeType.message,
            group_id=_group_id(obs.user_id),
        )

    async def end_session(self, user_id: str, session_id: str, at: datetime) -> None:
        return None

    async def recall(self, user_id: str, query: str, at: datetime, session_id: str | None = None) -> MemoryRecall:
        await self._ensure_ready()
        now = _aware(at)
        edges = await self.graphiti.search(query, group_ids=[_group_id(user_id)], num_results=self.recall_k * 2)
        items: list[MemoryItem] = []
        for e in edges:
            valid_at = getattr(e, "valid_at", None)
            invalid_at = getattr(e, "invalid_at", None)
            if invalid_at is not None and _aware(invalid_at) <= now:
                continue  # superseded before the time we're asking about
            if valid_at is not None and _aware(valid_at) > now:
                continue
            since = f" (since {valid_at.date().isoformat()})" if valid_at else ""
            items.append(MemoryItem(text=f"{e.fact}{since}", kind="fact", valid_from=valid_at, valid_to=invalid_at))
            if len(items) >= self.recall_k:
                break
        return MemoryRecall.from_items(
            items, self.max_chars, header="Facts about this user from earlier conversations:"
        )

    async def reset(self, user_id: str) -> None:
        from graphiti_core.utils.maintenance.graph_data_operations import clear_data

        await self._ensure_ready()
        await clear_data(self.graphiti.driver, group_ids=[_group_id(user_id)])

    async def aclose(self) -> None:
        await self.graphiti.close()
