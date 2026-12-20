"""Build the configured memory backend (AGENT_MEMORY_BACKEND)."""

from __future__ import annotations

from langgraph.store.base import BaseStore, IndexConfig

from app.config import Settings, settings
from app.graph.nodes._llm_invoke import NodeLLMConfig, build_llm
from app.memory.base import MemoryBackend, NoMemory
from app.memory.embeddings import make_embed_fn

BACKENDS = ("none", "full_history", "vector", "consolidation", "langmem", "graphiti", "cognee")
STORE_BACKENDS = frozenset({"full_history", "vector", "consolidation", "langmem"})
INDEXED_BACKENDS = frozenset({"vector", "langmem"})


def store_index_config(cfg: Settings = settings) -> IndexConfig:
    """pgvector / InMemoryStore index for backends that search by meaning."""
    return IndexConfig(dims=cfg.embedding_dims, embed=make_embed_fn(), fields=["text", "content"])


def build_memory_backend(
    name: str | None = None, *, store: BaseStore | None = None, cfg: Settings = settings
) -> MemoryBackend:
    """Return a backend instance.

    Args:
        name: one of BACKENDS; None → AGENT_MEMORY_BACKEND.
        store: BaseStore for the store-based backends (AsyncPostgresStore in the app,
            InMemoryStore in the bench). Indexed backends need it built with
            store_index_config().

    Raises:
        ValueError: unknown name, or a store-based backend without a store.
    """
    name = name or cfg.memory_backend
    if name not in BACKENDS:
        raise ValueError(f"unknown memory backend {name!r}; choose from {BACKENDS}")
    if name == "none":
        return NoMemory()
    if name in STORE_BACKENDS and store is None:
        raise ValueError(f"memory backend {name!r} needs a BaseStore")

    k, max_chars = cfg.memory_recall_k, cfg.memory_max_context_chars
    memory_llm = build_llm(NodeLLMConfig(model=cfg.memory_llm_model, temperature=0.0))

    if name == "full_history":
        from app.memory.backends.store import FullHistoryMemory

        return FullHistoryMemory(store, recall_k=k, max_chars=max_chars)  # type: ignore[arg-type]
    if name == "vector":
        from app.memory.backends.store import VectorMemory

        return VectorMemory(store, recall_k=k, max_chars=max_chars)  # type: ignore[arg-type]
    if name == "consolidation":
        from app.memory.backends.consolidation import ConsolidationMemory, ProfileParams

        params = ProfileParams(
            habit_min_weeks=cfg.memory_habit_min_weeks,
            habit_min_span_days=cfg.memory_habit_min_span_days,
            phase_ttl_days=cfg.memory_phase_ttl_days,
        )
        return ConsolidationMemory(store, memory_llm, params=params, max_chars=max_chars)  # type: ignore[arg-type]
    if name == "langmem":
        from app.memory.backends.langmem_backend import LangMemMemory

        return LangMemMemory(store, memory_llm, recall_k=k, max_chars=max_chars)  # type: ignore[arg-type]
    if name == "graphiti":
        from app.memory.backends.graphiti_backend import GraphitiMemory

        return GraphitiMemory(recall_k=k, max_chars=max_chars)
    from app.memory.backends.cognee_backend import CogneeMemory

    return CogneeMemory(recall_k=k, max_chars=max_chars)
