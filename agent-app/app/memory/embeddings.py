"""Embedding function for the BaseStore-backed memory backends (vector, langmem).

Uses LiteLLM so any OpenAI-compatible embeddings endpoint works; the default
(AGENT_EMBEDDING_MODEL / AGENT_EMBEDDING_BASE_URL) is nomic-embed-text on a local
Ollama. Same key-pairing rule as app/graph/nodes/_llm_invoke.py: a custom
endpoint never receives a provider key from the environment.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence

from app.config import settings

type AEmbedFn = Callable[[Sequence[str]], Awaitable[list[list[float]]]]

_LOCAL_KEY = "no-key"


def make_embed_fn(model: str | None = None, base_url: str | None = None) -> AEmbedFn:
    """Return an async ``texts -> vectors`` function for langgraph's IndexConfig(embed=...)."""
    model = model or settings.embedding_model
    api_base = settings.embedding_base_url if base_url is None else base_url

    async def embed(texts: Sequence[str]) -> list[list[float]]:
        import litellm

        if not texts:
            return []
        response = await litellm.aembedding(
            model=model,
            input=list(texts),
            api_base=api_base or None,
            api_key=_LOCAL_KEY if api_base else None,
        )
        return [row["embedding"] for row in response.data]

    return embed
