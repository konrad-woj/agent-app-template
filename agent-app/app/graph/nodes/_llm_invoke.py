"""Centralised async LLM wrapper with timeout enforcement and retry logic.

All node functions that call the LLM must use llm_invoke_with_retry instead
of calling llm.ainvoke directly. This ensures:

  - Every call is bounded by AGENT_LLM_TIMEOUT_SECONDS (default 60s), or a
    per-node override stored in llm.metadata["timeout_seconds"].
    asyncio.TimeoutError is translated to LLMServiceUnavailableError so the
    dead-letter decorator can handle it uniformly.

  - Transient errors (rate limit, 5xx / service unavailable) are retried up to
    AGENT_LLM_MAX_RETRIES times (default 3), or a per-node override stored in
    llm.metadata["max_retries"], with exponential backoff capped at 30s.
    Non-transient errors (LLMError base, other exceptions) are re-raised immediately.

Example usage:
    response = await llm_invoke_with_retry(llm, state["messages"], config)

Node-level overrides:
    from app.graph.nodes._llm_invoke import NodeLLMConfig, build_llm
    llm = build_llm(NodeLLMConfig(thinking=True, timeout_seconds=120))

Per-node endpoints (mix local and hosted models in one graph):
    # Local OpenAI-compatible server (vllm-metal, vLLM, Unsloth Studio, Ollama, ...)
    NodeLLMConfig(model="openai/Qwen/Qwen3.5-0.8B", base_url="http://127.0.0.1:8000/v1")
    # Hosted provider at its default endpoint, key read from an env var by name
    NodeLLMConfig(model="anthropic/<model-id>", base_url=PROVIDER_DEFAULT_URL, api_key_env="ANTHROPIC_API_KEY")
"""

import asyncio
import os
import re
from dataclasses import dataclass

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from langchain_litellm import ChatLiteLLM
from litellm.exceptions import APIConnectionError, APIError, RateLimitError, ServiceUnavailableError
from logger import get_logger
from pydantic import BaseModel, ValidationError

from app.config import settings
from app.exceptions import LLMError, LLMRateLimitError, LLMServiceError, LLMServiceUnavailableError

logger = get_logger(__name__)


PROVIDER_DEFAULT_URL = ""
"""Pass as ``NodeLLMConfig.base_url`` to call the provider's own default endpoint (no ``api_base``)."""

NO_KEY_PLACEHOLDER = "no-key"
"""Key sent to a node's own base_url when it names no api_key_env (see NodeLLMConfig)."""


@dataclass
class NodeLLMConfig:
    """Per-node LLM overrides. Any field left None falls back to the global Settings value.

    Endpoint fields:
      base_url:     None inherits AGENT_LLM_BASE_URL. A URL points this node at another
                    OpenAI-compatible server. PROVIDER_DEFAULT_URL ("") sends no api_base, so
                    LiteLLM uses the provider's default endpoint for the model prefix.
      api_key_env:  Name of the environment variable holding this node's API key. The key itself
                    never lives in code. Only read when the node sets base_url.

    Keys stay paired with their endpoint, so one endpoint's key never reaches another host:
      - The global AGENT_LLM_API_KEY is sent only to the global AGENT_LLM_BASE_URL. If it is
        unset, LiteLLM falls back to OPENAI_API_KEY for that endpoint.
      - A node with its own URL and no api_key_env sends the placeholder NO_KEY_PLACEHOLDER.
        Without it, LiteLLM would fall back to standard variables such as OPENAI_API_KEY and
        send that key to the node's host. Local servers accept any key; set api_key_env for
        one that checks it.
      - PROVIDER_DEFAULT_URL without api_key_env lets LiteLLM read the provider's standard
        variable (e.g. ANTHROPIC_API_KEY), which then goes only to that provider's endpoint.
      - A global AGENT_LLM_BASE_URL with neither AGENT_LLM_API_KEY nor OPENAI_API_KEY set sends
        NO_KEY_PLACEHOLDER, so a keyless local server works with no key configured.
    """

    model: str | None = None
    temperature: float | None = None
    thinking: bool | None = None
    timeout_seconds: float | None = None
    max_retries: int | None = None
    base_url: str | None = None
    api_key_env: str | None = None


def _resolve_endpoint(cfg: NodeLLMConfig) -> tuple[str | None, str | None]:
    """Return (api_base, api_key) for a node, keeping each key paired with its own endpoint.

    Raises:
        ValueError: api_key_env is set without base_url, or names an unset/empty variable.
    """
    if cfg.base_url is None:
        if cfg.api_key_env is not None:
            raise ValueError(
                f"NodeLLMConfig.api_key_env={cfg.api_key_env!r} needs base_url; "
                "the global endpoint always uses AGENT_LLM_API_KEY"
            )
        # AGENT_LLM_BASE_URL="" means the provider's default endpoint, same as PROVIDER_DEFAULT_URL
        api_base = settings.llm_base_url or None
        api_key = settings.llm_api_key
        if api_base and api_key is None and not os.environ.get("OPENAI_API_KEY"):
            # Keyless local server: LiteLLM's OpenAI client refuses to send a request with no
            # key at all, so send the placeholder. OPENAI_API_KEY, when set, still wins (as before).
            api_key = NO_KEY_PLACEHOLDER
        return api_base, api_key

    if cfg.api_key_env is not None:
        api_key = os.environ.get(cfg.api_key_env) or None
        if api_key is None:
            raise ValueError(f"Environment variable {cfg.api_key_env!r} (NodeLLMConfig.api_key_env) is not set")
        return cfg.base_url or None, api_key
    if cfg.base_url == PROVIDER_DEFAULT_URL:
        return None, None
    return cfg.base_url, NO_KEY_PLACEHOLDER


def _thinking_kwargs(api_base: str | None, thinking: bool) -> dict[str, object]:
    """Request fields that switch a self-hosted model's thinking mode on or off.

    Only OpenAI-compatible servers that render a chat template (vLLM, vllm-metal, llama.cpp,
    Unsloth Studio, ...) understand these, so they are sent only when there is an api_base.
    A provider's own endpoint (PROVIDER_DEFAULT_URL) gets none: LiteLLM forwards unknown
    fields unchanged, and hosted APIs reject them.

    vLLM and llama.cpp read ``chat_template_kwargs``. The top-level ``enable_thinking`` is kept
    for servers that read it there; vLLM logs it as ignored.
    """
    if api_base is None:
        return {}
    return {"enable_thinking": thinking, "chat_template_kwargs": {"enable_thinking": thinking}}


def build_llm(override: NodeLLMConfig | None = None) -> ChatLiteLLM:
    """Construct a LangChain LLM, merging an optional per-node override onto global settings.

    Timeout and max_retries are stored in llm.metadata so llm_invoke /
    llm_invoke_with_retry can read them without changing their signatures.

    Args:
        override: Per-node config; None means use all global settings defaults.

    Raises:
        ValueError: the node's api_key_env is invalid (see _resolve_endpoint).
    """
    cfg = override or NodeLLMConfig()
    timeout = cfg.timeout_seconds if cfg.timeout_seconds is not None else settings.llm_timeout_seconds
    max_retries = cfg.max_retries if cfg.max_retries is not None else settings.llm_max_retries
    thinking = cfg.thinking if cfg.thinking is not None else settings.llm_thinking
    api_base, api_key = _resolve_endpoint(cfg)
    return ChatLiteLLM(
        model=cfg.model or settings.llm_model,
        api_base=api_base,
        api_key=api_key,
        temperature=cfg.temperature,
        streaming=True,  # required for astream_events to emit on_chat_model_stream chunks; ainvoke still returns a complete aggregated message so the non-streaming endpoint is unaffected
        model_kwargs=_thinking_kwargs(api_base, thinking),
        metadata={"timeout_seconds": timeout, "max_retries": max_retries},
    )


def _translate_exception(exc: Exception) -> LLMError | None:
    """Map known provider-level exceptions to the internal LLMError hierarchy.

    Returns None for unknown exceptions so they propagate unmasked.
    """
    if isinstance(exc, RateLimitError):
        return LLMRateLimitError(str(exc))
    if isinstance(exc, (ServiceUnavailableError, APIConnectionError)):
        return LLMServiceUnavailableError(str(exc))
    if isinstance(exc, APIError):
        return LLMServiceError(str(exc))
    if isinstance(exc, httpx.ConnectError):
        return LLMServiceUnavailableError(str(exc))
    return None


async def llm_invoke(
    llm: BaseChatModel,
    messages: list[AnyMessage],
    config: RunnableConfig,
) -> AnyMessage:
    """Single LLM call wrapped in a timeout.

    Reads timeout_seconds from llm.metadata if set; falls back to settings.

    Raises:
        LLMServiceUnavailableError: on timeout or connection failure.
        LLMRateLimitError: on 429 responses.
        LLMServiceError: on unexpected provider errors.
    """
    timeout = (llm.metadata or {}).get("timeout_seconds", settings.llm_timeout_seconds)
    try:
        return await asyncio.wait_for(
            llm.ainvoke(messages, config),
            timeout=timeout,
        )
    except TimeoutError as err:
        raise LLMServiceUnavailableError(f"LLM call timed out after {timeout}s") from err
    except LLMError:
        raise
    except Exception as err:
        translated = _translate_exception(err)
        if translated is not None:
            raise translated from err
        raise


async def llm_invoke_with_retry(
    llm: BaseChatModel,
    messages: list[AnyMessage],
    config: RunnableConfig,
) -> AnyMessage:
    """LLM call with exponential-backoff retry for transient errors.

    Reads max_retries from llm.metadata if set; falls back to settings.
    Retries on LLMRateLimitError or LLMServiceUnavailableError. All other
    LLMError subclasses are re-raised immediately without retrying.

    Raises:
        LLMRateLimitError | LLMServiceUnavailableError: after all retries exhausted.
        LLMServiceError: immediately on non-retryable provider error.
    """
    _retryable = (LLMRateLimitError, LLMServiceUnavailableError)
    max_retries = (llm.metadata or {}).get("max_retries", settings.llm_max_retries)
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            return await llm_invoke(llm, messages, config)
        except _retryable as err:
            last_err = err
            if attempt < max_retries:
                wait = min(2**attempt, 30)
                logger.warning(
                    "LLM transient error, retrying",
                    attempt=attempt + 1,
                    wait_seconds=wait,
                    error=str(err),
                )
                await asyncio.sleep(wait)
        except LLMError:
            raise

    raise last_err  # type: ignore[misc]


# Models commonly wrap JSON in a ```json ... ``` fence despite "JSON only" instructions;
# strip it before validation so a formatting quirk isn't conflated with a genuinely bad answer.
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL)


def _strip_code_fences(text: str) -> str:
    match = _CODE_FENCE_RE.match(text.strip())
    return match.group(1) if match else text


def parse_structured[T: BaseModel](raw: str, schema: type[T]) -> T | None:
    """Parse an LLM response's raw text content as `schema`; return None on parse failure.

    Every node that prompts an LLM for structured JSON follows the same
    call-then-parse shape; this factors out just the parsing step so each
    caller keeps its own fallback behaviour for the None case. A surrounding
    markdown code fence is stripped first.
    """
    try:
        return schema.model_validate_json(_strip_code_fences(raw))
    except (ValidationError, ValueError):
        return None
