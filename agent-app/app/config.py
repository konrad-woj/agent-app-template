"""Application-wide settings loaded from environment variables or a .env file.

Pydantic-settings reads env vars with the AGENT_ prefix automatically.

Example .env:
    AGENT_LOCALE=en
    AGENT_DB_URI=postgresql://postgres:postgres@localhost:5433/langgraph
    AGENT_LLM_MODEL=openai/unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit
    AGENT_LLM_BASE_URL=http://127.0.0.1:8888/v1
    AGENT_LLM_API_KEY=your-api-key-here
    AGENT_LLM_THINKING=false
    AGENT_LLM_TIMEOUT_SECONDS=60
    AGENT_LLM_MAX_RETRIES=3
    AGENT_MCP_SERVER_URL=http://localhost:8001/mcp
    AGENT_MAX_REFLECTION_ATTEMPTS=5
    AGENT_MAX_REACT_STEPS=10
    AGENT_GUARD_MODEL=fastino/gliguard-LLMGuardrails-300M
    AGENT_GUARD_DEVICE=cpu
    AGENT_APP_HOST=0.0.0.0
    AGENT_APP_PORT=8000
    AGENT_MCP_HOST=0.0.0.0
    AGENT_MCP_PORT=8001
    LOG_LEVEL=INFO
    LOG_ENV=production
"""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    locale: str = Field(
        default="en",
        description="Locale directory under app/prompts/ used to load node prompts (e.g. 'en').",
    )
    db_uri: str = Field(
        default="postgresql://postgres:postgres@localhost:5433/langgraph",
        description="PostgreSQL connection string for LangGraph checkpointer.",
    )
    db_pool_max_size: int = Field(
        default=20,
        description="Maximum connections in the checkpointer's AsyncConnectionPool.",
    )
    llm_model: str = Field(
        default="openai/unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit",
        description="LiteLLM model identifier (e.g. 'openai/unsloth/Qwen3.6-35B-A3B-UD-MLX-4bit', 'gpt-5-mini').",
    )
    llm_base_url: str = Field(
        default="http://127.0.0.1:8888/v1",
        description="Base URL for the LLM provider (Unsloth Studio OpenAI-compatible endpoint).",
    )
    llm_api_key: str | None = Field(
        default=None,
        description="API key passed to the LLM provider. Works for any backend: Unsloth Studio, Ollama, Gemini, OpenAI, etc.",
    )
    llm_thinking: bool = Field(
        default=False,
        description="Enable extended thinking mode. False by default; set to true to activate chain-of-thought.",
    )
    llm_timeout_seconds: float = Field(
        default=60.0,
        description="Per-call timeout in seconds for LLM invocations. asyncio.TimeoutError is translated to LLMServiceUnavailableError.",
    )
    llm_max_retries: int = Field(
        default=3,
        description="Maximum retries for transient LLM errors (rate limit, 5xx). Uses exponential backoff capped at 30s.",
    )
    mcp_server_url: str = Field(
        default="http://localhost:8001/mcp",
        description="URL of the fastmcp tool server (streamable-http endpoint).",
    )
    mcp_connect_timeout_seconds: float = Field(
        default=10.0,
        description="Per-attempt timeout in seconds for connecting to the MCP server and listing tools.",
    )
    mcp_tool_call_timeout_seconds: float = Field(
        default=30.0,
        description="Per-call timeout in seconds for invoking an MCP tool (e.g. fact_check) from within a node.",
    )
    max_reflection_attempts: int = Field(
        default=5,
        description="Hard ceiling on reflection critic/refiner iterations. Loop exits on quality pass or when this limit is reached.",
    )
    max_react_steps: int = Field(
        default=10,
        description="Hard ceiling on ReAct tool-call iterations. Routes to writer when reached even if model still emits tool_calls.",
    )
    max_pipeline_steps: int = Field(
        default=50,
        description=(
            "LangGraph recursion_limit: maximum supersteps across the entire pipeline per invocation. "
            "Worst-case for this graph is ~26 (react=10 + reflection=10 + ~6 other nodes); "
            "50 is generous for normal runs while still bounding runaway execution."
        ),
    )
    web_search_max_results: int = Field(
        default=10,
        description="Server-side cap on max_results for web_search and fact_check MCP tools.",
    )
    guard_model: str = Field(
        default="fastino/gliguard-LLMGuardrails-300M",
        description="HuggingFace model name for the GLiGuard guardrail (GLiNER2-based).",
    )
    guard_device: str = Field(
        default="cpu",
        description="Device for GLiGuard inference: 'cpu', 'cuda', or 'mps'.",
    )
    guard_timeout_seconds: float = Field(
        default=10.0,
        description="Per-call timeout in seconds for GLiGuard classification calls. Exceeding it raises GuardTimeoutError.",
    )
    guard_max_concurrency: int = Field(
        default=4,
        description=(
            "Maximum concurrent GLiGuard inference calls across all requests. "
            "Bounds RAM/VRAM use under concurrent traffic; excess calls queue on a semaphore."
        ),
    )
    guard_load_timeout_seconds: float = Field(
        default=120.0,
        description=(
            "Per-attempt timeout in seconds for downloading/loading the GLiGuard model at startup. "
            "A stuck download is retried up to guard_load_retries times before startup fails."
        ),
    )
    guard_load_retries: int = Field(
        default=3,
        description="Number of attempts to load the GLiGuard model at startup before startup fails.",
    )
    readiness_check_timeout_seconds: float = Field(
        default=3.0,
        description="Timeout in seconds for the /ready endpoint's database connectivity check.",
    )
    api_key: str | None = Field(
        default=None,
        description=(
            "API key for X-API-Key header authentication. When unset, all requests are allowed (local dev / tests)."
        ),
    )
    rate_limit: str | None = Field(
        default=None,
        description=(
            "slowapi rate limit string applied to graph-invoking endpoints, e.g. '20/minute'. "
            "When unset, rate limiting is disabled."
        ),
    )
    sse_keepalive_seconds: int = Field(
        default=15,
        description=(
            "Interval in seconds between SSE keepalive ping frames. "
            "Prevents reverse proxies from closing idle connections during long graph runs."
        ),
    )
    app_host: str = Field(default="0.0.0.0", description="Bind host for the FastAPI app.")
    app_port: int = Field(default=8000, description="Bind port for the FastAPI app.")
    mcp_host: str = Field(default="0.0.0.0", description="Bind host for the MCP tool server.")
    mcp_port: int = Field(default=8001, description="Bind port for the MCP tool server.")
    graceful_shutdown_timeout_seconds: int = Field(
        default=25,
        description=(
            "On SIGTERM, uvicorn stops accepting new connections and waits up to this many "
            "seconds for in-flight requests to finish before forcibly cancelling them and closing "
            "the Postgres connection pool. Keep this below the deployment's terminationGracePeriodSeconds "
            "(k8s default 30s) so the process exits cleanly on its own instead of being SIGKILLed."
        ),
    )

    # ── Long-term memory (Phase 8, see PLAN.md and app/memory/) ──────────────
    memory_backend: Literal["none", "full_history", "vector", "consolidation", "langmem", "graphiti", "cognee"] = Field(
        default="none",
        description=(
            "Cross-thread user memory backend. 'none' adds no memory nodes to the graph. "
            "langmem/graphiti need the memory-langmem / memory-graphiti extras; cognee runs in an overlay "
            "(see pyproject.toml)."
        ),
    )
    memory_recall_k: int = Field(default=8, description="Maximum memory items recalled per turn.")
    memory_max_context_chars: int = Field(
        default=2000,
        description="Hard cap on the rendered memory block injected into the planner and writer prompts.",
    )
    memory_timeout_seconds: float = Field(
        default=30.0,
        description="Per-call timeout for memory recall and write. A timeout or error never fails the turn.",
    )
    memory_llm_model: str | None = Field(
        default=None,
        description="LiteLLM model id for memory extraction (consolidation, langmem, graphiti, cognee). None → AGENT_LLM_MODEL.",
    )
    embedding_model: str = Field(
        default="openai/nomic-embed-text",
        description="LiteLLM embedding model id for the vector/langmem backends and Graphiti/Cognee embedders.",
    )
    embedding_base_url: str | None = Field(
        default="http://127.0.0.1:11434/v1",
        description="OpenAI-compatible embeddings endpoint (default: local Ollama). None → provider default.",
    )
    embedding_dims: int = Field(default=768, description="Embedding vector size (nomic-embed-text: 768).")
    memory_habit_min_weeks: int = Field(
        default=3,
        description="consolidation backend: distinct ISO weeks a pattern must appear in before it counts as a habit.",
    )
    memory_habit_min_span_days: int = Field(
        default=21,
        description=(
            "consolidation backend: two or more sightings at least this many days apart also count as a habit, "
            "so monthly or quarterly work cycles qualify."
        ),
    )
    memory_phase_ttl_days: int = Field(
        default=14,
        description="consolidation backend: a phase stays active this many days after it was last seen.",
    )
    graph_db_host: str = Field(default="localhost", description="FalkorDB host for the graphiti backend.")
    graph_db_port: int = Field(default=6379, description="FalkorDB port for the graphiti backend.")
    graph_db_path: str | None = Field(
        default=None,
        description=(
            "File path for an embedded FalkorDB (falkordblite) instead of a server; no Docker needed. "
            "When set, graph_db_host/port are ignored."
        ),
    )


settings = Settings()
