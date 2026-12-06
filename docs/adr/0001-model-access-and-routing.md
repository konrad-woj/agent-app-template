# ADR 0001: Model access and routing: keep a thin client, make vLLM Semantic Router an opt-in profile

- **Status:** Proposed
- **Date:** 2026-12-06
- **Deciders:** template maintainers
- **Research:** [docs/research/2026-12-llm-routing-and-agent-best-practices.md](../research/2026-12-llm-routing-and-agent-best-practices.md)

## Context

The template teaches new developers how to build real-world agentic apps. Today:

- Every LLM call goes through `build_llm()` in `agent-app/app/graph/nodes/_llm_invoke.py`, which uses
  the LiteLLM SDK (`ChatLiteLLM`). `NodeLLMConfig` lets a node pick its own model, temperature,
  thinking mode, timeout and retries.
- `api_base` and `api_key` are **global** (`AGENT_LLM_BASE_URL`, `AGENT_LLM_API_KEY`). A node can
  change the model name, but every node calls the **same endpoint**. One node can't run on a local
  model while another calls a hosted API.
- The local default is an MLX build of Qwen3.6-35B-A3B served by Unsloth Studio on `:8888`.
- Decision models (guard, routing, PII) are planned in `agent-app/PLAN-decision-models.md`, which
  already uses vLLM-SR's Vela models directly, not through the Router.
- Deployment targets: an Apple Silicon Mac (demo), Docker Compose on one box, AWS EKS with GPUs, and
  AWS EKS on CPU with hosted model APIs.

The question: should the template switch to vLLM Semantic Router (vLLM-SR) v0.5 "Ariadne"
(released 2026-12-02) to manage local and remote LLMs and decision models?

## Options considered

| | Option | Summary |
|---|---|---|
| A | **Replace LiteLLM with vLLM-SR** | All model traffic goes through the Router at `:8899`. The app calls `vllm-sr/auto` or named models, and the Router chooses. |
| B | **Thin client by default + vLLM-SR as an opt-in profile** | Keep one OpenAI-compatible client boundary in the app. Fix per-node endpoints. Ship a documented `routing` profile that puts vLLM-SR in front for people who want to measure it. |
| C | **Status quo** | Keep LiteLLM as is. |

## Decision

**Option B.** Do not make vLLM-SR the default gateway of the template now.

1. **Keep explicit, per-node model choice as the taught default.** In a LangGraph app the graph
   already knows what each call is for: planner, researcher, critic, writer, guard. Choosing the
   model in node config is deterministic, testable and readable. A content-based router in front
   adds a second, opaque decision on top of one the code already made.
2. **Let each node choose its endpoint, not just its model name.** Add `base_url` and
   `api_key_env` to `NodeLLMConfig`, or a small named-profile table such as `local`, `hosted`
   and `router`. This makes "local and remote side by side" work with no new infrastructure.
3. **Recommend vllm-metal as the Mac serving engine, alongside Unsloth Studio.** It gives
   continuous batching, paged KV, prefix caching, structured outputs and tool-call parsing behind
   the OpenAI API, and the same `vllm serve` CLI runs on the EKS GPU nodes. This is the part of the
   two linked posts that helps the template most.
4. **Ship vLLM-SR as an opt-in `routing` profile.** It's a Compose profile and a short doc pointing
   `AGENT_LLM_BASE_URL` at the Router. It's framed as an experiment to *measure against fixed-tier
   baselines*, not as a default.
5. **Harden the LiteLLM dependency now.** LiteLLM was compromised twice in 2026 (v1.82.7/1.82.8 in
   March, v1.107.0 on 2026-10-21). The lockfile pins 1.86.0, which is not affected, but
   `pyproject.toml` only has a floor (`litellm>=1.70`). Exclude the bad versions, keep hash-locked
   installs, and add a release cooldown. Separately, evaluate dropping LiteLLM for a plain
   OpenAI-compatible client, since every target already speaks that API.

## Rationale

**Routing evidence doesn't yet justify a router as the default.**
- An independent common-protocol evaluation of four open-source routers (arXiv 2608.14641, Jul 2026)
  found vLLM-SR was the only router whose choices varied with the prompt. It still had the highest
  success rate on none of RouterBench, BFCL v4, tau2-bench or WebArena. Its gains "track
  selected-tier composition more closely than demonstrated task-specific targeting."
- "Dynamic LLM Routers are Often Misguided" (arXiv 2610.02762, Oct 2026) tested six commercial
  routers. At matched cost, none beat random choice between two well-chosen models.
- vLLM-SR's own headline results (+10.2 pts MMLU-Pro, −47% latency, −48.5% tokens) come from the
  2025 paper and predate v0.5. The v0.5 release post gives no accuracy, latency or throughput
  numbers.

**Churn and footprint are wrong for a starter template.**
- Five minor releases in 2026: v0.1 (Jan), v0.2 (Mar), v0.3 (Jun), v0.4 (Sep), v0.5 (Dec). v0.5 is
  a breaking schema change with a migration tool. The docs follow `main`/dev by default.
- On macOS the Router runs in Docker **on the CPU only**. The default decision model `vela3-fast`
  holds about 7 GB once loaded, and the docs say to give the Router about 12 GiB. Add a 35B-A3B
  4-bit model (about 18–20 GB of weights, estimated) plus Postgres, and a 32 GB Mac runs out of
  room. Our planned CPU decision model, Vela-2.0-0.3B, measured 79 ms p50 on 12 CPU cores. The
  docs give no CPU latency for `vela3-fast`.
- Setup is a dashboard flow: admin account, models, routes, activate. That's a lot of moving parts
  between a learner and their first agent call.

**Where vLLM-SR is a good fit, and why we keep a door open.**
- Callers that *can't* label their own calls, like coding agents (`vllm-sr connect claude-code`),
  or many apps sharing one platform gateway on EKS.
- Operations features we would otherwise build: a routing record per request, cost with a stated
  baseline, spend budgets, Shadow Dispatch, PII masking before the provider, and fail-closed
  jailbreak/PII rules.
- It serves an OpenAI-compatible API, so Option B's profile costs us almost nothing to keep.

## Consequences

**Positive**
- The default path stays one process plus an OpenAI-compatible model server, debuggable from the
  code alone.
- Per-node endpoints unlock local-plus-hosted mixes now, and on every target.
- One serving engine (vLLM) from Mac to EKS GPU, with one set of flags to teach.
- vLLM-SR can be evaluated honestly against fixed-tier baselines using the existing evals harness.

**Negative / risks**
- We skip vLLM-SR's built-in cost record and Shadow Dispatch on the default path. Langfuse covers
  traces and cost, but not counterfactual routing.
- vllm-metal is young. Prefix caching for hybrid (GDN) models is experimental and doesn't combine
  with speculative decoding. MTP is Gemma-only with greedy sampling.
- Staying on LiteLLM keeps a dependency with a recent supply-chain history until the follow-up
  evaluation is done.

## Revisit when

- vLLM-SR beats an "always mid-tier" and a two-model random baseline on **our** eval set
  (`agent-app/evals`) at matched cost, across two consecutive minor releases.
- vLLM-SR's configuration schema survives a minor release without a breaking migration.
- macOS host GPU support for the Router's model runtime lands (vLLM-SR issue #4636).

## Follow-ups

1. ~~Add `base_url` / `api_key_env` (or named profiles) to `NodeLLMConfig`, with tests.~~ Done:
   per-node `base_url` and `api_key_env`; keys stay paired with their endpoint.
2. ~~Add a `vllm-metal` local recipe next to Unsloth Studio in `agent-app/README.md`.~~ Done (Option C).
3. Add `docker compose --profile routing` for vLLM-SR plus a doc and an eval comparison script
   (fixed-tier vs router).
4. ~~Constrain `litellm` in `agent-app/pyproject.toml` (exclude 1.82.7, 1.82.8 and 1.107.0)~~ Done.
   ~~Release cooldown~~ Done: `[tool.uv] exclude-newer = "30 days"` in both packages.
   Still open: an issue on replacing it with a plain OpenAI-compatible client.
5. Note in `PLAN-decision-models.md`: vllm-metal now serves Decision 3.0 (text-only
   choice/yes-no/score) on MLX. That's a possible Mac GPU path for Track A.
