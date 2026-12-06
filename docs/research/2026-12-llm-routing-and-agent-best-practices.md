# LLM routing, local serving and agent best practices: research notes (December 2026)

Research behind [ADR 0001](../adr/0001-model-access-and-routing.md). Gathered 2026-12-06.

**How to read the evidence labels**

- **Primary:** read directly from the project's own release post, README, docs source or the paper.
- **Independent:** a third-party paper or benchmark that doesn't come from the project itself.
- **Secondary:** only seen through search summaries or vendor roundups; treat as a lead, not a fact.

---

## 1. vLLM Semantic Router v0.5 "Ariadne" (2026-12-02)

Sources (primary): [release post](https://vllm.ai/blog/2026-12-02-v0.5-vllm-sr-ariadne-release),
[README](https://github.com/vllm-project/semantic-router), docs source in the repo under
`website/docs/` (quickstart, gateway modes, choose-a-model, migrate-to-v0-5),
[perf/README](https://github.com/vllm-project/semantic-router/blob/main/perf/README.md).

**What it is.** It calls itself "an open, programmable decision layer for models and compute." The
Router sits between your harness and many backends (vLLM, Ollama, any OpenAI-compatible endpoint,
Anthropic) and picks or combines models per call according to "recipes."

**What changed in v0.5**
- **One decision model for every judgment.** You write typed questions (choice, yes/no, score, set,
  span, plus box/track for images and video). A decision model returns probabilities, and rules
  route on them. The default is `vela3-fast` on the CPU. `escalate` replaces the old
  confidence/cascade algorithms.
- **Standalone by default.** The Router serves the OpenAI-compatible API itself on `:8899`. Envoy is
  optional (`--gateway extproc`). One built-in runtime, `vllm-srun`, replaces the Candle, ONNX
  Runtime and OpenVINO bindings and runs on CPU, AMD Instinct and NVIDIA.
- **Coding-agent gateway.** `vllm-sr connect` wires Claude Code, Codex or Pi to the Router. The
  "agent" signal tells main, subagent, compaction and auxiliary calls apart.
- **Plugins:** `context`, `response_guard`, `tools` and a new `masking` plugin, which replaces PII
  with placeholders before a provider sees it and blocks the request if its detector is missing.
  Jailbreak and PII rules fail closed by default.
- **Cost and evidence:** each record carries cost, a stated baseline and the saving. Spend budgets
  apply per run and per user. Shadow Dispatch tries alternative candidates, and `recipe-lab`
  proposes and verifies routing changes on `sr-bench`.
- **Breaking release.** Config schema v0.5. `vllm-sr config migrate` rewrites old configs, and some
  forms (for example `image_gen`) can't be migrated.

**Footprint (primary, docs).**
- `vllm-sr serve` runs the Router, a Dashboard on `:8700` and a model runtime in Docker. It needs
  about 5 GB of disk plus 1–1.5 GB per built-in model, and Python 3.10+.
- `vela3-fast` holds **about 7 GB** once loaded; the docs say to give the Router **about 12 GiB**.
- **macOS: CPU only.** Docker's Linux VM gets no Metal. Host GPU support is tracked in issue #4636.
- First setup is a Dashboard flow: admin user, connect models, choose routing, choose decision
  model, activate.
- Published CPU latency: Vela-2.0-0.3B is 79 ms p50 on 12 CPU cores; Vela-2.0-0.8B is about 3 s;
  Decision 2.0 Kai-0.6B answers two questions in about 0.2 s on 16 cores. **`vela3-fast`: "Not
  measured."**

**Maturity (primary).** Releases: v0.1 (2026-01-05), v0.2 (03-10), v0.3 (06-05), v0.4 (09-24),
v0.5 (12-02). v0.5 had 1,339 commits from 137 contributors. The team launched Semantic Router Labs
(AMD-led) on 2026-11-26. Very active, with a breaking release each quarter.

**Benchmarks.**
- *Project (primary, 2025):* "When to Reason" (arXiv 2510.08731): MMLU-Pro accuracy +10.2 pts,
  latency −47.1%, tokens −48.5% vs direct vLLM. This predates v0.5.
- *v0.5 post:* no accuracy, latency or throughput numbers. `perf/` holds Go micro-benchmarks for
  hot paths, explicitly "not end-to-end quality or load benchmarks."
- *Independent:* see section 3.

## 2. vllm-metal (v0.28.0 announced 2026-09-22; v0.29.0 on Homebrew)

Sources (primary): [announcement](https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0),
[README](https://github.com/vllm-project/vllm-metal). Independent:
[SiliconBench, arXiv 2609.19169](https://arxiv.org/abs/2609.19169) (NeurIPS 2026 E&D track).

**Important:** vllm-metal is **a vLLM serving engine for Apple Silicon**. It isn't part of vLLM-SR,
and vLLM-SR's own runtime runs CPU-only on macOS. "MLX for local demos" means: run your *LLM* with
vllm-metal, and point your app (or a router) at it.

- It's upstream vLLM's scheduler, paged KV, chunked prefill and OpenAI frontend (streaming,
  tool-call parsing), with mlx_lm layers and a custom paged varlen Metal attention kernel.
- Install: `brew tap vllm-project/vllm-metal …` then `vllm serve <model>`. Needs macOS 15+.
- Features: LoRA, structured outputs, speculative decoding (Gemma 4 MTP, draft models, n-gram),
  GGUF, Qwen3.5/3.6/3.8 hybrid models, pipeline parallelism across Macs, and experimental VLMs,
  embeddings, reranking and STT.
- Since Nov 2026 it also serves **Decision 3.0 (D3) on MLX** for text-only choice, yes/no and score
  questions. That's relevant to `PLAN-decision-models.md` Track A.
- `--gpu-memory-utilization` sets a fixed memory budget. The default is 0.92, so lower it on a
  laptop.

**Performance.**
- *Vendor-run, SiliconBench agent split on an M5 Pro 64 GB:* on Qwen3.6-35B-A3B 4-bit (the
  template's default model family), a ragged 8-request batch took 3.64 s vs 10.99 s for mlx_lm.
  vllm-metal had the lowest TTFT and latency at concurrency 2–4 on Qwen3.8-27B.
- *Independent (SiliconBench):* nine Apple Silicon engines were tested. Only vllm-metal more than
  doubled throughput from concurrency 1 to 16, and only three stacks passed the completion,
  fidelity and model-coverage gates. "Explicit memory budgets do not guarantee memory headroom."
  CUDA vLLM and SGLang still scale better.

**Limitations (primary).** Hybrid-model prefix caching ("align mode") is experimental and doesn't
combine with speculative decoding. MTP is Gemma 4 only, with greedy sampling and
`--no-async-scheduling`.

**Why it matters for the template.** The research graph fans out (`Send` API), so a Mac serving
several requests at once is the normal case, not an edge case. vllm-metal is built for exactly
that, and it lets us teach **one engine and one CLI from laptop to EKS GPU**.

## 3. Does routing pay off? Independent evidence

| Study | Finding |
|---|---|
| [Task- and Session-Level Model Routing, arXiv 2608.14641](https://arxiv.org/abs/2608.14641) (Jul 2026) | Four open-source routers on RouterBench, BFCL v4, tau2-bench and WebArena (290 tasks, 2,610 locked outcomes). Three routers emit near-constant tiers; only vLLM-SR varies with content, yet it had the highest success rate on none of the four. No task-specific advantage over a share-matched content-blind allocation. Recommends fixed-tier baselines as required controls. |
| [Dynamic LLM Routers are Often Misguided, arXiv 2610.02762](https://arxiv.org/abs/2610.02762) (Oct 2026) | Six commercial routers, 14 settings: none beat random choice between two well-chosen models at matched cost. Some trailed by more than 10 points. Failure patterns: difficulty blindness, length reversal, routing by a query's source, and poorly chosen rosters. "A well-chosen roster leaves little to route." |
| [Routing Should Pay for Itself, arXiv 2609.37402](https://arxiv.org/abs/2609.37402) (Sep 2026) | Routers must also recover the cost of the supervision used to train them. Break-even volume matters. |
| [RouterArena, arXiv 2510.00202](https://arxiv.org/abs/2510.00202) | Open router leaderboard. Secondary summaries put vLLM-SR third (74.86); entries are mostly self-submitted. |
| Cascades (cited in `PLAN-decision-models.md`) | vLLM-SR's Kai→Vega cascade went from 65.8% to 82.3% (large model alone: 87.9%), with about 54% estimated savings. Jev-as-a-Judge recovered about 99–100% of frontier-judge accuracy at 41–76% of the cost. |

**Takeaway.** *Cascades* on typed, bounded decisions are supported by the evidence. Send cheap
first, escalate on low confidence, and measure calibration. *Open-ended content routing* across
an LLM roster doesn't yet reliably beat a fixed, well-chosen tier. Teach the cascade. Teach the
router as something you **measure against a fixed-tier baseline before you trust it.**

## 4. Gateway landscape

| Gateway | Notes | Evidence |
|---|---|---|
| **LiteLLM** (current) | Widest provider coverage, Python. **Compromised twice in 2026:** v1.82.7/1.82.8 on 2026-03-24 (via a poisoned Trivy GitHub Action that leaked the PyPI token) and v1.107.0 on 2026-10-21 (stolen GitHub CLI OAuth tokens, malicious PyPI wheels and Docker image, credential stealer). The template lock pins 1.86.0, which is not affected. | Secondary/news: [LiteLLM security update](https://docs.litellm.ai/blog/security-update-march-2026), [Help Net Security](https://www.helpnetsecurity.com/2026/10/22/litellm-compromised-supply-chain-attack-pypi-docker/), [Datadog Security Labs](https://securitylabs.datadoghq.com/articles/litellm-compromised-pypi-docker/) |
| **Agent Router** (formerly Envoy AI Gateway) | Joined the Agentic AI Foundation in Sept 2026. Envoy data plane, Kubernetes CRDs, `aigw` CLI, MCP routing, 1.x API stability commitment. A good fit for the EKS platform layer. | Secondary: [AAIF announcement](https://aaif.io/blog/agent-router-joins-aaif) |
| **Bifrost** | Go, low overhead in vendor and third-party benchmarks; roundups are often written by its vendor. | Secondary, vendor-heavy: [Vercel overview](https://vercel.com/i/open-source-ai-gateways) |
| **vLLM-SR** | Semantic decisions, guards, masking, cost evidence; heavy and fast-moving (section 1). | Primary |

**Lesson for teaching.** An AI gateway holds every provider key, so it's a high-value
supply-chain target. Whatever gateway you pick: hash-locked installs, exclude known-bad versions,
wait before adopting fresh releases, and keep keys scoped per environment.

## 5. Recommended curriculum: "real-world agentic apps, 2027 edition"

These are the practices we'd teach new developers in this template. Most are already in the code;
new or changed items are marked **(new)**.

1. **Start with a workflow graph, not a free-roaming agent.** Explicit nodes, bounded loops and
   step ceilings (already in `agent-lib`). Add autonomy (ReAct) only inside a node that needs it.
2. **The graph is your first router.** Each node picks its model in config. Cheap local model for
   guards and classification; strong model for planning and writing. This is deterministic,
   testable and free.
3. **One OpenAI-compatible boundary, per-node endpoints (new).** Any node can point at local
   (vllm-metal/vLLM) or hosted models without code changes.
4. **One serving engine from laptop to cluster (new).** `vllm serve` on a Mac via vllm-metal, the
   same on EKS GPU nodes; hosted APIs for the CPU-only EKS profile. Set memory budgets explicitly
   on laptops.
5. **Decision model first, LLM on low confidence.** Typed, calibrated, measured cascades
   (`PLAN-decision-models.md`). Report the fallback rate, because it sets your real latency and
   determinism.
6. **Evals before optimisation.** Golden datasets, an LLM judge with a shared pass policy, and
   regression runs in CI (already in `agent-app/evals`). Any routing change must beat an
   **always-mid-tier** baseline and a **two-model random** baseline at matched cost **(new)**.
7. **Durable state and human-in-the-loop.** Postgres checkpoints, `interrupt`, time-travel and
   replay (already present).
8. **Guardrails fail closed.** Layered input/output guards and PII redaction *before* any hosted
   provider sees the text.
9. **Tools through MCP, scoped per node.** Small tool surfaces; don't hand every tool to every
   step.
10. **Observe everything.** Traces with cost and latency per node (Langfuse), plus dead-letter
    metrics.
11. **Supply-chain hygiene for AI dependencies (new).** Lockfiles with hashes, version exclusions
    for known-compromised releases, release cooldowns, and least-privilege keys.
12. **Routers are an optimisation you measure, not a starting point (new).** Reach for vLLM-SR when
    you have callers that can't label their own calls (coding agents, many apps behind one platform
    gateway) or when you need its cost and evidence features, and only once your evals show the
    win.

## 6. Open questions

- Re-check after vLLM-SR v0.6: does the schema stay stable, and does macOS get host GPU support?
- Run vllm-metal vs Unsloth Studio on our own graph (fan-out at concurrency 4–8) before changing
  the default.
- Decide whether to replace LiteLLM with a plain OpenAI-compatible client. Our targets all speak
  that API, and doing so removes a dependency with a recent compromise history.
- Framework landscape (LangGraph vs vendor agent SDKs): only secondary roundups were found. They
  agree that LangGraph is the common choice for durable, human-in-the-loop workflows, which
  supports keeping it. No primary benchmark was found.
