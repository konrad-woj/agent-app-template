# Memory bench

Compares long-term memory backends on one question: **does the agent follow a user's
habits, use temporary phases only while they last, ignore one-off requests, and notice
when a preference changes?**

```bash
uv sync --extra memory-langmem --extra memory-graphiti   # once
docker run -p 6379:6379 falkordb/falkordb                # only for the graphiti backend
uv run python evals/run.py memory_bench                  # or: uv run task memory-bench
uv run --with "cognee>=1.6" python evals/run.py memory_bench_cognee
```

It needs the LLM endpoint (`AGENT_LLM_*`) and an embeddings endpoint (`AGENT_EMBEDDING_*`,
default `nomic-embed-text` on a local Ollama at `http://127.0.0.1:11434/v1`). It does not
need the app server, the MCP server or Postgres: the store-based backends run on an
`InMemoryStore`. Results go to `evals/.runs/memory_bench/<stamp>.json`, including every
probe's recalled memory and answer, so a failure can be read, not just counted.

## How a run works

For each backend, for each user in `evals/datasets/memory/longitudinal.yaml`, in time order:

1. **Session**: every message goes to `backend.observe()` with its simulated timestamp,
   then `backend.end_session()`.
2. **Probe**: a fresh session. `backend.recall()` returns the memory block, the app's real
   writer node (`app/graph/nodes/writer.py`) answers a neutral question with that block,
   and each listed preference is checked: by a rule when one exists (`checks.py`: table,
   bullets, word count, language), otherwise by the LLM judge.

The planner, web research and reflection are skipped. They cost many LLM calls per probe
and don't decide whether a preference reaches the answer. The graph wiring itself is
covered by `tests/memory/test_memory_nodes.py`.

## Backends

| Backend | What it stores | How it recalls | Time model |
|---|---|---|---|
| `none` | nothing | nothing | — (control) |
| `full_history` | every user message | all of them, newest first, cut at `AGENT_MEMORY_MAX_CONTEXT_CHARS` | dates in text |
| `vector` | every user message, embedded | semantic search (pgvector in the app) | dates in text |
| `consolidation` | LLM-extracted signals (dimension, value, scope) | deterministic profile: habit / explicit / phase / this-session | explicit rules, see below |
| `langmem` | LLM-managed free-text memories (LangMem) | semantic search | dates in text; the LLM decides overrides |
| `graphiti` | temporal knowledge graph (Zep's Graphiti, FalkorDB) | hybrid search, minus facts invalid at that time | bi-temporal edges |
| `cognee` | knowledge graph built per session (`cognify`) | graph context (`only_context=True`) | dates in text |

`consolidation` is the design from the research thread behind this phase: an
append-only log plus rules that promote a pattern to a habit only when it recurs across
separate weeks (or months, for monthly cycles), treat stated temporary context as a phase
with an expiry, and keep one-offs inside their session. See
`app/memory/backends/consolidation.py` for the rules and their thresholds.

## Metrics

Every probe check is a (preference, should-apply) pair, so each category is a pass rate
(higher is better):

| Category | Fails when |
|---|---|
| `habit_applied` | a habit was not applied |
| `explicit_applied` | a stated rule was not applied |
| `phase_applied` | an active phase was not applied |
| `new_pref_adopted` | a changed preference was not picked up |
| `one_off_ignored` | a one-off request was applied in a later session (**over-updating**) |
| `phase_expired` | a finished phase was still applied (**stale memory**) |
| `old_pref_dropped` | a preference the user moved away from was still applied (**over-anchoring**) |

`none` gives the base rate: what the writer does with no memory at all. A backend is only
useful where it beats `none`.

## Limits — read before quoting numbers

- **Small and synthetic.** 12 users, 23 probes, written by Claude. Good for comparing
  backends on the same footing, not for absolute claims.
- **Author bias.** The same author designed the `consolidation` rules and the dataset.
  Hard cases for those rules are included on purpose (u03 explicit change after a habit,
  u06 "today", u09 an unannounced switch), but the dataset needs an independently written
  half before its numbers say anything about `consolidation` versus the others.
- **The judge is an LLM** for checks without a rule. Use a stronger `judge_deployment`
  than the agent model when you can, and read the reasoning saved per verdict.
- **One run is noisy.** LLM extraction and the writer vary; use `runs: 3` or more before
  comparing close numbers.
- **Not run against real models yet.** The harness is tested end to end with a scripted
  LLM (`tests/evals/test_memory_bench.py`); the first real run is still to do.
