"""Memory bench runner — Phase 8 (see PLAN.md and evals/memory_bench/README.md).

Replays each synthetic user's timeline against every configured memory backend:

  session event → backend.observe() for each message (simulated timestamps), then end_session()
  probe event   → backend.recall() in a fresh session → the app's writer node answers the
                  probe query with that memory → each expected/avoided preference is
                  checked (deterministic rule, else LLM judge)

The writer is the app's real node (app/graph/nodes/writer.py) with the same memory
block the graph injects, so a backend is scored the way the app would use it. The
rest of the pipeline (planner, web research, reflection) is skipped: it costs many
LLM calls per probe and doesn't change whether a preference reaches the answer.

Usage:
    uv run python evals/run.py memory_bench
    uv run --with "cognee>=1.6" python evals/run.py memory_bench_cognee
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from app.config import settings
from app.graph.nodes._llm_invoke import NodeLLMConfig, build_llm, llm_invoke_with_retry, parse_structured
from app.graph.nodes.writer import make_writer_node
from app.memory.base import MemoryBackend, Observation
from app.memory.factory import INDEXED_BACKENDS, build_memory_backend, store_index_config
from evals._results import write_run
from evals.memory_bench.checks import apply_rule
from evals.memory_bench.metrics import REPORT_ORDER, CheckResult, as_dicts, summarise
from evals.memory_bench.schemas import (
    MemoryBenchConfig,
    MemoryDataset,
    Preference,
    ProbeEvent,
    SessionEvent,
    User,
    load_dataset,
)
from evals.memory_bench.stats import bootstrap_ci, paired_difference

JUDGE_SYSTEM = """You check whether an assistant's answer follows specific preferences of the user who asked.

For each check, decide only from the ANSWER text whether the answer does what the check describes.
Do not guess what the user wanted; a check is true only if the answer clearly does it.

Return only a JSON object:
{"verdicts": [{"id": "<check id>", "reasoning": "<one sentence>", "applied": true}]}"""


class _Verdict(BaseModel):
    id: str
    reasoning: str = ""
    applied: bool


class _JudgeOutput(BaseModel):
    verdicts: list[_Verdict]


@dataclass
class ProbeTrace:
    backend: str
    run: int
    user: str
    probe: str
    query: str
    memory: str
    answer: str
    recall_seconds: float
    error: str | None = None
    verdicts: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class BackendTiming:
    observe_seconds: float = 0.0
    observe_calls: int = 0
    end_session_seconds: float = 0.0
    recall_seconds: float = 0.0
    recall_calls: int = 0


def load_config(path: Path) -> MemoryBenchConfig:
    return MemoryBenchConfig.model_validate(yaml.safe_load(path.read_text()))


def _session_id(user: User, event: SessionEvent | ProbeEvent, run: int) -> str:
    name = event.session if isinstance(event, SessionEvent) else event.probe
    return f"{user.id}:{name}:r{run}"


async def judge_checks(judge: BaseChatModel, answer: str, prefs: list[Preference]) -> dict[str, _Verdict]:
    """One judge call for all LLM-judged checks of a probe."""
    if not prefs:
        return {}
    checks = "\n".join(f"- id: {p.id}\n  check: {p.check}" for p in prefs)
    human = f"CHECKS:\n{checks}\n\nANSWER:\n{answer}"
    response = await llm_invoke_with_retry(
        judge, [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=human)], {}
    )
    parsed = parse_structured(str(response.content), _JudgeOutput)
    return {v.id: v for v in parsed.verdicts} if parsed else {}


async def answer_probe(writer: Any, query: str, memory_context: str) -> str:
    state = {"messages": [HumanMessage(content=query)], "question": query, "plan": [], "memory_context": memory_context}
    out = await writer(state, {})
    if out.get("dead_letter"):
        raise RuntimeError(f"writer dead-lettered: {out['dead_letter'].get('error_message', out['dead_letter'])}")
    return str(out["draft_answer"])


async def run_user(
    backend: MemoryBackend,
    user: User,
    run: int,
    writer: Any,
    judge: BaseChatModel,
    timing: BackendTiming,
) -> tuple[list[CheckResult], list[ProbeTrace]]:
    results: list[CheckResult] = []
    traces: list[ProbeTrace] = []
    await backend.reset(user.id)
    for event in user.events():
        if isinstance(event, SessionEvent):
            sid = _session_id(user, event, run)
            for i, text in enumerate(event.messages):
                t0 = time.perf_counter()
                at = event.at.replace(minute=min(59, event.at.minute + i))
                await backend.observe(Observation(user_id=user.id, text=text, at=at, session_id=sid))
                timing.observe_seconds += time.perf_counter() - t0
                timing.observe_calls += 1
            t0 = time.perf_counter()
            await backend.end_session(user.id, sid, event.at)
            timing.end_session_seconds += time.perf_counter() - t0
            continue

        trace = ProbeTrace(backend.name, run, user.id, event.probe, event.query, "", "", 0.0)
        verdicts: dict[str, bool | None] = {}
        methods: dict[str, str] = {}
        try:
            t0 = time.perf_counter()
            recall = await backend.recall(user.id, event.query, event.at, session_id=_session_id(user, event, run))
            trace.recall_seconds = time.perf_counter() - t0
            timing.recall_seconds += trace.recall_seconds
            timing.recall_calls += 1
            trace.memory = recall.rendered
            trace.answer = await answer_probe(writer, event.query, recall.rendered)
            prefs = [user.preference(pid) for pid in [*event.expect, *event.avoid]]
            for p in prefs:
                if p.rule:
                    verdicts[p.id] = apply_rule(p.rule, trace.answer)
                    methods[p.id] = "rule"
            judged = await judge_checks(judge, trace.answer, [p for p in prefs if not p.rule])
            for p in prefs:
                if not p.rule:
                    v = judged.get(p.id)
                    verdicts[p.id] = v.applied if v else None
                    methods[p.id] = "judge"
                    if v:
                        trace.verdicts[p.id] = {"applied": v.applied, "reasoning": v.reasoning}
        except Exception as exc:  # one broken probe must not hide the rest of the run
            trace.error = f"{type(exc).__name__}: {exc}"
        for pid in event.expect:
            pref = user.preference(pid)
            results.append(
                CheckResult(
                    backend.name,
                    run,
                    user.id,
                    event.probe,
                    pid,
                    pref.label,
                    True,
                    verdicts.get(pid),
                    methods.get(pid, "-"),
                )
            )
        for pid in event.avoid:
            pref = user.preference(pid)
            results.append(
                CheckResult(
                    backend.name,
                    run,
                    user.id,
                    event.probe,
                    pid,
                    pref.label,
                    False,
                    verdicts.get(pid),
                    methods.get(pid, "-"),
                )
            )
        traces.append(trace)
        status = (
            "ERROR " + trace.error
            if trace.error
            else ", ".join(
                f"{pid}={'✓' if verdicts.get(pid) == (pid in event.expect) else '✗'}"
                for pid in [*event.expect, *event.avoid]
            )
        )
        print(f"    {user.id}/{event.probe}: {status}")
    return results, traces


def _build_backend(name: str, cfg: MemoryBenchConfig) -> MemoryBackend:
    run_settings = settings.model_copy(update={"memory_llm_model": cfg.deployment or settings.memory_llm_model})
    store = InMemoryStore(index=store_index_config(run_settings)) if name in INDEXED_BACKENDS else InMemoryStore()
    return build_memory_backend(name, store=store, cfg=run_settings)


def _report(results: list[CheckResult], timings: dict[str, BackendTiming]) -> None:
    summaries = summarise(results)
    backends = list(summaries)
    width = max(14, *(len(b) for b in backends))
    print(f"\n{'═' * (24 + (width + 2) * len(backends))}")
    print(f"{'pass rate (n)':<24}" + "".join(f"{b:>{width + 2}}" for b in backends))
    print(f"{'overall':<24}" + "".join(f"{summaries[b].accuracy:>{width + 2}.0%}" for b in backends))
    for cat in REPORT_ORDER:
        cells = []
        for b in backends:
            rate_n = summaries[b].by_category.get(cat)
            cells.append(f"{rate_n[0]:.0%} ({rate_n[1]})" if rate_n else "-")
        if any(c != "-" for c in cells):
            print(f"{cat:<24}" + "".join(f"{c:>{width + 2}}" for c in cells))
    print(f"{'errors':<24}" + "".join(f"{summaries[b].errors:>{width + 2}}" for b in backends))
    for label, fn in (
        ("observe s/msg", lambda t: t.observe_seconds / max(t.observe_calls, 1)),
        ("recall s/probe", lambda t: t.recall_seconds / max(t.recall_calls, 1)),
    ):
        print(f"{label:<24}" + "".join(f"{fn(timings[b]):>{width + 2}.2f}" for b in backends))
    print("═" * (24 + (width + 2) * len(backends)))
    uncertainty = _uncertainty(results, backends)
    print("95% CI, users resampled (overall pass rate):")
    for b, ci in uncertainty["overall_ci"].items():
        print(f"  {b:<{width}}  {ci[0]:.0%}  [{ci[1]:.0%}, {ci[2]:.0%}]" if ci else f"  {b:<{width}}  -")
    if uncertainty["vs_best"]:
        best = uncertainty["best"]
        print(f"Paired difference vs {best} (CI excluding 0 = a real gap):")
        for b, d in uncertainty["vs_best"].items():
            print(f"  {b:<{width}}  {d[0]:+.0%}  [{d[1]:+.0%}, {d[2]:+.0%}]" if d else f"  {b:<{width}}  -")


def _uncertainty(results: list[CheckResult], backends: list[str]) -> dict[str, Any]:
    overall = {b: bootstrap_ci(results, b) for b in backends}
    ranked = [b for b in backends if overall[b] is not None]
    best = max(ranked, key=lambda b: overall[b][0]) if ranked else None  # type: ignore[index]
    vs_best = {b: paired_difference(results, b, best) for b in backends if b != best} if best else {}
    return {"overall_ci": overall, "best": best, "vs_best": vs_best}


async def run_async(
    cfg: MemoryBenchConfig,
    *,
    writer_llm: BaseChatModel | None = None,
    judge_llm: BaseChatModel | None = None,
    backend_factory: Any = None,
    save: bool = True,
) -> int:
    """Run the bench and return the process exit code (1 if every check errored)."""
    dataset: MemoryDataset = load_dataset(cfg.dataset)
    users = [u for u in dataset.users if not cfg.users or u.id in cfg.users]
    writer_llm = writer_llm or build_llm(NodeLLMConfig(model=cfg.deployment, temperature=0.3))
    judge_llm = judge_llm or build_llm(NodeLLMConfig(model=cfg.judge_deployment or cfg.deployment, temperature=0.0))
    writer = make_writer_node(writer_llm)
    factory = backend_factory or (lambda name: _build_backend(name, cfg))

    results: list[CheckResult] = []
    traces: list[ProbeTrace] = []
    timings: dict[str, BackendTiming] = {}
    print(
        f"\nMemory bench — {dataset.dataset_name}: {len(users)} users × {len(cfg.backends)} backends × {cfg.runs} run(s)"
    )
    for name in cfg.backends:
        timing = timings.setdefault(name, BackendTiming())
        backend = factory(name)
        try:
            for run in range(cfg.runs):
                print(f"\n  [{name}] run {run + 1}/{cfg.runs}")
                for user in users:
                    try:
                        r, t = await run_user(backend, user, run, writer, judge_llm, timing)
                    except Exception as exc:  # e.g. observe() failed mid-timeline: score the user's probes as errors
                        print(f"    {user.id}: ERROR {type(exc).__name__}: {exc}")
                        r, t = _errored_user(name, run, user, f"{type(exc).__name__}: {exc}"), []
                    results.extend(r)
                    traces.extend(t)
        finally:
            await backend.aclose()

    if not results:
        print("No probes selected — failing closed.")
        return 1
    _report(results, timings)
    if save:
        payload = {
            "config": cfg.model_dump(),
            "summary": {b: s.__dict__ for b, s in summarise(results).items()},
            "uncertainty": _uncertainty(results, list(summarise(results))),
            "timings": {b: t.__dict__ for b, t in timings.items()},
            "checks": as_dicts(results),
            "probes": [t.__dict__ for t in traces],
        }
        out = write_run("memory_bench", payload)
        print(f"  Results written to {out}")
    return 1 if all(r.applied is None for r in results) else 0


def _errored_user(backend: str, run: int, user: User, error: str) -> list[CheckResult]:
    out: list[CheckResult] = []
    for ev in user.events():
        if isinstance(ev, ProbeEvent):
            for pid in ev.expect:
                out.append(
                    CheckResult(backend, run, user.id, ev.probe, pid, user.preference(pid).label, True, None, "-")
                )
            for pid in ev.avoid:
                out.append(
                    CheckResult(backend, run, user.id, ev.probe, pid, user.preference(pid).label, False, None, "-")
                )
    return out


def run_from_config(path: Path) -> int:
    """evals/run.py entry point."""
    return asyncio.run(run_async(load_config(path)))
