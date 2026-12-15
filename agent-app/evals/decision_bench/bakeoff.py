"""Decision-model bake-off — Phases 2 (zero-shot) and 3 (fine-tuned) of PLAN-decision-models.md.

For each model in the config:

1. **Quality.** Score every gold set of the model's tracks with the Phase 1 metrics, one item at a
   time (batch 1, the production path), and record each call's latency.
2. **Latency matrix.** Send the track's workload through each serving variant (S1 shared model,
   S2 micro-batcher, S3 worker pool; serving.py) at each concurrency level (loadgen.py), and check
   that the variants give the same labels as S1.

Each model runs in this process in turn and writes `<out>/<model>.json`; `report.md` is rebuilt
from every JSON in the folder, next to the Phase 1 rule baselines. Re-running with `--resume`
skips models that already have a result.

Runs in the pinned bake-off environment, not the app's (see the README, "Phase 2 bake-off"):

    evals/decision_bench/bakeoff.sh                      # every model in decision_zero_shot.yaml
    evals/decision_bench/bakeoff.sh --models vela,openmed --skip-latency
    evals/decision_bench/bakeoff.sh --config evals/configs/decision_finetuned.yaml   # Phase 3

The quality gate needs the LLM-only run: cascade.py joins a model JSON from here with it.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import gc
import json
import os
import platform
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from evals.decision_bench.clients import MODELS, load_client
from evals.decision_bench.loadgen import run_load
from evals.decision_bench.metrics import Prediction, latency_summary
from evals.decision_bench.run import score as score_rules
from evals.decision_bench.run import score_labels, score_phi
from evals.decision_bench.schemas import DATASETS_DIR, EvalDataset, LabelSet, PhiDataset, Span, load_dataset
from evals.decision_bench.serving import MicroBatcher, SharedModel, WorkerPool

AGENT_APP = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = AGENT_APP / "evals" / "configs" / "decision_zero_shot.yaml"
DEFAULT_OUT = AGENT_APP / "evals" / ".runs" / "decision_bench" / "bakeoff"
LATENCY_GATE_MS = 200.0  # p95 at concurrency 25 (PLAN-decision-models.md, "Acceptance gates")
GATE_CONCURRENCY = 25

Track = Literal["A", "B", "C"]
TRACKS: tuple[Track, ...] = ("A", "B", "C")
Variant = Literal["S1", "S2", "S3"]


class LatencyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concurrency: list[int] = [1, 10, 25, 50]
    variants: list[Variant] = ["S1", "S2", "S3"]
    requests: int = Field(default=100, ge=1)
    s1_max_inflight: int = 4
    s2_max_batch: int = 16
    s2_max_wait_ms: float = 5.0
    s3_processes: int = 2
    workloads: dict[Track, str]  # track -> gold dataset whose inputs are sent


class BakeoffConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["decision_bakeoff"]
    models: list[str] = Field(min_length=1)
    datasets: dict[Track, list[str]]
    latency: LatencyConfig
    torch_threads: int = 4


def load_config(path: Path) -> BakeoffConfig:
    cfg = BakeoffConfig.model_validate(yaml.safe_load(path.read_text()))
    unknown = [m for m in cfg.models if m not in MODELS]
    if unknown:
        raise ValueError(f"{path}: unknown models {unknown}; known: {sorted(MODELS)}")
    return cfg


# --- one model -----------------------------------------------------------------------------------


def _spans(scored: list[Any]) -> list[Span]:
    return [s.span() for s in scored]


def quality(client: Any, track: Track, path: Path) -> dict[str, Any]:
    """Phase 1 metrics for one gold set, predicted one item at a time; plus per-call latency."""
    dataset = load_dataset(path)
    times: list[float] = []

    def timed(fn: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - start) * 1000)
        return out

    if track == "C":
        if not isinstance(dataset, PhiDataset):
            raise ValueError(f"{path.name} is not a PHI dataset")
        result = score_phi(dataset, lambda text: _spans(timed(lambda: client.predict(text))))
    else:
        if isinstance(dataset, PhiDataset):
            raise ValueError(f"{path.name} is a PHI dataset")
        label_set = dataset.label_set

        def predict(context: str | None, text: str) -> Prediction:
            return timed(lambda: client.predict(label_set, context, text))

        result = score_labels(dataset, predict)
    return {
        "dataset": path.name,
        "label_set": dataset.label_set.key,
        **result,
        "item_latency_ms": latency_summary(times),
    }


def _workload(track: Track, path: Path) -> tuple[LabelSet, list[Any]]:
    dataset = load_dataset(path)
    if track == "C":
        return dataset.label_set, [item.text for item in dataset.items]
    if isinstance(dataset, EvalDataset):
        return dataset.label_set, [(item.context, item.text) for item in dataset.items]
    return dataset.label_set, [(None, item.text) for item in dataset.items]


def _label_of(output: Any) -> Any:
    """What must agree across variants: the label, or the (start, end, label) spans."""
    if isinstance(output, Prediction):
        return output.label
    return [(s.start, s.end, s.label) for s in output]


# S3 worker processes: each loads its own client once.
_WORKER: dict[str, Any] = {}


def _worker_init(key: str, label_set_key: str | None, threads: int) -> None:
    import torch  # bake-off environment only

    from evals.decision_bench.schemas import load_label_set

    torch.set_num_threads(threads)  # pyright: ignore[reportPrivateImportUsage]
    _WORKER["client"] = load_client(key)
    _WORKER["label_set"] = load_label_set(label_set_key) if label_set_key else None


def _worker_call(item: Any) -> Any:
    client, label_set = _WORKER["client"], _WORKER["label_set"]
    return client.predict(item) if label_set is None else client.predict(label_set, *item)


async def _cell(server: Any, items: list[Any], concurrency: int, requests: int) -> dict[str, Any]:
    try:
        result = await run_load(server.submit, items, concurrency, max(requests, 2 * concurrency))
    finally:
        await server.aclose()
    return {
        "concurrency": concurrency,
        "requests": result.requests,
        "latency_ms": result.latency_ms,
        "throughput_rps": result.throughput_rps,
        "errors": result.errors,
        "labels": {i: _label_of(o) for i, o in result.outputs.items()},
        **(
            {"mean_batch": sum(server.batch_sizes) / len(server.batch_sizes)}
            if getattr(server, "batch_sizes", None)
            else {}
        ),
    }


def latency(key: str, client: Any, track: Track, cfg: BakeoffConfig) -> dict[str, Any]:
    """The latency matrix for one model on one track's workload."""
    lat = cfg.latency
    label_set, items = _workload(track, DATASETS_DIR / lat.workloads[track])
    span = track == "C"

    def one(item: Any) -> Any:
        return client.predict(item) if span else client.predict(label_set, *item)

    def batch(batch_items: list[Any]) -> list[Any]:
        return client.predict_batch(batch_items) if span else client.predict_batch(label_set, batch_items)

    cells: dict[str, list[dict[str, Any]]] = {}
    for variant in lat.variants:
        if variant == "S2" and not client.supports_batch:
            cells[variant] = []
            continue
        rows = []
        for concurrency in lat.concurrency:
            if variant == "S1":
                server: Any = SharedModel(one, max_inflight=lat.s1_max_inflight)
            elif variant == "S2":
                server = MicroBatcher(batch, max_batch=lat.s2_max_batch, max_wait_ms=lat.s2_max_wait_ms)
            else:
                threads = max(1, cfg.torch_threads // lat.s3_processes)
                server = WorkerPool(
                    _worker_call,
                    _worker_init,
                    (key, None if span else label_set.key, threads),
                    processes=lat.s3_processes,
                )
                server.warm()
            rows.append(asyncio.run(_cell(server, items, concurrency, lat.requests)))
            print(
                f"  {key} {track} {variant} c={concurrency}: p95 {rows[-1]['latency_ms'].get('p95', 0):.0f} ms",
                flush=True,
            )
        cells[variant] = rows

    # Same labels as S1 at concurrency 1, item by item, for every other cell.
    reference = cells[lat.variants[0]][0]["labels"] if cells.get(lat.variants[0]) else {}
    for rows in cells.values():
        for row in rows:
            labels = row.pop("labels")
            shared = [i for i in labels if i in reference]
            row["label_agreement"] = sum(labels[i] == reference[i] for i in shared) / len(shared) if shared else None
    return {"track": track, "workload": lat.workloads[track], "items": len(items), "variants": cells}


def evaluate_model(key: str, cfg: BakeoffConfig, skip_latency: bool) -> dict[str, Any]:
    import torch  # bake-off environment only

    torch.set_num_threads(cfg.torch_threads)  # pyright: ignore[reportPrivateImportUsage]
    spec = MODELS[key]
    start = time.perf_counter()
    client = load_client(key)
    load_s = time.perf_counter() - start
    tracks: list[Track] = [t for t in TRACKS if t in spec.tracks and t in cfg.datasets]
    results = []
    for track in tracks:
        for name in cfg.datasets[track]:
            print(f"  {key}: {name}", flush=True)
            results.append({"track": track, **quality(client, track, DATASETS_DIR / name)})
    timings = []
    if not skip_latency:
        timings = [latency(key, client, track, cfg) for track in tracks if track in cfg.latency.workloads]
    del client
    gc.collect()
    return {
        "model": key,
        "factory": spec.factory,
        "kwargs": spec.kwargs,
        "note": spec.note,
        "load_s": load_s,
        "results": results,
        "latency": timings,
    }


def environment() -> dict[str, Any]:
    packages = ["torch", "transformers", "gliner2", "tokz-opendecision", "huggingface-hub", "numpy"]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    cpu = next(
        (line.split(":", 1)[1].strip() for line in _read_lines("/proc/cpuinfo") if line.startswith("model name")),
        platform.processor(),
    )
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "packages": versions,
    }


def _read_lines(path: str) -> list[str]:
    try:
        return Path(path).read_text().splitlines()
    except OSError:
        return []


# --- report --------------------------------------------------------------------------------------


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def _gate_cell(model_latency: list[dict[str, Any]], track: Track) -> tuple[float | None, str | None]:
    """Best p95 at the gate's concurrency over the variants run, and which variant."""
    best: tuple[float | None, str | None] = (None, None)
    for timing in model_latency:
        if timing["track"] != track:
            continue
        for variant, rows in timing["variants"].items():
            for row in rows:
                p95 = row["latency_ms"].get("p95")
                if row["concurrency"] == GATE_CONCURRENCY and p95 is not None and (best[0] is None or p95 < best[0]):
                    best = (p95, variant)
    return best


def _fine_tuned(models: list[dict[str, Any]]) -> bool:
    return any(m["model"].endswith("-ft") or m["model"] == "deberta" for m in models)


def render_report(models: list[dict[str, Any]], rules: dict[str, dict[str, Any]], env: dict[str, Any]) -> str:
    title = "Phase 3 fine-tuned bake-off" if _fine_tuned(models) else "Phase 2 zero-shot bake-off"
    lines = [
        f"# Decision bench — {title}",
        "",
        f"Run on {env['cpu']} ({env['cpus']} CPUs, {env['platform']}); "
        + ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v),
        "",
        "Draft gold sets (not yet reviewed). Quality is measured one item at a time. The quality gate",
        "(within 2 points of LLM-only at ≤ 50% fallback) needs the LLM-only run: see `cascade.py`.",
        "`accuracy at 50% coverage` is the accuracy on the half of the items each model is most confident about.",
        "",
    ]
    titles: tuple[tuple[Track, str], ...] = (("A", "Track A — routing"), ("B", "Track B — eval checks"))
    for track, title in titles:
        rows = [(m, r) for m in models for r in m["results"] if r["track"] == track]
        if not rows:
            continue
        lines += [
            f"## {title}",
            "",
            "| Dataset | Model | Accuracy % (95% CI) | Macro-F1 % | Kappa | Accuracy at 50% coverage % | ECE | p50 ms/item |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for dataset in dict.fromkeys(r["dataset"] for _, r in rows):
            base = rules.get(dataset)
            if base:
                lo, hi = base["accuracy_ci95"]
                kappa = "—" if base.get("kappa") is None else f"{base['kappa']:.2f}"
                lines.append(
                    f"| {dataset} | rules (Phase 1) | {_pct(base['accuracy'])} ({_pct(lo)}–{_pct(hi)}) "
                    f"| {_pct(base['macro_f1'])} | {kappa} | — | — | — |"
                )
            for model, r in sorted(
                ((m, r) for m, r in rows if r["dataset"] == dataset), key=lambda x: -x[1]["macro_f1"]
            ):
                lo, hi = r["accuracy_ci95"]
                kappa = "—" if r.get("kappa") is None else f"{r['kappa']:.2f}"
                ece = "—" if r.get("ece") is None else f"{r['ece']:.2f}"
                lines.append(
                    f"| {dataset} | {model['model']} | {_pct(r['accuracy'])} ({_pct(lo)}–{_pct(hi)}) "
                    f"| {_pct(r['macro_f1'])} | {kappa} | {_pct(r.get('accuracy_at_50_coverage'))} | {ece} "
                    f"| {r['item_latency_ms']['p50']:.0f} |"
                )
        lines.append("")
        lines += _summary(models, track, "Leader" if _fine_tuned(models) else "Zero-shot leader")
    phi_rows = [(m, r) for m in models for r in m["results"] if r["track"] == "C"]
    if phi_rows:
        lines += [
            "## Track C — PHI",
            "",
            "| Model | Strict P/R/F1 % | Relaxed P/R/F1 % | Leaked docs % (95% CI) | Over-redaction % | Recall gate | p50 ms/item |",
            "|---|---|---|---|---|---|---|",
        ]
        base = rules.get("phi.gold.yaml")
        ordered = sorted(phi_rows, key=lambda x: x[1]["leakage_rate"])
        for model, r in ([({"model": "regex (Phase 1)"}, base)] if base else []) + ordered:
            s, x = r["strict"], r["relaxed"]
            lo, hi = r["leakage_ci95"]
            gate = "pass" if r.get("recall_gate_passed") else "fail"
            ms = f"{r['item_latency_ms']['p50']:.0f}" if "item_latency_ms" in r else "—"
            lines.append(
                f"| {model['model']} | {_pct(s['precision'])}/{_pct(s['recall'])}/{_pct(s['f1'])} "
                f"| {_pct(x['precision'])}/{_pct(x['recall'])}/{_pct(x['f1'])} "
                f"| {_pct(r['leakage_rate'])} ({_pct(lo)}–{_pct(hi)}) | {_pct(r['over_redaction_rate'])} | {gate} | {ms} |"
            )
        lines += ["", "Relaxed recall per gated category (gate: ≥ 95% on names and structured IDs):", ""]
        labels = sorted({k for _, r in ordered for k in r.get("gated_recall", {})})
        lines += ["| Model | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for model, r in ordered:
            lines.append(f"| {model['model']} | " + " | ".join(_pct(r["gated_recall"].get(k)) for k in labels) + " |")
        lines.append("")
        lines += _summary(models, "C")
    lines += _latency_section(models)
    return "\n".join(lines)


def _summary(models: list[dict[str, Any]], track: Track, heading: str = "Zero-shot leader") -> list[str]:
    """The track's leader and whether it clears what can be checked from this run."""
    scored = []
    for m in models:
        results = [r for r in m["results"] if r["track"] == track]
        if not results:
            continue
        p95, variant = _gate_cell(m["latency"], track)
        if track == "C":
            quality = 1.0 - results[0]["leakage_rate"]
            passed_quality: bool | None = bool(results[0].get("recall_gate_passed"))
        else:
            quality = sum(r["macro_f1"] for r in results) / len(results)
            passed_quality = None  # needs the LLM-only baseline
        scored.append((quality, m["model"], p95, variant, passed_quality))
    if not scored:
        return []
    scored.sort(reverse=True)
    quality, name, p95, variant, passed = scored[0]
    measure = "lowest leakage" if track == "C" else "highest mean macro-F1"
    latency_note = (
        "latency not measured"
        if p95 is None
        else f"p95 {p95:.0f} ms at concurrency {GATE_CONCURRENCY} ({variant}): "
        + ("meets" if p95 <= LATENCY_GATE_MS else "misses")
        + f" the {LATENCY_GATE_MS:.0f} ms gate"
    )
    quality_note = (
        "quality gate: see cascade.py with the LLM-only run"
        if passed is None
        else ("passes" if passed else "fails") + " the PHI recall gate"
    )
    return [f"**{heading} ({measure}): {name}** — {latency_note}; {quality_note}.", ""]


def _latency_section(models: list[dict[str, Any]]) -> list[str]:
    rows = [(m["model"], t) for m in models for t in m["latency"]]
    if not rows:
        return []
    lines = [
        "## Latency (p50 / p95 ms, throughput req/s)",
        "",
        "S1 shared model (4 calls in flight), S2 micro-batcher (≤ 16 items, ≤ 5 ms wait), S3 two worker",
        f"processes. Closed loop: concurrency = requests in flight. Gate: p95 ≤ {LATENCY_GATE_MS:.0f} ms at {GATE_CONCURRENCY}.",
        "",
    ]
    concurrency = sorted({row["concurrency"] for _, t in rows for v in t["variants"].values() for row in v})
    lines += [
        "| Model | Track | Variant | " + " | ".join(f"c={c}" for c in concurrency) + " | Same labels as S1 |",
        "|---|---|---|" + "---|" * len(concurrency) + "---|",
    ]
    for name, t in rows:
        for variant, cells in t["variants"].items():
            if not cells:
                lines.append(
                    f"| {name} | {t['track']} | {variant} | " + " | ".join("n/a" for _ in concurrency) + " | — |"
                )
                continue
            by_c = {row["concurrency"]: row for row in cells}
            values = []
            for c in concurrency:
                row = by_c.get(c)
                values.append(
                    "—"
                    if row is None or not row["latency_ms"]
                    else f"{row['latency_ms']['p50']:.0f} / {row['latency_ms']['p95']:.0f} ({row['throughput_rps']:.1f})"
                )
            agreements = [row["label_agreement"] for row in cells if row["label_agreement"] is not None]
            agree = _pct(min(agreements)) + "%" if agreements else "—"
            lines.append(f"| {name} | {t['track']} | {variant} | " + " | ".join(values) + f" | {agree} |")
    lines.append("")
    return lines


def rebuild_report(out: Path, cfg: BakeoffConfig) -> Path:
    models = [json.loads(p.read_text()) for p in sorted(out.glob("*.json")) if p.name != "environment.json"]
    order = {name: i for i, name in enumerate(cfg.models)}
    models.sort(key=lambda m: order.get(m["model"], len(order)))
    rule_files = sorted({name for names in cfg.datasets.values() for name in names})
    rules = {name: score_rules(DATASETS_DIR / name) for name in rule_files}
    env = json.loads((out / "environment.json").read_text())
    path = out / "report.md"
    path.write_text(render_report(models, rules, env) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Decision-model bake-off (Phase 2 zero-shot, Phase 3 fine-tuned).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--models", help="comma-separated subset of the config's models")
    parser.add_argument("--out", type=Path, help="results folder (default: a new timestamped folder)")
    parser.add_argument("--resume", action="store_true", help="skip models that already have a result in --out")
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument("--report-only", action="store_true", help="rebuild report.md from --out and exit")
    args = parser.parse_args()
    cfg = load_config(args.config)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    out: Path = args.out or DEFAULT_OUT / stamp
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        print(rebuild_report(out, cfg))
        return
    (out / "environment.json").write_text(json.dumps(environment(), indent=2))
    models = args.models.split(",") if args.models else cfg.models
    for key in models:
        if key not in MODELS:
            parser.error(f"unknown model {key!r}")
        path = out / f"{key}.json"
        if args.resume and path.exists():
            print(f"{key}: already done", flush=True)
            continue
        print(f"{key}: running", flush=True)
        result = evaluate_model(key, cfg, args.skip_latency)
        path.write_text(json.dumps(result, indent=2))
        rebuild_report(out, cfg)
    print(rebuild_report(out, cfg))


if __name__ == "__main__":
    main()
