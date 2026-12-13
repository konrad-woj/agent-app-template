"""Score a baseline on decision-bench datasets — Phase 1 of PLAN-decision-models.md.

    uv run python evals/run.py decision_baseline

Runs the rule baselines (baselines.py) over each dataset in the config, prints a markdown report
and saves the full numbers to evals/.runs/decision_bench/<stamp>.json. No LLM, model download,
app server or database is needed, so the numbers are reproducible on any machine; Phase 2 adds
the decision-model clients to the same report.

Exit code 0 when every dataset was scored (baseline numbers aren't gated), 1 when the config
selects nothing.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from evals._results import write_run
from evals.decision_bench.baselines import KeywordRouter, RegexPhiDetector
from evals.decision_bench.metrics import (
    ABSTAIN,
    classification_report,
    leakage,
    over_redaction,
    selective_report,
    span_report,
    wilson_interval,
)
from evals.decision_bench.schemas import DATASETS_DIR, PhiDataset, RoutingDataset, load_dataset


class DecisionBenchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["decision_bench"]
    baseline: Literal["rules"] = "rules"
    datasets: list[str] = Field(min_length=1)  # file names under evals/decision_bench/datasets/


def load_config(path: Path) -> DecisionBenchConfig:
    return DecisionBenchConfig.model_validate(yaml.safe_load(path.read_text()))


def score_routing(dataset: RoutingDataset) -> dict[str, Any]:
    router = KeywordRouter(dataset.label_set.name)
    gold = [item.label for item in dataset.items]
    preds = [router.predict(item.text) for item in dataset.items]
    report = classification_report(gold, [p.label for p in preds], dataset.label_set.label_ids)
    selective = selective_report(gold, preds, threshold=1.0)
    correct = sum(g == p.label for g, p in zip(gold, preds, strict=True))
    errors = [
        {"id": item.id, "gold": g, "pred": p.label, "text": item.text}
        for item, g, p in zip(dataset.items, gold, preds, strict=True)
        if g != p.label
    ]
    return {
        "kind": "routing",
        "n": report.n,
        "accuracy": report.accuracy,
        "accuracy_ci95": wilson_interval(correct, report.n),
        "macro_f1": report.macro_f1,
        "per_label": {k: dataclasses.asdict(v) for k, v in report.per_label.items()},
        "confusion": report.confusion,
        "coverage": selective.coverage,
        "selective_accuracy": selective.selective_accuracy,
        "abstained": sum(p.label == ABSTAIN for p in preds),
        "errors": errors,
    }


def score_phi(dataset: PhiDataset) -> dict[str, Any]:
    detector = RegexPhiDetector()
    labels = dataset.label_set.label_ids
    gold = [item.spans for item in dataset.items]
    pred = [detector.predict(item.text) for item in dataset.items]
    strict = span_report(gold, pred, labels, mode="strict")
    relaxed = span_report(gold, pred, labels, mode="relaxed")
    leaked, with_phi = leakage(gold, pred)
    touched, protected_total = over_redaction([item.protected for item in dataset.items], pred)
    return {
        "kind": "phi",
        "n": len(dataset.items),
        "strict": {k: v for k, v in dataclasses.asdict(strict).items() if k != "per_label"},
        "relaxed": {k: v for k, v in dataclasses.asdict(relaxed).items() if k != "per_label"},
        "per_label_relaxed": {k: dataclasses.asdict(v) for k, v in relaxed.per_label.items()},
        "leakage_rate": leaked / with_phi if with_phi else 0.0,
        "leakage_ci95": wilson_interval(leaked, with_phi),
        "leaked_documents": leaked,
        "documents_with_phi": with_phi,
        "over_redaction_rate": touched / protected_total if protected_total else 0.0,
        "over_redacted_spans": touched,
        "protected_spans": protected_total,
    }


def score(path: Path) -> dict[str, Any]:
    dataset = load_dataset(path)
    result = score_phi(dataset) if isinstance(dataset, PhiDataset) else score_routing(dataset)
    review = {s: sum(i.review_status == s for i in dataset.items) for s in ("draft", "reviewed")}
    return {"dataset": path.name, "label_set": dataset.label_set.key, "review_status": review, **result}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def render_markdown(results: list[dict[str, Any]], baseline: str) -> str:
    lines = [f"# Decision bench — `{baseline}` baseline", ""]
    routing = [r for r in results if r["kind"] == "routing"]
    phi = [r for r in results if r["kind"] == "phi"]
    if routing:
        lines += [
            "## Track A — routing",
            "",
            "| Dataset | n | Accuracy % (95% CI) | Macro-F1 % | Coverage % | Accuracy when answered % |",
            "|---|---|---|---|---|---|",
        ]
        for r in routing:
            lo, hi = r["accuracy_ci95"]
            sel = "—" if r["selective_accuracy"] is None else _pct(r["selective_accuracy"])
            lines.append(
                f"| {r['dataset']} | {r['n']} | {_pct(r['accuracy'])} ({_pct(lo)}–{_pct(hi)}) | {_pct(r['macro_f1'])} "
                f"| {_pct(r['coverage'])} | {sel} |"
            )
        lines.append("")
    if phi:
        lines += [
            "## Track C — PHI",
            "",
            "| Dataset | n | Strict P/R/F1 % | Relaxed P/R/F1 % | Leaked docs % (95% CI) | Over-redaction % |",
            "|---|---|---|---|---|---|",
        ]
        for r in phi:
            s, x = r["strict"], r["relaxed"]
            lo, hi = r["leakage_ci95"]
            lines.append(
                f"| {r['dataset']} | {r['n']} | {_pct(s['precision'])}/{_pct(s['recall'])}/{_pct(s['f1'])} "
                f"| {_pct(x['precision'])}/{_pct(x['recall'])}/{_pct(x['f1'])} "
                f"| {_pct(r['leakage_rate'])} ({_pct(lo)}–{_pct(hi)}) | {_pct(r['over_redaction_rate'])} |"
            )
        lines.append("")
    drafts = sum(r["review_status"]["draft"] for r in results)
    if drafts:
        lines.append(f"{drafts} of {sum(r['n'] for r in results)} items are unreviewed drafts.")
    return "\n".join(lines)


def run(cfg: DecisionBenchConfig, save: bool = True) -> tuple[int, list[dict[str, Any]]]:
    results = [score(DATASETS_DIR / name) for name in cfg.datasets]
    print(render_markdown(results, cfg.baseline))
    if save:
        out = write_run("decision_bench", {"baseline": cfg.baseline, "results": results})
        print(f"\nsaved {out}")
    return (0 if results else 1), results


def run_from_config(path: Path) -> int:
    code, _ = run(load_config(path))
    return code
