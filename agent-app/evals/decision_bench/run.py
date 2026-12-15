"""Score a baseline on decision-bench datasets — Phase 1 of PLAN-decision-models.md.

    uv run python evals/run.py decision_baseline       # rules: offline, reproducible
    uv run python evals/run.py decision_llm_baseline   # the configured LLM on Tracks A and B

Runs a baseline over each dataset in the config, prints a markdown report and saves the full
numbers to evals/.runs/decision_bench/<stamp>.json. `baseline: rules` (baselines.py) needs no LLM,
model download, app server or database, so its numbers are reproducible on any machine.
`baseline: llm` (llm_baseline.py) asks the app's configured LLM, which is the "LLM-only" number
the cascade gate is measured against; PHI datasets keep the regex baseline either way. Phase 2
adds the decision-model clients to the same report.

Exit code 0 when every dataset was scored (baseline numbers aren't gated), 1 when the config
selects nothing.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from evals._results import write_run
from evals.decision_bench.baselines import KeywordRouter, RegexPhiDetector, RuleJudge
from evals.decision_bench.metrics import (
    ABSTAIN,
    Prediction,
    accuracy_at_coverage,
    classification_report,
    cohens_kappa,
    expected_calibration_error,
    leakage,
    ordinal_report,
    over_redaction,
    selective_report,
    span_report,
    wilson_interval,
)
from evals.decision_bench.schemas import (
    DATASETS_DIR,
    EvalDataset,
    EvalItem,
    LabelSet,
    PhiDataset,
    RoutingDataset,
    Span,
    load_dataset,
)

Baseline = Literal["rules", "llm"]
# (context, text) -> prediction; routing items have no context
Predictor = Callable[[str | None, str], Prediction]


class DecisionBenchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["decision_bench"]
    baseline: Baseline = "rules"
    datasets: list[str] = Field(min_length=1)  # file names under evals/decision_bench/datasets/


def load_config(path: Path) -> DecisionBenchConfig:
    return DecisionBenchConfig.model_validate(yaml.safe_load(path.read_text()))


def make_predictor(label_set: LabelSet, baseline: Baseline) -> Predictor:
    """The baseline's predict function for a single- or pair-label set."""
    if baseline == "llm":
        from app.graph.nodes._llm_invoke import NodeLLMConfig, build_llm  # imported here: only llm runs need it
        from evals.decision_bench.llm_baseline import LlmJudge

        return LlmJudge(label_set, build_llm(NodeLLMConfig(temperature=0.0))).predict
    if label_set.task == "pair_label":
        judge = RuleJudge(label_set.name)
        return lambda context, text: judge.predict(context or "", text)
    router = KeywordRouter(label_set.name)
    return lambda _context, text: router.predict(text)


def score_labels(dataset: RoutingDataset | EvalDataset, predict: Predictor) -> dict[str, Any]:
    """Classification metrics for Track A (one input) and Track B (two inputs) datasets."""
    label_set = dataset.label_set
    labels = label_set.label_ids
    contexts = [item.context if isinstance(item, EvalItem) else None for item in dataset.items]
    gold = [item.label for item in dataset.items]
    preds = [predict(context, item.text) for context, item in zip(contexts, dataset.items, strict=True)]
    pred_labels = [p.label for p in preds]
    report = classification_report(gold, pred_labels, labels)
    selective = selective_report(gold, preds, threshold=0.0)
    correct = sum(g == p for g, p in zip(gold, pred_labels, strict=True))
    # (confidence, correct) for answered items that report a confidence, for calibration
    scored = [
        (p.confidence, g == p.label)
        for g, p in zip(gold, preds, strict=True)
        if p.label != ABSTAIN and p.confidence is not None
    ]
    errors = [
        {"id": item.id, "gold": g, "pred": p, "text": item.text} | ({"context": c} if c is not None else {})
        for item, c, g, p in zip(dataset.items, contexts, gold, pred_labels, strict=True)
        if g != p
    ]
    result: dict[str, Any] = {
        "kind": "eval" if isinstance(dataset, EvalDataset) else "routing",
        "n": report.n,
        "accuracy": report.accuracy,
        "accuracy_ci95": wilson_interval(correct, report.n),
        "macro_f1": report.macro_f1,
        "kappa": cohens_kappa(gold, pred_labels, labels, weights="quadratic" if label_set.ordinal else "none"),
        "per_label": {k: dataclasses.asdict(v) for k, v in report.per_label.items()},
        "confusion": report.confusion,
        "coverage": selective.coverage,
        "selective_accuracy": selective.selective_accuracy,
        "abstained": sum(p == ABSTAIN for p in pred_labels),
        "ece": expected_calibration_error([c for c, _ in scored], [ok for _, ok in scored]) if scored else None,
        # the cascade view at 50% fallback; meaningless when every confidence is the same (rules)
        "accuracy_at_50_coverage": accuracy_at_coverage(gold, preds, 0.5) if len({c for c, _ in scored}) > 1 else None,
        "errors": errors,
        # every item's answer, so the cascade (cascade.py) can join a decision model's run with the LLM's
        "predictions": [
            {"id": item.id, "label": p.label, "confidence": p.confidence}
            for item, p in zip(dataset.items, preds, strict=True)
        ],
    }
    if label_set.ordinal:
        result["ordinal"] = dataclasses.asdict(ordinal_report(gold, pred_labels, labels))
    if label_set.collapse:
        coarse = sorted(set(label_set.collapse.values()))
        coarse_gold = [label_set.collapse[g] for g in gold]
        coarse_pred = [label_set.collapse.get(p, ABSTAIN) for p in pred_labels]
        collapsed = classification_report(coarse_gold, coarse_pred, coarse)
        result["collapsed"] = {
            "labels": coarse,
            "accuracy": collapsed.accuracy,
            "macro_f1": collapsed.macro_f1,
            "per_label": {k: dataclasses.asdict(v) for k, v in collapsed.per_label.items()},
        }
    return result


# PHI recall gate (PLAN-decision-models.md, "Acceptance gates"): >= 0.95 on names and structured IDs.
GATED_PHI_LABELS = (
    "name",
    "phone",
    "fax",
    "email",
    "ssn",
    "mrn",
    "health_plan_id",
    "account_number",
    "license_number",
    "vehicle_id",
    "device_id",
    "url",
    "ip_address",
)


def score_phi(dataset: PhiDataset, detect: Callable[[str], list[Span]] | None = None) -> dict[str, Any]:
    """Span metrics for a PHI dataset; `detect` defaults to the regex baseline."""
    detect = detect or RegexPhiDetector().predict
    labels = dataset.label_set.label_ids
    gold = [item.spans for item in dataset.items]
    pred = [detect(item.text) for item in dataset.items]
    strict = span_report(gold, pred, labels, mode="strict")
    relaxed = span_report(gold, pred, labels, mode="relaxed")
    leaked, with_phi = leakage(gold, pred)
    touched, protected_total = over_redaction([item.protected for item in dataset.items], pred)
    gated = {k: relaxed.per_label[k].recall for k in GATED_PHI_LABELS if relaxed.per_label[k].support}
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
        "gated_recall": gated,
        "recall_gate_passed": bool(gated) and all(r >= 0.95 for r in gated.values()),
    }


def score(path: Path, baseline: Baseline = "rules") -> dict[str, Any]:
    dataset = load_dataset(path)
    if isinstance(dataset, PhiDataset):
        result = {"predictor": "regex", **score_phi(dataset)}
    else:
        result = {"predictor": baseline, **score_labels(dataset, make_predictor(dataset.label_set, baseline))}
    review = {s: sum(i.review_status == s for i in dataset.items) for s in ("draft", "reviewed")}
    return {"dataset": path.name, "label_set": dataset.label_set.key, "review_status": review, **result}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def render_markdown(results: list[dict[str, Any]], baseline: str) -> str:
    lines = [f"# Decision bench — `{baseline}` baseline", ""]
    if baseline == "llm" and any(r["kind"] == "phi" for r in results):
        lines += ["PHI datasets are scored with the regex baseline; they are never sent to the LLM.", ""]
    routing = [r for r in results if r["kind"] == "routing"]
    evals = [r for r in results if r["kind"] == "eval"]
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
    if evals:
        lines += [
            "## Track B — eval checks",
            "",
            "| Dataset | n | Accuracy % (95% CI) | Macro-F1 % | Kappa | App verdict accuracy % | Coverage % |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in evals:
            lo, hi = r["accuracy_ci95"]
            kappa = "—" if r["kappa"] is None else f"{r['kappa']:.2f}" + (" (quadratic)" if "ordinal" in r else "")
            coarse = _pct(r["collapsed"]["accuracy"]) if "collapsed" in r else "—"
            lines.append(
                f"| {r['dataset']} | {r['n']} | {_pct(r['accuracy'])} ({_pct(lo)}–{_pct(hi)}) | {_pct(r['macro_f1'])} "
                f"| {kappa} | {coarse} | {_pct(r['coverage'])} |"
            )
        for r in evals:
            if r.get("ordinal") and r["ordinal"]["mean_absolute_error"] is not None:
                o = r["ordinal"]
                lines.append(
                    f"\n{r['dataset']}: mean absolute error {o['mean_absolute_error']:.2f} steps; "
                    f"{_pct(o['within_one'])}% within one step."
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
    results = [score(DATASETS_DIR / name, cfg.baseline) for name in cfg.datasets]
    print(render_markdown(results, cfg.baseline))
    if save:
        out = write_run("decision_bench", {"baseline": cfg.baseline, "results": results})
        print(f"\nsaved {out}")
    return (0 if results else 1), results


def run_from_config(path: Path) -> int:
    code, _ = run(load_config(path))
    return code
