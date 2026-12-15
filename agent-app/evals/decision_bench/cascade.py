"""Cascade metrics: decision model first, the LLM on low confidence — Phase 3 of PLAN-decision-models.md.

The quality gate compares the cascade with the LLM alone on the same gold set: cascade accuracy
within 2 points of LLM-only, with the LLM answering at most half of the items. The cascade accepts
the model's answer when its confidence is at least a threshold and otherwise uses the LLM's answer.

The threshold is fitted on gold items, so measuring on those same items would flatter it. Each
item's threshold is fitted on the other folds (5-fold cross-fitting with a fixed seed) and applied
to the item's own fold; every gold item is scored once, by a threshold that never saw it.

Inputs are run JSONs that hold per-item `predictions` (`score_labels` writes them): a bake-off
model file (`bakeoff.py`) and an LLM-only run (`evals/run.py decision_llm_baseline`). Items are
joined by dataset and item id.

    uv run python -m evals.decision_bench.cascade \\
        --model evals/.runs/decision_bench/bakeoff/<run>/vela.json \\
        --llm evals/.runs/decision_bench/<stamp>.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evals.decision_bench.metrics import ABSTAIN, Prediction

MAX_FALLBACK = 0.5  # the LLM may answer at most half of the items
MAX_GAP = 0.02  # cascade accuracy may be at most 2 points below LLM-only
FOLDS = 5


@dataclass(frozen=True)
class CascadeOutcome:
    """The cascade at one threshold on one set of items."""

    accuracy: float  # end to end: the model's answer when accepted, the LLM's otherwise
    fallback_rate: float  # share of items sent to the LLM
    model_accuracy: float | None  # accuracy on the items the model kept; None when it kept none


@dataclass(frozen=True)
class CascadeReport:
    n: int
    llm_accuracy: float
    model_accuracy: float  # the model alone, every item
    accuracy: float  # the cross-fitted cascade
    fallback_rate: float
    model_accuracy_when_kept: float | None
    thresholds: list[float]  # one per fold
    gap_points: float  # (cascade - LLM-only) in percentage points
    gate_passed: bool


def _accepts(p: Prediction, threshold: float) -> bool:
    return p.label != ABSTAIN and p.confidence is not None and p.confidence >= threshold


def outcome(
    gold: Sequence[str], model: Sequence[Prediction], llm: Sequence[Prediction], threshold: float
) -> CascadeOutcome:
    """The cascade at `threshold`. A model answer with no confidence is never accepted."""
    if not len(gold) == len(model) == len(llm):
        raise ValueError(f"gold, model and llm have {len(gold)}, {len(model)} and {len(llm)} items")
    if not gold:
        raise ValueError("no items")
    kept = [_accepts(m, threshold) for m in model]
    answers = [m.label if k else lm.label for m, lm, k in zip(model, llm, kept, strict=True)]
    kept_correct = [g == m.label for g, m, k in zip(gold, model, kept, strict=True) if k]
    return CascadeOutcome(
        accuracy=sum(g == a for g, a in zip(gold, answers, strict=True)) / len(gold),
        fallback_rate=1 - sum(kept) / len(gold),
        model_accuracy=sum(kept_correct) / len(kept_correct) if kept_correct else None,
    )


def fit_threshold(
    gold: Sequence[str], model: Sequence[Prediction], llm: Sequence[Prediction], max_fallback: float = MAX_FALLBACK
) -> float:
    """The threshold with the best cascade accuracy whose fallback rate is at most `max_fallback`.

    Candidates are the model's own confidences. Ties go to the lower threshold (less fallback).
    When no candidate keeps the fallback rate low enough, the lowest threshold is returned.
    """
    candidates = sorted({m.confidence for m in model if m.label != ABSTAIN and m.confidence is not None})
    if not candidates:
        return float("inf")  # nothing can be accepted: everything goes to the LLM
    best: tuple[float, float] | None = None  # (accuracy, threshold)
    for t in candidates:
        o = outcome(gold, model, llm, t)
        if o.fallback_rate > max_fallback + 1e-9:
            continue
        if best is None or o.accuracy > best[0] + 1e-12:
            best = (o.accuracy, t)
    return candidates[0] if best is None else best[1]


def fold_ids(n: int, folds: int = FOLDS, seed: int = 0) -> list[int]:
    """A fold number per item: shuffled with a fixed seed, sizes differing by at most one."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    out = [0] * n
    for rank, i in enumerate(order):
        out[i] = rank % folds
    return out


def cross_fitted(
    gold: Sequence[str],
    model: Sequence[Prediction],
    llm: Sequence[Prediction],
    folds: int = FOLDS,
    seed: int = 0,
    max_fallback: float = MAX_FALLBACK,
    max_gap: float = MAX_GAP,
) -> CascadeReport:
    """Score each fold with a threshold fitted on the other folds, then pool the folds."""
    n = len(gold)
    if n < folds:
        raise ValueError(f"{n} items is fewer than {folds} folds")
    assignment = fold_ids(n, folds, seed)
    answers: list[str] = [""] * n
    kept: list[bool] = [False] * n
    thresholds: list[float] = []
    for f in range(folds):
        train = [i for i in range(n) if assignment[i] != f]
        t = fit_threshold([gold[i] for i in train], [model[i] for i in train], [llm[i] for i in train], max_fallback)
        thresholds.append(t)
        for i in range(n):
            if assignment[i] == f:
                kept[i] = _accepts(model[i], t)
                answers[i] = model[i].label if kept[i] else llm[i].label
    accuracy = sum(g == a for g, a in zip(gold, answers, strict=True)) / n
    fallback = 1 - sum(kept) / n
    kept_correct = [gold[i] == model[i].label for i in range(n) if kept[i]]
    llm_accuracy = sum(g == p.label for g, p in zip(gold, llm, strict=True)) / n
    return CascadeReport(
        n=n,
        llm_accuracy=llm_accuracy,
        model_accuracy=sum(g == p.label for g, p in zip(gold, model, strict=True)) / n,
        accuracy=accuracy,
        fallback_rate=fallback,
        model_accuracy_when_kept=sum(kept_correct) / len(kept_correct) if kept_correct else None,
        thresholds=thresholds,
        gap_points=100 * (accuracy - llm_accuracy),
        gate_passed=accuracy >= llm_accuracy - max_gap - 1e-9 and fallback <= max_fallback + 1e-9,
    )


# --- run files ---------------------------------------------------------------------------------


def _predictions(result: dict[str, Any]) -> dict[str, Prediction]:
    if "predictions" not in result:
        raise ValueError(
            f"{result.get('dataset')}: the run has no per-item predictions; re-run it with this version of the bench"
        )
    return {p["id"]: Prediction(label=p["label"], confidence=p["confidence"]) for p in result["predictions"]}


def _label_results(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text())
    return {r["dataset"]: r for r in payload["results"] if r.get("kind") in {"routing", "eval"}}


def compare(model_path: Path, llm_path: Path) -> list[dict[str, Any]]:
    """Cross-fitted cascade per dataset found in both runs."""
    from evals.decision_bench.schemas import DATASETS_DIR, EvalDataset, RoutingDataset, load_dataset

    model_runs, llm_runs = _label_results(model_path), _label_results(llm_path)
    rows = []
    for name in sorted(model_runs.keys() & llm_runs.keys()):
        dataset = load_dataset(DATASETS_DIR / name)
        if not isinstance(dataset, RoutingDataset | EvalDataset):
            raise ValueError(f"{name} is not a Track A or B dataset")
        model_preds, llm_preds = _predictions(model_runs[name]), _predictions(llm_runs[name])
        ids = [item.id for item in dataset.items]
        missing = [i for i in ids if i not in model_preds or i not in llm_preds]
        if missing:
            raise ValueError(f"{name}: no prediction for {len(missing)} items, e.g. {missing[:3]}")
        report = cross_fitted(
            [item.label for item in dataset.items], [model_preds[i] for i in ids], [llm_preds[i] for i in ids]
        )
        rows.append({"dataset": name, **asdict(report)})
    return rows


def render(model_name: str, rows: list[dict[str, Any]]) -> str:
    lines = [
        f"## Cascade: {model_name}, then the LLM",
        "",
        f"Thresholds cross-fitted over {FOLDS} folds; gate: within {100 * MAX_GAP:.0f} points of LLM-only "
        f"with at most {100 * MAX_FALLBACK:.0f}% sent to the LLM.",
        "",
        "| Dataset | n | LLM-only % | Model alone % | Cascade % | Gap (points) | Sent to LLM % "
        "| Model accuracy when kept % | Gate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        kept = "—" if r["model_accuracy_when_kept"] is None else f"{100 * r['model_accuracy_when_kept']:.1f}"
        lines.append(
            f"| {r['dataset']} | {r['n']} | {100 * r['llm_accuracy']:.1f} | {100 * r['model_accuracy']:.1f} "
            f"| {100 * r['accuracy']:.1f} | {r['gap_points']:+.1f} | {100 * r['fallback_rate']:.1f} | {kept} "
            f"| {'pass' if r['gate_passed'] else 'fail'} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, nargs="+", help="bake-off model JSON(s)")
    parser.add_argument("--llm", type=Path, required=True, help="decision_llm_baseline run JSON")
    parser.add_argument("--out", type=Path, help="also write the markdown here")
    args = parser.parse_args(argv)
    sections = [render(path.stem, compare(path, args.llm)) for path in args.model]
    text = "\n\n".join(sections)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
