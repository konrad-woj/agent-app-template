"""Cascade metrics (Phase 3): threshold fitting, cross-fitting and joining run files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.decision_bench import cascade
from evals.decision_bench.metrics import ABSTAIN, Prediction
from evals.decision_bench.schemas import DATASETS_DIR, RoutingDataset, load_dataset


def _items(name: str) -> list:
    dataset = load_dataset(DATASETS_DIR / name)
    assert isinstance(dataset, RoutingDataset)
    return list(dataset.items)


def P(label: str, confidence: float | None = None) -> Prediction:
    return Prediction(label=label, confidence=confidence)


def test_outcome_uses_model_when_confident_and_llm_otherwise() -> None:
    gold = ["a", "b", "a", "b"]
    model = [P("a", 0.9), P("a", 0.4), P(ABSTAIN, 0.0), P("b", None)]
    llm = [P("b"), P("b"), P("a"), P("a")]
    o = cascade.outcome(gold, model, llm, threshold=0.5)
    # kept: item 0 only (right); LLM answers 1 (right), 2 (right), 3 (wrong)
    assert o.accuracy == pytest.approx(0.75)
    assert o.fallback_rate == pytest.approx(0.75)
    assert o.model_accuracy == 1.0


def test_outcome_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="items"):
        cascade.outcome(["a"], [P("a", 1.0)], [], threshold=0.5)


def test_fit_threshold_respects_fallback_cap() -> None:
    gold = ["a"] * 4
    # the model is wrong on its most confident items, so the best accuracy would send everything to the LLM
    model = [P("b", 0.9), P("b", 0.8), P("a", 0.7), P("a", 0.6)]
    llm = [P("a")] * 4
    t = cascade.fit_threshold(gold, model, llm, max_fallback=0.5)
    assert cascade.outcome(gold, model, llm, t).fallback_rate <= 0.5


def test_fit_threshold_prefers_lower_threshold_on_ties() -> None:
    gold = ["a"] * 4
    model = [P("a", 0.9), P("a", 0.8), P("a", 0.7), P("a", 0.6)]
    llm = [P("a")] * 4
    assert cascade.fit_threshold(gold, model, llm) == 0.6


def test_fit_threshold_without_confidences_sends_everything_to_llm() -> None:
    assert cascade.fit_threshold(["a"], [P("a", None)], [P("a")]) == float("inf")


def test_fold_ids_are_balanced_and_deterministic() -> None:
    ids = cascade.fold_ids(23, folds=5, seed=0)
    assert ids == cascade.fold_ids(23, folds=5, seed=0)
    counts = [ids.count(f) for f in range(5)]
    assert max(counts) - min(counts) <= 1


def test_cross_fitted_perfect_model_passes_gate() -> None:
    gold = ["a", "b"] * 10
    model = [P(g, 0.5 + i / 100) for i, g in enumerate(gold)]
    llm = [P("a")] * 20  # LLM-only: 50%
    report = cascade.cross_fitted(gold, model, llm)
    assert report.accuracy == 1.0
    # a fold's threshold is fitted without that fold, so its least confident item may go to the LLM
    assert report.fallback_rate <= 0.1
    assert report.gate_passed
    assert report.gap_points == pytest.approx(50.0)


def test_cross_fitted_fails_when_cascade_trails_llm() -> None:
    gold = ["a"] * 20
    model = [P("b", 0.9)] * 20  # always wrong, always confident
    llm = [P("a")] * 20
    report = cascade.cross_fitted(gold, model, llm)
    assert report.llm_accuracy == 1.0
    assert not report.gate_passed


def test_cross_fitted_needs_enough_items() -> None:
    with pytest.raises(ValueError, match="folds"):
        cascade.cross_fitted(["a"] * 3, [P("a", 1.0)] * 3, [P("a")] * 3)


def _run_file(tmp_path: Path, name: str, dataset: str, preds: dict[str, Prediction]) -> Path:
    path = tmp_path / f"{name}.json"
    result = {
        "dataset": dataset,
        "kind": "routing",
        "predictions": [{"id": i, "label": p.label, "confidence": p.confidence} for i, p in preds.items()],
    }
    path.write_text(json.dumps({"results": [result]}))
    return path


def test_compare_joins_runs_by_item_id(tmp_path: Path) -> None:
    name = "routing_scope.gold.yaml"
    items = _items(name)
    model = _run_file(tmp_path, "m", name, {item.id: P(item.label, 0.9) for item in items})
    llm = _run_file(tmp_path, "llm", name, {item.id: P(ABSTAIN) for item in reversed(items)})
    (row,) = cascade.compare(model, llm)
    assert row["dataset"] == name
    assert row["accuracy"] == 1.0
    assert row["llm_accuracy"] == 0.0
    assert "| pass |" in cascade.render("m", [row])


def test_compare_names_missing_predictions(tmp_path: Path) -> None:
    name = "routing_scope.gold.yaml"
    items = _items(name)
    model = _run_file(tmp_path, "m", name, {item.id: P(item.label, 0.9) for item in items[1:]})
    llm = _run_file(tmp_path, "llm", name, {item.id: P(item.label) for item in items})
    with pytest.raises(ValueError, match="no prediction"):
        cascade.compare(model, llm)


def test_compare_rejects_runs_without_predictions(tmp_path: Path) -> None:
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"results": [{"dataset": "routing_scope.gold.yaml", "kind": "routing"}]}))
    with pytest.raises(ValueError, match="per-item predictions"):
        cascade.compare(path, path)
