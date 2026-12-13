"""Metrics for the decision-model bake-off, checked against hand-computed values."""

import math
from typing import ClassVar

import pytest

from evals.decision_bench.metrics import (
    ABSTAIN,
    Prediction,
    classification_report,
    determinism_report,
    expected_calibration_error,
    latency_summary,
    leakage,
    over_redaction,
    risk_coverage,
    selective_report,
    span_report,
    wilson_interval,
)
from evals.decision_bench.schemas import Span

LABELS = ["a", "b", "c"]


class TestClassificationReport:
    def test_hand_computed(self) -> None:
        gold = ["a", "a", "a", "b", "b", "c"]
        pred = ["a", "a", "b", "b", ABSTAIN, "a"]
        r = classification_report(gold, pred, LABELS)
        assert r.accuracy == pytest.approx(3 / 6)
        # a: tp 2, predicted 3, support 3 -> P 2/3, R 2/3
        assert r.per_label["a"].precision == pytest.approx(2 / 3)
        assert r.per_label["a"].recall == pytest.approx(2 / 3)
        # b: tp 1, predicted 2, support 2 -> P 1/2, R 1/2 (the abstention is a miss, not a false positive)
        assert (r.per_label["b"].precision, r.per_label["b"].recall) == (0.5, 0.5)
        # c: never predicted -> P 0, R 0, F1 0, and it still counts in the macro average
        assert r.per_label["c"].f1 == 0.0
        assert r.macro_f1 == pytest.approx((2 / 3 + 0.5 + 0) / 3)
        assert r.confusion["b"][ABSTAIN] == 1

    def test_unknown_prediction_counts_as_abstention(self) -> None:
        r = classification_report(["a"], ["zzz"], LABELS)
        assert r.confusion["a"][ABSTAIN] == 1 and r.accuracy == 0.0

    def test_length_mismatch_and_unknown_gold_raise(self) -> None:
        with pytest.raises(ValueError, match="items"):
            classification_report(["a"], [], LABELS)
        with pytest.raises(ValueError, match="not in the label set"):
            classification_report(["d"], ["a"], LABELS)


class TestSelective:
    GOLD: ClassVar[list[str]] = ["a", "a", "b", "b"]
    PREDS: ClassVar[list[Prediction]] = [
        Prediction("a", 0.9),
        Prediction("b", 0.6),
        Prediction("b", 0.95),
        Prediction(ABSTAIN, 0.99),
    ]

    def test_threshold_gates_items(self) -> None:
        r = selective_report(self.GOLD, self.PREDS, threshold=0.8)
        assert (r.accepted, r.coverage, r.fallback_rate, r.selective_accuracy) == (2, 0.5, 0.5, 1.0)

    def test_abstention_is_never_accepted(self) -> None:
        r = selective_report(self.GOLD, self.PREDS, threshold=0.0)
        assert r.accepted == 3 and r.selective_accuracy == pytest.approx(2 / 3)

    def test_nothing_accepted_gives_none(self) -> None:
        r = selective_report(self.GOLD, self.PREDS, threshold=1.0)
        assert r.selective_accuracy is None and r.fallback_rate == 1.0

    def test_missing_confidence_only_passes_at_zero(self) -> None:
        assert selective_report(["a"], [Prediction("a")], 0.5).accepted == 0
        assert selective_report(["a"], [Prediction("a")], 0.0).accepted == 1

    def test_risk_coverage_is_monotone_in_coverage(self) -> None:
        curve = risk_coverage(self.GOLD, self.PREDS, [0.0, 0.7, 0.92, 1.0])
        assert [c.accepted for c in curve] == [3, 2, 1, 0]


class TestCalibration:
    def test_perfectly_calibrated_is_zero(self) -> None:
        assert expected_calibration_error([0.75] * 4, [True, True, True, False]) == pytest.approx(0.0)

    def test_hand_computed_two_bins(self) -> None:
        # bin 0.9: conf 0.9, acc 0.5 -> gap 0.4, weight 0.5; bin 0.2: conf 0.2, acc 0 -> gap 0.2, weight 0.5
        ece = expected_calibration_error([0.9, 0.9, 0.2, 0.2], [True, False, False, False])
        assert ece == pytest.approx(0.5 * 0.4 + 0.5 * 0.2)

    def test_confidence_one_falls_in_top_bin(self) -> None:
        assert expected_calibration_error([1.0], [True]) == pytest.approx(0.0)

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError):
            expected_calibration_error([1.2], [True])


class TestWilson:
    def test_known_value(self) -> None:
        lo, hi = wilson_interval(8, 10)
        assert lo == pytest.approx(0.4902, abs=1e-4) and hi == pytest.approx(0.9433, abs=1e-4)

    def test_edges(self) -> None:
        assert wilson_interval(0, 0) == (0.0, 1.0)
        assert wilson_interval(0, 20)[0] == 0.0
        assert wilson_interval(20, 20)[1] == pytest.approx(1.0)
        with pytest.raises(ValueError):
            wilson_interval(3, 2)


def s(start: int, end: int, label: str = "name") -> Span:
    return Span(start=start, end=end, label=label)


class TestSpans:
    def test_strict_needs_exact_offsets_and_label(self) -> None:
        gold = [[s(0, 5), s(10, 14, "date")]]
        pred = [[s(0, 5), s(10, 13, "date"), s(20, 25, "phone")]]
        r = span_report(gold, pred, ["name", "date", "phone"], mode="strict")
        assert (r.tp, r.fp, r.fn) == (1, 2, 1)
        assert r.precision == pytest.approx(1 / 3) and r.recall == pytest.approx(1 / 2)

    def test_relaxed_accepts_overlap_with_same_label(self) -> None:
        gold = [[s(0, 5), s(10, 14, "date")]]
        pred = [[s(0, 5), s(10, 13, "date"), s(11, 12, "name")]]
        r = span_report(gold, pred, ["name", "date"], mode="relaxed")
        assert (r.tp, r.fp, r.fn) == (2, 1, 0)

    def test_each_gold_span_matches_once(self) -> None:
        r = span_report([[s(0, 10)]], [[s(0, 4), s(5, 10)]], ["name"], mode="relaxed")
        assert (r.tp, r.fp, r.fn) == (1, 1, 0)

    def test_per_label_includes_unexpected_predicted_labels(self) -> None:
        r = span_report([[]], [[s(0, 3, "other")]], ["name"])
        assert r.per_label["other"].precision == 0.0 and r.fp == 1

    def test_bad_mode(self) -> None:
        with pytest.raises(ValueError):
            span_report([[]], [[]], ["name"], mode="fuzzy")


class TestLeakageAndOverRedaction:
    def test_a_document_leaks_if_any_character_is_left(self) -> None:
        gold = [[s(0, 10)], [s(0, 4)], [s(0, 4), s(6, 9, "date")], []]
        pred = [[s(0, 5, "date"), s(5, 10, "geo")], [s(0, 3)], [s(0, 4)], [s(0, 2)]]
        # doc 1 fully covered by two predictions with other labels (still redacted); doc 2 misses one
        # character; doc 3 misses the date; doc 4 has no PHI and isn't counted.
        assert leakage(gold, pred) == (2, 3)

    def test_over_redaction_counts_touched_protected_spans(self) -> None:
        protected = [[s(0, 9, "drug"), s(10, 15, "dose")], [s(0, 4, "year")]]
        pred = [[s(12, 20)], []]
        assert over_redaction(protected, pred) == (1, 3)


class TestDeterminism:
    def test_identical_runs(self) -> None:
        run = [Prediction("a", 0.9, {"a": 0.9, "b": 0.1})]
        r = determinism_report([run, list(run)])
        assert (r.exact_rate, r.label_agreement_rate, r.max_probability_diff) == (1.0, 1.0, 0.0)

    def test_float_noise_keeps_labels(self) -> None:
        a = [Prediction("a", 0.9, {"a": 0.9, "b": 0.1}), Prediction("b", 0.8, {"a": 0.2, "b": 0.8})]
        b = [Prediction("a", 0.9001, {"a": 0.9001, "b": 0.0999}), Prediction("a", 0.55, {"a": 0.55, "b": 0.45})]
        r = determinism_report([a, b])
        assert r.exact_rate == 0.0 and r.label_agreement_rate == 0.5 and r.unstable_items == [1]
        assert r.max_probability_diff == pytest.approx(0.35)

    def test_no_probabilities(self) -> None:
        assert determinism_report([[Prediction("a")], [Prediction("a")]]).max_probability_diff is None

    def test_mismatched_runs_raise(self) -> None:
        with pytest.raises(ValueError):
            determinism_report([[Prediction("a")], []])
        with pytest.raises(ValueError):
            determinism_report([])


class TestLatency:
    def test_nearest_rank(self) -> None:
        summary = latency_summary([float(x) for x in range(1, 101)])
        assert (summary["p50"], summary["p90"], summary["p95"], summary["p99"], summary["max"]) == (50, 90, 95, 99, 100)
        assert math.isclose(summary["mean"], 50.5)

    def test_single_sample_and_empty(self) -> None:
        assert latency_summary([7.0])["p99"] == 7.0
        with pytest.raises(ValueError):
            latency_summary([])
