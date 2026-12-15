"""Metrics for the decision-model bake-off — Phase 1 of PLAN-decision-models.md.

Pure Python, no numpy, so every number can be checked by hand in tests/evals/decision_bench.

Classification (Tracks A and B): accuracy, per-label precision/recall/F1, macro-F1, a confusion
matrix, and the cascade metrics: coverage, selective accuracy and fallback rate at a confidence
threshold, plus expected calibration error. Track B adds agreement with the gold labels as
Cohen's kappa (quadratic-weighted for ordinal scores) and, for scores, mean absolute error and
within-one accuracy.

Spans (Track C): strict (same offsets and label) and relaxed (overlapping, same label)
precision/recall/F1 per label; document leakage rate (any gold PHI character left unredacted,
whatever label the prediction had, because a redaction with the wrong type still protects the
text); over-redaction rate on protected clinical text.

Shared: Wilson score intervals for rates, determinism across repeated runs, latency percentiles.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from evals.decision_bench.schemas import Span

ABSTAIN = "__abstain__"


@dataclass(frozen=True)
class Prediction:
    """One model output for one item. `label` is ABSTAIN when the model declines to answer."""

    label: str
    confidence: float | None = None
    probabilities: dict[str, float] | None = None


@dataclass
class LabelScores:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class ClassificationReport:
    accuracy: float
    macro_f1: float
    per_label: dict[str, LabelScores]
    confusion: dict[str, dict[str, int]]  # gold label -> predicted label -> count
    n: int


@dataclass
class SelectiveReport:
    threshold: float
    coverage: float  # fraction of items accepted (not abstained, confidence >= threshold)
    selective_accuracy: float | None  # accuracy on accepted items; None if nothing accepted
    fallback_rate: float  # 1 - coverage: items that would go to the LLM
    accepted: int
    n: int


@dataclass
class SpanReport:
    precision: float
    recall: float
    f1: float
    per_label: dict[str, LabelScores]
    tp: int
    fp: int
    fn: int


@dataclass
class DeterminismReport:
    runs: int
    items: int
    exact_rate: float  # items whose every run equals the first run exactly
    label_agreement_rate: float  # items whose every run has the first run's label
    max_probability_diff: float | None  # largest |p_run - p_first| over items, runs and labels
    unstable_items: list[int] = field(default_factory=list)  # indexes whose label changed


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2 * precision * recall, precision + recall)


def classification_report(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> ClassificationReport:
    """Accuracy, per-label P/R/F1 and macro-F1 over `labels`.

    An abstained prediction counts as wrong for accuracy and recall and adds no false positive.
    Macro-F1 averages over every label in the label set, including ones with no gold support,
    so a model that never predicts a rare label is penalised for it.
    """
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} items, pred has {len(pred)}")
    unknown = set(gold) - set(labels)
    if unknown:
        raise ValueError(f"gold labels not in the label set: {sorted(unknown)}")
    confusion: dict[str, dict[str, int]] = {g: dict.fromkeys([*labels, ABSTAIN], 0) for g in labels}
    for g, p in zip(gold, pred, strict=True):
        confusion[g][p if p in confusion[g] else ABSTAIN] += 1
    per_label: dict[str, LabelScores] = {}
    for label in labels:
        tp = confusion[label][label]
        predicted = sum(confusion[g][label] for g in labels)
        support = sum(confusion[label].values())
        precision = _safe_div(tp, predicted)
        recall = _safe_div(tp, support)
        per_label[label] = LabelScores(precision, recall, _f1(precision, recall), support)
    correct = sum(confusion[label][label] for label in labels)
    return ClassificationReport(
        accuracy=_safe_div(correct, len(gold)),
        macro_f1=_safe_div(sum(s.f1 for s in per_label.values()), len(labels)),
        per_label=per_label,
        confusion=confusion,
        n=len(gold),
    )


def selective_report(gold: Sequence[str], preds: Sequence[Prediction], threshold: float) -> SelectiveReport:
    """Cascade view: accept a prediction when it isn't an abstention and its confidence >= threshold.

    A prediction with no confidence is accepted only at threshold <= 0 (a model that exposes no
    score can't be gated).
    """
    if len(gold) != len(preds):
        raise ValueError(f"gold has {len(gold)} items, preds has {len(preds)}")
    accepted = [
        (g, p)
        for g, p in zip(gold, preds, strict=True)
        if p.label != ABSTAIN and (threshold <= 0 or (p.confidence is not None and p.confidence >= threshold))
    ]
    n = len(gold)
    coverage = _safe_div(len(accepted), n)
    return SelectiveReport(
        threshold=threshold,
        coverage=coverage,
        selective_accuracy=(sum(g == p.label for g, p in accepted) / len(accepted)) if accepted else None,
        fallback_rate=1.0 - coverage if n else 0.0,
        accepted=len(accepted),
        n=n,
    )


def accuracy_at_coverage(gold: Sequence[str], preds: Sequence[Prediction], coverage: float) -> float | None:
    """Accuracy on the `coverage` share of items the model is most confident about.

    The cascade view without a fitted threshold: at coverage 0.5 the gate keeps the most
    confident half and sends the rest to the LLM. Abstentions and missing confidences rank last.
    Ties keep dataset order. None when no item is kept.
    """
    if len(gold) != len(preds):
        raise ValueError(f"gold has {len(gold)} items, preds has {len(preds)}")
    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage {coverage} must be in (0, 1]")

    def rank(i: int) -> float:
        p = preds[i]
        return -1.0 if p.label == ABSTAIN or p.confidence is None else p.confidence

    keep = sorted(range(len(gold)), key=lambda i: -rank(i))[: math.floor(coverage * len(gold))]
    kept = [i for i in keep if preds[i].label != ABSTAIN]
    if not keep:
        return None
    return sum(gold[i] == preds[i].label for i in kept) / len(keep)


def risk_coverage(
    gold: Sequence[str], preds: Sequence[Prediction], thresholds: Sequence[float]
) -> list[SelectiveReport]:
    """selective_report at each threshold, for choosing a gate in Phase 3."""
    return [selective_report(gold, preds, t) for t in thresholds]


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """ECE with equal-width bins on [0, 1]; a confidence of exactly 1.0 falls in the top bin."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    if not confidences:
        return 0.0
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for conf, ok in zip(confidences, correct, strict=True):
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"confidence {conf} is outside [0, 1]")
        bins[min(int(conf * n_bins), n_bins - 1)].append((conf, ok))
    total = len(confidences)
    return sum(len(b) / total * abs(sum(c for c, _ in b) / len(b) - sum(ok for _, ok in b) / len(b)) for b in bins if b)


def cohens_kappa(
    gold: Sequence[str],
    pred: Sequence[str],
    labels: Sequence[str],
    weights: Literal["none", "linear", "quadratic"] = "none",
) -> float | None:
    """Cohen's kappa between gold and predicted labels, over items whose prediction is a label.

    Abstentions are left out (report coverage beside it). For an ordinal scale pass `labels` in
    order, lowest first, with linear or quadratic weights. None when fewer than two items remain
    or chance agreement is total (every item in one category on both sides).
    """
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} items, pred has {len(pred)}")
    index = {label: i for i, label in enumerate(labels)}
    pairs = [(index[g], index[p]) for g, p in zip(gold, pred, strict=True) if p in index]
    k = len(labels)
    if len(pairs) < 2 or k < 2:
        return None

    def weight(i: int, j: int) -> float:
        if weights == "none":
            return 0.0 if i == j else 1.0
        d = abs(i - j) / (k - 1)
        return d if weights == "linear" else d * d

    n = len(pairs)
    gold_counts = Counter(i for i, _ in pairs)
    pred_counts = Counter(j for _, j in pairs)
    observed = sum(weight(i, j) for i, j in pairs) / n
    expected = sum(gold_counts[i] * pred_counts[j] * weight(i, j) for i in range(k) for j in range(k)) / (n * n)
    return None if expected == 0 else 1.0 - observed / expected


@dataclass
class OrdinalReport:
    mean_absolute_error: float | None  # in scale steps, over answered items
    within_one: float | None  # fraction of answered items off by at most one step
    answered: int
    n: int


def ordinal_report(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> OrdinalReport:
    """Distance metrics for an ordered scale (labels lowest first); abstentions are left out."""
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} items, pred has {len(pred)}")
    index = {label: i for i, label in enumerate(labels)}
    diffs = [abs(index[g] - index[p]) for g, p in zip(gold, pred, strict=True) if p in index]
    if not diffs:
        return OrdinalReport(None, None, 0, len(gold))
    return OrdinalReport(
        mean_absolute_error=sum(diffs) / len(diffs),
        within_one=sum(d <= 1 for d in diffs) / len(diffs),
        answered=len(diffs),
        n=len(gold),
    )


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; (0, 1) when n == 0."""
    if n == 0:
        return (0.0, 1.0)
    if not 0 <= successes <= n:
        raise ValueError(f"successes {successes} outside [0, {n}]")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def span_report(
    gold_docs: Sequence[Sequence[Span]],
    pred_docs: Sequence[Sequence[Span]],
    labels: Sequence[str],
    mode: str = "strict",
) -> SpanReport:
    """Micro P/R/F1 over all documents, plus per-label scores.

    strict: a prediction matches a gold span with the same label and identical offsets.
    relaxed: a prediction matches a gold span with the same label that it overlaps.
    Each gold span and each prediction is matched at most once.
    """
    if mode not in ("strict", "relaxed"):
        raise ValueError(f"mode must be 'strict' or 'relaxed', got {mode!r}")
    if len(gold_docs) != len(pred_docs):
        raise ValueError(f"{len(gold_docs)} gold documents, {len(pred_docs)} predicted")
    counts = {label: Counter[str]() for label in labels}
    for gold, pred in zip(gold_docs, pred_docs, strict=True):
        unmatched = list(gold)
        for p in sorted(pred, key=lambda s: (s.start, s.end)):
            match = next(
                (
                    g
                    for g in unmatched
                    if g.label == p.label
                    and ((g.start, g.end) == (p.start, p.end) if mode == "strict" else _overlaps(g, p))
                ),
                None,
            )
            if p.label not in counts:
                counts[p.label] = Counter()
            if match is not None:
                unmatched.remove(match)
                counts[p.label]["tp"] += 1
            else:
                counts[p.label]["fp"] += 1
        for g in unmatched:
            counts.setdefault(g.label, Counter())["fn"] += 1
    per_label: dict[str, LabelScores] = {}
    for label, c in counts.items():
        precision = _safe_div(c["tp"], c["tp"] + c["fp"])
        recall = _safe_div(c["tp"], c["tp"] + c["fn"])
        per_label[label] = LabelScores(precision, recall, _f1(precision, recall), c["tp"] + c["fn"])
    tp = sum(c["tp"] for c in counts.values())
    fp = sum(c["fp"] for c in counts.values())
    fn = sum(c["fn"] for c in counts.values())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return SpanReport(precision, recall, _f1(precision, recall), per_label, tp, fp, fn)


def _covered(span: Span, preds: Sequence[Span]) -> bool:
    """True when every character of `span` lies inside some predicted span (any label)."""
    chars = set(range(span.start, span.end))
    for p in preds:
        chars -= set(range(p.start, p.end))
    return not chars


def leakage(gold_docs: Sequence[Sequence[Span]], pred_docs: Sequence[Sequence[Span]]) -> tuple[int, int]:
    """(leaked documents, documents with any PHI). A document leaks if any gold PHI character is not redacted."""
    with_phi = [(g, p) for g, p in zip(gold_docs, pred_docs, strict=True) if g]
    leaked = sum(any(not _covered(span, pred) for span in gold) for gold, pred in with_phi)
    return leaked, len(with_phi)


def over_redaction(protected_docs: Sequence[Sequence[Span]], pred_docs: Sequence[Sequence[Span]]) -> tuple[int, int]:
    """(protected spans touched by any prediction, protected spans in total)."""
    touched = total = 0
    for protected, pred in zip(protected_docs, pred_docs, strict=True):
        for span in protected:
            total += 1
            touched += any(_overlaps(span, p) for p in pred)
    return touched, total


def determinism_report(runs: Sequence[Sequence[Prediction]]) -> DeterminismReport:
    """Compare every run against the first; all runs must cover the same items in the same order."""
    if not runs:
        raise ValueError("need at least one run")
    n = len(runs[0])
    if any(len(r) != n for r in runs):
        raise ValueError("every run must have the same number of items")
    exact = agree = 0
    unstable: list[int] = []
    max_diff: float | None = None
    for i in range(n):
        first = runs[0][i]
        exact += all(r[i] == first for r in runs)
        same_label = all(r[i].label == first.label for r in runs)
        agree += same_label
        if not same_label:
            unstable.append(i)
        for r in runs[1:]:
            a, b = first.probabilities, r[i].probabilities
            if a is not None and b is not None:
                diff = max(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in a.keys() | b.keys())
                max_diff = diff if max_diff is None else max(max_diff, diff)
    return DeterminismReport(
        runs=len(runs),
        items=n,
        exact_rate=_safe_div(exact, n),
        label_agreement_rate=_safe_div(agree, n),
        max_probability_diff=max_diff,
        unstable_items=unstable,
    )


def latency_summary(ms: Sequence[float]) -> dict[str, float]:
    """Nearest-rank percentiles (p50, p90, p95, p99), mean and max, in milliseconds."""
    if not ms:
        raise ValueError("no latency samples")
    ordered = sorted(ms)

    def pct(q: float) -> float:
        return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]

    return {
        "n": len(ordered),
        "p50": pct(50),
        "p90": pct(90),
        "p95": pct(95),
        "p99": pct(99),
        "mean": sum(ordered) / len(ordered),
        "max": ordered[-1],
    }
