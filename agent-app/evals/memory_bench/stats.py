"""Uncertainty for the memory bench: user-clustered bootstrap confidence intervals.

Checks from one user are not independent (one bad extraction fails every probe of
that user), so the bootstrap resamples users, not checks. A paired difference
between two backends resamples the same users for both, which is what makes a
"backend A beats backend B" claim testable on a small dataset.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Sequence

from evals.memory_bench.metrics import SCORED_CATEGORIES, CheckResult

type Interval = tuple[float, float, float]  # (point estimate, low, high)


def _by_user(results: Sequence[CheckResult]) -> dict[str, list[CheckResult]]:
    out: dict[str, list[CheckResult]] = defaultdict(list)
    for r in results:
        out[r.user].append(r)
    return out


def _accuracy(rs: Sequence[CheckResult], category: str | None) -> float | None:
    vals = [
        bool(r.correct)
        for r in rs
        if r.correct is not None and (r.category == category if category else r.category in SCORED_CATEGORIES)
    ]
    return sum(vals) / len(vals) if vals else None


def _percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _bootstrap(
    users: list[str], stat: Callable[[list[str]], float | None], iters: int, seed: int, alpha: float
) -> Interval | None:
    point = stat(users)
    if point is None:
        return None
    rng = random.Random(seed)
    samples = [s for _ in range(iters) if (s := stat(rng.choices(users, k=len(users)))) is not None]
    if not samples:
        return None
    return point, _percentile(samples, alpha / 2), _percentile(samples, 1 - alpha / 2)


def bootstrap_ci(
    results: Sequence[CheckResult],
    backend: str,
    category: str | None = None,
    *,
    iters: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval | None:
    """Pass rate of one backend (overall, or one category) with a user-clustered bootstrap CI."""
    groups = _by_user([r for r in results if r.backend == backend])

    def stat(users: list[str]) -> float | None:
        return _accuracy([r for u in users for r in groups[u]], category)

    return _bootstrap(sorted(groups), stat, iters, seed, alpha)


def paired_difference(
    results: Sequence[CheckResult],
    a: str,
    b: str,
    category: str | None = None,
    *,
    iters: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Interval | None:
    """Pass rate of ``a`` minus ``b`` on the same resampled users. A CI that excludes 0 is a real gap."""
    ga = _by_user([r for r in results if r.backend == a])
    gb = _by_user([r for r in results if r.backend == b])
    common = sorted(set(ga) & set(gb))

    def stat(users: list[str]) -> float | None:
        pa = _accuracy([r for u in users for r in ga[u]], category)
        pb = _accuracy([r for u in users for r in gb[u]], category)
        return None if pa is None or pb is None else pa - pb

    return _bootstrap(common, stat, iters, seed, alpha)
