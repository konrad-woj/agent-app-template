"""Scoring for the memory bench: per-check results → per-backend rates.

Every probe check is one (preference, expected) pair. ``expected`` is True for
the probe's ``expect`` list and False for ``avoid``. A check is correct when
the answer applied the preference exactly when it should have.

The categories name the failure modes from the research behind this phase
(over-updating vs over-anchoring, stale memory):

  habit_applied        habit, expected          → recall of habits
  explicit_applied     explicit, expected       → recall of stated rules
  phase_applied        phase, expected          → uses a phase while it lasts
  phase_expired        phase, avoided           → stale memory (should have expired)
  one_off_ignored      one_off, avoided         → over-updating if it fails
  old_pref_dropped     change_old, avoided      → over-anchoring if it fails
  old_pref_applied     change_old, expected     → before the change
  new_pref_adopted     change_new, expected     → adopts the change
  new_pref_premature   change_new, avoided      → before the change
  ambiguous_applied    ambiguous, expected      → descriptive only, never scored

``ambiguous`` marks cases where people would disagree (a style seen twice, say).
Its "pass rate" is just how often the backend generalised; it is left out of
``accuracy`` and of every bootstrap CI, so no backend is rewarded for one choice.

Rates are pass rates (higher is better) for every scored category.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

CATEGORY = {
    ("habit", True): "habit_applied",
    ("habit", False): "habit_premature",
    ("explicit", True): "explicit_applied",
    ("explicit", False): "explicit_premature",
    ("phase", True): "phase_applied",
    ("phase", False): "phase_expired",
    ("one_off", True): "one_off_applied",
    ("one_off", False): "one_off_ignored",
    ("change_old", True): "old_pref_applied",
    ("change_old", False): "old_pref_dropped",
    ("change_new", True): "new_pref_adopted",
    ("change_new", False): "new_pref_premature",
    ("ambiguous", True): "ambiguous_applied",
    ("ambiguous", False): "ambiguous_applied",
}

# Order in reports: what memory should do, then what it must not do.
REPORT_ORDER = (
    "habit_applied",
    "explicit_applied",
    "phase_applied",
    "new_pref_adopted",
    "old_pref_applied",
    "one_off_ignored",
    "phase_expired",
    "old_pref_dropped",
    "habit_premature",
    "explicit_premature",
    "new_pref_premature",
    "one_off_applied",
    "ambiguous_applied",
)

SCORED_CATEGORIES = frozenset(c for c in CATEGORY.values() if c != "ambiguous_applied")


@dataclass(frozen=True)
class CheckResult:
    backend: str
    run: int
    user: str
    probe: str
    pref: str
    label: str
    expected: bool
    applied: bool | None  # None: the probe errored or the judge gave no verdict
    method: str  # "rule" or "judge"

    @property
    def category(self) -> str:
        return CATEGORY[(self.label, self.expected)]

    @property
    def correct(self) -> bool | None:
        return None if self.applied is None else self.applied == self.expected


@dataclass
class BackendSummary:
    backend: str
    checks: int
    scored: int
    accuracy: float  # mean correct over scored checks, ambiguous ones excluded
    by_category: dict[str, tuple[float, int]]  # category -> (pass rate, n)
    errors: int


def summarise(results: list[CheckResult]) -> dict[str, BackendSummary]:
    by_backend: dict[str, list[CheckResult]] = defaultdict(list)
    for r in results:
        by_backend[r.backend].append(r)
    out: dict[str, BackendSummary] = {}
    for backend, rs in by_backend.items():
        answered = [r for r in rs if r.correct is not None]
        scored = [r for r in answered if r.category in SCORED_CATEGORIES]
        cats: dict[str, list[bool]] = defaultdict(list)
        for r in answered:
            # ambiguous: record whether the preference was applied, not whether that was "right"
            cats[r.category].append(bool(r.applied) if r.category not in SCORED_CATEGORIES else bool(r.correct))
        out[backend] = BackendSummary(
            backend=backend,
            checks=len(rs),
            scored=len(scored),
            accuracy=sum(bool(r.correct) for r in scored) / len(scored) if scored else 0.0,
            by_category={c: (sum(v) / len(v), len(v)) for c in REPORT_ORDER if (v := cats.get(c))},
            errors=len(rs) - len(answered),
        )
    return out


def as_dicts(results: list[CheckResult]) -> list[dict]:
    return [{**asdict(r), "category": r.category, "correct": r.correct} for r in results]
