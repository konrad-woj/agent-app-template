"""Memory bench bias controls: generator ground truth, frozen split, ambiguous cases, bootstrap CIs."""

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from evals.memory_bench import generate as gen
from evals.memory_bench.checks import apply_rule
from evals.memory_bench.metrics import CheckResult, summarise
from evals.memory_bench.schemas import MemoryBenchConfig, MemoryDataset, dataset_sha256, load_dataset
from evals.memory_bench.stats import bootstrap_ci, paired_difference

T = datetime(2026, 9, 1)


def _day(n: int) -> datetime:
    return T + timedelta(days=n)


def test_generator_is_seeded_and_valid():
    a, b = gen.generate("dev", 6, seed=3), gen.generate("dev", 6, seed=3)
    assert a == b
    assert gen.generate("dev", 6, seed=4) != a
    ds = MemoryDataset.model_validate(a)
    for u in ds.users:
        for p in u.preferences:
            assert p.rule is not None  # generated checks never need the LLM judge
            apply_rule(p.rule, "text")


def test_dev_and_test_phrasings_are_disjoint():
    for pool in (gen.TOPICS, gen.PROBE_QUERIES, gen.ASK, gen.EXPLICIT, gen.ONE_OFF, gen.CHANGE):
        assert not set(gen._half(pool, "dev")) & set(gen._half(pool, "test"))


def test_shipped_generated_splits_match_their_generator():
    splits: tuple[tuple[gen.Split, int], ...] = (("dev", 1), ("test", 2))
    for split, seed in splits:
        shipped = load_dataset(f"memory/generated_{split}.yaml")
        assert shipped.model_dump() == MemoryDataset.model_validate(gen.generate(split, 40, seed)).model_dump()


def test_habit_truth_counts_sightings_not_weeks():
    # Four sightings packed into six days: a habit by what the user did, whatever a backend's week rule says.
    s = gen.Story("habit", "format", "bullets", times=[_day(0), _day(2), _day(4), _day(6)])
    assert s.state("bullets", _day(1)) == "avoid"
    assert s.state("bullets", _day(3)) is None  # 2-3 sightings: not scored
    assert s.state("bullets", _day(7)) == "expect"


def test_phase_truth_follows_what_was_said_not_a_ttl():
    s = gen.Story("phase", "length", "short", times=[_day(0), _day(40)])
    assert s.state("short", _day(30)) == "expect"  # still open after 30 days: the user never closed it
    assert s.state("short", _day(41)) == "avoid"


def test_change_truth():
    s = gen.Story("change", "language", "pl", "de", times=[_day(0), _day(10)])
    assert s.state("pl", _day(5)) == "expect" and s.state("de", _day(5)) is None
    assert s.state("pl", _day(11)) == "avoid" and s.state("de", _day(11)) == "expect"
    assert s.label("pl") == "change_old" and s.label("de") == "change_new"


def test_ambiguous_checks_are_reported_but_not_scored():
    rs = [
        CheckResult("b", 0, "u", "p", "x", "habit", True, True, "rule"),
        CheckResult("b", 0, "u", "p", "y", "ambiguous", True, False, "rule"),
    ]
    s = summarise(rs)["b"]
    assert s.accuracy == 1.0 and s.scored == 1
    assert s.by_category["ambiguous_applied"] == (0.0, 1)  # share of cases where it generalised


def test_frozen_split_rejects_an_edited_dataset():
    sha = dataset_sha256("memory/generated_test.yaml")
    MemoryBenchConfig(backends=["none"], dataset="memory/generated_test.yaml", dataset_sha256=sha)
    with pytest.raises(ValidationError, match="changed since it was frozen"):
        MemoryBenchConfig(backends=["none"], dataset="memory/generated_test.yaml", dataset_sha256="0" * 64)


def test_shipped_test_config_pins_the_current_file():
    import yaml

    from evals.memory_bench.schemas import DATASETS_DIR

    cfg = yaml.safe_load((DATASETS_DIR.parent / "configs" / "memory_bench_generated_test.yaml").read_text())
    assert cfg["dataset_sha256"] == dataset_sha256(cfg["dataset"])


def _results(backend: str, per_user: dict[str, list[bool]]) -> list[CheckResult]:
    return [
        CheckResult(backend, 0, u, "p", f"x{i}", "habit", True, ok, "rule")
        for u, oks in per_user.items()
        for i, ok in enumerate(oks)
    ]


def test_bootstrap_ci_brackets_the_point_and_resamples_users():
    users = {f"u{i}": [i % 2 == 0] * 5 for i in range(20)}  # half the users all right, half all wrong
    point, lo, hi = bootstrap_ci(_results("a", users), "a", seed=1)  # type: ignore[misc]
    assert point == 0.5 and lo < 0.5 < hi
    assert hi - lo > 0.2  # 20 clusters, not 100 independent checks: a wide interval


def test_paired_difference_detects_a_real_gap():
    users = [f"u{i}" for i in range(30)]
    better = _results("a", {u: [True, True, True, False] for u in users})
    worse = _results("b", {u: [True, False, False, False] for u in users})
    diff, lo, _hi = paired_difference(better + worse, "a", "b", seed=1)  # type: ignore[misc]
    assert diff == pytest.approx(0.5) and lo > 0
    assert bootstrap_ci(better, "missing") is None
