"""build_profile rules: habit vs phase vs one-off vs change (app/memory/backends/consolidation.py)."""

from datetime import datetime, timedelta

from app.memory.backends.consolidation import ProfileParams, Sighting, build_profile

P = ProfileParams(habit_min_weeks=3, habit_min_span_days=21, phase_ttl_days=14)
T0 = datetime(2026, 9, 7, 9)  # a Monday


def s(dim: str, value: str, days: float, scope: str = "none", session: str | None = None) -> Sighting:
    return Sighting(dim, value, scope, T0 + timedelta(days=days), session or f"s{days}")  # type: ignore[arg-type]


def kinds(items) -> dict[str, str]:
    return {i.text.split(" (")[0]: i.kind for i in items}


def test_three_weeks_make_a_habit():
    items = build_profile(
        [s("answer_format", "bullet points", d) for d in (0, 7, 14)], T0 + timedelta(days=20), None, P
    )
    assert kinds(items) == {"answer format: bullet points": "habit"}


def test_two_weeks_are_a_phase_not_a_habit():
    items = build_profile([s("answer_format", "table", d) for d in (0, 7)], T0 + timedelta(days=9), None, P)
    assert kinds(items) == {"answer format: table": "phase"}


def test_monthly_cycle_counts_as_habit():
    items = build_profile([s("recurring_task", "vendor report", d) for d in (0, 30)], T0 + timedelta(days=60), None, P)
    assert kinds(items) == {"recurring task: vendor report": "habit"}


def test_one_off_only_in_its_own_session():
    sightings = [s("language", "german", 0, session="a")]
    assert kinds(build_profile(sightings, T0 + timedelta(hours=1), "a", P)) == {"language: german": "session"}
    assert build_profile(sightings, T0 + timedelta(days=1), "b", P) == []


def test_session_scope_never_builds_a_phase():
    sightings = [s("answer_length", "short", d, scope="session") for d in (0, 1)]
    assert build_profile(sightings, T0 + timedelta(days=2), "other", P) == []


def test_temporary_rule_is_a_phase_that_expires():
    sightings = [s("audience", "board", 0, scope="temporary")]
    assert kinds(build_profile(sightings, T0 + timedelta(days=2), None, P)) == {"audience: board": "phase"}
    assert build_profile(sightings, T0 + timedelta(days=15), None, P) == []


def test_explicit_rule_is_durable_at_once_and_supersedes_habit():
    sightings = [s("answer_length", "short", d) for d in (0, 7, 14)] + [s("answer_length", "detailed", 30, "permanent")]
    assert kinds(build_profile(sightings, T0 + timedelta(days=20), None, P)) == {"answer length: short": "habit"}
    assert kinds(build_profile(sightings, T0 + timedelta(days=31), None, P)) == {"answer length: detailed": "explicit"}


def test_implicit_change_goes_phase_then_habit():
    old = [s("answer_format", "table", d) for d in (0, 7, 14)]
    new = [s("answer_format", "bullet points", d) for d in (35, 42, 49)]
    mid = build_profile(old + new[:2], T0 + timedelta(days=44), None, P)
    assert kinds(mid) == {"answer format: table": "habit", "answer format: bullet points": "phase"}
    assert mid[-1].kind == "phase" and "takes precedence" in mid[-1].text
    late = build_profile(old + new, T0 + timedelta(days=77), None, P)
    assert kinds(late) == {"answer format: bullet points": "habit"}


def test_topics_are_phases_even_when_repeated():
    sightings = [s("domain_focus", "ifrs 17", d) for d in (0, 7, 14, 21)]
    assert kinds(build_profile(sightings, T0 + timedelta(days=22), None, P)) == {"domain focus: ifrs 17": "phase"}
    assert build_profile(sightings, T0 + timedelta(days=60), None, P) == []


def test_multi_valued_dimensions_do_not_supersede():
    sightings = [s("answer_structure", "tl;dr first", d) for d in (0, 7, 14)] + [
        s("answer_structure", "next steps at the end", 15, "permanent")
    ]
    assert set(kinds(build_profile(sightings, T0 + timedelta(days=16), None, P))) == {
        "answer structure: tl;dr first",
        "answer structure: next steps at the end",
    }


def test_future_sightings_are_ignored():
    sightings = [s("language", "polish", 10, "permanent")]
    assert build_profile(sightings, T0 + timedelta(days=5), None, P) == []
