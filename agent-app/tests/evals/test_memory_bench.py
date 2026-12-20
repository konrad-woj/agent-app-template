"""Memory bench: dataset validation, deterministic checks, metrics, and a scripted end-to-end run."""

import pytest
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from app.memory.backends.consolidation import ConsolidationMemory, ProfileParams
from app.memory.base import NoMemory
from evals.memory_bench.checks import apply_rule, has_table, language, mostly_bullets
from evals.memory_bench.metrics import CheckResult, summarise
from evals.memory_bench.run import run_async
from evals.memory_bench.schemas import MemoryBenchConfig, User, load_dataset
from tests.memory.fakes import ScriptedChatModel


def test_shipped_dataset_loads_and_every_rule_is_known():
    ds = load_dataset("memory/longitudinal.yaml")
    assert len(ds.users) >= 10
    for u in ds.users:
        for p in u.preferences:
            if p.rule:
                apply_rule(p.rule, "text")  # raises on an unknown rule


def test_probe_naming_unknown_preference_fails_validation():
    with pytest.raises(ValidationError, match="unknown preference ids"):
        User.model_validate(
            {
                "id": "u",
                "preferences": [{"id": "a", "label": "habit", "check": "c"}],
                "timeline": [{"probe": "p", "at": "2026-09-01T09:00:00", "query": "q", "expect": ["b"]}],
            }
        )


def test_config_rejects_unknown_backend():
    with pytest.raises(ValidationError, match="unknown backends"):
        MemoryBenchConfig(backends=["mem0"])


def test_checks():
    assert has_table("| a | b |\n| --- | --- |\n| 1 | 2 |")
    assert not has_table("a | b")
    assert mostly_bullets("- a\n- b\nc")
    assert not mostly_bullets("one\ntwo\n- three")
    assert language("To jest odpowiedź i w niej jest się na do dla jak oraz nie.") == "pl"
    assert language("Das ist die Antwort und der Text ist nicht mit für von zu ein.") == "de"
    assert language("This is the answer and the text is in English for the reader.") == "en"
    assert apply_rule("max_words:3", "a b c") and not apply_rule("min_words:4", "a b c")


def test_summarise_categories():
    rs = [
        CheckResult("b", 0, "u", "p", "x", "habit", True, True, "rule"),
        CheckResult("b", 0, "u", "p", "y", "one_off", False, True, "rule"),
        CheckResult("b", 0, "u", "p", "z", "phase", False, None, "-"),
    ]
    s = summarise(rs)["b"]
    assert s.accuracy == 0.5 and s.errors == 1
    assert s.by_category["habit_applied"] == (1.0, 1) and s.by_category["one_off_ignored"] == (0.0, 1)


async def test_scripted_run_consolidation_beats_no_memory():
    llm = ScriptedChatModel()

    def factory(name):
        return (
            NoMemory()
            if name == "none"
            else ConsolidationMemory(InMemoryStore(), llm, params=ProfileParams(), max_chars=2000)
        )

    cfg = MemoryBenchConfig(backends=["none", "consolidation"], users=["u01_anna_finance", "u09_eva_salesops"])
    code = await run_async(cfg, writer_llm=llm, judge_llm=llm, backend_factory=factory, save=False)
    assert code == 0


async def test_run_scores_backend_errors_as_errors_not_failures():
    class Broken(NoMemory):
        name = "broken"

        async def observe(self, obs):
            raise RuntimeError("db down")

    llm = ScriptedChatModel()
    cfg = MemoryBenchConfig(backends=["none"], users=["u05_sofia_legal"])
    code = await run_async(cfg, writer_llm=llm, judge_llm=llm, backend_factory=lambda n: Broken(), save=False)
    assert code == 1  # every check errored → fail closed
