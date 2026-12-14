"""The decision_bench runner (evals/decision_bench/run.py) and its evals/run.py wiring."""

from pathlib import Path

import pytest

from evals import run as eval_run
from evals.decision_bench import run as bench
from evals.decision_bench.schemas import DATASETS_DIR

CONFIG = Path(eval_run.CONFIGS_DIR / "decision_baseline.yaml")


def test_config_resolves_through_the_single_entrypoint() -> None:
    path, runner_type = eval_run.resolve("decision_baseline")
    assert (path, runner_type) == (CONFIG, "decision_bench")
    assert eval_run.available_configs()["decision_baseline"] == "decision_bench"


def test_run_scores_every_dataset_and_is_reproducible(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = bench.load_config(CONFIG)
    code, first = bench.run(cfg, save=False)
    _, second = bench.run(cfg, save=False)
    out = capsys.readouterr().out
    assert code == 0
    assert first == second
    assert [r["dataset"] for r in first] == cfg.datasets
    assert "## Track A — routing" in out and "## Track B — eval checks" in out and "## Track C — PHI" in out
    assert "unreviewed drafts" in out


def test_routing_result_fields_are_consistent() -> None:
    result = bench.score(DATASETS_DIR / "routing_tool.gold.yaml")
    assert result["kind"] == "routing" and result["label_set"] == "routing_tool@1"
    lo, hi = result["accuracy_ci95"]
    assert lo <= result["accuracy"] <= hi
    assert len(result["errors"]) == round(result["n"] * (1 - result["accuracy"]))
    assert result["review_status"] == {"draft": result["n"], "reviewed": 0}


def test_phi_result_fields_are_consistent() -> None:
    result = bench.score(DATASETS_DIR / "phi.gold.yaml")
    assert result["kind"] == "phi"
    assert result["relaxed"]["recall"] >= result["strict"]["recall"]
    assert result["documents_with_phi"] < result["n"]  # the gold set includes PHI-free documents
    assert 0 <= result["leakage_rate"] <= 1


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        bench.DecisionBenchConfig.model_validate({"type": "decision_bench", "datasets": []})
    with pytest.raises(ValueError):
        bench.DecisionBenchConfig.model_validate({"type": "decision_bench", "datasets": ["x"], "baseline": "bert"})


def test_save_writes_a_run_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evals._results.RUNS_DIR", tmp_path)
    cfg = bench.DecisionBenchConfig(type="decision_bench", datasets=["routing_tier.gold.yaml"])
    bench.run(cfg, save=True)
    assert len(list((tmp_path / "decision_bench").glob("*.json"))) == 1
