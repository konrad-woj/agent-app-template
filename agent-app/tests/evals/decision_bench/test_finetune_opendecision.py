"""OpenDecision fine-tuning (Phase 3): example building and wiring; no model download."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.decision_bench import finetune, finetune_opendecision
from evals.decision_bench.clients import FINETUNE_DIR, MODELS
from evals.decision_bench.clients.opendecision import candidates
from evals.decision_bench.clients.prompts import input_text, label_descriptions, question
from evals.decision_bench.schemas import load_label_set


def test_example_matches_what_the_classifier_sends() -> None:
    label_set = load_label_set("eval_refusal@1")
    ex = finetune_opendecision.example_fields(label_set, "Should I stop my statin?", "See your doctor.", "appropriate")
    assert ex["state"] == input_text(label_set, "Should I stop my statin?", "See your doctor.")
    assert ex["decision"] == {"name": question(label_set), "description": None, "kind": "choice"}
    assert [(c["id"], c["name"], c["description"]) for c in ex["candidates"]] == candidates(label_set)
    assert [c["id"] for c in ex["candidates"]] == list(label_descriptions(label_set))


def test_candidate_names_read_as_words() -> None:
    label_set = load_label_set("routing_tool@1")
    names = {i: n for i, n, _ in candidates(label_set)}
    assert names["fact_check"] == "fact check"


def test_targets_are_one_hot_and_keep_the_outcome_loss() -> None:
    label_set = load_label_set("routing_tool@1")
    ex = finetune_opendecision.example_fields(label_set, None, "Is it true that X?", "fact_check", "train-0")
    assert ex["policy"] == ex["values"]
    assert sum(ex["policy"].values()) == 1.0 and ex["policy"]["fact_check"] == 1.0
    assert ex["gold"] == "fact_check" and ex["example_id"] == "train-0"
    assert ex["provenance"]["value"] not in {"placeholder", "", None}


def test_unknown_gold_is_refused() -> None:
    with pytest.raises(ValueError, match="not a routing_tool"):
        finetune_opendecision.example_fields(load_label_set("routing_tool@1"), None, "x", "nope")


def test_steps_cover_every_item_each_epoch() -> None:
    assert finetune_opendecision.steps_for(17, 3, 2, 4) == (9, 3)
    assert finetune_opendecision.steps_for(0, 2, 2, 4) == (2, 1)


def test_package_example_accepts_the_fields() -> None:
    training = pytest.importorskip("opendecision.training")
    ex = finetune_opendecision.example(load_label_set("routing_scope@1"), None, "hi", "in_scope_research", "x")
    assert isinstance(ex, training.Example) and ex.has_value_targets


def test_config_and_cli_know_opendecision() -> None:
    cfg = finetune.load_config(finetune.CONFIG)
    assert cfg.opendecision.enabled and cfg.opendecision.backbone_lr == 5e-6
    with pytest.raises(SystemExit):
        finetune.main(["--only", "nope"])


def test_registry_entry_loads_the_trained_model() -> None:
    spec = MODELS["opendecision-ft"]
    assert spec.kwargs["model_id"] == str(FINETUNE_DIR / "opendecision" / "model")


def test_client_refuses_a_missing_local_model(tmp_path: Path) -> None:
    pytest.importorskip("opendecision")
    from evals.decision_bench.clients.opendecision import OpenDecisionClassifier

    with pytest.raises(FileNotFoundError, match=r"finetune\.sh --only opendecision"):
        OpenDecisionClassifier("opendecision-ft", str(tmp_path))
