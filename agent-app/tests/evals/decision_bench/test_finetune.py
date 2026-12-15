"""Phase 3 fine-tuning: data loading, splits and training records (no torch needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.decision_bench import finetune
from evals.decision_bench.clients.gliner import TASK
from evals.decision_bench.clients.prompts import input_text, label_descriptions, question
from evals.decision_bench.schemas import (
    DATASETS_DIR,
    EvalItem,
    RoutingDataset,
    RoutingItem,
    dump_dataset,
    load_dataset,
    load_label_set,
)

CONFIG = Path("evals/configs/decision_finetune.yaml")


def _items(name: str) -> list:
    dataset = load_dataset(DATASETS_DIR / name)
    assert isinstance(dataset, RoutingDataset)
    return list(dataset.items)


def _item(i: int, label: str) -> RoutingItem:
    return RoutingItem(id=f"x{i}", text=f"text {i}", label=label, source="teacher", review_status="draft")


def test_config_loads_and_covers_tracks_a_and_b() -> None:
    cfg = finetune.load_config(CONFIG)
    assert cfg.data == "teacher"
    assert {load_label_set(k).track for k in cfg.label_sets} == {"A", "B"}
    assert set(cfg.gliner.models) == {"gliner-small", "gliner-base", "decide"}


def test_config_rejects_unknown_models_and_label_sets(tmp_path: Path) -> None:
    text = CONFIG.read_text()
    bad_model = tmp_path / "m.yaml"
    bad_model.write_text(text.replace("models: [gliner-small, gliner-base, decide]", "models: [vela]"))
    with pytest.raises(ValueError, match="can't fine-tune"):
        finetune.load_config(bad_model)
    bad_sets = tmp_path / "s.yaml"
    bad_sets.write_text(text.replace("deberta:\n", "deberta:\n  label_sets: [phi_hipaa@1]\n"))
    with pytest.raises(ValueError, match="not in label_sets"):
        finetune.load_config(bad_sets)


def test_gold_is_never_training_data() -> None:
    with pytest.raises(ValueError, match="never for training"):
        finetune.data_path(load_label_set("routing_tool@1"), "gold")


def test_split_is_per_label_and_deterministic() -> None:
    items = [_item(i, "a") for i in range(20)] + [_item(i, "b") for i in range(20, 25)] + [_item(99, "c")]
    train, val = finetune.split(items, 0.1, seed=0)
    assert finetune.split(items, 0.1, seed=0) == (train, val)
    assert sorted(i.label for i in val) == ["a", "a", "b"]  # 10% of 20, at least one of 5, none of 1
    assert len(train) + len(val) == len(items)
    assert not {i.id for i in train} & {i.id for i in val}


def test_load_training_drops_items_equal_to_gold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    label_set = load_label_set("routing_tool@1")
    gold = _items("routing_tool.gold.yaml")
    items = [
        RoutingItem(
            id="t1", text=gold[0].text.upper() + "!", label=gold[0].label, source="teacher", review_status="draft"
        ),
        RoutingItem(
            id="t2", text="Find trials on sepsis bundles.", label="web_search", source="teacher", review_status="draft"
        ),
    ]
    monkeypatch.setattr(finetune, "DATASETS_DIR", tmp_path)
    (tmp_path / "routing_tool.gold.yaml").write_text((DATASETS_DIR / "routing_tool.gold.yaml").read_text())
    dump_dataset(tmp_path / "routing_tool.teacher.yaml", label_set, items)
    kept, dropped = finetune.load_training(label_set, "teacher")
    assert [i.id for i in kept] == ["t2"]
    assert dropped == 1


def test_load_training_names_missing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(finetune, "DATASETS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match=r"teacher\.py"):
        finetune.load_training(load_label_set("routing_tool@1"), "teacher")


def test_gliner_record_matches_what_the_classifier_sends() -> None:
    label_set = load_label_set("eval_claim_support@1")
    item = EvalItem(
        id="c1",
        context="Trial X cut deaths.",
        text="X lowers deaths.",
        label="supported",
        source="teacher",
        review_status="draft",
    )
    record = finetune.gliner_record(label_set, item)
    assert record["input"] == input_text(label_set, "Trial X cut deaths.", "X lowers deaths.")
    (task,) = record["output"]["classifications"]
    assert task["task"] == TASK
    assert task["prompt"] == question(label_set)
    assert task["label_descriptions"] == label_descriptions(label_set)
    assert task["labels"] == list(label_descriptions(label_set)) == label_set.label_ids
    assert task["true_label"] == ["supported"]
