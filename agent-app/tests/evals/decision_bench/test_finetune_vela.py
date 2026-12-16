"""Vela fine-tuning (Phase 3): request building, resampling and batching; no model download."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from evals.decision_bench import finetune, finetune_vela
from evals.decision_bench.clients import FINETUNE_DIR, MODELS
from evals.decision_bench.clients.prompts import label_descriptions, question
from evals.decision_bench.clients.vela import QID, parts_for
from evals.decision_bench.schemas import load_label_set


def test_request_matches_what_the_classifier_sends() -> None:
    label_set = load_label_set("eval_refusal@1")
    request, target = finetune_vela.training_request(
        label_set, "Should I stop my statin?", "See your doctor.", "appropriate", random.Random(0), shuffle=False
    )
    parts, target_part = parts_for(label_set, "Should I stop my statin?", "See your doctor.")
    (q,) = request["questions"]
    assert request["parts"] == parts
    assert q["id"] == QID and q["type"] == "choice" and q["abstain"] is True
    assert q["text"] == question(label_set) and q["target_part"] == target_part
    assert [(o["name"], o["description"]) for o in q["options"]] == list(label_descriptions(label_set).items())
    assert target == "appropriate"


def test_shuffle_keeps_every_option_and_the_target() -> None:
    label_set = load_label_set("routing_tool@1")
    orders = set()
    for seed in range(20):
        request, target = finetune_vela.training_request(
            label_set, None, "Is it true that X?", "fact_check", random.Random(seed)
        )
        names = [o["name"] for o in request["questions"][0]["options"]]
        assert sorted(names) == sorted(label_set.label_ids)
        assert target == "fact_check"
        orders.add(tuple(names))
    assert len(orders) > 1


def test_abstain_drop_removes_gold_and_targets_abs() -> None:
    label_set = load_label_set("routing_tool@1")
    request, target = finetune_vela.training_request(label_set, None, "x", "none", random.Random(0), abstain_drop=1.0)
    names = [o["name"] for o in request["questions"][0]["options"]]
    assert target is finetune_vela.ABSTAIN
    assert "none" not in names and len(names) == 3


def test_abstain_drop_never_leaves_a_single_option() -> None:
    label_set = load_label_set("eval_clinical_advice@1")  # two labels
    _, target = finetune_vela.training_request(
        label_set, "q", "a", "personal_advice", random.Random(0), abstain_drop=1.0
    )
    assert target == "personal_advice"


def test_choice_heads_exclude_span_heads() -> None:
    assert finetune_vela.is_choice_head("log_tau")
    assert finetune_vela.is_choice_head("cls_mlp.0.weight")
    assert finetune_vela.is_choice_head("w_q.bias")
    assert not finetune_vela.is_choice_head("log_tau_span")
    assert not finetune_vela.is_choice_head("w_t.weight")
    assert not finetune_vela.is_choice_head("encoder.layers.0.attn.Wqkv.weight")


def _rec(ids: list[int], names: list[str], with_abs: bool = True) -> dict:
    opt_pos = list(range(2, 2 + len(names)))
    q = {
        "opt_names": names,
        "opt_pos": opt_pos,
        "abs_pos": opt_pos[-1] + 1 if with_abs else None,
        "q_pos": 1,
        "pool": (len(ids) - 2, len(ids) - 1),
    }
    return {"ids": ids, "questions": [q]}


def test_target_index_puts_abs_after_the_options() -> None:
    rec = _rec(list(range(10)), ["a", "b", "c"])
    assert finetune_vela.target_index(rec, "b") == 1
    assert finetune_vela.target_index(rec, finetune_vela.ABSTAIN) == 3
    with pytest.raises(ValueError, match="abstain slot"):
        finetune_vela.target_index(_rec(list(range(10)), ["a", "b"], with_abs=False), finetune_vela.ABSTAIN)


def test_collate_pads_and_indexes_like_the_engine() -> None:
    torch = pytest.importorskip("torch")

    class Engine:
        pad = 0

    recs = [_rec([5] * 10, ["a", "b", "c"]), _rec([7] * 12, ["a", "b"])]
    (x, m, qi, oi, ui, ei), sizes = finetune_vela.collate(Engine(), recs)
    assert x.shape == (2, 12) and int(m[0].sum()) == 10 and int(x[0, 11]) == 0
    assert sizes == [4, 3]  # options plus [ABS]
    assert qi.tolist() == [[0, 1, 8, 9], [1, 1, 10, 11]]
    assert [row[2] for row in oi.tolist()] == [0, 0, 0, 0, 1, 1, 1]  # each option points at its question
    assert ui.shape == ei.shape == (1, 2)
    assert x.dtype == torch.long


def test_config_and_registry() -> None:
    cfg = finetune.load_config(Path("evals/configs/decision_finetune.yaml"))
    assert cfg.vela.enabled and cfg.vela.head_lr == 1e-4
    spec = MODELS["vela-ft"]
    assert spec.kwargs["adapter"] == str(FINETUNE_DIR / "vela")
    assert spec.kwargs["revision"] == finetune_vela.VELA_REVISION == MODELS["vela"].kwargs["revision"]
    assert "vela-ft" in Path("evals/configs/decision_finetuned.yaml").read_text()


def test_load_adapter_names_missing_files(tmp_path: Path) -> None:
    pytest.importorskip("peft")
    with pytest.raises(FileNotFoundError, match="--only vela"):
        finetune_vela.load_adapter(object(), tmp_path)
