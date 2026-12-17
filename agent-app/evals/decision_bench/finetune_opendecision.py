"""OpenDecision-Small fine-tuning — Phase 3 of PLAN-decision-models.md.

The `tokz-opendecision` package ships its own trainer (`opendecision.training.train`; also
`python -m opendecision.cli.train`), whose defaults are the recipe of the released models: a full
fine-tune, backbone learning rate 5e-6, head learning rate 5e-5, soft cross-entropy on the policy
(targets sharpened with temperature 0.5) plus 0.25 × outcome BCE, warmup then cosine decay, and
option order reshuffled every epoch. Phase 0 recorded "no packaged trainer"; that was wrong (found
2026-12-17). This module only adapts our data to it:

- each item becomes one `Example` whose state, decision name and candidates are exactly what
  `OpenDecisionClassifier` sends at inference (`input_text`, the label set's question, and the
  shared `candidates` list), with a one-hot policy and outcome target;
- the step count comes from epochs over the training items; bf16 and activation checkpointing
  are off, since this runs on CPU.

The trainer keeps the last step, not the best (it has no early stopping); validation accuracy is
logged every epoch. The model is written to `<out>/model` and loads with
`OpenDecision.from_pretrained`, so inference costs the same as the base model.
"""

# pyright: reportPrivateImportUsage=false
# (torch's stubs in the app venv hide names the bake-off environment exports)

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evals.decision_bench.clients.opendecision import candidates
from evals.decision_bench.clients.prompts import input_text, question
from evals.decision_bench.schemas import LabelSet

OPENDECISION_ID = "Tokz-labs/OpenDecision-Small"

Item = tuple[LabelSet, str | None, str, str]  # (label set, context, text, gold label), as finetune_vela


def example_fields(
    label_set: LabelSet, context: str | None, text: str, gold: str, example_id: str = ""
) -> dict[str, Any]:
    """An `opendecision.training.Example`'s fields, shaped like the decision OpenDecisionClassifier asks."""
    options = candidates(label_set)
    if gold not in {i for i, _, _ in options}:
        raise ValueError(f"{example_id}: gold {gold!r} is not a {label_set.key} label")
    target = {i: 1.0 if i == gold else 0.0 for i, _, _ in options}
    return {
        "example_id": example_id,
        "state": input_text(label_set, context, text),
        "decision": {"name": question(label_set), "description": None, "kind": "choice"},
        "candidates": tuple({"id": i, "name": n, "description": d} for i, n, d in options),
        "policy": dict(target),
        "values": dict(target),  # the chosen label is the one that turns out right
        "gold": gold,
        # Any non-placeholder value source keeps the outcome loss on.
        "provenance": {"policy": "teacher", "value": "teacher", "gold": "teacher"},
        "meta": {"label_set": label_set.key},
    }


def example(label_set: LabelSet, context: str | None, text: str, gold: str, example_id: str = "") -> Any:
    from opendecision.training import Example  # pyright: ignore  # bake-off environment only

    return Example(**example_fields(label_set, context, text, gold, example_id))


def steps_for(n_items: int, epochs: int, batch_size: int, grad_accum: int) -> tuple[int, int]:
    """(total optimizer steps, steps per epoch)."""
    per_epoch = max(1, math.ceil(n_items / (batch_size * grad_accum)))
    return epochs * per_epoch, per_epoch


def train(
    items: Sequence[Item],
    val: Sequence[Item],
    out: Path,
    *,
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 4,
    backbone_lr: float = 5e-6,
    head_lr: float = 5e-5,
    warmup_ratio: float = 0.1,
    seed: int = 0,
) -> dict[str, Any]:
    from opendecision import OpenDecision  # pyright: ignore  # bake-off environment only
    from opendecision.training import Collator, TrainConfig  # pyright: ignore
    from opendecision.training import train as od_train  # pyright: ignore
    from opendecision.training.trainer import policy_accuracy  # pyright: ignore

    train_ex = [example(*item, example_id=f"train-{n}") for n, item in enumerate(items)]
    val_ex = [example(*item, example_id=f"val-{n}") for n, item in enumerate(val)]
    steps, per_epoch = steps_for(len(train_ex), epochs, batch_size, grad_accum)
    cfg = TrainConfig(
        steps=steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        warmup_steps=max(1, int(warmup_ratio * steps)),
        seed=seed,
        bf16=False,
        activation_checkpointing=False,
        log_every=max(1, per_epoch // 4),
        eval_every=per_epoch,
    )
    engine = OpenDecision.from_pretrained(OPENDECISION_ID, device="cpu")
    import torch

    val_collator = Collator(engine.encoder, max_options=cfg.max_options, shuffle_options=False)
    val_records = [val_collator.encode(ex) for ex in val_ex]
    zero_shot = policy_accuracy(engine.model, val_records, val_collator, torch.device("cpu"), 8, False)
    print(f"opendecision: {len(train_ex)} train, {len(val_ex)} val, {steps} steps; zero-shot val {zero_shot:.3f}")
    start = time.perf_counter()
    summary = od_train(engine.model, engine.encoder, train_ex, val_ex, cfg, out / "trainer", device="cpu")
    engine.model.float().cpu().eval()
    engine.save_pretrained(out / "model")
    return {
        "base": OPENDECISION_ID,
        "train_items": len(train_ex),
        "val_items": len(val_ex),
        "steps": steps,
        "train_s": round(time.perf_counter() - start, 1),
        "zero_shot_val_accuracy": zero_shot,
        "val_accuracy": summary["eval"][-1]["val_top1"] if summary["eval"] else None,
        "history": summary["eval"],
    }
