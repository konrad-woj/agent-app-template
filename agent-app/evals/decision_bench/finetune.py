"""Phase 3 fine-tuning of the decision models — PLAN-decision-models.md, "Fine-Tuning Strategy".

Trains on synthetic data only: `datasets/<label set>.<data>.yaml`, where `data` is `teacher` (the
teacher-LLM items from generate/teacher.py) by default, or `synthetic` (the Phase 1 templates)
for a quick pipeline check. Gold sets are never read for training; a training item whose wording
equals a gold item is dropped. Each label set's items are split per label into train and
validation (`val_share`, fixed seed); validation drives early stopping only. The numbers that
count come from re-running the bake-off on the gold sets with the fine-tuned models.

Three kinds of model:

- GLiNER2.5 (small, base, Decide): one LoRA adapter per model, trained on every label set at
  once. GLiNER2 reads the question and the label descriptions as input, so one adapter can serve
  them all. Written to `<FINETUNE_DIR>/<model>/adapter`, loaded by the `<model>-ft` bake-off entries.
- DeBERTa-v3-small: the plan's control, a classifier head per label set (pairs encoded as a
  sentence pair), written to `<FINETUNE_DIR>/deberta/<label set>/`, loaded by the `deberta` entry.
- Vela-2.0-0.3B: our own recipe (no official one exists), LoRA on the encoder plus the choice
  heads, one adapter for every label set (finetune_vela.py). Written to `<FINETUNE_DIR>/vela/`,
  loaded by the `vela-ft` entry.
- OpenDecision-Small: the package's own trainer and released recipe (a full fine-tune), one model
  for every label set (finetune_opendecision.py). Written to `<FINETUNE_DIR>/opendecision/model`,
  loaded by the `opendecision-ft` entry.

Runs in the bake-off environment:

    evals/decision_bench/finetune.sh                                  # everything in the config
    evals/decision_bench/finetune.sh --only gliner --models gliner-small
    evals/decision_bench/finetune.sh --data synthetic --force         # pipeline check on templates
"""

# pyright: reportPrivateImportUsage=false
# (torch's stubs in the app venv hide names the bake-off environment exports)

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import shutil
import time
from collections import defaultdict
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from evals.decision_bench.clients import FINETUNABLE, FINETUNE_DIR
from evals.decision_bench.clients.prompts import input_text, label_descriptions, question
from evals.decision_bench.generate.teacher import _key
from evals.decision_bench.schemas import (
    DATASETS_DIR,
    EvalDataset,
    EvalItem,
    LabelSet,
    RoutingDataset,
    RoutingItem,
    load_dataset,
    load_label_set,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "decision_finetune.yaml"
Item = RoutingItem | EvalItem


class GlinerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[str]
    epochs: int = 5
    batch_size: int = 8
    lora_r: int = 8
    lora_alpha: float = 16.0
    encoder_lr: float = 1e-4
    task_lr: float = 5e-4
    patience: int = 2


class DebertaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label_sets: list[str] | None = None  # default: every label set in the config
    epochs: int = 5
    batch_size: int = 16
    lr: float = 3e-5
    max_length: int = 256
    patience: int = 2


class VelaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    epochs: int = 3
    batch_size: int = 8
    lora_r: int = 8
    lora_alpha: float = 16.0
    lora_lr: float = 2e-4
    head_lr: float = 1e-4  # TRAINING.md's head learning rate
    shuffle_options: bool = True
    abstain_drop: float = 0.1  # share of items whose gold option is dropped, with [ABS] as the target
    patience: int = 1


class OpenDecisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    epochs: int = 3
    batch_size: int = 2  # the released recipe: 2 x 4 accumulated
    grad_accum: int = 4
    backbone_lr: float = 5e-6
    head_lr: float = 5e-5
    warmup_ratio: float = 0.1  # the recipe's 200 of 2000 steps


class FinetuneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["decision_finetune"]
    data: str = "teacher"
    label_sets: list[str]
    val_share: float = 0.1
    seed: int = 0
    torch_threads: int = 4
    gliner: GlinerConfig
    deberta: DebertaConfig = DebertaConfig()
    vela: VelaConfig = VelaConfig()
    opendecision: OpenDecisionConfig = OpenDecisionConfig()


def load_config(path: Path) -> FinetuneConfig:
    cfg = FinetuneConfig.model_validate(yaml.safe_load(path.read_text()))
    unknown = [m for m in cfg.gliner.models if m not in FINETUNABLE]
    if unknown:
        raise ValueError(f"{path}: can't fine-tune {unknown}; known: {sorted(FINETUNABLE)}")
    extra = set(cfg.deberta.label_sets or []) - set(cfg.label_sets)
    if extra:
        raise ValueError(f"{path}: deberta.label_sets {sorted(extra)} are not in label_sets")
    return cfg


# --- data ------------------------------------------------------------------------------------


def data_path(label_set: LabelSet, data: str) -> Path:
    if data == "gold":
        raise ValueError("gold sets are for validation, calibration and reporting only, never for training")
    return DATASETS_DIR / f"{label_set.name}.{data}.yaml"


def load_training(label_set: LabelSet, data: str) -> tuple[list[Item], int]:
    """Training items for a label set, minus any whose wording equals a gold item; (items, dropped)."""
    path = data_path(label_set, data)
    if not path.exists():
        raise FileNotFoundError(f"no training data {path}; generate it with evals/decision_bench/generate/teacher.py")
    dataset = load_dataset(path)
    if not isinstance(dataset, RoutingDataset | EvalDataset) or dataset.label_set.key != label_set.key:
        raise ValueError(f"{path} is not a {label_set.key} dataset")
    gold_path = DATASETS_DIR / f"{label_set.name}.gold.yaml"
    gold = load_dataset(gold_path).items if gold_path.exists() else []
    gold_keys = {_key(getattr(g, "context", None), g.text) for g in gold}  # pyright: ignore[reportAttributeAccessIssue]
    items = [i for i in dataset.items if _key(getattr(i, "context", None), i.text) not in gold_keys]
    return items, len(dataset.items) - len(items)


def split(items: Sequence[Item], val_share: float, seed: int) -> tuple[list[Item], list[Item]]:
    """Per-label split; every label with 2+ items puts at least one in validation."""
    by_label: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        by_label[item.label].append(item)
    rng = random.Random(seed)
    train: list[Item] = []
    val: list[Item] = []
    for label in sorted(by_label):
        group = list(by_label[label])
        rng.shuffle(group)
        n_val = max(1, round(val_share * len(group))) if len(group) >= 2 else 0
        val += group[:n_val]
        train += group[n_val:]
    return train, val


def gliner_record(label_set: LabelSet, item: Item) -> dict[str, Any]:
    """A gliner2 training record that matches what GlinerClassifier sends at inference."""
    from evals.decision_bench.clients.gliner import TASK

    context = item.context if isinstance(item, EvalItem) else None
    return {
        "input": input_text(label_set, context, item.text),
        "output": {
            "classifications": [
                {
                    "task": TASK,
                    "labels": label_set.label_ids,
                    "true_label": [item.label],
                    "prompt": question(label_set),
                    "label_descriptions": label_descriptions(label_set),
                }
            ]
        },
    }


def _pair(item: Item) -> tuple[str | None, str]:
    return (item.context if isinstance(item, EvalItem) else None, item.text)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict[str, str]:
    out = {}
    for package in ("torch", "transformers", "gliner2", "peft", "tokz-opendecision"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return out


def _prepare_out(out: Path, force: bool) -> None:
    if out.exists():
        if not force:
            raise FileExistsError(f"{out} exists; pass --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)


def _val_accuracy(client: Any, label_set: LabelSet, val: Sequence[Item]) -> float | None:
    if not val:
        return None
    preds = client.predict_batch(label_set, [_pair(i) for i in val])
    return sum(p.label == i.label for p, i in zip(preds, val, strict=True)) / len(val)


# --- GLiNER2 LoRA ----------------------------------------------------------------------------


def train_gliner(
    key: str, cfg: FinetuneConfig, splits: dict[str, tuple[LabelSet, list[Item], list[Item]]], force: bool
) -> dict[str, Any]:
    from gliner2 import AutoExtractor
    from gliner2.training import ExtractorTrainer, TrainingConfig  # pyright: ignore

    from evals.decision_bench.clients.gliner import GlinerClassifier

    out = FINETUNE_DIR / key
    _prepare_out(out, force)
    rng = random.Random(cfg.seed)
    train = [gliner_record(ls, i) for ls, tr, _ in splits.values() for i in tr]
    val = [gliner_record(ls, i) for ls, _, va in splits.values() for i in va]
    rng.shuffle(train)
    g = cfg.gliner
    trainer_cfg = TrainingConfig(
        output_dir=str(out / "trainer"),
        num_epochs=g.epochs,
        batch_size=g.batch_size,
        eval_batch_size=2 * g.batch_size,
        encoder_lr=g.encoder_lr,
        task_lr=g.task_lr,
        use_lora=True,
        lora_r=g.lora_r,
        lora_alpha=g.lora_alpha,
        save_adapter_only=True,
        eval_strategy="epoch",
        save_best=True,
        early_stopping=True,
        early_stopping_patience=g.patience,
        logging_steps=20,
        fp16=False,
        bf16=False,  # CPU training: the boundary models default to bf16, which needs a GPU to help
        num_workers=0,
        seed=cfg.seed,
    )
    start = time.perf_counter()
    result = ExtractorTrainer(model=AutoExtractor.from_pretrained(FINETUNABLE[key]), config=trainer_cfg).train(
        train_data=train, eval_data=val
    )
    train_s = time.perf_counter() - start
    best = out / "trainer" / "best"
    shutil.copytree(best if best.exists() else out / "trainer" / "final", out / "adapter")
    client = GlinerClassifier(name=f"{key}-ft", model_id=FINETUNABLE[key], adapter=str(out / "adapter"))
    val_accuracy = {ls.key: _val_accuracy(client, ls, va) for ls, _, va in splits.values()}
    return {
        "model": key,
        "base": FINETUNABLE[key],
        "train_items": len(train),
        "val_items": len(val),
        "train_s": round(train_s, 1),
        "trainer": {k: v for k, v in result.items() if isinstance(v, int | float | str)},
        "val_accuracy": val_accuracy,
        "config": g.model_dump(),
    }


# --- DeBERTa control -------------------------------------------------------------------------


def train_deberta(label_set: LabelSet, cfg: FinetuneConfig, train: list[Item], val: list[Item]) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from evals.decision_bench.clients.deberta import DEBERTA_ID, DEBERTA_REVISION, DebertaClassifier, encode

    d = cfg.deberta
    out = FINETUNE_DIR / "deberta" / label_set.name
    labels = label_set.label_ids
    tokenizer = AutoTokenizer.from_pretrained(DEBERTA_ID, revision=DEBERTA_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        DEBERTA_ID,
        revision=DEBERTA_REVISION,
        dtype=torch.float32,  # the checkpoint is float16, which overflows in CPU training
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)},
    )
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=d.lr, weight_decay=0.01)
    total = d.epochs * math.ceil(len(train) / d.batch_size)
    warmup = max(1, total // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, max(0.0, (total - step) / max(1, total - warmup)))
    )
    probe = DebertaClassifier(name="deberta", run_dir=str(out.parent))
    best: tuple[float, dict[str, Any]] | None = None
    history = []
    stale = 0
    start = time.perf_counter()
    for epoch in range(d.epochs):
        model.train()
        order = list(train)
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order), d.batch_size):
            batch = order[i : i + d.batch_size]
            enc = encode(tokenizer, label_set, [_pair(x) for x in batch], d.max_length)
            target = torch.tensor([labels.index(x.label) for x in batch])
            loss = model(**enc, labels=target).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        model.eval()
        probe._loaded[label_set.key] = (tokenizer, model)
        accuracy = _val_accuracy(probe, label_set, val) or 0.0
        history.append({"epoch": epoch + 1, "loss": sum(losses) / len(losses), "val_accuracy": accuracy})
        print(f"  deberta {label_set.key} epoch {epoch + 1}: loss {history[-1]['loss']:.4f}, val {accuracy:.3f}")
        if best is None or accuracy > best[0]:
            best, stale = (accuracy, copy.deepcopy(model.state_dict())), 0
        else:
            stale += 1
            if stale >= d.patience:
                break
    assert best is not None
    model.load_state_dict(best[1])
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return {
        "label_set": label_set.key,
        "train_items": len(train),
        "val_items": len(val),
        "train_s": round(time.perf_counter() - start, 1),
        "val_accuracy": best[0],
        "history": history,
    }


# --- CLI ---------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--only", choices=["gliner", "deberta", "vela", "opendecision"], help="train one kind only")
    parser.add_argument("--models", nargs="+", help="GLiNER2 models to train (default: the config's)")
    parser.add_argument("--data", help="training file suffix (default: the config's, `teacher`)")
    parser.add_argument("--force", action="store_true", help="replace models already trained")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.data:
        cfg.data = args.data
    if args.models:
        cfg.gliner.models = args.models
        unknown = [m for m in args.models if m not in FINETUNABLE]
        if unknown:
            parser.error(f"can't fine-tune {unknown}; known: {sorted(FINETUNABLE)}")

    import torch

    torch.set_num_threads(cfg.torch_threads)  # pyright: ignore[reportPrivateImportUsage]
    splits: dict[str, tuple[LabelSet, list[Item], list[Item]]] = {}
    data_meta = {}
    for key in cfg.label_sets:
        label_set = load_label_set(key)
        items, dropped = load_training(label_set, cfg.data)
        train, val = split(items, cfg.val_share, cfg.seed)
        splits[key] = (label_set, train, val)
        path = data_path(label_set, cfg.data)
        data_meta[key] = {
            "file": path.name,
            "sha256": sha256(path),
            "train": len(train),
            "val": len(val),
            "dropped_equal_to_gold": dropped,
        }
        print(f"{key}: {len(train)} train, {len(val)} val from {path.name} ({dropped} dropped as equal to gold)")

    common = {
        "data": cfg.data,
        "datasets": data_meta,
        "seed": cfg.seed,
        "val_share": cfg.val_share,
        "versions": _versions(),
        "machine": f"{platform.processor() or platform.machine()} ({platform.platform()})",
    }
    if args.only in (None, "gliner"):
        for key in cfg.gliner.models:
            print(f"training {key} LoRA on {sum(len(t) for _, t, _ in splits.values())} items", flush=True)
            meta = {**common, **train_gliner(key, cfg, splits, args.force)}
            (FINETUNE_DIR / key / "meta.json").write_text(json.dumps(meta, indent=2))
            print(f"{key}: val accuracy {meta['val_accuracy']}", flush=True)
    if args.only in (None, "deberta"):
        out = FINETUNE_DIR / "deberta"
        _prepare_out(out, args.force)
        results = []
        for key in cfg.deberta.label_sets or cfg.label_sets:
            label_set, train, val = splits[key]
            print(f"training deberta for {key}", flush=True)
            results.append(train_deberta(label_set, cfg, train, val))
        (out / "meta.json").write_text(json.dumps({**common, "label_sets": results}, indent=2))
    if args.only == "vela" or (args.only is None and cfg.vela.enabled):
        from evals.decision_bench.finetune_vela import train as train_vela

        out = FINETUNE_DIR / "vela"
        _prepare_out(out, args.force)
        v = cfg.vela
        train_items = [(ls, *_pair(i), i.label) for ls, tr, _ in splits.values() for i in tr]
        val_items = [(ls, *_pair(i), i.label) for ls, _, va in splits.values() for i in va]
        result = train_vela(
            train_items,
            val_items,
            out,
            epochs=v.epochs,
            batch_size=v.batch_size,
            lora_r=v.lora_r,
            lora_alpha=v.lora_alpha,
            lora_lr=v.lora_lr,
            head_lr=v.head_lr,
            shuffle_options=v.shuffle_options,
            abstain_drop=v.abstain_drop,
            patience=v.patience,
            seed=cfg.seed,
        )
        (out / "meta.json").write_text(json.dumps({**common, **result, "config": v.model_dump()}, indent=2))
    if args.only == "opendecision" or (args.only is None and cfg.opendecision.enabled):
        from evals.decision_bench.finetune_opendecision import train as train_opendecision

        out = FINETUNE_DIR / "opendecision"
        _prepare_out(out, args.force)
        o = cfg.opendecision
        result = train_opendecision(
            [(ls, *_pair(i), i.label) for ls, tr, _ in splits.values() for i in tr],
            [(ls, *_pair(i), i.label) for ls, _, va in splits.values() for i in va],
            out,
            epochs=o.epochs,
            batch_size=o.batch_size,
            grad_accum=o.grad_accum,
            backbone_lr=o.backbone_lr,
            head_lr=o.head_lr,
            warmup_ratio=o.warmup_ratio,
            seed=cfg.seed,
        )
        (out / "meta.json").write_text(json.dumps({**common, **result, "config": o.model_dump()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
