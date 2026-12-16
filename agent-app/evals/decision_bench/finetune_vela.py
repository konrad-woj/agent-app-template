"""Vela-2.0-0.3B fine-tuning — Phase 3 of PLAN-decision-models.md.

There is no published fine-tuning script for Vela 2.0 (checked 2026-12-16: the model repo, its
TRAINING.md and the vLLM-SR docs). TRAINING.md gives the original recipe: cross-entropy on the
choice logits, encoder learning rate 3e-5, head learning rate 1e-4, and GLiNER2-style option
resampling, where options are shuffled or dropped and a dropped gold option makes `[ABS]` the
target. This module follows that recipe with two changes for a small CPU budget:

- the encoder gets LoRA adapters (attention Wqkv/Wo, MLP Wi/Wo) instead of a full fine-tune;
- the choice-path heads (norm, w_o, w_q, w_p, cls_mlp, log_tau) are trained in full. The span
  heads (w_t, w_e, log_tau_span) are left alone.

Requests are built exactly as `VelaClassifier` builds them (same parts, question, options and
abstain slot), and tokenised and assembled by Vela's own engine, so training sees what inference
sees. The forward pass is the model's own `forward`, with gradients. Logits are trained raw; the
shipped choice temperature is applied at inference as before.

Output: `<out>/adapter/` (PEFT LoRA) and `<out>/heads.safetensors` (choice heads), which
`load_adapter` merges into the base model, so inference costs the same as the base model.
"""

from __future__ import annotations

# pyright: reportPrivateImportUsage=false
# (torch's stubs in the app venv hide names the bake-off environment exports)
import random
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from evals.decision_bench.clients.prompts import label_descriptions, question
from evals.decision_bench.clients.vela import QID, parts_for
from evals.decision_bench.schemas import LabelSet

VELA_ID = "vllm-sr/Vela-2.0-0.3B"
VELA_REVISION = "d6f03aa9baca4f9017fa8f8e9c2764d3bed3f409"
LORA_TARGETS = r"encoder\.layers\.\d+\.(attn\.(Wqkv|Wo)|mlp\.(Wi|Wo))"
CHOICE_HEADS = frozenset({"norm", "w_o", "w_q", "w_p", "cls_mlp"})  # plus the log_tau parameter
ABSTAIN = None  # a training target of None means `[ABS]`


def is_choice_head(name: str) -> bool:
    return name == "log_tau" or name.split(".")[0] in CHOICE_HEADS


def training_request(
    label_set: LabelSet,
    context: str | None,
    text: str,
    gold: str,
    rng: random.Random,
    shuffle: bool = True,
    abstain_drop: float = 0.0,
) -> tuple[dict[str, Any], str | None]:
    """The request VelaClassifier sends, with the recipe's resampling; (request, target or None for [ABS]).

    Options are shuffled when `shuffle` is set. With probability `abstain_drop`, and only when at
    least two other options remain, the gold option is dropped and the target becomes [ABS].
    """
    options = list(label_descriptions(label_set).items())
    if shuffle:
        rng.shuffle(options)
    target: str | None = gold
    if abstain_drop > 0 and len(options) > 2 and rng.random() < abstain_drop:
        options = [o for o in options if o[0] != gold]
        target = ABSTAIN
    parts, target_part = parts_for(label_set, context, text)
    q = {
        "id": QID,
        "type": "choice",
        "text": question(label_set),
        "options": [{"name": n, "description": d} for n, d in options],
        "target_part": target_part,
        "abstain": True,
    }
    return {"parts": parts, "questions": [q]}, target


def assemble(engine: Any, request: dict[str, Any]) -> dict[str, Any] | None:
    """Vela's own tokenisation and sequence assembly; None when the item doesn't fit one window."""
    parts, questions, _ = engine._to_generic(request)
    rec = engine._assemble(engine._prep({"parts": parts, "questions": questions}))
    return None if rec["trunc"]["protected_cut"] else rec


def collate(engine: Any, recs: Sequence[dict[str, Any]]) -> tuple[list[Any], list[int]]:
    """Model inputs for a batch of one-question records, as Vela2._forward builds them; (tensors, options per row)."""
    import torch

    width = max(len(r["ids"]) for r in recs)
    x = torch.full((len(recs), width), engine.pad, dtype=torch.long)
    m = torch.zeros((len(recs), width), dtype=torch.long)
    qi, oi, sizes = [], [], []
    for b, r in enumerate(recs):
        x[b, : len(r["ids"])] = torch.tensor(r["ids"])
        m[b, : len(r["ids"])] = 1
        (q,) = r["questions"]
        positions = list(q["opt_pos"]) + ([q["abs_pos"]] if q["abs_pos"] is not None else [])
        own = len(qi)
        qi.append((b, q["q_pos"], q["pool"][0], q["pool"][1]))
        oi.extend((b, p, own) for p in positions)
        sizes.append(len(positions))
    dummy = torch.zeros((1, 2), dtype=torch.long)  # no span question: the span head gets a dummy row
    return [x, m, torch.tensor(qi), torch.tensor(oi), dummy, dummy], sizes


def target_index(rec: dict[str, Any], target: str | None) -> int:
    (q,) = rec["questions"]
    names = q["opt_names"]
    if target is ABSTAIN:
        if q["abs_pos"] is None:
            raise ValueError("an [ABS] target needs the abstain slot")
        return len(names)  # [ABS] comes after the options
    return names.index(target)


def load_adapter(model: Any, path: str | Path) -> Any:
    """Merge a LoRA adapter and load the choice heads from `path` (as written by `train`)."""
    from peft import PeftModel  # pyright: ignore
    from safetensors.torch import load_file

    path = Path(path)
    if not (path / "adapter" / "adapter_config.json").exists() or not (path / "heads.safetensors").exists():
        raise FileNotFoundError(
            f"no Vela adapter in {path}; train one with evals/decision_bench/finetune.sh --only vela"
        )
    peft_model: Any = PeftModel.from_pretrained(model, str(path / "adapter"))
    merged = peft_model.merge_and_unload()
    result = merged.load_state_dict(load_file(str(path / "heads.safetensors")), strict=False)
    if result.unexpected_keys:
        raise ValueError(f"{path}/heads.safetensors has unknown keys: {result.unexpected_keys[:5]}")
    return merged.eval()


Example = tuple[LabelSet, str | None, str, str]  # (label set, context, text, gold label)


def train(
    examples: Sequence[Example],
    val: Sequence[Example],
    out: Path,
    *,
    epochs: int = 3,
    batch_size: int = 8,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_lr: float = 2e-4,
    head_lr: float = 1e-4,
    shuffle_options: bool = True,
    abstain_drop: float = 0.1,
    patience: int = 1,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model  # pyright: ignore
    from safetensors.torch import save_file
    from transformers import AutoModel

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = AutoModel.from_pretrained(VELA_ID, revision=VELA_REVISION, trust_remote_code=True)  # fp32, as required
    engine = model.vela2_engine  # tokenizer and assembly only; the forward pass below is ours
    peft_model: Any = get_peft_model(
        model, LoraConfig(r=lora_r, lora_alpha=int(lora_alpha), lora_dropout=0.05, target_modules=LORA_TARGETS)
    )
    heads = {n: p for n, p in model.named_parameters() if is_choice_head(n)}
    for p in heads.values():
        p.requires_grad_(True)
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    optimizer = torch.optim.AdamW(
        [{"params": lora, "lr": lora_lr}, {"params": list(heads.values()), "lr": head_lr}], weight_decay=0.01
    )
    total = epochs * -(-len(examples) // batch_size)
    warmup = max(1, total // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, max(0.0, (total - step) / max(1, total - warmup)))
    )

    def batch_loss(batch: Sequence[Example], resample: bool) -> tuple[Any, int]:
        recs, targets = [], []
        for label_set, context, text, gold in batch:
            request, target = training_request(
                label_set,
                context,
                text,
                gold,
                rng,
                shuffle=resample and shuffle_options,
                abstain_drop=abstain_drop if resample else 0.0,
            )
            rec = assemble(engine, request)
            if rec is not None:
                recs.append(rec)
                targets.append(target_index(rec, target))
        if not recs:
            return None, 0
        tensors, sizes = collate(engine, recs)
        logits, _ = model(*tensors)
        losses, correct, start = [], 0, 0
        for n, t in zip(sizes, targets, strict=True):
            row = logits[start : start + n]
            start += n
            losses.append(torch.nn.functional.cross_entropy(row.unsqueeze(0), torch.tensor([t])))
            correct += int(int(row[: n - 1].argmax()) == t)  # the answer is the best option, never [ABS]
        return torch.stack(losses).mean(), correct

    def val_accuracy() -> float:
        model.eval()
        correct = 0
        with torch.inference_mode():
            for i in range(0, len(val), 2 * batch_size):
                correct += batch_loss(val[i : i + 2 * batch_size], resample=False)[1]
        return correct / len(val) if val else 0.0

    best, stale, history = -1.0, 0, []
    start_time = time.perf_counter()
    zero_shot = val_accuracy()
    log(f"vela: {len(examples)} train, {len(val)} val; zero-shot val accuracy {zero_shot:.3f}")
    for epoch in range(epochs):
        model.train()
        order = list(examples)
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order), batch_size):
            loss, _ = batch_loss(order[i : i + batch_size], resample=True)
            if loss is None:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora + list(heads.values()), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        accuracy = val_accuracy()
        history.append({"epoch": epoch + 1, "loss": sum(losses) / max(1, len(losses)), "val_accuracy": accuracy})
        log(f"vela epoch {epoch + 1}: loss {history[-1]['loss']:.4f}, val {accuracy:.3f}")
        if accuracy > best:
            best, stale = accuracy, 0
            peft_model.save_pretrained(str(out / "adapter"))
            save_file({n: p.detach().clone().contiguous() for n, p in heads.items()}, str(out / "heads.safetensors"))
        else:
            stale += 1
            if stale >= patience:
                break
    return {
        "base": VELA_ID,
        "revision": VELA_REVISION,
        "train_items": len(examples),
        "val_items": len(val),
        "train_s": round(time.perf_counter() - start_time, 1),
        "zero_shot_val_accuracy": zero_shot,
        "val_accuracy": best,
        "history": history,
    }
