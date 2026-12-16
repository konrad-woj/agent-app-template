"""DeBERTa-v3-small control: a plain classifier head per label set — Phase 3 of PLAN-decision-models.md.

The plan's control for Track A: every decision-model candidate must beat a DeBERTa classifier
fine-tuned on the same synthetic data, or the control wins. `finetune.py` trains one model per
label set into `<run_dir>/<label set name>/`; this client loads them as label sets are asked for.
Pair label sets are encoded as a sentence pair (context, text).
"""

# pyright: reportPrivateImportUsage=false
# (torch's stubs in the app venv hide names the bake-off environment exports)

from __future__ import annotations

from pathlib import Path
from typing import Any

from evals.decision_bench.metrics import Prediction
from evals.decision_bench.schemas import LabelSet

DEBERTA_ID = "microsoft/deberta-v3-small"
DEBERTA_REVISION = "a36c739020e01763fe789b4b85e2df55d6180012"
MAX_LENGTH = 256


def encode(
    tokenizer: Any, label_set: LabelSet, items: list[tuple[str | None, str]], max_length: int = MAX_LENGTH
) -> Any:
    """Tokenize items; pair label sets as (context, text) pairs."""
    texts = [text for _, text in items]
    if label_set.inputs is None:
        return tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    contexts = [context or "" for context, _ in items]
    return tokenizer(contexts, texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")


class DebertaClassifier:
    supports_batch = True

    def __init__(self, name: str, run_dir: str) -> None:
        self.name = name
        self.run_dir = Path(run_dir)
        self._loaded: dict[str, tuple[Any, Any]] = {}

    def _model(self, label_set: LabelSet) -> tuple[Any, Any]:
        if label_set.key not in self._loaded:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # bake-off environment only

            path = self.run_dir / label_set.name
            if not (path / "config.json").exists():
                raise FileNotFoundError(
                    f"no DeBERTa model for {label_set.key} in {path}; train one with evals/decision_bench/finetune.sh"
                )
            import torch  # bake-off environment only

            model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).eval()
            labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
            if labels != label_set.label_ids:
                raise ValueError(f"{path}: trained labels {labels} don't match {label_set.key} {label_set.label_ids}")
            self._loaded[label_set.key] = (AutoTokenizer.from_pretrained(path), model)
        return self._loaded[label_set.key]

    def predict_batch(self, label_set: LabelSet, items: list[tuple[str | None, str]]) -> list[Prediction]:
        import torch  # bake-off environment only

        tokenizer, model = self._model(label_set)
        with torch.inference_mode():
            probs = torch.softmax(model(**encode(tokenizer, label_set, items)).logits, dim=-1).tolist()
        out = []
        for row in probs:
            probabilities = dict(zip(label_set.label_ids, (float(p) for p in row), strict=True))
            label = max(probabilities, key=probabilities.__getitem__)
            out.append(Prediction(label=label, confidence=probabilities[label], probabilities=probabilities))
        return out

    def predict(self, label_set: LabelSet, context: str | None, text: str) -> Prediction:
        (prediction,) = self.predict_batch(label_set, [(context, text)])
        return prediction
