"""GLiNER2-family clients: GLiNER2.5 small/base, GLiNER2.5-Decide and GLiGuard.

Classification uses the gliner2 v3 `Classifier` API, which takes the question as the task
instruction and a description per label, and returns the full probability vector (Phase 0 only
saw the top label's confidence through `classify_text`). Spans use `extract_entities` with the
phi_hipaa label descriptions as entity types. A classifier can carry a Phase 3 LoRA adapter
(`finetune.py`), merged into the base model at load time.
"""

from __future__ import annotations

from typing import Any

from evals.decision_bench.clients import ScoredSpan
from evals.decision_bench.clients.phi_map import trim
from evals.decision_bench.clients.prompts import input_text, label_descriptions, question
from evals.decision_bench.metrics import ABSTAIN, Prediction
from evals.decision_bench.schemas import LabelSet, load_label_set

TASK = "decision"
SPAN_THRESHOLD = 0.3  # recall-first; every span client uses the same floor


def load_with_adapter(model_id: str, adapter: str) -> Any:
    """The base model with a Phase 3 LoRA adapter merged in, so inference costs the same as the base."""
    from pathlib import Path

    from gliner2 import AutoExtractor  # bake-off environment only
    from peft import PeftModel  # pyright: ignore  # bake-off environment only

    if not (Path(adapter) / "adapter_config.json").exists():
        raise FileNotFoundError(f"no LoRA adapter in {adapter}; train one with evals/decision_bench/finetune.sh")
    peft_model: Any = PeftModel.from_pretrained(AutoExtractor.from_pretrained(model_id), adapter)
    return peft_model.merge_and_unload()


class GlinerClassifier:
    supports_batch = True

    def __init__(self, name: str, model_id: str, adapter: str | None = None) -> None:
        from gliner2.classification import Classifier  # pyright: ignore  # bake-off environment only

        self.name = name
        self.model_id = model_id
        self.adapter = adapter
        if adapter is None:
            self.model = Classifier.from_pretrained(model_id)
        else:
            self.model = Classifier(load_with_adapter(model_id, adapter))
        self._schemas: dict[str, Any] = {}

    def _schema(self, label_set: LabelSet) -> Any:
        if label_set.key not in self._schemas:
            from gliner2.classification import ClassificationSchema  # pyright: ignore

            self._schemas[label_set.key] = ClassificationSchema().single(
                TASK, label_descriptions(label_set), instruction=question(label_set), ordered=label_set.ordinal
            )
        return self._schemas[label_set.key]

    @staticmethod
    def _prediction(result: Any) -> Prediction:
        task = result[TASK]
        if task.label is None:
            return Prediction(label=ABSTAIN, confidence=0.0)
        probabilities = {k: float(v) for k, v in task.probabilities.items()}
        return Prediction(label=task.label, confidence=probabilities[task.label], probabilities=probabilities)

    def predict(self, label_set: LabelSet, context: str | None, text: str) -> Prediction:
        return self._prediction(self.model.classify(input_text(label_set, context, text), self._schema(label_set)))

    def predict_batch(self, label_set: LabelSet, items: list[tuple[str | None, str]]) -> list[Prediction]:
        texts = [input_text(label_set, context, text) for context, text in items]
        return [self._prediction(r) for r in self.model.batch_classify(texts, self._schema(label_set))]


class GlinerSpans:
    """Zero-shot PHI spans: each phi_hipaa label, with its description, is an entity type."""

    supports_batch = True

    def __init__(self, name: str, model_id: str) -> None:
        from gliner2 import AutoExtractor  # bake-off environment only

        self.name = name
        self.model_id = model_id
        self.model = AutoExtractor.from_pretrained(model_id)
        self.entity_types = label_descriptions(load_label_set("phi_hipaa@1"))

    @staticmethod
    def _spans(text: str, result: dict[str, Any]) -> list[ScoredSpan]:
        spans = []
        for label, found in result.get("entities", {}).items():
            for e in found:
                start, end = trim(text, int(e["start"]), int(e["end"]))
                if start < end:
                    spans.append(ScoredSpan(start=start, end=end, label=label, score=float(e["confidence"])))
        return drop_overlaps(spans)

    def predict(self, text: str) -> list[ScoredSpan]:
        result = self.model.extract_entities(
            text, self.entity_types, threshold=SPAN_THRESHOLD, include_confidence=True, include_spans=True
        )
        return self._spans(text, result)

    def predict_batch(self, texts: list[str]) -> list[list[ScoredSpan]]:
        results = self.model.batch_extract_entities(
            texts,
            self.entity_types,
            batch_size=len(texts),
            threshold=SPAN_THRESHOLD,
            include_confidence=True,
            include_spans=True,
        )
        return [self._spans(t, r) for t, r in zip(texts, results, strict=True)]


def drop_overlaps(spans: list[ScoredSpan]) -> list[ScoredSpan]:
    """Keep the highest-scoring span where spans overlap; return the rest in text order."""
    kept: list[ScoredSpan] = []
    for span in sorted(spans, key=lambda s: -s.score):
        if not any(span.start < k.end and k.start < span.end for k in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: s.start)
