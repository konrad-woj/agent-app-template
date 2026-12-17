"""Vela-2.0-0.3B client (vLLM-SR), loaded with its remote code pinned by revision.

Classification uses Vela's typed-parts request: Track A items are the `user` part; Track B items
put the context in `user` (a question) or `context` (evidence, reference points) and the text in
`answer`, which is what Vela was trained on. Every question is a `choice` with an abstain slot.

Confidence is the calibrated probability of the chosen label times (1 - abstain probability), so
the gate falls back both when the choice is unsure and when the model would rather abstain.

Spans use the 17 PII types Vela was trained on, with its shipped per-length thresholds, mapped
onto phi_hipaa@1. There is no batch path (`predict(list)` loops), so S2 doesn't apply.

A classifier can carry a Phase 3 adapter (finetune_vela.py): LoRA on the encoder plus retrained
choice heads, merged at load time.
"""

from __future__ import annotations

from typing import Any

from evals.decision_bench.clients import ScoredSpan
from evals.decision_bench.clients.phi_map import VELA, map_span, merge_adjacent
from evals.decision_bench.clients.prompts import label_descriptions, question
from evals.decision_bench.metrics import Prediction
from evals.decision_bench.schemas import LabelSet

QID = "decision"


def _load(model_id: str, revision: str) -> Any:
    from transformers import AutoModel  # bake-off environment only

    model = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    model.eval()
    return model


def parts_for(label_set: LabelSet, context: str | None, text: str) -> tuple[list[dict[str, str]], str]:
    """(typed parts, the part the question is about)."""
    if label_set.inputs is None or context is None:
        return [{"type": "user", "text": text}], "user"
    context_role = "user" if "question" in label_set.inputs.context else "context"
    return [{"type": context_role, "text": context}, {"type": "answer", "text": text}], "answer"


class VelaClassifier:
    supports_batch = False

    def __init__(self, name: str, model_id: str, revision: str, adapter: str | None = None) -> None:
        self.name = name
        self.model_id = model_id
        self.adapter = adapter
        self.model = _load(model_id, revision)
        if adapter is not None:
            from evals.decision_bench.finetune_vela import load_adapter

            self.model = load_adapter(self.model, adapter)

    def predict(self, label_set: LabelSet, context: str | None, text: str) -> Prediction:
        parts, target = parts_for(label_set, context, text)
        options = [{"name": label, "description": d} for label, d in label_descriptions(label_set).items()]
        q = {"id": QID, "type": "choice", "text": question(label_set), "options": options, "target_part": target}
        answer = self.model.predict({"parts": parts, "questions": [q]})["answers"][0]
        probabilities = {k: float(v) for k, v in answer["probabilities"].items()}
        label = str(answer["answer"])
        keep = 1.0 - float(answer.get("abstain_probability", 0.0))
        return Prediction(label=label, confidence=probabilities[label] * keep, probabilities=probabilities)

    def predict_batch(self, label_set: LabelSet, items: list[tuple[str | None, str]]) -> list[Prediction]:
        return [self.predict(label_set, context, text) for context, text in items]


class VelaSpans:
    supports_batch = False

    def __init__(self, name: str, model_id: str, revision: str) -> None:
        self.name = name
        self.model_id = model_id
        self.model = _load(model_id, revision)
        self.types = list(VELA)

    def predict(self, text: str) -> list[ScoredSpan]:
        result = self.model.extract_entities(text, self.types, include_confidence=True)
        mapped = [
            map_span(text, int(e["start"]), int(e["end"]), label, float(e["confidence"]), VELA)
            for label, found in result["entities"].items()
            for e in found
        ]
        return merge_adjacent(text, [s for s in mapped if s is not None])

    def predict_batch(self, texts: list[str]) -> list[list[ScoredSpan]]:
        return [self.predict(t) for t in texts]
