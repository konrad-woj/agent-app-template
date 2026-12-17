"""OpenDecision-Small client (Tokz Labs).

The question is the decision's name, each label a candidate with its description. `decide` takes
a list of inputs and batches them, so the micro-batcher can use it (Phase 0 recorded "no batch
API": that was about one decision per call, not one input).

Confidence is the top `policy` probability, uncalibrated. Phase 0 saw it saturate at 1.0, and the
model card warns it is overconfident without temperature scaling, which Phase 3 fits.

`model_id` may also be a local directory written by Phase 3 fine-tuning (finetune_opendecision.py);
`candidates` is shared with it, so training sees the options inference sends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evals.decision_bench.clients.prompts import input_text, label_descriptions, question
from evals.decision_bench.metrics import Prediction
from evals.decision_bench.schemas import LabelSet

NAME = "decision"


def candidates(label_set: LabelSet) -> list[tuple[str, str, str]]:
    """(id, name the model reads, description) per label, in label-set order."""
    return [(label, label.replace("_", " "), d) for label, d in label_descriptions(label_set).items()]


class OpenDecisionClassifier:
    supports_batch = True

    def __init__(self, name: str, model_id: str) -> None:
        from opendecision import OpenDecision  # pyright: ignore  # bake-off environment only

        self.name = name
        self.model_id = model_id
        if Path(model_id).is_absolute() and not (Path(model_id) / "config.json").exists():
            raise FileNotFoundError(
                f"no OpenDecision model in {model_id}; train one with evals/decision_bench/finetune.sh --only opendecision"
            )
        self.model = OpenDecision.from_pretrained(model_id)
        self._decisions: dict[str, Any] = {}

    def _decision(self, label_set: LabelSet) -> dict[str, Any]:
        if label_set.key not in self._decisions:
            from opendecision.schema import Candidate, Choice, Decision  # pyright: ignore

            options = [Candidate(id=i, name=n, description=d) for i, n, d in candidates(label_set)]
            self._decisions[label_set.key] = {NAME: Decision(name=question(label_set), spec=Choice(options))}
        return self._decisions[label_set.key]

    @staticmethod
    def _prediction(batch: Any) -> Prediction:
        (result,) = batch.values()  # one decision per call; results are keyed by the question text
        policy = {k: float(v) for k, v in result.policy.items()}
        return Prediction(label=result.best, confidence=policy[result.best], probabilities=policy)

    def predict(self, label_set: LabelSet, context: str | None, text: str) -> Prediction:
        return self._prediction(self.model.decide(input_text(label_set, context, text), self._decision(label_set)))

    def predict_batch(self, label_set: LabelSet, items: list[tuple[str | None, str]]) -> list[Prediction]:
        texts = [input_text(label_set, context, text) for context, text in items]
        results = self.model.decide(texts, self._decision(label_set), batch_size=len(texts))
        return [self._prediction(r) for r in results]
