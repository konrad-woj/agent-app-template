"""LLM-only baseline for the single-label tracks (A routing, B evals) — Phase 1 of PLAN-decision-models.md.

The acceptance gate compares a cascade with "LLM-only" (cascade accuracy within 2 points of it),
so the bench needs the LLM's own numbers on the same gold sets. `LlmJudge` asks the app's
configured LLM (build_llm, so AGENT_LLM_* settings apply; point it at a local model) one question
per item, built from the label set: its question, input names and label descriptions.

Answers that don't parse, or name a label outside the set, count as abstentions; the model's
self-reported confidence goes into Prediction.confidence so calibration can be reported too.
PHI spans are not asked of the LLM; Track C keeps the regex baseline.

    uv run python evals/run.py decision_llm_baseline
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, field_validator

from app.graph.nodes._llm_invoke import parse_structured
from evals.decision_bench.metrics import ABSTAIN, Prediction
from evals.decision_bench.schemas import LabelSet

ROUTING_QUESTION = "Which label fits this message from a user of a healthcare research assistant?"


class LlmAnswer(BaseModel):
    label: str
    confidence: float | None = None

    @field_validator("label", mode="before")
    @classmethod
    def _score_as_text(cls, v: object) -> object:
        return str(v) if isinstance(v, int) else v  # ordinal labels come back as `"label": 3`

    @field_validator("confidence")
    @classmethod
    def _clamp(cls, v: float | None) -> float | None:
        return None if v is None else min(1.0, max(0.0, v))


def system_prompt(label_set: LabelSet) -> str:
    question = label_set.question or ROUTING_QUESTION
    labels = "\n".join(f"- {label.id}: {label.description}" for label in label_set.labels)
    scale = " The labels are an ordered scale, lowest first." if label_set.ordinal else ""
    return (
        f"You label items for an evaluation benchmark. {question}{scale}\n\n"
        f"Labels:\n{labels}\n\n"
        "Choose exactly one label id from the list. Respond with JSON only: "
        '{"label": "<label id>", "confidence": <your probability that the label is right, 0 to 1>}'
    )


def human_prompt(label_set: LabelSet, context: str | None, text: str) -> str:
    if label_set.inputs is None or context is None:
        return f"Message:\n{text}"
    return f"{label_set.inputs.context.capitalize()}:\n{context}\n\n{label_set.inputs.text.capitalize()}:\n{text}"


@dataclass
class LlmJudge:
    """One LLM call per item; predict(context, text). Routing items pass context=None."""

    label_set: LabelSet
    llm: BaseChatModel

    def predict(self, context: str | None, text: str) -> Prediction:
        messages = [
            SystemMessage(content=system_prompt(self.label_set)),
            HumanMessage(content=human_prompt(self.label_set, context, text)),
        ]
        response = self.llm.invoke(messages)
        parsed = parse_structured(str(response.content), LlmAnswer)
        if parsed is None or parsed.label not in self.label_set.label_ids:
            return Prediction(label=ABSTAIN, confidence=0.0)
        return Prediction(label=parsed.label, confidence=parsed.confidence)
