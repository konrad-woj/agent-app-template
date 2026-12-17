"""Decision-model clients for the zero-shot bake-off — Phase 2 of PLAN-decision-models.md.

Every client wraps one model behind one of two small interfaces, so the bake-off scores them all
with the same metrics as the Phase 1 baselines:

- `LabelClient` (Tracks A and B): `predict(label_set, context, text)` returns a `Prediction`
  with the model's confidence; `predict_batch` takes many items when the library has a batch path.
- `SpanClient` (Track C): `predict(text)` returns PHI spans mapped onto `phi_hipaa@1` labels, each
  with the model's score.

Clients import their model libraries lazily, so this package (and its tests) loads without
torch. The libraries come from the pinned bake-off environment, not the app's lock:
see evals/decision_bench/README.md, "Phase 2 bake-off".
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from evals.decision_bench.metrics import Prediction
from evals.decision_bench.schemas import LabelSet, Span


@dataclass(frozen=True)
class ScoredSpan:
    start: int
    end: int
    label: str  # a phi_hipaa@1 label
    score: float

    def span(self) -> Span:
        return Span(start=self.start, end=self.end, label=self.label)


class LabelClient(Protocol):
    name: str
    supports_batch: bool

    def predict(self, label_set: LabelSet, context: str | None, text: str) -> Prediction: ...

    def predict_batch(self, label_set: LabelSet, items: list[tuple[str | None, str]]) -> list[Prediction]: ...


class SpanClient(Protocol):
    name: str
    supports_batch: bool

    def predict(self, text: str) -> list[ScoredSpan]: ...

    def predict_batch(self, texts: list[str]) -> list[list[ScoredSpan]]: ...


@dataclass(frozen=True)
class ModelSpec:
    """One bake-off entry: which class to build, with which arguments, for which tracks."""

    key: str
    factory: str  # "module:Class", imported lazily
    kwargs: dict[str, Any] = field(default_factory=dict)
    tracks: frozenset[str] = frozenset()
    note: str = ""


# Where finetune.py writes Phase 3 models: one folder per model key (gitignored, like every run).
FINETUNE_DIR = Path(__file__).resolve().parents[2] / ".runs" / "decision_bench" / "finetune"

# Phase 3: GLiNER2.5 models that finetune.py trains a LoRA adapter for (one adapter per model,
# shared by every Track A and B label set, since GLiNER2 reads the question and labels as input).
FINETUNABLE = {
    "gliner-small": "fastino/gliner2.5-small-v1",
    "gliner-base": "fastino/gliner2.5-base-v1",
    "decide": "fastino/GLiNER2.5-Decide",
}

# Pinned by revision where Phase 0 reviewed remote code (Vela); the others load library code only.
MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in [
        ModelSpec(
            "gliner-small",
            "evals.decision_bench.clients.gliner:GlinerClassifier",
            {"model_id": "fastino/gliner2.5-small-v1"},
            frozenset({"A", "B"}),
        ),
        ModelSpec(
            "gliner-base",
            "evals.decision_bench.clients.gliner:GlinerClassifier",
            {"model_id": "fastino/gliner2.5-base-v1"},
            frozenset({"A", "B"}),
        ),
        ModelSpec(
            "decide",
            "evals.decision_bench.clients.gliner:GlinerClassifier",
            {"model_id": "fastino/GLiNER2.5-Decide"},
            frozenset({"A", "B"}),
        ),
        ModelSpec(
            "gliguard",
            "evals.decision_bench.clients.gliner:GlinerClassifier",
            {"model_id": "fastino/gliguard-LLMGuardrails-300M"},
            frozenset({"A", "B"}),
            "the app's current guard model, as a control",
        ),
        ModelSpec(
            "opendecision",
            "evals.decision_bench.clients.opendecision:OpenDecisionClassifier",
            {"model_id": "Tokz-labs/OpenDecision-Small"},
            frozenset({"A", "B"}),
        ),
        ModelSpec(
            "vela",
            "evals.decision_bench.clients.vela:VelaClassifier",
            {"model_id": "vllm-sr/Vela-2.0-0.3B", "revision": "d6f03aa9baca4f9017fa8f8e9c2764d3bed3f409"},
            frozenset({"A", "B"}),
        ),
        *(
            ModelSpec(
                f"{key}-ft",
                "evals.decision_bench.clients.gliner:GlinerClassifier",
                {"model_id": model_id, "adapter": str(FINETUNE_DIR / key / "adapter")},
                frozenset({"A", "B"}),
                "Phase 3: LoRA adapter from finetune.py",
            )
            for key, model_id in FINETUNABLE.items()
        ),
        ModelSpec(
            "vela-ft",
            "evals.decision_bench.clients.vela:VelaClassifier",
            {
                "model_id": "vllm-sr/Vela-2.0-0.3B",
                "revision": "d6f03aa9baca4f9017fa8f8e9c2764d3bed3f409",
                "adapter": str(FINETUNE_DIR / "vela"),
            },
            frozenset({"A", "B"}),
            "Phase 3: our LoRA recipe for Vela (finetune_vela.py); no official one exists",
        ),
        ModelSpec(
            "opendecision-ft",
            "evals.decision_bench.clients.opendecision:OpenDecisionClassifier",
            {"model_id": str(FINETUNE_DIR / "opendecision" / "model")},
            frozenset({"A", "B"}),
            "Phase 3: the package's own trainer and released recipe (finetune_opendecision.py)",
        ),
        ModelSpec(
            "deberta",
            "evals.decision_bench.clients.deberta:DebertaClassifier",
            {"run_dir": str(FINETUNE_DIR / "deberta")},
            frozenset({"A", "B"}),
            "Phase 3 control: DeBERTa-v3-small with a classifier head per label set, from finetune.py",
        ),
        ModelSpec(
            "openmed",
            "evals.decision_bench.clients.openmed:OpenMedSpans",
            {"model_id": "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"},
            frozenset({"C"}),
            "the plan's primary PHI model",
        ),
        ModelSpec(
            "regex+openmed",
            "evals.decision_bench.clients.openmed:RegexThenOpenMed",
            {"model_id": "OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1"},
            frozenset({"C"}),
            "the plan's PHI pipeline: regex for structured IDs, then the token classifier",
        ),
        ModelSpec(
            "gliner-base-spans",
            "evals.decision_bench.clients.gliner:GlinerSpans",
            {"model_id": "fastino/gliner2.5-base-v1"},
            frozenset({"C"}),
            "comparator: zero-shot entity extraction with the HIPAA label descriptions",
        ),
        ModelSpec(
            "vela-spans",
            "evals.decision_bench.clients.vela:VelaSpans",
            {"model_id": "vllm-sr/Vela-2.0-0.3B", "revision": "d6f03aa9baca4f9017fa8f8e9c2764d3bed3f409"},
            frozenset({"C"}),
            "comparator: Vela's 17 trained PII types with its shipped thresholds",
        ),
        ModelSpec(
            "gliguard-spans",
            "evals.decision_bench.clients.gliner:GlinerSpans",
            {"model_id": "fastino/gliguard-LLMGuardrails-300M"},
            frozenset({"C"}),
            "control: the app's current guard model",
        ),
    ]
}


def load_client(key: str) -> Any:
    """Build the client for a MODELS key; this is where the model library is imported."""
    if key not in MODELS:
        raise ValueError(f"unknown model {key!r}; known: {sorted(MODELS)}")
    spec = MODELS[key]
    module_name, _, class_name = spec.factory.partition(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(name=key, **spec.kwargs)
