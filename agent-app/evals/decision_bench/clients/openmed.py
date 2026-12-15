"""OpenMed-PII-SuperClinical token classifier (Track C primary), alone and behind the regex layer.

The transformers token-classification pipeline with `aggregation_strategy="simple"` gives one
span per entity with a score. Spans below SPAN_THRESHOLD are dropped (the same floor as every
span client), types are mapped onto phi_hipaa@1, and adjacent pieces of one value are merged.

`RegexThenOpenMed` is the plan's pipeline: the regex layer's structured-ID spans first, then the
model's spans wherever they don't overlap a regex span.
"""

from __future__ import annotations

from typing import Any

from evals.decision_bench.baselines import RegexPhiDetector
from evals.decision_bench.clients import ScoredSpan
from evals.decision_bench.clients.gliner import SPAN_THRESHOLD
from evals.decision_bench.clients.phi_map import OPENMED, map_span, merge_adjacent


class OpenMedSpans:
    supports_batch = True

    def __init__(self, name: str, model_id: str) -> None:
        from transformers import pipeline  # bake-off environment only

        self.name = name
        self.model_id = model_id
        self.pipe = pipeline("token-classification", model=model_id, aggregation_strategy="simple", device="cpu")

    @staticmethod
    def _spans(text: str, raw: list[dict[str, Any]]) -> list[ScoredSpan]:
        mapped = [
            map_span(text, int(e["start"]), int(e["end"]), str(e["entity_group"]), float(e["score"]), OPENMED)
            for e in raw
            if float(e["score"]) >= SPAN_THRESHOLD
        ]
        return merge_adjacent(text, [s for s in mapped if s is not None])

    def predict(self, text: str) -> list[ScoredSpan]:
        return self._spans(text, self.pipe(text))

    def predict_batch(self, texts: list[str]) -> list[list[ScoredSpan]]:
        return [self._spans(t, r) for t, r in zip(texts, self.pipe(texts, batch_size=len(texts)), strict=True)]


class RegexThenOpenMed(OpenMedSpans):
    def __init__(self, name: str, model_id: str) -> None:
        super().__init__(name, model_id)
        self.regex = RegexPhiDetector()

    def _combine(self, text: str, model_spans: list[ScoredSpan]) -> list[ScoredSpan]:
        regex_spans = [ScoredSpan(s.start, s.end, s.label, 1.0) for s in self.regex.predict(text)]
        extra = [m for m in model_spans if not any(m.start < r.end and r.start < m.end for r in regex_spans)]
        return sorted(regex_spans + extra, key=lambda s: s.start)

    def predict(self, text: str) -> list[ScoredSpan]:
        return self._combine(text, super().predict(text))

    def predict_batch(self, texts: list[str]) -> list[list[ScoredSpan]]:
        return [self._combine(t, spans) for t, spans in zip(texts, super().predict_batch(texts), strict=True)]
