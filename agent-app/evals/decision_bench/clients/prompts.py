"""One framing of each question for every model, built from the label set.

The label set already holds what a model needs: the question, the input names and a description
per label. Every client reads it through these helpers, so no model gets a better-worded prompt
than another, and a label-set change (a new version) reaches all of them at once.
"""

from __future__ import annotations

import re

from evals.decision_bench.schemas import LabelSet

ROUTING_QUESTION = "Which label fits this message from a user of a healthcare research assistant?"


def question(label_set: LabelSet) -> str:
    return label_set.question or ROUTING_QUESTION


def plain(text: str) -> str:
    """One line, with "(...)" asides rewritten as ", ...," (gliner2 reserves parentheses in prompts)."""
    text = " ".join(text.split())
    text = re.sub(r"\s*\(\s*", ", ", text)
    text = re.sub(r"\s*\)\s*", ", ", text)
    text = re.sub(r",\s*([,.;:])", r"\1", text)
    return text.strip(" ,")


def label_descriptions(label_set: LabelSet) -> dict[str, str]:
    """{label id: description}, in the label set's order (lowest first for ordinal scales).

    Every model reads the same plain-text descriptions.
    """
    return {label.id: plain(label.description) for label in label_set.labels}


def input_text(label_set: LabelSet, context: str | None, text: str) -> str:
    """The text a single-input model reads: the item itself, or both inputs with their names."""
    if label_set.inputs is None or context is None:
        return text
    return f"{label_set.inputs.context.capitalize()}: {context}\n\n{label_set.inputs.text.capitalize()}: {text}"
