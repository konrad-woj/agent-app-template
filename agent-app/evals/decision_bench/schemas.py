"""Label sets and datasets for the decision-model bake-off — Phase 1 of PLAN-decision-models.md.

A label set is a versioned artifact (`label_sets/<name>.v<version>.yaml`); a dataset names the
label set it was labelled against (`label_set: routing_scope@1`), so changing label wording means
a new version, not a silent edit.

Three dataset kinds:

- Track A routing: one `text` and one `label` per item.
- Track B evals: a `context` and a `text` per item (evidence and claim, question and answer,
  reference key points and answer) and one `label`. The label set says what the two inputs are.
- Track C PHI: one `marked` string per item. PHI spans are written inline as `[[label:text]]` and
  clinically important non-PHI text as `{{kind:text}}`; the loader strips the markup and computes
  character offsets, so offsets can't drift from the text when an item is edited by hand.

Every dataset is validated at load time (labels exist in the label set, ids are unique, spans
don't overlap) and errors name the file and item, like evals/run_experiment.py does for
experiment datasets.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

BENCH_DIR = Path(__file__).parent
LABEL_SETS_DIR = BENCH_DIR / "label_sets"
DATASETS_DIR = BENCH_DIR / "datasets"

Source = Literal["gold", "template", "paraphrase", "teacher"]
ReviewStatus = Literal["draft", "reviewed"]

# [[label:text]] marks a PHI span; {{kind:text}} marks protected (clinically important) non-PHI text.
_MARK_RE = re.compile(r"\[\[([a-z0-9_+]+):(.+?)\]\]|\{\{([a-z0-9_+]+):(.+?)\}\}")


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str


class PairInputs(BaseModel):
    """What the two inputs of a `pair_label` item are, in words a prompt can use."""

    model_config = ConfigDict(extra="forbid")

    context: str
    text: str


class LabelSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    version: int
    track: Literal["A", "B", "C"]
    task: Literal["single_label", "pair_label", "spans"]
    question: str = ""  # the question a decision model answers, for pair_label sets
    inputs: PairInputs | None = None  # required for pair_label
    labels: list[Label] = Field(min_length=2)
    ordinal: bool = False  # labels are an ordered scale, listed lowest first
    # label -> the coarser verdict the app acts on (e.g. contradicted -> unsupported); empty if none
    collapse: dict[str, str] = {}
    protected_kinds: list[Label] = []

    @model_validator(mode="after")
    def _consistent(self) -> LabelSet:
        for group in (self.labels, self.protected_kinds):
            ids = [label.id for label in group]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate label ids in {self.key}: {ids}")
        if (self.task == "pair_label") != (self.inputs is not None):
            raise ValueError(f"{self.key}: `inputs` is required for pair_label sets and only for them")
        if self.collapse and set(self.collapse) != set(self.label_ids):
            raise ValueError(f"{self.key}: `collapse` must map every label exactly once")
        return self

    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def label_ids(self) -> list[str]:
        return [label.id for label in self.labels]

    @property
    def protected_ids(self) -> list[str]:
        return [kind.id for kind in self.protected_kinds]


class Span(BaseModel):
    """A labelled character range [start, end) of an item's text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: int = Field(ge=0)
    end: int
    label: str

    @model_validator(mode="after")
    def _non_empty(self) -> Span:
        if self.end <= self.start:
            raise ValueError(f"span end {self.end} must be after start {self.start}")
        return self


class RoutingItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str = Field(min_length=1)
    label: str
    source: Source
    review_status: ReviewStatus
    tags: list[str] = []


class EvalItem(BaseModel):
    """Track B: a typed check over two inputs, e.g. is this claim (text) supported by this evidence (context)?"""

    model_config = ConfigDict(extra="forbid")

    id: str
    context: str = Field(min_length=1)
    text: str = Field(min_length=1)
    label: str
    source: Source
    review_status: ReviewStatus
    tags: list[str] = []


class PhiItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str = Field(min_length=1)
    spans: list[Span]
    protected: list[Span] = []
    source: Source
    review_status: ReviewStatus
    tags: list[str] = []

    @model_validator(mode="after")
    def _spans_fit_and_do_not_overlap(self) -> PhiItem:
        for group in (self.spans, self.protected):
            ordered = sorted(group, key=lambda s: s.start)
            for span in ordered:
                if span.end > len(self.text):
                    raise ValueError(f"span {span} runs past the end of the text")
            for left, right in itertools.pairwise(ordered):
                if right.start < left.end:
                    raise ValueError(f"spans overlap: {left} and {right}")
        return self

    @property
    def marked(self) -> str:
        return to_marked(self.text, self.spans, self.protected)


class RoutingDataset(BaseModel):
    label_set: LabelSet
    description: str = ""
    items: list[RoutingItem]


class EvalDataset(BaseModel):
    label_set: LabelSet
    description: str = ""
    items: list[EvalItem]


type Dataset = RoutingDataset | EvalDataset | PhiDataset


class PhiDataset(BaseModel):
    label_set: LabelSet
    description: str = ""
    items: list[PhiItem]


def parse_marked(marked: str) -> tuple[str, list[Span], list[Span]]:
    """Strip `[[label:text]]` and `{{kind:text}}` markup; return (text, phi_spans, protected_spans)."""
    text_parts: list[str] = []
    spans: list[Span] = []
    protected: list[Span] = []
    pos = 0  # position in `marked`
    length = 0  # length of the plain text built so far
    for match in _MARK_RE.finditer(marked):
        before = marked[pos : match.start()]
        text_parts.append(before)
        length += len(before)
        label, inner, target = (
            (match.group(1), match.group(2), spans)
            if match.group(1) is not None
            else (match.group(3), match.group(4), protected)
        )
        target.append(Span(start=length, end=length + len(inner), label=label))
        text_parts.append(inner)
        length += len(inner)
        pos = match.end()
    text_parts.append(marked[pos:])
    text = "".join(text_parts)
    for bracket in ("[[", "]]", "{{", "}}"):
        if bracket in text:
            raise ValueError(f"unbalanced or malformed markup {bracket!r} in: {marked!r}")
    return text, spans, protected


def to_marked(text: str, spans: list[Span], protected: list[Span] | None = None) -> str:
    """Inverse of parse_marked."""
    marks = [(s, "[[", "]]") for s in spans] + [(s, "{{", "}}") for s in protected or []]
    out: list[str] = []
    pos = 0
    for span, opener, closer in sorted(marks, key=lambda m: m[0].start):
        out.append(text[pos : span.start])
        out.append(f"{opener}{span.label}:{text[span.start : span.end]}{closer}")
        pos = span.end
    out.append(text[pos:])
    return "".join(out)


def label_set_path(ref: str) -> Path:
    name, _, version = ref.partition("@")
    if not name or not version.isdigit():
        raise ValueError(f"label set reference must look like 'name@1', got {ref!r}")
    return LABEL_SETS_DIR / f"{name}.v{version}.yaml"


def load_label_set(ref: str) -> LabelSet:
    """Load a label set by reference, e.g. `routing_scope@1`."""
    path = label_set_path(ref)
    if not path.is_file():
        raise ValueError(f"unknown label set {ref!r}: {path} does not exist")
    label_set = LabelSet.model_validate(yaml.safe_load(path.read_text()))
    if label_set.key != ref:
        raise ValueError(f"{path}: declares {label_set.key!r}, expected {ref!r}")
    return label_set


def load_dataset(path: Path) -> Dataset:
    """Load and validate a dataset file.

    File-level `source` and `review_status` are defaults that an item can override.

    Raises:
        ValueError: naming the file (and item, where relevant) for any schema or label error.
    """
    try:
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict) or "label_set" not in data:
            raise ValueError("a dataset needs a top-level `label_set:` and `items:`")
        label_set = load_label_set(data["label_set"])
    except (OSError, yaml.YAMLError, ValueError, ValidationError) as exc:
        raise ValueError(f"{path}: {exc}") from exc

    defaults = {k: data[k] for k in ("source", "review_status") if k in data}
    raw_items: list[dict[str, Any]] = data.get("items") or []
    if not raw_items:
        raise ValueError(f"{path}: no items")
    items: list[Any] = []
    seen: set[str] = set()
    for raw in raw_items:
        item_id = raw.get("id", "<no id>")
        try:
            if item_id in seen:
                raise ValueError("duplicate id")
            seen.add(item_id)
            fields = {**defaults, **raw}
            if label_set.task == "spans":
                items.append(_phi_item(fields, label_set))
            else:
                items.append(_labelled_item(fields, label_set))
        except (ValueError, ValidationError) as exc:
            raise ValueError(f"{path}: item {item_id}: {exc}") from exc

    description = data.get("description", "")
    if label_set.task == "spans":
        return PhiDataset(label_set=label_set, description=description, items=items)
    if label_set.task == "pair_label":
        return EvalDataset(label_set=label_set, description=description, items=items)
    return RoutingDataset(label_set=label_set, description=description, items=items)


def _labelled_item(fields: dict[str, Any], label_set: LabelSet) -> RoutingItem | EvalItem:
    if isinstance(fields.get("label"), int):  # ordinal scales are written as `label: 3`
        fields = {**fields, "label": str(fields["label"])}
    model = EvalItem if label_set.task == "pair_label" else RoutingItem
    item = model.model_validate(fields)
    if item.label not in label_set.label_ids:
        raise ValueError(f"label {item.label!r} is not in {label_set.key}: {label_set.label_ids}")
    return item


def _phi_item(fields: dict[str, Any], label_set: LabelSet) -> PhiItem:
    fields = dict(fields)
    if "marked" not in fields:
        raise ValueError("a PHI item needs `marked` text")
    text, spans, protected = parse_marked(fields.pop("marked"))
    item = PhiItem.model_validate({**fields, "text": text, "spans": spans, "protected": protected})
    for span in item.spans:
        if span.label not in label_set.label_ids:
            raise ValueError(f"PHI label {span.label!r} is not in {label_set.key}")
    for span in item.protected:
        if span.label not in label_set.protected_ids:
            raise ValueError(f"protected kind {span.label!r} is not in {label_set.key}")
    return item


def dump_dataset(
    path: Path,
    label_set: LabelSet,
    items: list[RoutingItem] | list[EvalItem] | list[PhiItem],
    description: str = "",
    header: str = "",
) -> None:
    """Write items as a dataset YAML that load_dataset reads back unchanged."""
    rows: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, PhiItem):
            row: dict[str, Any] = {"id": item.id, "marked": item.marked}
        elif isinstance(item, EvalItem):
            row = {"id": item.id, "context": item.context, "text": item.text, "label": item.label}
        else:
            row = {"id": item.id, "text": item.text, "label": item.label}
        row |= {"source": item.source, "review_status": item.review_status}
        if item.tags:
            row["tags"] = item.tags
        rows.append(row)
    body = yaml.safe_dump(
        {"label_set": label_set.key, "description": description, "items": rows},
        sort_keys=False,
        allow_unicode=True,
        width=120,
    )
    comment = "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(comment + body)
