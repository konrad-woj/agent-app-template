"""Dataset and config models for the memory bench.

Validated at load time (extra="forbid"), like the other eval datasets, so a
typo in a hand-written timeline fails before any LLM call.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

type Label = Literal["habit", "explicit", "phase", "one_off", "change_old", "change_new", "ambiguous"]

DATASETS_DIR = Path(__file__).parent.parent / "datasets"


class Preference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: Label
    check: str  # what the judge looks for in the answer
    rule: str | None = None  # optional deterministic check, see checks.py; None → LLM judge


class SessionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session: str
    at: datetime
    messages: list[str] = Field(min_length=1)


class ProbeEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    probe: str
    at: datetime
    query: str
    expect: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)


class User(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    persona: str = ""
    preferences: list[Preference]
    timeline: list[SessionEvent | ProbeEvent]

    @model_validator(mode="after")
    def probes_name_known_preferences(self) -> User:
        known = {p.id for p in self.preferences}
        if len(known) != len(self.preferences):
            raise ValueError(f"{self.id}: duplicate preference ids")
        for ev in self.timeline:
            if isinstance(ev, ProbeEvent):
                unknown = (set(ev.expect) | set(ev.avoid)) - known
                if unknown:
                    raise ValueError(f"{self.id}/{ev.probe}: unknown preference ids {sorted(unknown)}")
                if set(ev.expect) & set(ev.avoid):
                    raise ValueError(f"{self.id}/{ev.probe}: a preference is both expected and avoided")
        return self

    def events(self) -> list[SessionEvent | ProbeEvent]:
        """Timeline in time order (the YAML may list events out of order)."""
        return sorted(self.timeline, key=lambda e: e.at)

    def preference(self, pref_id: str) -> Preference:
        return next(p for p in self.preferences if p.id == pref_id)


class MemoryDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    users: list[User] = Field(min_length=1)


class MemoryBenchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["memory_bench"] = "memory_bench"
    dataset: str = "memory/longitudinal.yaml"  # relative to evals/datasets/
    backends: list[str] = Field(min_length=1)
    deployment: str | None = None  # LiteLLM id for the writer and memory extraction; None → AGENT_LLM_MODEL
    judge_deployment: str | None = None  # LiteLLM id for the judge; None → deployment
    runs: int = Field(default=1, ge=1)
    users: list[str] | None = None  # subset of user ids; None → all
    # Frozen split: the run refuses to start if the dataset file's SHA-256 differs, so a
    # held-out test set can't be edited after results were seen. None → no check.
    dataset_sha256: str | None = None

    @model_validator(mode="after")
    def known_backends_and_dataset(self) -> MemoryBenchConfig:
        from app.memory.factory import BACKENDS

        unknown = [b for b in self.backends if b not in BACKENDS]
        if unknown:
            raise ValueError(f"unknown backends {unknown}; choose from {BACKENDS}")
        if self.dataset_sha256 is not None:
            actual = dataset_sha256(self.dataset)
            if actual != self.dataset_sha256:
                raise ValueError(
                    f"{self.dataset} changed since it was frozen (sha256 {actual}, config pins "
                    f"{self.dataset_sha256}); a held-out split must not be edited"
                )
        ds = load_dataset(self.dataset)
        if self.users:
            missing = set(self.users) - {u.id for u in ds.users}
            if missing:
                raise ValueError(f"users not in dataset: {sorted(missing)}")
        return self


def dataset_sha256(rel_path: str) -> str:
    return hashlib.sha256((DATASETS_DIR / rel_path).read_bytes()).hexdigest()


def load_dataset(rel_path: str) -> MemoryDataset:
    data = yaml.safe_load((DATASETS_DIR / rel_path).read_text())
    return MemoryDataset.model_validate(data)
