"""Consolidation memory: tells habits from phases from one-offs.

Every user message goes through one LLM call that extracts *signals*
(dimension, value, scope; see app/prompts/en/memory/extract.system.md). The
signals are an append-only log. Everything after that is deterministic: at
recall time ``build_profile`` replays the log up to ``at`` and decides what
each signal currently means.

Rules (thresholds come from settings; defaults in brackets):

  explicit       The user stated it as a standing rule ("from now on…"). Becomes
                 the durable value for its dimension at once.
  habit          Seen in >= memory_habit_min_weeks distinct ISO weeks [3], or at
                 least twice >= memory_habit_min_span_days apart [21] so monthly
                 and quarterly cycles qualify. Becomes the durable value.
  phase          A temporary rule ("this week", "for this project"), or a value
                 seen in at least two sessions that isn't a habit yet. Active until
                 memory_phase_ttl_days [14] after it was last seen, and shown
                 above the durable value while active.
  session        Seen once without an explicit scope, or limited by the user to
                 this request ("today", "this one"): used for the rest of that
                 session only. This is the one-off case.

Topics (domain_focus) never become habits on repetition alone: a three-week
project is a phase. They become durable only when stated as standing.

For single-valued dimensions (format, language, length, …) a newly durable
value supersedes the old one, which keeps a ``valid_to`` date instead of being
deleted. Evidence for the other values is reset at that point, so an old habit
has to re-establish itself from scratch. Multi-valued dimensions (topics,
recurring tasks) never supersede each other.

The thresholds are the design's main assumption; the memory bench
(evals/memory_bench/) is what tests them.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from logger import get_logger
from pydantic import BaseModel, Field

from app.graph.nodes._llm_invoke import llm_invoke_with_retry, parse_structured
from app.memory.base import MemoryItem, MemoryRecall, Observation
from app.prompts.loader import load_system, render_human

logger = get_logger(__name__)

type Scope = Literal["none", "permanent", "temporary", "session"]

DIMENSIONS = (
    "language",
    "answer_format",
    "answer_structure",
    "answer_length",
    "tone",
    "citation_style",
    "audience",
    "role",
    "domain_focus",
    "recurring_task",
    "other",
)
MULTI_VALUED = frozenset({"answer_structure", "domain_focus", "recurring_task", "other"})
# What someone is working on is a phase by nature: a three-week project is not a habit.
# A topic only becomes durable when the user states it as standing ("I cover our Nordic market").
NEVER_HABIT = frozenset({"domain_focus"})


class Signal(BaseModel):
    dimension: str
    value: str
    scope: Scope = "none"
    evidence: str = ""


class _Extraction(BaseModel):
    signals: list[Signal] = Field(default_factory=list)


@dataclass(frozen=True)
class Sighting:
    dimension: str
    value: str
    scope: Scope
    at: datetime
    session_id: str


@dataclass(frozen=True)
class ProfileParams:
    habit_min_weeks: int = 3
    habit_min_span_days: int = 21
    phase_ttl_days: int = 14


@dataclass
class _Evidence:
    sightings: list[Sighting] = field(default_factory=list)

    def add(self, s: Sighting) -> None:
        self.sightings.append(s)

    def is_habit(self, p: ProfileParams) -> bool:
        if not self.sightings:
            return False
        weeks = {s.at.isocalendar()[:2] for s in self.sightings}
        span = self.sightings[-1].at - self.sightings[0].at
        return len(weeks) >= p.habit_min_weeks or (
            len(self.sightings) >= 2 and span >= timedelta(days=p.habit_min_span_days)
        )


def _fmt(d: datetime) -> str:
    return d.date().isoformat()


def _label(dimension: str) -> str:
    return dimension.replace("_", " ")


def build_profile(
    sightings: list[Sighting], now: datetime, session_id: str | None, params: ProfileParams
) -> list[MemoryItem]:
    """Replay sightings up to ``now`` and return what is currently true, most binding first.

    Pure function: no I/O, no LLM. Order of the result: explicit/habit (durable),
    then active phases, then this session's one-offs; superseded values are not
    returned (they are history, not guidance).
    """
    by_dim: dict[str, list[Sighting]] = defaultdict(list)
    for s in sorted(sightings, key=lambda s: s.at):
        if s.at <= now:
            by_dim[s.dimension].append(s)

    durable: list[MemoryItem] = []
    phases: list[MemoryItem] = []
    session: list[MemoryItem] = []
    ttl = timedelta(days=params.phase_ttl_days)

    for dim, dim_sightings in by_dim.items():
        multi = dim in MULTI_VALUED
        evidence: dict[str, _Evidence] = defaultdict(_Evidence)
        durable_values: dict[str, tuple[str, datetime]] = {}  # value -> (how, since)

        for s in dim_sightings:
            evidence[s.value].add(s)
            becomes_durable: str | None = None
            if s.value not in durable_values:
                if s.scope == "permanent":
                    becomes_durable = "explicit"
                elif s.scope == "none" and dim not in NEVER_HABIT and evidence[s.value].is_habit(params):
                    becomes_durable = "habit"
            if becomes_durable:
                if not multi:
                    # Supersede: one durable value per single-valued dimension, and the
                    # losers start collecting evidence from scratch.
                    durable_values.clear()
                    for other in list(evidence):
                        if other != s.value:
                            evidence[other] = _Evidence()
                durable_values[s.value] = (becomes_durable, s.at)

        for value, (how, since) in durable_values.items():
            seen = evidence[value].sightings
            text = (
                f"{_label(dim)}: {value} (stated as a standing preference on {_fmt(since)})"
                if how == "explicit"
                else f"{_label(dim)}: {value} (habit; seen in {len({x.at.isocalendar()[:2] for x in seen})} "
                f"different weeks, last {_fmt(seen[-1].at)})"
            )
            durable.append(MemoryItem(text=text, kind=how, valid_from=since))

        for value, ev in evidence.items():
            if value in durable_values or not ev.sightings:
                continue
            last = ev.sightings[-1]
            temporary = any(x.scope == "temporary" for x in ev.sightings)
            active = now - last.at <= ttl
            repeated = len({x.session_id for x in ev.sightings if x.scope != "session"}) >= 2
            if active and (temporary or repeated):
                until = last.at + ttl
                text = (
                    f"{_label(dim)}: {value} (current phase since {_fmt(ev.sightings[0].at)}, "
                    f"expected to end around {_fmt(until)}; takes precedence over the habit while active)"
                )
                phases.append(MemoryItem(text=text, kind="phase", valid_from=ev.sightings[0].at, valid_to=until))
            elif session_id is not None and last.session_id == session_id:
                session.append(
                    MemoryItem(
                        text=f"{_label(dim)}: {value} (this conversation only)", kind="session", valid_from=last.at
                    )
                )

    return durable + phases + session


def signals_namespace(user_id: str) -> tuple[str, ...]:
    return ("memory", "signals", user_id)


class ConsolidationMemory:
    name = "consolidation"

    def __init__(self, store: BaseStore, llm: BaseChatModel, *, params: ProfileParams, max_chars: int) -> None:
        self.store = store
        self.llm = llm
        self.params = params
        self.max_chars = max_chars
        self._system = load_system("memory", "extract")

    async def _sightings(self, user_id: str) -> list[Sighting]:
        out: list[Sighting] = []
        offset = 0
        while page := await self.store.asearch(signals_namespace(user_id), limit=500, offset=offset):
            for it in page:
                v = it.value
                out.append(
                    Sighting(v["dimension"], v["value"], v["scope"], datetime.fromisoformat(v["at"]), v["session_id"])
                )
            offset += len(page)
        return out

    async def extract(self, obs: Observation, known: list[Sighting]) -> list[Signal]:
        known_values: dict[str, set[str]] = defaultdict(set)
        for s in known:
            known_values[s.dimension].add(s.value)
        known_text = json.dumps({k: sorted(v) for k, v in sorted(known_values.items())}) if known_values else "none yet"
        human = render_human("memory", "extract", known_values=known_text, date=_fmt(obs.at), message=obs.text)
        response = await llm_invoke_with_retry(
            self.llm, [SystemMessage(content=self._system), HumanMessage(content=human)], {}
        )
        parsed = parse_structured(str(response.content), _Extraction)
        if parsed is None:
            logger.warning("memory.consolidation.parse_failed", user_id=obs.user_id)
            return []
        return [
            Signal(
                dimension=s.dimension if s.dimension in DIMENSIONS else "other",
                value=s.value.strip().lower()[:80],
                scope=s.scope,
                evidence=s.evidence[:200],
            )
            for s in parsed.signals
            if s.value.strip()
        ]

    async def observe(self, obs: Observation) -> None:
        if obs.role != "user":
            return
        signals = await self.extract(obs, await self._sightings(obs.user_id))
        for sig in signals:
            await self.store.aput(
                signals_namespace(obs.user_id),
                uuid.uuid4().hex,
                {**sig.model_dump(), "at": obs.at.isoformat(), "session_id": obs.session_id},
                index=False,
            )
        logger.info("memory.consolidation.observed", user_id=obs.user_id, signal_count=len(signals))

    async def end_session(self, user_id: str, session_id: str, at: datetime) -> None:
        return None

    async def recall(self, user_id: str, query: str, at: datetime, session_id: str | None = None) -> MemoryRecall:
        items = build_profile(await self._sightings(user_id), at, session_id, self.params)
        return MemoryRecall.from_items(items, self.max_chars, header="What we know about this user's preferences:")

    async def reset(self, user_id: str) -> None:
        ns = signals_namespace(user_id)
        while items := await self.store.asearch(ns, limit=500):
            for it in items:
                await self.store.adelete(ns, it.key)

    async def aclose(self) -> None:
        return None
