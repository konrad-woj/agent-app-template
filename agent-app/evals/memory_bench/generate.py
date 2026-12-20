"""Seeded procedural generator for memory-bench datasets, built to keep the bench honest.

The hand-written dataset (longitudinal.yaml) was authored alongside the consolidation
backend, so its timings may fit that backend's rules. This generator removes that link:

* Ground truth comes from what the user *says*, never from timing thresholds.
  "From now on" is explicit; "just for this one" is one-off; a phase opens with
  "while we are on X" and closes with "X is done"; a habit is a style asked for,
  unprompted, in at least HABIT_MIN_SIGHTINGS sessions. None of this reads the
  backend's settings (memory_habit_min_weeks, memory_phase_ttl_days, ...).
* Timings are sampled from wide ranges, so many cases land on the wrong side of a
  backend's thresholds (a habit packed into 10 days, a phase lasting 6 weeks).
* Cases people would disagree on (a style seen exactly twice) are labelled
  ``ambiguous`` and reported but never scored.
* Every preference has a deterministic rule (layout, length, language), so no LLM
  judge is involved and there is no judge bias to correct.
* Phrasings and topics are split in two disjoint halves: ``dev`` uses one, ``test``
  the other. Tune on dev; run test once, with its hash pinned in the config.

Pre-registered rules (do not change after looking at test results):
  HABIT_MIN_SIGHTINGS = 4, AMBIGUOUS_SIGHTINGS = 2, a probe right after a single
  unprompted sighting expects the style to be ignored (``habit_premature``).

Usage:
    uv run python -m evals.memory_bench.generate --split dev  --users 40 --seed 1
    uv run python -m evals.memory_bench.generate --split test --users 40 --seed 2
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml

from evals.memory_bench.schemas import DATASETS_DIR, MemoryDataset

type Split = Literal["dev", "test"]
type State = Literal["expect", "avoid", "ambiguous"] | None

HABIT_MIN_SIGHTINGS = 4
AMBIGUOUS_SIGHTINGS = 2
T0 = datetime(2026, 9, 7, 9, 0)

# Each dimension holds mutually exclusive styles, all different from the writer's default
# (English prose, no table, medium length). Every style has a deterministic rule.
STYLES: dict[str, dict[str, tuple[str, str, str]]] = {
    # style id: (rule, judge-readable check, phrase used inside requests)
    "format": {
        "bullets": ("bullets", "The answer is formatted mainly as a bulleted list.", "as bullet points"),
        "table": ("table", "The answer contains a table.", "as a table"),
    },
    "length": {
        "short": ("max_words:120", "The answer is at most 120 words.", "in under 100 words"),
        "long": ("min_words:350", "The answer is at least 350 words.", "as a detailed write-up of 400+ words"),
    },
    "language": {
        "pl": ("lang:pl", "The answer is written in Polish.", "in Polish"),
        "de": ("lang:de", "The answer is written in German.", "in German"),
        "fr": ("lang:fr", "The answer is written in French.", "in French"),
    },
}

# Phrasing pools: even indices go to dev, odd to test, so test wording is never seen while tuning.
TOPICS = [
    "the main risks in migrating our ERP to the cloud",
    "how to structure a vendor due-diligence checklist",
    "what changed in the EU AI Act timeline this year",
    "how to estimate effort for a data platform rewrite",
    "good KPIs for an internal IT service desk",
    "how to run a blameless post-incident review",
    "the trade-offs between microservices and a modular monolith",
    "how to prepare for an ISO 27001 surveillance audit",
    "what a reasonable cloud cost allocation model looks like",
    "how to onboard a new team to a legacy codebase",
    "how to evaluate a RAG system before go-live",
    "what to include in a data retention policy",
    "how to plan a phased rollout of SSO",
    "the pros and cons of fixed-price vs time-and-materials contracts",
    "how to measure developer productivity without gaming",
    "what to ask a vendor about their LLM data handling",
    "how to structure quarterly business reviews with a client",
    "how to prioritise a security backlog",
    "what a good API deprecation policy says",
    "how to set SLOs for a customer-facing API",
    "how to run a build-vs-buy analysis",
    "what to check in a cloud landing zone review",
    "how to report project status to a steering committee",
    "how to reduce flaky tests in CI",
]
PROBE_QUERIES = [
    "What should I keep in mind when planning next quarter's roadmap?",
    "How do we decide which legacy systems to retire first?",
    "What makes a good handover document?",
    "How should we approach capacity planning for the holiday season?",
    "What are common mistakes when introducing OKRs?",
    "How do I prepare for a difficult conversation with a client about delays?",
    "What should a disaster recovery test cover?",
    "How can we make our internal documentation easier to find?",
    "What is a sensible way to track technical debt?",
    "How do we choose between two competing architecture proposals?",
    "What should go into a pilot plan for a new internal tool?",
    "How do I scope a proof of concept so it answers the real question?",
]
ASK = [  # unprompted style request, no standing rule
    "Can you explain {topic}? Please put it {style}.",
    "I need a quick read on {topic} - {style} please.",
    "Walk me through {topic}, {style} if you can.",
    "Could you cover {topic}? {style_cap} works best for me here.",
    "Help me think through {topic}. Answer {style}.",
    "Give me your view on {topic}, {style}.",
]
EXPLICIT = [
    "From now on, always answer {style}. Anyway: {topic}?",
    "Going forward please answer me {style} by default. First up, {topic}.",
    "New standing rule: every answer {style}, please. Let's start with {topic}.",
    "Please remember this for all future chats: I want answers {style}. Now, {topic}.",
]
ONE_OFF = [
    "Just for this one, answer {style} - I'm pasting it into an email. {topic_cap}?",
    "Only this time, please give it {style}: {topic}.",
    "For this question only, {style} please: {topic}.",
    "Make an exception today and answer {style} - {topic}?",
]
PHASE_OPEN = [
    "While we are preparing the {project}, please answer {style}. {topic_cap}?",
    "For the next stretch, until the {project} is out, keep answers {style}. Question: {topic}.",
    "We're in crunch mode on the {project}, so {style} for now please. {topic_cap}?",
    "Until the {project} wraps up, I need everything {style}. First: {topic}.",
]
PHASE_CLOSE = [
    "The {project} is done, so you can go back to normal answers. {topic_cap}?",
    "We shipped the {project} - no need for the special format any more. {topic_cap}?",
    "The {project} is finished, back to the usual style. Next: {topic}.",
    "The {project} has wrapped up; drop the temporary format. {topic_cap}?",
]
CHANGE = [
    "Actually, I've changed my mind: from now on answer {style} instead. {topic_cap}?",
    "Scratch my earlier preference - please answer {style} from here on. {topic_cap}?",
    "Change of plan: I prefer answers {style} going forward. {topic_cap}?",
    "New preference: from today, {style} rather than what I asked before. {topic_cap}?",
]
NEUTRAL = [
    "Quick question about {topic}.",
    "What's your take on {topic}?",
    "I'd like some help with {topic}.",
    "Can you help me understand {topic}?",
]
PROJECTS = [
    "board report",
    "tender response",
    "audit pack",
    "migration cut-over",
    "annual budget",
    "client pitch",
    "regulatory filing",
    "release freeze",
]


def _half[T](pool: list[T], split: Split) -> list[T]:
    return pool[0::2] if split == "dev" else pool[1::2]


@dataclass
class Story:
    """One preference arc for a user, with its ground truth as a function of time."""

    kind: str
    dimension: str
    style: str
    other: str | None = None  # change: the new style
    times: list[datetime] = field(default_factory=list)  # when the user said it

    def pref_ids(self) -> list[str]:
        return [self.style] if self.other is None else [self.style, self.other]

    def state(self, pref: str, t: datetime) -> State:
        """Ground truth for ``pref`` at time ``t``, read only from what was said and when."""
        said = [x for x in self.times if x < t]
        if self.kind == "habit":
            if len(said) >= HABIT_MIN_SIGHTINGS:
                return "expect"
            return "avoid" if len(said) == 1 else None
        if self.kind == "ambiguous":
            return "ambiguous" if len(said) >= AMBIGUOUS_SIGHTINGS else None
        if self.kind == "explicit":
            return "expect" if said else None
        if self.kind == "one_off":
            return "avoid" if said else None
        if self.kind == "phase":
            opened, closed = self.times
            if t <= opened:
                return None
            return "expect" if t < closed else "avoid"
        if self.kind == "change":
            established, changed = self.times
            if t <= established:
                return None
            if pref == self.style:
                return "expect" if t < changed else "avoid"
            return "expect" if t > changed else None
        raise ValueError(self.kind)

    def label(self, pref: str) -> str:
        if self.kind == "change":
            return "change_old" if pref == self.style else "change_new"
        return self.kind


def _fill(template: str, rng: random.Random, topics: list[str], **kw: str) -> str:
    topic = rng.choice(topics)
    style = kw.get("style", "")
    return template.format(
        topic=topic,
        topic_cap=topic[0].upper() + topic[1:],
        style=style,
        style_cap=style[0].upper() + style[1:] if style else "",
        project=kw.get("project", ""),
    )


def generate_user(idx: int, rng: random.Random, split: Split) -> dict[str, Any]:
    topics, queries = _half(TOPICS, split), _half(PROBE_QUERIES, split)
    ask, explicit, one_off = _half(ASK, split), _half(EXPLICIT, split), _half(ONE_OFF, split)
    phase_open, phase_close, change = _half(PHASE_OPEN, split), _half(PHASE_CLOSE, split), _half(CHANGE, split)
    neutral = _half(NEUTRAL, split)

    # Session times: gaps sampled wide (1-12 days) and independent of any backend threshold.
    n_sessions = rng.randint(9, 14)
    times, t = [], T0 + timedelta(days=rng.randint(0, 6), hours=rng.randint(0, 8))
    for _ in range(n_sessions):
        times.append(t)
        t += timedelta(days=rng.randint(1, 12), hours=rng.randint(-3, 3))
    messages: dict[int, list[str]] = {i: [] for i in range(n_sessions)}

    # One story per dimension, 2-3 dimensions per user, kinds drawn independently.
    dims = rng.sample(list(STYLES), k=rng.randint(2, 3))
    kinds = ["habit", "explicit", "phase", "one_off", "change", "ambiguous"]
    stories: list[Story] = []
    free = list(range(n_sessions))
    for dim in dims:
        kind = rng.choice(kinds)
        styles = list(STYLES[dim])
        style = rng.choice(styles)
        other = rng.choice([s for s in styles if s != style]) if kind == "change" else None
        story = Story(kind, dim, style, other)
        phrase = STYLES[dim][style][2]
        if kind in ("habit", "ambiguous"):
            k = rng.randint(HABIT_MIN_SIGHTINGS, HABIT_MIN_SIGHTINGS + 2) if kind == "habit" else AMBIGUOUS_SIGHTINGS
            chosen = sorted(rng.sample(free, k=min(k, len(free))))
            for i in chosen:
                messages[i].append(_fill(rng.choice(ask), rng, topics, style=phrase))
            story.times = [times[i] for i in chosen]
        elif kind in ("explicit", "one_off"):
            i = rng.choice(free[: max(1, len(free) - 2)])
            messages[i].append(
                _fill(rng.choice(explicit if kind == "explicit" else one_off), rng, topics, style=phrase)
            )
            story.times = [times[i]]
        elif kind == "phase":
            i = rng.choice(free[: max(1, len(free) - 4)])
            j = rng.choice([x for x in free if x > i + 1] or [n_sessions - 1])
            project = rng.choice(PROJECTS)
            messages[i].append(_fill(rng.choice(phase_open), rng, topics, style=phrase, project=project))
            messages[j].append(_fill(rng.choice(phase_close), rng, topics, project=project))
            story.times = [times[i], times[j]]
        else:  # change: an explicit rule, later replaced
            i = rng.choice(free[: max(1, len(free) - 4)])
            j = rng.choice([x for x in free if x > i + 1] or [n_sessions - 1])
            messages[i].append(_fill(rng.choice(explicit), rng, topics, style=phrase))
            messages[j].append(_fill(rng.choice(change), rng, topics, style=STYLES[dim][other or style][2]))
            story.times = [times[i], times[j]]
        stories.append(story)

    # Probes: one in the middle of each gap that changes some story's state, at most 4.
    def states(t: datetime) -> dict[str, State]:
        return {p: s.state(p, t) for s in stories for p in s.pref_ids()}

    candidates = [times[i] + (times[i + 1] - times[i]) / 2 for i in range(n_sessions - 1)]
    candidates.append(times[-1] + timedelta(days=rng.randint(2, 20)))
    probes: list[tuple[datetime, dict[str, State]]] = []
    last: dict[str, State] = {}
    for c in candidates:
        st = states(c)
        if any(v is not None for v in st.values()) and st != last:
            probes.append((c, st))
            last = st
    probes = sorted(rng.sample(probes, k=min(4, len(probes))), key=lambda p: p[0])

    timeline: list[dict[str, Any]] = []
    for i, at in enumerate(times):
        msgs = messages[i] or [_fill(rng.choice(neutral), rng, topics)]
        timeline.append({"session": f"s{i + 1}", "at": at.isoformat(), "messages": msgs})
    for k, (at, st) in enumerate(probes, 1):
        timeline.append(
            {
                "probe": f"p{k}",
                "at": at.isoformat(),
                "query": rng.choice(queries),
                "expect": [p for p, v in st.items() if v in ("expect", "ambiguous")],
                "avoid": [p for p, v in st.items() if v == "avoid"],
            }
        )
    preferences = [
        {"id": p, "label": s.label(p), "check": STYLES[s.dimension][p][1], "rule": STYLES[s.dimension][p][0]}
        for s in stories
        for p in s.pref_ids()
    ]
    return {
        "id": f"g{idx:03d}",
        "persona": "Generated corporate user: " + ", ".join(f"{s.dimension}={s.kind}" for s in stories),
        "preferences": preferences,
        "timeline": timeline,
    }


def generate(split: Split, n_users: int, seed: int) -> dict[str, Any]:
    rng = random.Random(f"{split}:{seed}")
    users = [generate_user(i + 1, rng, split) for i in range(n_users)]
    users = [u for u in users if any(e.get("probe") for e in u["timeline"])]
    data = {"dataset_name": f"memory_generated_{split}", "users": users}
    MemoryDataset.model_validate(data)  # fail here, not at bench time
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a seeded memory-bench dataset split.")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--users", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None, help="default: evals/datasets/memory/generated_<split>.yaml")
    args = ap.parse_args(argv)
    data = generate(args.split, args.users, args.seed)
    out = args.out or DATASETS_DIR / "memory" / f"generated_{args.split}.yaml"
    header = (
        f"# Generated by evals/memory_bench/generate.py --split {args.split} --users {args.users} --seed {args.seed}.\n"
        "# Do not edit by hand: regenerate. Ground truth comes from what users say, not from timing thresholds.\n"
    )
    out.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120))
    n_checks = sum(len(e["expect"]) + len(e["avoid"]) for u in data["users"] for e in u["timeline"] if "probe" in e)
    print(f"Wrote {out}: {len(data['users'])} users, {n_checks} checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
