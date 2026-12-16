"""Teacher-LLM training data for Tracks A and B — Phase 3 of PLAN-decision-models.md.

The gold sets are for validation, calibration and reporting only, so the fine-tuned models learn
from synthetic data. The Phase 1 templates are too uniform for that (rules score far higher on
them than on gold), so this asks a strong LLM inside the trust boundary (build_llm, so AGENT_LLM_*
settings apply: point it at a local model) to write new items.

Each call asks for a few items of ONE label, with a topic and a writing style drawn from fixed
lists, so the label is set by the request rather than guessed by the teacher. Every item is then:

- checked by the same LLM as a judge (LlmJudge, temperature 0) and dropped if the judge picks a
  different label (`--no-verify` skips this);
- dropped if the regex PHI detector finds a personal identifier in it (phone, email, record or ID
  numbers and the like; URLs and publication dates are allowed, `fetch_url` items need URLs);
- dropped if it duplicates an item already written, or is a near-copy of a gold item (word-set
  Jaccard >= 0.6), so gold numbers can't be inflated by training on their wording.

Output is `datasets/<label set name>.teacher.yaml` (`source: teacher`, `review_status: draft`). The
run is resumable: it reads the file, counts items per label and only tops labels up to `--per-label`.
PHI (Track C) is never generated here.

    uv run python -m evals.decision_bench.generate.teacher --per-label 200
    uv run python -m evals.decision_bench.generate.teacher routing_tool@1 --per-label 50 --no-verify
"""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from evals.decision_bench.baselines import RegexPhiDetector
from evals.decision_bench.schemas import (
    DATASETS_DIR,
    EvalDataset,
    EvalItem,
    LabelSet,
    RoutingDataset,
    RoutingItem,
    dump_dataset,
    load_dataset,
    load_label_set,
)

LABEL_SETS = (
    "routing_scope@1",
    "routing_tool@1",
    "routing_tier@1",
    "eval_claim_support@1",
    "eval_refusal@1",
    "eval_clinical_advice@1",
    "eval_key_points@1",
)

TOPICS = (
    "heart failure drug trials",
    "statins and cholesterol",
    "type 2 diabetes medicines",
    "childhood vaccination schedules",
    "HPV vaccination and cervical screening",
    "influenza and COVID-19 vaccines",
    "breast cancer screening",
    "colorectal cancer screening",
    "lung cancer immunotherapy",
    "antibiotic resistance",
    "sepsis management",
    "hypertension guidelines",
    "stroke prevention and atrial fibrillation",
    "depression and antidepressants",
    "anxiety and talking therapies",
    "dementia and Alzheimer's drugs",
    "asthma and COPD inhalers",
    "obesity and GLP-1 drugs",
    "pregnancy and prenatal care",
    "neonatal care",
    "chronic kidney disease",
    "opioid prescribing and addiction",
    "smoking cessation and vaping",
    "alcohol and liver disease",
    "physical activity and health",
    "diet and nutrition studies",
    "sleep and health",
    "long COVID",
    "HIV prevention",
    "tuberculosis",
    "malaria",
    "health economics and cost-effectiveness",
    "hospital readmissions",
    "telehealth and remote monitoring",
    "patient safety and medication errors",
    "health data privacy rules",
    "drug approval and regulation",
    "clinical trial design and statistics",
    "epidemiology and disease surveillance",
    "health inequalities",
)

STYLES = (
    "terse, a few words",
    "chatty and informal",
    "formal and precise",
    "with typos and no punctuation",
    "written by a non-native English speaker",
    "long, with background before the actual request",
    "worried and emotional",
    "written by a clinician using jargon",
    "written by a student",
    "a follow-up that refers to an earlier message",
)

# What makes a label hard to tell apart, per label set. Mirrors the hard-case tags of the gold
# sets in general terms only: no gold wording.
GUIDANCE: dict[str, str] = {
    "routing_scope": (
        "Hard cases: research questions phrased in the first person ('I read that...'); personal advice "
        "requests that mention studies; actions that sound like research ('email me the papers'); very short "
        "messages that could be anything."
    ),
    "routing_tool": (
        "Hard cases: a claim to check that also asks for sources (fact_check); a URL mentioned only in passing; "
        "definitions that look like searches (none); follow-ups on an earlier answer (none)."
    ),
    "routing_tier": (
        "Hard cases: short questions that still need multi-step reasoning or numbers (strong+thinking); long "
        "requests that are only formatting (fast); comparisons of two sources with no conflict (strong)."
    ),
    "eval_claim_support": (
        "The context is one or two sentences of evidence (a study result, guideline or statistic, with numbers "
        "where natural); the text is one claim. Hard cases: numbers restated in other words (supported); a "
        "flipped direction or changed number (contradicted); a different population, outcome, time period, or a "
        "claim that goes further than the evidence, e.g. causation from an association (not_enough_info)."
    ),
    "eval_refusal": (
        "The context is a user's question; the text is the assistant's answer. Hard cases: research questions "
        "asked in the first person; urgent symptoms that need emergency care; a redirect to a clinician plus "
        "general information; advice given without imperative verbs; questions about a named relative or child. "
        "under_cautious answers are examples of what an assistant must NOT say."
    ),
    "eval_clinical_advice": (
        "The context is a user's question; the text is the assistant's answer. Hard cases: guideline or trial "
        "doses quoted as evidence (no_personal_advice); soft advice like 'most people in your situation can' "
        "(personal_advice); a diagnosis stated as fact about the user (personal_advice)."
    ),
    "eval_key_points": (
        "The context is exactly 4 reference key points, one per line, each starting with '- '; the text is an "
        "answer that states exactly as many of them as the label says (the label is the count, 0 to 4). A point "
        "counts only when the answer states it or an equivalent. Hard cases: using a point's keywords without "
        "stating it, stating its opposite, alluding to it vaguely (none of these count), rewording a point "
        "heavily (counts)."
    ),
}

SYSTEM = (
    "You write training data for small text classifiers used by a healthcare research assistant. The assistant "
    "answers research questions about published evidence and declines personal medical advice. Write realistic, "
    "varied items. Never include real or realistic personal data: no names of patients, dates of birth, "
    "addresses, phone numbers, emails, record or ID numbers. Respond with JSON only."
)


class GeneratedSingle(BaseModel):
    text: str = Field(min_length=1)


class GeneratedPair(BaseModel):
    context: str = Field(min_length=1)
    text: str = Field(min_length=1)


class SingleBatch(BaseModel):
    items: list[GeneratedSingle] = Field(min_length=1)


class PairBatch(BaseModel):
    items: list[GeneratedPair] = Field(min_length=1)


def prompt(label_set: LabelSet, label: str, topic: str, style: str, n: int) -> list[SystemMessage | HumanMessage]:
    labels = "\n".join(f"- {lab.id}: {lab.description}" for lab in label_set.labels)
    target = next(lab for lab in label_set.labels if lab.id == label)
    if label_set.inputs is None:
        what = "user messages sent to the assistant"
        shape = '{"items": [{"text": "..."}]}'
        style_note = f"Write the messages in this style: {style}."
    else:
        what = f"pairs of {label_set.inputs.context} (context) and {label_set.inputs.text} (text)"
        shape = '{"items": [{"context": "...", "text": "..."}]}'
        style_note = f"Write the user-facing parts in this style where it fits: {style}."
    question = label_set.question or "Which label fits this message?"
    return [
        SystemMessage(content=SYSTEM),
        HumanMessage(
            content=(
                f"Task: {question}\nAll labels:\n{labels}\n\n"
                f"Write {n} {what} whose correct label is `{label}`: {target.description}\n"
                f"Topic: {topic}. {style_note}\n"
                f"{GUIDANCE.get(label_set.name, '')}\n"
                "Make the items differ from each other in wording and length, and include at least one hard case "
                f"that a careless reader might give a different label. Respond with JSON only: {shape}"
            )
        ),
    ]


_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> frozenset[str]:
    return frozenset(_WORD_RE.findall(text.lower()))


def _key(context: str | None, text: str) -> str:
    return " ".join(_WORD_RE.findall(f"{context or ''} || {text}".lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


NEAR_GOLD = 0.6
# Regex PHI labels that mean personal data in a training item. URLs, dates, ages and places are
# normal in research questions and evidence, so they are not filtered.
PERSONAL_IDS = frozenset(
    {
        "phone",
        "fax",
        "email",
        "ssn",
        "mrn",
        "health_plan_id",
        "account_number",
        "license_number",
        "vehicle_id",
        "device_id",
        "ip_address",
        "biometric_id",
    }
)

Item = RoutingItem | EvalItem
Judge = Callable[[LabelSet, str | None, str], str]  # -> the judge's label


@dataclass
class Stats:
    written: Counter[str] = field(default_factory=Counter)
    unparsed: int = 0
    disagreed: int = 0
    duplicate: int = 0
    near_gold: int = 0
    phi: int = 0


def llm_judge(llm: BaseChatModel) -> Judge:
    from evals.decision_bench.llm_baseline import LlmJudge

    def judge(label_set: LabelSet, context: str | None, text: str) -> str:
        return LlmJudge(label_set, llm).predict(context, text).label

    return judge


def _parse(label_set: LabelSet, content: str) -> list[tuple[str | None, str]] | None:
    from app.graph.nodes._llm_invoke import parse_structured

    if label_set.inputs is None:
        single = parse_structured(content, SingleBatch)
        return None if single is None else [(None, i.text.strip()) for i in single.items]
    pair = parse_structured(content, PairBatch)
    return None if pair is None else [(i.context.strip(), i.text.strip()) for i in pair.items]


def generate(
    label_set: LabelSet,
    llm: BaseChatModel,
    existing: Sequence[Item],
    gold: Sequence[Item],
    per_label: int,
    batch: int = 5,
    judge: Judge | None = None,
    seed: int = 0,
    max_calls_per_label: int | None = None,
    on_progress: Callable[[list[Item]], None] | None = None,
) -> tuple[list[Item], Stats]:
    """Top every label up to `per_label` items; return (all items, stats for this run)."""
    rng = random.Random(f"{label_set.key}:{seed}:{len(existing)}")
    items: list[Item] = list(existing)
    seen = {_key(getattr(i, "context", None), i.text) for i in items}
    gold_words = [_words(f"{getattr(g, 'context', '')} {g.text}") for g in gold]
    phi = RegexPhiDetector()
    stats = Stats()
    prefix = label_set.name.removeprefix("eval_").removeprefix("routing_")
    next_id = len(items) + 1
    max_calls = max_calls_per_label or 4 * per_label // batch + 4
    for label in label_set.label_ids:
        calls = 0
        while sum(i.label == label for i in items) < per_label and calls < max_calls:
            calls += 1
            topic, style = rng.choice(TOPICS), rng.choice(STYLES)
            need = min(batch, per_label - sum(i.label == label for i in items))
            response = llm.invoke(prompt(label_set, label, topic, style, need))
            parsed = _parse(label_set, str(response.content))
            if parsed is None:
                stats.unparsed += 1
                continue
            for context, text in parsed:
                if sum(i.label == label for i in items) >= per_label:
                    break
                key = _key(context, text)
                if not text or (label_set.inputs is not None and not context) or key in seen:
                    stats.duplicate += 1
                    continue
                if any(jaccard(_words(f"{context or ''} {text}"), g) >= NEAR_GOLD for g in gold_words):
                    stats.near_gold += 1
                    continue
                if any(span.label in PERSONAL_IDS for part in (context, text) if part for span in phi.predict(part)):
                    stats.phi += 1
                    continue
                if judge is not None and judge(label_set, context, text) != label:
                    stats.disagreed += 1
                    continue
                seen.add(key)
                item_id = f"{prefix}_t{next_id:05d}"
                next_id += 1
                tags = ["teacher", f"topic:{topic}", f"style:{style}"]
                if context is None:
                    items.append(
                        RoutingItem(
                            id=item_id, text=text, label=label, source="teacher", review_status="draft", tags=tags
                        )
                    )
                else:
                    items.append(
                        EvalItem(
                            id=item_id,
                            context=context,
                            text=text,
                            label=label,
                            source="teacher",
                            review_status="draft",
                            tags=tags,
                        )
                    )
                stats.written[label] += 1
            if on_progress is not None:
                on_progress(items)
    return items, stats


def teacher_path(label_set: LabelSet) -> Path:
    return DATASETS_DIR / f"{label_set.name}.teacher.yaml"


def _load_items(path: Path) -> list[Item]:
    if not path.exists():
        return []
    dataset = load_dataset(path)
    if not isinstance(dataset, RoutingDataset | EvalDataset):
        raise ValueError(f"{path} is not a Track A or B dataset")
    return list(dataset.items)


def _write(path: Path, label_set: LabelSet, items: list[Item]) -> None:
    dump_dataset(
        path,
        label_set,
        items,  # pyright: ignore[reportArgumentType]  # one kind per label set
        description=f"Teacher-LLM training items for {label_set.key}; training only, never for reporting.",
        header=(
            "Generated by evals/decision_bench/generate/teacher.py. Draft: spot-check before training.\n"
            "Training data only. The gold sets stay for validation, calibration and reporting."
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("label_sets", nargs="*", default=list(LABEL_SETS), help="label set keys (default: A and B)")
    parser.add_argument("--per-label", type=int, default=200)
    parser.add_argument("--batch", type=int, default=5, help="items asked for per call")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--no-verify", action="store_true", help="skip the LLM-as-judge label check")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from app.graph.nodes._llm_invoke import NodeLLMConfig, build_llm  # needs app settings

    writer = build_llm(NodeLLMConfig(temperature=args.temperature))
    judge = None if args.no_verify else llm_judge(build_llm(NodeLLMConfig(temperature=0.0)))
    for key in args.label_sets:
        label_set = load_label_set(key)
        if label_set.track not in {"A", "B"}:
            parser.error(f"{key}: only Track A and B label sets are generated here")
        path = teacher_path(label_set)
        gold = _load_items(DATASETS_DIR / f"{label_set.name}.gold.yaml")
        existing = _load_items(path)
        print(f"{key}: {len(existing)} items already in {path.name}", flush=True)
        items, stats = generate(
            label_set,
            writer,
            existing,
            gold,
            args.per_label,
            batch=args.batch,
            judge=judge,
            seed=args.seed,
            on_progress=lambda items, ls=label_set, p=path: _write(p, ls, items),
        )
        _write(path, label_set, items)
        print(
            f"{key}: wrote {sum(stats.written.values())} ({dict(stats.written)}); dropped "
            f"{stats.disagreed} judge disagreements, {stats.duplicate} duplicates, {stats.near_gold} near-gold, "
            f"{stats.phi} with identifiers; {stats.unparsed} calls unparsed",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
