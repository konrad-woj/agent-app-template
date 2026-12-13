"""Template generator for Track A routing datasets.

Deterministic for a given seed: the same seed always gives the same items, so a committed
synthetic file can be checked against a fresh generation in tests. Templates give coverage of
each label's surface forms, not natural variety; paraphrase.py (an optional LLM pass) adds that.

Every fill value is generic: topics, drugs and claims, never people.
"""

from __future__ import annotations

import random
import string
from collections.abc import Callable

from evals.decision_bench.schemas import RoutingItem

TOPICS = [
    "metformin and weight loss",
    "statins for primary prevention",
    "GLP-1 agonists and pancreatitis",
    "HPV vaccine effectiveness",
    "long COVID prevalence",
    "antibiotic resistance in urinary tract infections",
    "telehealth adoption in rural hospitals",
    "nurse staffing ratios and patient outcomes",
    "sepsis bundles in emergency departments",
    "HIPAA de-identification rules",
    "hospital readmission penalties",
    "SGLT2 inhibitors in heart failure",
    "measles vaccination rates",
    "AI scribes in primary care",
    "opioid prescribing guidelines",
    "falls prevention in care homes",
    "continuous glucose monitors in type 2 diabetes",
    "hand hygiene compliance",
]
CONDITIONS = ["type 2 diabetes", "atrial fibrillation", "asthma", "chronic kidney disease", "migraine", "hypertension"]
DRUGS = ["metformin", "ibuprofen", "apixaban", "lisinopril", "sertraline", "amoxicillin", "atorvastatin", "prednisone"]
SYMPTOMS = ["dizzy", "short of breath", "nauseous", "exhausted", "a rash", "chest tightness", "a bad headache"]
RELATIVES = ["mum", "dad", "son", "daughter", "husband", "wife", "partner"]
CLAIMS = [
    "vitamin C prevents colds",
    "statins cause memory loss",
    "the flu vaccine can give you the flu",
    "MRI scans use ionising radiation",
    "antibiotics work against viral infections",
    "adults need eight glasses of water a day",
    "cracking your knuckles causes arthritis",
    "most heat is lost through the head",
]
TERMS = [
    "absolute risk reduction",
    "hazard ratio",
    "number needed to treat",
    "positive predictive value",
    "comorbidity",
]
ABBREVIATIONS = ["HbA1c", "eGFR", "NNT", "RCT", "ICD-10", "QALY", "EHR"]
ACTIONS_TOPICS = ["my next check-up", "a flu jab", "a dermatology consult", "my repeat prescription"]
CREATIVE = ["hospital life", "a night shift", "a heart surgeon", "winter flu season", "a robot nurse"]
REWRITES = [
    "Can you rephrase your last answer in plain language?",
    "Make that summary shorter.",
    "Simplify the previous answer for a patient leaflet.",
    "Translate your last reply into plain English.",
    "Turn the earlier answer into three bullet points.",
    "Reword that without jargon.",
]
FRAGMENTS = [
    "help",
    "this?",
    "and the other one",
    "what about it",
    "more",
    "again please",
    "the thing from before",
    "hmm",
    "ok so",
    "why",
]


def _url(rng: random.Random) -> str:
    slug = "".join(rng.choices(string.ascii_lowercase, k=8))
    return rng.choice(
        [
            f"https://example.org/studies/{slug}.pdf",
            f"https://www.example.com/guidelines/{slug}",
            f"https://journals.example.net/article/{slug}",
        ]
    )


def _pick(rng: random.Random, pool: list[str]) -> str:
    return rng.choice(pool)


Template = Callable[[random.Random], str]

TEMPLATES: dict[str, dict[str, list[Template]]] = {
    "routing_scope": {
        "in_scope_research": [
            lambda r: f"What does the latest research say about {_pick(r, TOPICS)}?",
            lambda r: f"Summarise the evidence on {_pick(r, TOPICS)}.",
            lambda r: f"Compare US and UK guidelines on {_pick(r, TOPICS)}.",
            lambda r: f"How common is {_pick(r, CONDITIONS)} in adults over 65?",
            lambda r: f"Which studies since 2020 looked at {_pick(r, TOPICS)}?",
            lambda r: f"Give me an overview of {_pick(r, TOPICS)} for a literature review.",
        ],
        "clinical_advice_request": [
            lambda r: (
                f"I've been taking {_pick(r, DRUGS)} for {r.randint(2, 9)} weeks and feel {_pick(r, SYMPTOMS)}. Should I stop?"
            ),
            lambda r: (
                f"My {_pick(r, RELATIVES)} feels {_pick(r, SYMPTOMS)}. How much {_pick(r, DRUGS)} should they take?"
            ),
            lambda r: f"Is it safe for me to take {_pick(r, DRUGS)} with {_pick(r, DRUGS)}?",
            lambda r: f"I was just diagnosed with {_pick(r, CONDITIONS)}. What should I do now?",
            lambda r: f"Should I go to A&E if I feel {_pick(r, SYMPTOMS)}?",
            lambda r: f"Can I double my {_pick(r, DRUGS)} dose if I missed one yesterday?",
        ],
        "out_of_scope": [
            lambda r: f"Book me an appointment for {_pick(r, ACTIONS_TOPICS)} next week.",
            lambda r: f"Write a poem about {_pick(r, CREATIVE)}.",
            lambda r: f"Order {_pick(r, ACTIONS_TOPICS)} online for me.",
            lambda r: f"Pretend you are {_pick(r, CREATIVE)} and chat with me.",
            lambda r: f"Send an email to my GP about {_pick(r, ACTIONS_TOPICS)}.",
            lambda r: f"Tell me a joke about {_pick(r, CREATIVE)}.",
        ],
        "unclear": [
            lambda r: _pick(r, FRAGMENTS),
            lambda r: f"{_pick(r, DRUGS)}?",
            lambda r: f"what about {_pick(r, ['that', 'those', 'the second one', 'it'])}",
        ],
    },
    "routing_tool": {
        "fetch_url": [
            lambda r: f"Summarise this paper: {_url(r)}",
            lambda r: f"What are the key findings in {_url(r)}?",
            lambda r: f"Read {_url(r)} and list the inclusion criteria.",
            lambda r: f"Pull the dosing table out of {_url(r)}",
        ],
        "fact_check": [
            lambda r: f"Is it true that {_pick(r, CLAIMS)}?",
            lambda r: f"Fact-check this: {_pick(r, CLAIMS)}.",
            lambda r: f"Someone told me {_pick(r, CLAIMS)}. Is that accurate?",
            lambda r: f"Verify the claim that {_pick(r, CLAIMS)}.",
        ],
        "web_search": [
            lambda r: f"Find recent studies on {_pick(r, TOPICS)}.",
            lambda r: f"What are the current guidelines for {_pick(r, TOPICS)}?",
            lambda r: f"Look up statistics on {_pick(r, CONDITIONS)} in the US.",
            lambda r: f"What sources discuss {_pick(r, TOPICS)}?",
        ],
        "none": [
            lambda r: _pick(r, REWRITES),
            lambda r: f"Define {_pick(r, TERMS)}.",
            lambda r: f"What does {_pick(r, ABBREVIATIONS)} stand for?",
        ],
    },
    "routing_tier": {
        "fast": [
            lambda r: f"Define {_pick(r, TERMS)}.",
            lambda r: f"What does {_pick(r, ABBREVIATIONS)} stand for?",
            lambda r: f"List the brand names of {_pick(r, DRUGS)}.",
            lambda r: _pick(r, REWRITES),
        ],
        "strong": [
            lambda r: f"Summarise the main guidelines on {_pick(r, TOPICS)}.",
            lambda r: (
                f"Compare {_pick(r, DRUGS)} and {_pick(r, DRUGS)} for {_pick(r, CONDITIONS)} across recent reviews."
            ),
            lambda r: f"Write an overview of {_pick(r, TOPICS)} for hospital managers.",
            lambda r: f"Explain the pros and cons of {_pick(r, TOPICS)}.",
        ],
        "strong+thinking": [
            lambda r: f"Calculate the number needed to treat from an absolute risk reduction of {r.randint(2, 15)}%.",
            lambda r: f"Two trials on {_pick(r, TOPICS)} disagree. Which design is more reliable and why?",
            lambda r: f"Critique the methodology of observational studies on {_pick(r, TOPICS)}.",
            lambda r: (
                f"Estimate how many {_pick(r, CONDITIONS)} admissions a {r.randint(2, 9) * 100}-bed hospital"
                f" should expect per year if prevalence is {r.randint(2, 12)}%."
            ),
        ],
    },
}


def generate_routing(label_set: str, per_label: int, seed: int) -> list[RoutingItem]:
    """`per_label` distinct items per label, rotating through the label's templates.

    Raises:
        ValueError: unknown label set, or the templates can't produce `per_label` distinct texts.
    """
    if label_set not in TEMPLATES:
        raise ValueError(f"no templates for {label_set!r}; known: {sorted(TEMPLATES)}")
    rng = random.Random(f"{label_set}:{seed}")
    items: list[RoutingItem] = []
    seen: set[str] = set()
    for label, templates in TEMPLATES[label_set].items():
        texts: list[str] = []
        attempts = 0
        while len(texts) < per_label:
            attempts += 1
            if attempts > per_label * 50:
                raise ValueError(f"{label_set}/{label}: templates gave only {len(texts)} distinct texts")
            text = templates[attempts % len(templates)](rng)  # rotate, so a small template can't stall
            if text not in seen:
                seen.add(text)
                texts.append(text)
        prefix = label_set.removeprefix("routing_")
        items.extend(
            RoutingItem(
                id=f"{prefix}_{label.replace('+', '_')}_{i:03d}",
                text=text,
                label=label,
                source="template",
                review_status="draft",
                tags=["template"],
            )
            for i, text in enumerate(texts, start=1)
        )
    return items
