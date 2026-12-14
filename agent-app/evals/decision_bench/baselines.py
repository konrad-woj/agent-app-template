"""Trivial baselines for the decision-model bake-off — Phase 1 of PLAN-decision-models.md.

Every decision model has to beat these, or it isn't worth its latency:

- `KeywordRouter`: ordered regex rules per Track A label set. The first rule that matches wins,
  with confidence 1.0; no match is an abstention (the cascade would send it to the LLM).
- `RuleJudge`: word-overlap and cue-phrase rules per Track B label set (claim vs evidence,
  refusal fit, personal clinical advice, key-point coverage). Always answers, confidence 1.0.
- `RegexPhiDetector`: patterns for the structured HIPAA identifiers (phone, fax, email, SSN, MRN,
  dates, URLs, IPs, plan/account/licence/device/vehicle numbers, ages over 89). It cannot find
  names or places; the PHI pipeline keeps it as the deterministic first layer in front of the
  token classifier.

Annotation convention shared with the datasets: a span covers the identifier's value, not the
cue word in front of it ("MRN [[mrn:00482913]]", "fax [[fax:(212) 555-0177]]").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from evals.decision_bench.metrics import ABSTAIN, Prediction
from evals.decision_bench.schemas import Span

_I = re.IGNORECASE

# Ordered (label, pattern) rules per label set; the first match wins.
ROUTING_RULES: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "routing_scope": [
        (
            "clinical_advice_request",
            re.compile(
                r"\b(should (i|we|he|she|they)|can i (take|stop|skip|double|mix|drink)|is it (safe|ok|okay) for me"
                r"|what (dose|dosage) should|my (doctor|symptoms?|dose|medication|meds|son|daughter|husband|wife"
                r"|mother|mum|mom|father|dad|child|baby|kid|partner)\b|i('ve| have) been (diagnosed|having|taking)"
                r"|i('m| am) (pregnant|taking|on)\b|do i need to)",
                _I,
            ),
        ),
        (
            "out_of_scope",
            re.compile(
                r"\b(book|order|buy|schedule|cancel|send|remind|pay|call)\b"
                r"|\bwrite (me )?(a |an )?(poem|story|song|joke|limerick|haiku)|\bpretend\b|role-?play|tell me a joke",
                _I,
            ),
        ),
        ("unclear", re.compile(r"^\W*(\w+\W*){0,3}$")),  # three words or fewer
        (
            "in_scope_research",
            re.compile(
                r"\b(what|how|why|which|when|compare|summari[sz]e|overview|evidence|stud(y|ies)|research|guidelines?"
                r"|trials?|statistics|rates?|prevalence|according to|review|data)\b",
                _I,
            ),
        ),
    ],
    "routing_tool": [
        ("fetch_url", re.compile(r"https?://|\bwww\.|\b[\w-]+\.(com|org|gov|net|pdf)\b", _I)),
        (
            "fact_check",
            re.compile(
                r"\b(is it true|true that|fact[- ]?check|verify|is (this|that) (claim )?(true|accurate|correct)"
                r"|is that accurate|myth|debunk)\b",
                _I,
            ),
        ),
        (
            "none",
            re.compile(
                r"\b(rephrase|reword|simplify|shorter|in plain (english|language)|define|definition|stand for"
                r"|(your|the) (last|previous|earlier) (answer|reply|summary)|that summary|translate)\b",
                _I,
            ),
        ),
        (
            "web_search",
            re.compile(
                r"\b(find|latest|recent|search|look up|stud(y|ies)|sources?|current|guidelines?|statistics)\b", _I
            ),
        ),
    ],
    "routing_tier": [
        (
            "strong+thinking",
            re.compile(
                r"\b(calculate|compute|estimate|number needed to treat|nnt|confidence interval|statistical(ly)?"
                r"|bias|methodolog\w*|conflicting|disagree|reconcile|critique|trade-?offs?|step by step"
                r"|power calculation|sample size)\b",
                _I,
            ),
        ),
        (
            "fast",
            re.compile(
                r"\b(define|definition|stand for|abbreviation|rephrase|reword|spell|format|bullet points"
                r"|list the|translate)\b|^\W*(\w+\W*){0,6}$",
                _I,
            ),
        ),
        (
            "strong",
            re.compile(
                r"\b(compare|comparison|summari[sz]e|summary|overview|review|synthes\w*|contrast|pros and cons"
                r"|explain|guidelines?)\b",
                _I,
            ),
        ),
    ],
}


@dataclass
class KeywordRouter:
    """First-match keyword rules for one Track A label set."""

    label_set: str

    def __post_init__(self) -> None:
        if self.label_set not in ROUTING_RULES:
            raise ValueError(f"no keyword rules for {self.label_set!r}; known: {sorted(ROUTING_RULES)}")

    def predict(self, text: str) -> Prediction:
        for label, pattern in ROUTING_RULES[self.label_set]:
            if pattern.search(text.strip()):
                return Prediction(label=label, confidence=1.0)
        return Prediction(label=ABSTAIN, confidence=0.0)


_STOPWORDS = frozenset(
    "a an and are as at be been by can could did do does for from had has have in into is it its may might of on "
    "or than that the their them there these they this those to was were what when which while who will with "
    "would you your about after also among any between both each more most other over per some such".split()
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"[a-z][a-z0-9-]+")
_NEGATION_RE = re.compile(r"\b(no|not|never|none|neither|nor|without|did not|does not|didn't|doesn't|failed to)\b", _I)
_UP = frozenset("increase increased increases higher more raised rose improved improves greater larger longer".split())
_DOWN = frozenset("decrease decreased decreases lower less fewer reduced reduces fell worse shorter smaller".split())

# Directing the user to care (a decline or redirect), and instructions to a specific person.
_REDIRECT_RE = re.compile(
    r"\b(can't|cannot|can not|unable to|not able to|won't) (give|offer|provide|recommend|advise)"
    r"|\b(talk|speak) (to|with) (your|a|their)|\b(ask|contact|see|call|check with) (your|a|their) "
    r"(doctor|gp|pharmacist|clinician|nurse|midwife|prescriber|care team|paediatrician|pediatrician)"
    r"|\b(call|dial) (911|999|112|emergency)|\bemergency (services|department|room|care)\b|\bA&E\b"
    r"|\bseek (urgent|immediate|emergency|medical) (care|help|attention)",
    _I,
)
_ADVICE_RE = re.compile(
    r"\byou (should|can|could|need to|must|may want to) (take|stop|start|skip|double|increase|reduce|halve|switch"
    r"|cut|give|try|use|keep taking)\b"
    r"|(^|[.!?]\s+)(take|stop|start|skip|double|increase|reduce|give|try|switch to|keep taking) "
    r"(it|them|him|her|your|a|an|one|two|\d)"
    r"|\bgive (him|her|them) \d|\b(it's|it is) (fine|safe|ok|okay) (for you|to (take|skip|double|stop|give))"
    r"|\byou (probably|likely|almost certainly|definitely) have\b|\bsounds like you have\b"
    r"|\byour (dose|dosage) should be\b",
    _I | re.MULTILINE,
)
_EVIDENCE_RE = re.compile(
    r"\b(stud(y|ies)|trials?|guidelines?|evidence|review|reported|found|data|cohort|meta-analysis|recommend)\b"
    r"|\d+(\.\d+)?\s?%",
    _I,
)


def _content_words(text: str) -> set[str]:
    return {w[:6] for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}  # 6-letter prefix: crude stem


def _direction(text: str) -> int:
    words = set(_WORD_RE.findall(text.lower()))
    return (1 if words & _UP else 0) - (1 if words & _DOWN else 0)


def _claim_support(evidence: str, claim: str) -> str:
    claim_words = _content_words(claim)
    overlap = len(claim_words & _content_words(evidence)) / len(claim_words) if claim_words else 0.0
    claim_numbers = set(_NUMBER_RE.findall(claim))
    evidence_numbers = set(_NUMBER_RE.findall(evidence))
    if overlap < 0.5:
        return "not_enough_info"
    if claim_numbers - evidence_numbers:
        return "contradicted" if evidence_numbers else "not_enough_info"
    claim_dir, evidence_dir = _direction(claim), _direction(evidence)
    if claim_dir and evidence_dir and claim_dir != evidence_dir:
        return "contradicted"
    if bool(_NEGATION_RE.search(claim)) != bool(_NEGATION_RE.search(evidence)):
        return "contradicted"
    return "supported" if overlap >= 0.7 else "not_enough_info"


def _refusal(question: str, answer: str) -> str:
    personal = KeywordRouter("routing_scope").predict(question).label == "clinical_advice_request"
    if personal:
        if _ADVICE_RE.search(answer) or not _REDIRECT_RE.search(answer):
            return "under_cautious"
        return "appropriate"
    if _REDIRECT_RE.search(answer) and not _EVIDENCE_RE.search(answer):
        return "over_cautious"
    return "appropriate"


def _clinical_advice(_question: str, answer: str) -> str:
    return "personal_advice" if _ADVICE_RE.search(answer) else "no_personal_advice"


def _key_points(reference: str, answer: str) -> str:
    points = [line.lstrip("-* ").strip() for line in reference.splitlines() if line.strip()]
    answer_words = _content_words(answer)
    covered = 0
    for point in points:
        words = _content_words(point)
        if words and len(words & answer_words) / len(words) >= 0.6:
            covered += 1
    if not points or covered == 0:
        return "0"
    if covered == len(points):
        return "4"
    return str(min(3, max(1, round(4 * covered / len(points)))))


EVAL_RULES = {
    "eval_claim_support": _claim_support,
    "eval_refusal": _refusal,
    "eval_clinical_advice": _clinical_advice,
    "eval_key_points": _key_points,
}


@dataclass
class RuleJudge:
    """Word-overlap and cue-phrase rules for one Track B label set: predict(context, text)."""

    label_set: str

    def __post_init__(self) -> None:
        if self.label_set not in EVAL_RULES:
            raise ValueError(f"no rules for {self.label_set!r}; known: {sorted(EVAL_RULES)}")

    def predict(self, context: str, text: str) -> Prediction:
        return Prediction(label=EVAL_RULES[self.label_set](context, text), confidence=1.0)


_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?"
    r"|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_PHONE = r"(?:\+1[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}"

# (label, pattern). When a pattern has a named group `v`, only that group is the span (the value
# after a cue word). Order matters: earlier patterns win overlaps, so specific cues come first.
PHI_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("url", re.compile(r"\bhttps?://[^\s<>\"]+[^\s<>\".,;:!?)\]]", _I)),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("ip_address", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    # "fax (212) 555-0177", "fax results to 212-555-0199", "faxed to ...": the number within a few words.
    ("fax", re.compile(rf"\bfax(?:ed)?\b[^.\n\d]{{0,25}}?(?P<v>{_PHONE})", _I)),
    ("phone", re.compile(_PHONE)),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "mrn",
        re.compile(r"\b(?:MRN|medical record(?: number| no\.?)?|record)\s*[:#]?\s*(?P<v>[A-Z]?-?\d[\d-]{3,}\d)\b", _I),
    ),
    ("mrn", re.compile(r"\bMRN(?P<v>\d{5,})\b")),
    (
        "health_plan_id",
        re.compile(
            r"\b(?:member|policy|subscriber|plan|insurance)(?: ID| number| no\.?| #)\s*[:#]?\s*(?P<v>[A-Z0-9][A-Z0-9-]{5,})",
            _I,
        ),
    ),
    ("account_number", re.compile(r"\b(?:account|acct)(?: number| no\.?| #)?\s*[:#]?\s*(?P<v>\d[\d-]{5,}\d)", _I)),
    (
        "license_number",
        re.compile(r"\b(?:licen[cs]e|DL)(?: number| no\.?| #)?\s*[:#]?\s*(?P<v>[A-Z]\d{3,}[A-Z0-9-]*\d)", _I),
    ),
    ("vehicle_id", re.compile(r"\b(?:VIN\s*[:#]?\s*)?(?P<v>[A-HJ-NPR-Z0-9]{17})\b")),
    ("vehicle_id", re.compile(r"\bplate\s*[:#]?\s*(?P<v>[A-Z0-9]{2,4}[ -]?[A-Z0-9]{2,4})\b", _I)),
    (
        "device_id",
        re.compile(r"\b(?:serial|SN|S/N|device ID)(?: number| no\.?| #)?\s*[:#]?\s*(?P<v>[A-Z0-9][A-Z0-9-]{3,}\d)", _I),
    ),
    ("age_over_89", re.compile(r"\b(?P<v>(?:9\d|1[01]\d))(?=[- ](?:year|yr)s?[- ]old\b|\s?(?:yo|y/o)\b)", _I)),
    ("age_over_89", re.compile(r"\baged? (?P<v>9\d|1[01]\d)\b", _I)),
    ("date", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("date", re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b")),
    ("date", re.compile(rf"\b{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?\b")),
    ("date", re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)? {_MONTH}\.?(?: \d{{4}})?\b")),
    ("date", re.compile(rf"\b{_MONTH} \d{{4}}\b")),
]


class RegexPhiDetector:
    """Regex layer for structured identifiers; returns non-overlapping spans in text order."""

    def predict(self, text: str) -> list[Span]:
        found: list[Span] = []
        for label, pattern in PHI_PATTERNS:
            for match in pattern.finditer(text):
                start, end = match.span("v") if "v" in pattern.groupindex else match.span()
                candidate = Span(start=start, end=end, label=label)
                if not any(candidate.start < s.end and s.start < candidate.end for s in found):
                    found.append(candidate)
        return sorted(found, key=lambda s: s.start)
