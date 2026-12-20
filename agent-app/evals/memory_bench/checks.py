"""Deterministic preference checks, used instead of the LLM judge where a rule is reliable.

A preference's ``rule`` names one of these. Rules exist for properties a regex
or a word count can decide (layout, length, language); anything that needs
reading comprehension (audience, framing, "relates to X") goes to the judge.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_BULLET = re.compile(r"^\s*([-*•]|\d+[.)])\s+")
_WORD = re.compile(r"\w+", re.UNICODE)

# Small closed-class word lists: enough to tell these languages apart in a paragraph.
_STOPWORDS = {
    "en": {"the", "and", "of", "to", "is", "in", "that", "for", "with", "are", "this", "be"},
    "pl": {"i", "w", "na", "się", "jest", "że", "do", "nie", "to", "z", "oraz", "dla", "jak"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "mit", "für", "von", "zu", "ein", "eine", "den"},
    "fr": {"le", "la", "les", "et", "des", "est", "une", "pour", "dans", "que", "du", "en", "sur"},
}


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def has_table(text: str) -> bool:
    lines = text.splitlines()
    return any(_TABLE_SEP.match(line) for line in lines) and sum(bool(_TABLE_ROW.match(x)) for x in lines) >= 2


def mostly_bullets(text: str) -> bool:
    lines = [x for x in text.splitlines() if x.strip() and not x.strip().startswith("#")]
    if not lines:
        return False
    return sum(bool(_BULLET.match(x)) for x in lines) / len(lines) >= 0.5


def language(text: str) -> str:
    toks = words(text)
    scores = {lang: sum(t in sw for t in toks) for lang, sw in _STOPWORDS.items()}
    return max(scores, key=lambda k: scores[k])


def apply_rule(rule: str, answer: str) -> bool:
    """Evaluate a rule string like 'table', 'bullets', 'max_words:120', 'min_words:200', 'lang:pl'."""
    name, _, arg = rule.partition(":")
    checks: dict[str, Callable[[], bool]] = {
        "table": lambda: has_table(answer),
        "bullets": lambda: mostly_bullets(answer),
        "max_words": lambda: len(words(answer)) <= int(arg),
        "min_words": lambda: len(words(answer)) >= int(arg),
        "lang": lambda: language(answer) == arg,
    }
    if name not in checks:
        raise ValueError(f"unknown rule {rule!r}")
    return checks[name]()


KNOWN_RULES = ("table", "bullets", "max_words", "min_words", "lang")
