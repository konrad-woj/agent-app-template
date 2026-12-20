"""Rule-based stand-ins for the LLMs the memory code calls, so tests run offline.

ScriptedChatModel answers by looking at the prompt:
  - memory extraction prompt  → keyword-based signals (a decent extractor)
  - writer prompt             → an answer that follows the memory block
  - judge prompt              → keyword checks on the answer
It is not a quality model; it exercises the plumbing and the profile rules.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_FORMAT = [
    (r"\bbullet", "answer_format", "bullet points"),
    (r"\btable\b", "answer_format", "table"),
    (r"tl;dr|summary first|summary up front|start with a summary", "answer_structure", "tl;dr first"),
    (r"next steps", "answer_structure", "next steps at the end"),
    (r"\bsources\b|references", "citation_style", "sources at the end"),
    (r"\bshort\b|\bbrief\b|few sentences|quick one", "answer_length", "short"),
    (r"\bdetailed\b", "answer_length", "detailed"),
    (r"in polish|po polsku|\b(jakie|jak|się)\b", "language", "polish"),
    (r"in english", "language", "english"),
    (r"in german", "language", "german"),
    (r"in french|\b(quels|comment|les)\b", "language", "french"),
    (r"formulas or code", "other", "include formulas or code"),
    (r"like i'm five", "audience", "child"),
    (r"non-technical|executives", "audience", "non-technical executives"),
    (r"ifrs 17", "domain_focus", "ifrs 17"),
    (r"brazil", "domain_focus", "brazil market entry"),
    (r"vendor risk report|raport ryzyka dostawców", "recurring_task", "monthly vendor risk report"),
    (r"steering committee", "recurring_task", "quarterly steering committee update"),
]
_PERMANENT = r"always|from now on|i'm a data scientist|my updates always"
_TEMPORARY = r"this week|next two weeks|for this project|still on the"
_SESSION = r"this one|today|right now|for this slide|quick one|needs this"


def extract(message: str) -> dict[str, Any]:
    low = message.lower()
    scope = (
        "permanent"
        if re.search(_PERMANENT, low)
        else "temporary"
        if re.search(_TEMPORARY, low)
        else "session"
        if re.search(_SESSION, low)
        else "none"
    )
    signals = []
    for pattern, dim, value in _FORMAT:
        if re.search(pattern, low):
            sc = scope
            if dim == "domain_focus" and sc == "session":
                sc = "none"
            signals.append({"dimension": dim, "value": value, "scope": sc, "evidence": pattern})
    return {"signals": signals}


def write_answer(memory: str) -> str:
    """An answer that does whatever the memory block says, phases taking precedence."""
    lines = [x for x in memory.splitlines() if x.startswith("- ")]
    phase = [x for x in lines if "current phase" in x]
    durable = [x for x in lines if x not in phase]
    ordered = phase + durable  # first match wins below

    def has(term: str) -> bool:
        return any(term in x for x in ordered)

    def first(*terms: str) -> str | None:
        for x in ordered:
            for t in terms:
                if f": {t}" in x:
                    return t
        return None

    body_words = {
        "polish": "To jest odpowiedź i w niej jest się na do dla jak oraz nie.",
        "german": "Das ist die Antwort und der Text ist nicht mit für von zu ein.",
        "french": "Voici la réponse et les points sont pour une est dans que des.",
    }
    lang = first("polish", "german", "french", "english")
    sentence = body_words.get(lang or "", "This is the answer and the text is in English for the reader.")
    fmt = first("bullet points", "table")
    length = first("short", "detailed")
    n = 3 if length == "short" else 60 if length == "detailed" else 30
    parts: list[str] = []
    if has("tl;dr first"):
        parts.append("TL;DR: the short version.")
    if fmt == "bullet points":
        parts += [f"- {sentence}" for _ in range(n // 3 or 1)]
    elif fmt == "table":
        parts += ["| a | b |", "| --- | --- |", f"| {sentence} | x |"]
    else:
        parts.append(" ".join([sentence] * (n // 3 or 1)))
    for term, text in [
        ("ifrs 17", "This matters for your IFRS 17 transition."),
        ("brazil", "For the Brazil market entry, this changes."),
        ("vendor risk report", "Put this in your monthly vendor risk report."),
        ("steering committee", "Frame it for the quarterly steering committee update."),
        ("formulas or code", "Formula: x = a + b."),
        ("non-technical executives", "Written plainly for executives."),
        ("child", "Like a game with toys."),
    ]:
        if has(term):
            parts.append(text)
    if has("next steps at the end"):
        parts.append("Next steps: 1. act.")
    if has("sources at the end"):
        parts.append("Sources: example.org")
    return "\n".join(parts)


def judge(prompt: str) -> dict[str, Any]:
    checks = re.findall(r"- id: (\S+)\n  check: (.+)", prompt)
    answer = prompt.split("ANSWER:\n", 1)[1].lower()
    keys = {
        "tl;dr": "tl;dr",
        "ifrs 17": "ifrs 17",
        "brazil": "brazil",
        "vendor risk report": "vendor risk report",
        "steering committee": "steering committee",
        "formula": "formula",
        "executive": "executives",
        "board": "executives",
        "next steps": "next steps",
        "sources": "sources:",
        "child-friendly": "like a game",
    }
    verdicts = []
    for cid, check in checks:
        key = next((v for k, v in keys.items() if k in check.lower()), None)
        verdicts.append({"id": cid, "reasoning": "keyword", "applied": bool(key and key in answer)})
    return {"verdicts": verdicts}


class ScriptedChatModel(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> ChatResult:
        self.calls += 1
        system = str(messages[0].content)
        human = str(messages[-1].content)
        if "extract durable preference" in system:
            message = human.split("MESSAGE (sent", 1)[1].split("):\n", 1)[1]
            content = json.dumps(extract(message))
        elif "research writer" in system:
            memory = human.split("ABOUT THIS USER", 1)[1] if "ABOUT THIS USER" in human else ""
            content = json.dumps({"answer": write_answer(memory), "claims": []})
        elif "You check whether an assistant's answer" in system:
            content = json.dumps(judge(human))
        else:
            content = "{}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
