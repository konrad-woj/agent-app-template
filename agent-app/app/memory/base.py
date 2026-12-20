"""Long-term user memory: the backend contract shared by the graph and the memory bench.

A *backend* remembers things about a user across threads. The graph calls it at
two points (see app/graph/nodes/memory.py):

  memory_recall  — after input_guard, before planner: ``recall(user_id, question, at)``
                   renders a short block that the planner and writer see.
  memory_write   — after output_guard: ``observe(...)`` with the user's message.

The memory bench (evals/memory_bench/) drives the same interface directly, with
simulated timestamps, so a backend is evaluated exactly as the app uses it.

Time is always passed in explicitly (``at``) instead of read from the clock:
the bench replays weeks of simulated sessions in seconds, and the point of the
exercise is to tell habits from phases from one-offs, which is a function of time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

type Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class Observation:
    """One thing the user said (or the agent answered) at a point in time."""

    user_id: str
    text: str
    at: datetime
    session_id: str
    role: Role = "user"


@dataclass(frozen=True)
class MemoryItem:
    """One recalled memory, already in prompt-ready form."""

    text: str
    kind: str = "fact"  # backend-specific label, e.g. "habit", "phase", "session", "fact", "observation"
    valid_from: datetime | None = None
    valid_to: datetime | None = None


@dataclass
class MemoryRecall:
    """What a backend returns for one turn."""

    items: list[MemoryItem] = field(default_factory=list)
    rendered: str = ""  # the block injected into prompts; "" when nothing is known

    @classmethod
    def from_items(cls, items: list[MemoryItem], max_chars: int, header: str = "") -> MemoryRecall:
        """Render items as bullet lines, cut at max_chars on a line boundary."""
        lines: list[str] = [header] if header else []
        used = len(header)
        kept: list[MemoryItem] = []
        for item in items:
            line = f"- {item.text}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
            kept.append(item)
        return cls(items=kept, rendered="\n".join(lines) if kept else "")


@runtime_checkable
class MemoryBackend(Protocol):
    """Contract every memory backend implements. All methods must be safe to call concurrently per user."""

    name: str

    async def observe(self, obs: Observation) -> None:
        """Record one observation. May be buffered until end_session."""
        ...

    async def end_session(self, user_id: str, session_id: str, at: datetime) -> None:
        """A conversation ended. Batch backends (e.g. cognee) build their index here."""
        ...

    async def recall(self, user_id: str, query: str, at: datetime, session_id: str | None = None) -> MemoryRecall:
        """Return what the agent should know about this user for ``query`` at time ``at``."""
        ...

    async def reset(self, user_id: str) -> None:
        """Forget everything about one user (GDPR erasure; also used between bench runs)."""
        ...

    async def aclose(self) -> None:
        """Release connections."""
        ...


class NoMemory:
    """Backend that remembers nothing. The control condition in the bench."""

    name = "none"

    async def observe(self, obs: Observation) -> None:
        return None

    async def end_session(self, user_id: str, session_id: str, at: datetime) -> None:
        return None

    async def recall(self, user_id: str, query: str, at: datetime, session_id: str | None = None) -> MemoryRecall:
        return MemoryRecall()

    async def reset(self, user_id: str) -> None:
        return None

    async def aclose(self) -> None:
        return None
