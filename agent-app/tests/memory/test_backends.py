"""Store-based backends, the consolidation backend with a scripted LLM, and the factory."""

import hashlib
from datetime import datetime, timedelta

import pytest
from langgraph.store.base import IndexConfig
from langgraph.store.memory import InMemoryStore

from app.memory.backends.consolidation import ConsolidationMemory, ProfileParams
from app.memory.backends.store import FullHistoryMemory, VectorMemory
from app.memory.base import MemoryBackend, MemoryItem, MemoryRecall, NoMemory, Observation
from app.memory.factory import build_memory_backend
from tests.memory.fakes import ScriptedChatModel

T0 = datetime(2026, 9, 7, 9)


async def bag_of_words(texts):
    out = []
    for t in texts:
        v = [0.0] * 64
        for w in t.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        out.append(v)
    return out


def obs(text: str, days: float, session: str = "s", user: str = "u1") -> Observation:
    return Observation(user_id=user, text=text, at=T0 + timedelta(days=days), session_id=session)


def test_recall_render_respects_max_chars():
    items = [MemoryItem(text="x" * 40) for _ in range(10)]
    r = MemoryRecall.from_items(items, max_chars=100, header="H")
    assert r.rendered.startswith("H\n- ") and len(r.rendered) <= 100 and len(r.items) == 2


def test_no_items_renders_nothing():
    assert MemoryRecall.from_items([], 100, header="H").rendered == ""


async def test_full_history_newest_first_and_time_bounded():
    m = FullHistoryMemory(InMemoryStore(), recall_k=5, max_chars=2000)
    await m.observe(obs("first", 0))
    await m.observe(obs("second", 1))
    await m.observe(obs("future", 10))
    r = await m.recall("u1", "q", T0 + timedelta(days=2))
    assert [i.text.split("] ")[1] for i in r.items] == ["second", "first"]


async def test_users_are_isolated_and_reset_forgets():
    m = FullHistoryMemory(InMemoryStore(), recall_k=5, max_chars=2000)
    await m.observe(obs("mine", 0, user="a"))
    await m.observe(obs("theirs", 0, user="b"))
    assert "theirs" not in (await m.recall("a", "q", T0 + timedelta(days=1))).rendered
    await m.reset("a")
    assert (await m.recall("a", "q", T0 + timedelta(days=1))).rendered == ""
    assert "theirs" in (await m.recall("b", "q", T0 + timedelta(days=1))).rendered


async def test_vector_recall_finds_related_message():
    store = InMemoryStore(index=IndexConfig(dims=64, embed=bag_of_words, fields=["text"]))
    m = VectorMemory(store, recall_k=1, max_chars=2000)
    await m.observe(obs("kubernetes cluster autoscaling question", 0))
    await m.observe(obs("lunch menu for friday", 1))
    r = await m.recall("u1", "kubernetes cluster sizing", T0 + timedelta(days=2))
    assert len(r.items) == 1 and "kubernetes" in r.items[0].text


async def test_consolidation_end_to_end_with_scripted_llm():
    m = ConsolidationMemory(InMemoryStore(), ScriptedChatModel(), params=ProfileParams(), max_chars=2000)
    for d in (0, 7, 14):
        await m.observe(obs("Key points as bullets please, what is CSRD?", d, session=f"s{d}"))
    await m.observe(obs("Put this one in a table for the slide", 15, session="s15"))
    r = await m.recall("u1", "q", T0 + timedelta(days=20), session_id="new")
    assert "bullet points (habit" in r.rendered
    assert "table" not in r.rendered  # one-off from an earlier session


async def test_consolidation_ignores_assistant_messages():
    llm = ScriptedChatModel()
    m = ConsolidationMemory(InMemoryStore(), llm, params=ProfileParams(), max_chars=2000)
    await m.observe(Observation("u1", "bullets", T0, "s", role="assistant"))
    assert llm.calls == 0


def test_backends_satisfy_protocol():
    assert isinstance(NoMemory(), MemoryBackend)
    assert isinstance(FullHistoryMemory(InMemoryStore(), recall_k=1, max_chars=10), MemoryBackend)


def test_factory_rejects_unknown_and_storeless():
    with pytest.raises(ValueError, match="unknown memory backend"):
        build_memory_backend("nope")
    with pytest.raises(ValueError, match="needs a BaseStore"):
        build_memory_backend("vector")
    assert build_memory_backend("none").name == "none"
    assert build_memory_backend("consolidation", store=InMemoryStore()).name == "consolidation"
