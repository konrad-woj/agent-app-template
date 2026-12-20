"""memory_recall / memory_write nodes and their wiring into the graph."""

from datetime import datetime
from unittest.mock import MagicMock

from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from app.graph.nodes._memory_context import with_user_memory
from app.graph.nodes.memory import make_memory_recall_node, make_memory_write_node
from app.graph.workflow import _build_graph, _NullGuard
from app.memory.backends.store import FullHistoryMemory
from app.memory.base import MemoryRecall, NoMemory, Observation

CONFIG = {"configurable": {"thread_id": "t1"}}


class Recorder(NoMemory):
    name = "recorder"

    def __init__(self, fail: bool = False):
        self.observed: list[Observation] = []
        self.fail = fail

    async def observe(self, obs):
        if self.fail:
            raise RuntimeError("down")
        self.observed.append(obs)

    async def recall(self, user_id, query, at, session_id=None):
        if self.fail:
            raise RuntimeError("down")
        return MemoryRecall(rendered=f"- memory for {user_id} about {query} in {session_id}")


def state(**kw):
    return {"messages": [HumanMessage(content="What is DORA?")], "question": "What is DORA?", **kw}


async def test_recall_sets_memory_context_with_thread_as_session():
    out = await make_memory_recall_node(Recorder())(state(user_id="u1"), CONFIG)
    assert out == {"memory_context": "- memory for u1 about What is DORA? in t1"}


async def test_recall_without_user_or_on_failure_is_empty():
    assert await make_memory_recall_node(Recorder())(state(), CONFIG) == {"memory_context": ""}
    assert await make_memory_recall_node(Recorder(fail=True))(state(user_id="u1"), CONFIG) == {"memory_context": ""}


async def test_write_records_question_and_skips_blocked_turns():
    rec = Recorder()
    await make_memory_write_node(rec)(state(user_id="u1", status="done"), CONFIG)
    await make_memory_write_node(rec)(state(user_id="u1", status="blocked"), CONFIG)
    await make_memory_write_node(rec)(state(status="done"), CONFIG)
    assert [(o.user_id, o.text, o.session_id) for o in rec.observed] == [("u1", "What is DORA?", "t1")]
    assert isinstance(rec.observed[0].at, datetime)


async def test_write_failure_does_not_raise():
    assert await make_memory_write_node(Recorder(fail=True))(state(user_id="u1", status="done"), CONFIG) == {}


def test_with_user_memory_appends_block_only_when_present():
    assert with_user_memory("Q", {}) == "Q"
    assert with_user_memory("Q", {"memory_context": "  "}) == "Q"
    out = with_user_memory("Q", {"memory_context": "- answer format: table"})
    assert out.startswith("Q") and "ABOUT THIS USER" in out and "- answer format: table" in out


def _nodes(memory) -> set[str]:
    return set(_build_graph(MagicMock(), [], _NullGuard(), None, None, memory).compile().get_graph().nodes)


def test_memory_nodes_only_when_backend_configured():
    assert {"memory_recall", "memory_write"} <= _nodes(FullHistoryMemory(InMemoryStore(), recall_k=1, max_chars=10))
    assert not {"memory_recall", "memory_write"} & _nodes(NoMemory())
    assert not {"memory_recall", "memory_write"} & _nodes(None)


def test_memory_edges_sit_between_guards_and_planner_and_end():
    builder = _build_graph(MagicMock(), [], _NullGuard(), None, None, Recorder())
    assert ("memory_recall", "planner") in builder.edges and ("memory_write", "__end__") in builder.edges
    ok = {"status": "done", "dead_letter": None}
    (input_route,) = builder.branches["input_guard"].values()
    (output_route,) = builder.branches["output_guard"].values()
    assert input_route.path.invoke(ok) == "memory_recall"
    assert input_route.path.invoke({"status": "blocked"}) == "__end__"
    assert output_route.path.invoke(ok) == "memory_write"
    assert output_route.path.invoke({"dead_letter": {"x": 1}}) == "dead_letter"
