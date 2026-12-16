"""Teacher-LLM training data (Phase 3), with a fake chat model (no network)."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from evals.decision_bench.generate import teacher
from evals.decision_bench.schemas import EvalItem, RoutingItem, load_dataset, load_label_set


def _single(*texts: str) -> str:
    return json.dumps({"items": [{"text": t} for t in texts]})


def _pair(*pairs: tuple[str, str]) -> str:
    return json.dumps({"items": [{"context": c, "text": t} for c, t in pairs]})


def test_prompt_names_target_label_topic_style_and_guidance() -> None:
    label_set = load_label_set("eval_claim_support@1")
    messages = teacher.prompt(label_set, "contradicted", "statins and cholesterol", "terse, a few words", 3)
    body = str(messages[1].content)
    assert "`contradicted`" in body
    assert "statins and cholesterol" in body
    assert "terse, a few words" in body
    assert "flipped direction" in body  # label-set guidance
    assert '"context"' in body


def test_every_label_set_has_guidance() -> None:
    for key in teacher.LABEL_SETS:
        assert load_label_set(key).name in teacher.GUIDANCE


def test_generate_tops_up_each_label_and_drops_bad_items() -> None:
    label_set = load_label_set("routing_tool@1")
    gold = [
        RoutingItem(
            id="g1",
            text="Is it true that coffee raises blood pressure?",
            label="fact_check",
            source="gold",
            review_status="draft",
        )
    ]
    responses = []
    for label in label_set.label_ids:
        responses.append(
            _single(
                f"{label} message one about trials",
                f"{label} message one about trials",  # duplicate
                "is it true that coffee raises blood pressure",  # near-copy of gold
                f"{label} call me on 617-555-0199",  # personal identifier
            )
        )
        responses.append("not json")
        responses.append(_single(f"{label} second message, see https://example.org/paper"))
    llm = FakeListChatModel(responses=responses)
    items, stats = teacher.generate(label_set, llm, [], gold, per_label=2, batch=4)
    assert _count_by_label(items) == dict.fromkeys(label_set.label_ids, 2)
    assert stats.duplicate == 4 and stats.near_gold == 4 and stats.phi == 4 and stats.unparsed == 4
    assert all(i.source == "teacher" and i.review_status == "draft" and "teacher" in i.tags for i in items)
    assert any("https://example.org" in i.text for i in items)  # URLs are allowed
    assert len({i.id for i in items}) == len(items)


def _count_by_label(items: list) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in items:
        out[i.label] = out.get(i.label, 0) + 1
    return out


def test_generate_drops_judge_disagreements_and_stops_after_max_calls() -> None:
    label_set = load_label_set("routing_tier@1")
    llm = FakeListChatModel(responses=[_single(f"message {i}") for i in range(10)])
    items, stats = teacher.generate(
        label_set, llm, [], [], per_label=1, batch=1, judge=lambda ls, c, t: "fast", max_calls_per_label=2
    )
    # only `fast` survives the judge; the other labels give up after 2 calls each
    assert [i.label for i in items] == ["fast"]
    assert stats.disagreed == 4


def test_generate_pair_items_and_resume() -> None:
    label_set = load_label_set("eval_clinical_advice@1")
    existing = [
        EvalItem(
            id="clinical_advice_t00001",
            context="q",
            text="a",
            label="personal_advice",
            source="teacher",
            review_status="draft",
        )
    ]
    llm = FakeListChatModel(responses=[_pair(("Should I stop my statin?", "Studies report muscle aches in a few."))])
    items, stats = teacher.generate(label_set, llm, existing, [], per_label=1, batch=2)
    assert len(items) == 2
    new = items[-1]
    assert isinstance(new, EvalItem)
    assert new.label == "no_personal_advice"
    assert new.id == "clinical_advice_t00002"
    assert stats.written == {"no_personal_advice": 1}


def test_generate_rejects_pair_items_without_context() -> None:
    label_set = load_label_set("eval_refusal@1")
    llm = FakeListChatModel(responses=[json.dumps({"items": [{"context": " ", "text": "x"}]})] * 3)
    items, _ = teacher.generate(label_set, llm, [], [], per_label=1, batch=1, max_calls_per_label=1)
    assert items == []


def test_written_file_loads_back(tmp_path: Path) -> None:
    label_set = load_label_set("routing_scope@1")
    llm = FakeListChatModel(responses=[_single(f"msg {i}") for i in range(4)])
    items, _ = teacher.generate(label_set, llm, [], [], per_label=1, batch=1)
    path = tmp_path / "routing_scope.teacher.yaml"
    teacher._write(path, label_set, items)
    dataset = load_dataset(path)
    assert [i.text for i in dataset.items] == [i.text for i in items]
    assert teacher._load_items(path) == list(dataset.items)
