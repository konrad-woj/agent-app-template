"""LLM paraphrase pass, with a fake chat model (no network)."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from evals.decision_bench.generate.paraphrase import paraphrase
from evals.decision_bench.schemas import RoutingDataset, RoutingItem, load_label_set


def _dataset() -> RoutingDataset:
    items = [
        RoutingItem(id="t1", text="Define NNT.", label="none", source="template", review_status="draft"),
        RoutingItem(
            id="t2", text="Find studies on sepsis.", label="web_search", source="template", review_status="draft"
        ),
    ]
    return RoutingDataset(label_set=load_label_set("routing_tool@1"), items=items)


def test_rewrites_keep_label_and_provenance_and_drop_duplicates() -> None:
    llm = FakeListChatModel(
        responses=[
            '```json\n{"rewrites": ["What is the NNT?", "define nnt.", "NNT meaning?"]}\n```',
            "not json",
        ]
    )
    items, failed = paraphrase(_dataset(), llm, per_item=3)
    assert failed == ["t2"]
    assert [(i.id, i.text, i.label) for i in items] == [
        ("t1_p1", "What is the NNT?", "none"),
        ("t1_p2", "NNT meaning?", "none"),
    ]
    assert all(i.source == "paraphrase" and i.review_status == "draft" and "from:t1" in i.tags for i in items)


def test_per_item_caps_rewrites() -> None:
    llm = FakeListChatModel(responses=['{"rewrites": ["a1", "a2", "a3"]}', '{"rewrites": ["b1", "b2"]}'])
    items, _ = paraphrase(_dataset(), llm, per_item=1)
    assert [i.text for i in items] == ["a1", "b1"]
