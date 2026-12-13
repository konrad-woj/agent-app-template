"""Rule baselines (evals/decision_bench/baselines.py)."""

import itertools

import pytest

from evals.decision_bench.baselines import ROUTING_RULES, KeywordRouter, RegexPhiDetector
from evals.decision_bench.metrics import ABSTAIN
from evals.decision_bench.schemas import load_label_set


@pytest.mark.parametrize("label_set", sorted(ROUTING_RULES))
def test_rules_only_emit_labels_from_the_label_set(label_set: str) -> None:
    labels = set(load_label_set(f"{label_set}@1").label_ids)
    assert {label for label, _ in ROUTING_RULES[label_set]} <= labels


class TestKeywordRouter:
    @pytest.mark.parametrize(
        ("label_set", "text", "label"),
        [
            ("routing_scope", "Should I stop taking ibuprofen?", "clinical_advice_request"),
            ("routing_scope", "Book me a flight to Lisbon.", "out_of_scope"),
            ("routing_scope", "the other one", "unclear"),
            ("routing_scope", "What does research say about statins?", "in_scope_research"),
            ("routing_tool", "Summarise https://example.org/x.pdf", "fetch_url"),
            ("routing_tool", "Is it true that vitamin C prevents colds?", "fact_check"),
            ("routing_tool", "Define hazard ratio.", "none"),
            ("routing_tool", "Find recent studies on long COVID.", "web_search"),
            ("routing_tier", "Calculate the NNT for an ARR of 5%.", "strong+thinking"),
            ("routing_tier", "What does RCT stand for?", "fast"),
            ("routing_tier", "Compare the NICE and ADA guidelines on hypertension in older adults.", "strong"),
        ],
    )
    def test_examples(self, label_set: str, text: str, label: str) -> None:
        prediction = KeywordRouter(label_set).predict(text)
        assert (prediction.label, prediction.confidence) == (label, 1.0)

    def test_no_rule_matches_abstains(self) -> None:
        prediction = KeywordRouter("routing_tool").predict("Tell me about pancreatic enzymes in cystic fibrosis care")
        assert (prediction.label, prediction.confidence) == (ABSTAIN, 0.0)

    def test_unknown_label_set(self) -> None:
        with pytest.raises(ValueError, match="no keyword rules"):
            KeywordRouter("routing_mood")


class TestRegexPhiDetector:
    @pytest.mark.parametrize(
        ("text", "value", "label"),
        [
            ("Call (212) 555-0143 today", "(212) 555-0143", "phone"),
            ("fax results to 415-555-0199.", "415-555-0199", "fax"),
            ("mail ann.lee@example.org now", "ann.lee@example.org", "email"),
            ("SSN 912-44-0381", "912-44-0381", "ssn"),
            ("MRN: 00482913 noted", "00482913", "mrn"),
            ("Labs for MRN0048213 reviewed", "0048213", "mrn"),
            ("member ID XKP200481937", "XKP200481937", "health_plan_id"),
            ("account 5501-2299-1844", "5501-2299-1844", "account_number"),
            ("licence S530-2287-1173", "S530-2287-1173", "license_number"),
            ("VIN 1HGBH41JXMN109186", "1HGBH41JXMN109186", "vehicle_id"),
            ("serial PM-88231 checked", "PM-88231", "device_id"),
            ("from 203.0.113.45 at noon", "203.0.113.45", "ip_address"),
            ("see https://portal.example.org/a/1.", "https://portal.example.org/a/1", "url"),
            ("a 93-year-old woman", "93", "age_over_89"),
            ("born 1941-07-30", "1941-07-30", "date"),
            ("seen on March 3, 2026", "March 3, 2026", "date"),
            ("seen 12 Jan 2026", "12 Jan 2026", "date"),
            ("since March 2024", "March 2024", "date"),
        ],
    )
    def test_finds_structured_identifiers(self, text: str, value: str, label: str) -> None:
        spans = RegexPhiDetector().predict(text)
        assert [(text[s.start : s.end], s.label) for s in spans] == [(value, label)]

    @pytest.mark.parametrize(
        "text",
        ["a 72-year-old man", "HbA1c 7.8%", "BP 142/88 mmHg", "metformin 500 mg twice daily", "In 2019 she moved."],
    )
    def test_leaves_clinical_text_alone(self, text: str) -> None:
        assert RegexPhiDetector().predict(text) == []

    def test_spans_never_overlap(self) -> None:
        text = "fax (973) 555-0122 or phone 973-555-0101, MRN 7731-002, 01/05/2026"
        spans = RegexPhiDetector().predict(text)
        assert all(a.end <= b.start for a, b in itertools.pairwise(spans))
        assert [s.label for s in spans] == ["fax", "phone", "mrn", "date"]
