"""Label sets, the PHI markup format and dataset validation (evals/decision_bench/schemas.py)."""

from pathlib import Path

import pytest

from evals.decision_bench.schemas import (
    DATASETS_DIR,
    LABEL_SETS_DIR,
    PhiDataset,
    RoutingDataset,
    Span,
    load_dataset,
    load_label_set,
    parse_marked,
    to_marked,
)


class TestMarkup:
    def test_parse_computes_offsets_for_phi_and_protected_spans(self) -> None:
        text, spans, protected = parse_marked("Pt [[name:Ann Lee]] on {{drug:metformin}} since [[date:3/4]].")
        assert text == "Pt Ann Lee on metformin since 3/4."
        assert [(text[s.start : s.end], s.label) for s in spans] == [("Ann Lee", "name"), ("3/4", "date")]
        assert [(text[s.start : s.end], s.label) for s in protected] == [("metformin", "drug")]

    def test_value_may_contain_colons(self) -> None:
        text, spans, _ = parse_marked("see [[url:https://example.org/a:b]]")
        assert text[spans[0].start : spans[0].end] == "https://example.org/a:b"

    @pytest.mark.parametrize("marked", ["[[name:Ann", "Ann]]", "{{drug:x}", "[[Name:Ann]]"])
    def test_malformed_markup_raises(self, marked: str) -> None:
        with pytest.raises(ValueError, match="markup"):
            parse_marked(marked)

    def test_round_trip(self) -> None:
        marked = "[[name:Hope]] takes {{drug:apixaban}} {{dose:5 mg}}; call [[phone:(212) 555-0143]]"
        assert to_marked(*parse_marked(marked)) == marked

    def test_no_markup(self) -> None:
        assert parse_marked("plain text") == ("plain text", [], [])


class TestLabelSets:
    @pytest.mark.parametrize("path", sorted(LABEL_SETS_DIR.glob("*.yaml")), ids=lambda p: p.name)
    def test_every_label_set_loads_under_its_file_name(self, path: Path) -> None:
        name, version = path.stem.split(".v")
        assert load_label_set(f"{name}@{version}").key == f"{name}@{version}"

    @pytest.mark.parametrize("ref", ["routing_scope", "routing_scope@x", "@1", "nope@1"])
    def test_bad_reference_raises(self, ref: str) -> None:
        with pytest.raises(ValueError):
            load_label_set(ref)


class TestSpan:
    def test_empty_span_rejected(self) -> None:
        with pytest.raises(ValueError):
            Span(start=3, end=3, label="name")


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "ds.yaml"
    path.write_text(body)
    return path


ROUTING_HEADER = "label_set: routing_tool@1\nsource: gold\nreview_status: draft\nitems:\n"
PHI_HEADER = "label_set: phi_hipaa@1\nsource: gold\nreview_status: draft\nitems:\n"


class TestLoadDataset:
    def test_file_level_defaults_apply_and_items_can_override(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            ROUTING_HEADER
            + "  - {id: a, text: 'Define NNT.', label: none}\n"
            + "  - {id: b, text: 'Define RCT.', label: none, review_status: reviewed}\n",
        )
        ds = load_dataset(path)
        assert isinstance(ds, RoutingDataset)
        assert [(i.source, i.review_status) for i in ds.items] == [("gold", "draft"), ("gold", "reviewed")]

    @pytest.mark.parametrize(
        ("items", "match"),
        [
            ("  - {id: a, text: 'x', label: search}\n", r"item a: label 'search' is not in routing_tool@1"),
            ("  - {id: a, text: 'x', label: none}\n  - {id: a, text: 'y', label: none}\n", "item a: duplicate id"),
            ("  - {id: a, text: '', label: none}\n", "item a"),
            ("  - {id: a, text: 'x', label: none, colour: red}\n", "item a"),
        ],
    )
    def test_routing_errors_name_file_and_item(self, tmp_path: Path, items: str, match: str) -> None:
        with pytest.raises(ValueError, match=rf"ds\.yaml: .*{match}"):
            load_dataset(_write(tmp_path, ROUTING_HEADER + items))

    @pytest.mark.parametrize(
        ("marked", "match"),
        [
            ("'[[person:Ann]]'", "PHI label 'person'"),
            ("'{{medicine:x}}'", "protected kind 'medicine'"),
            ("'no markup but [[broken'", "markup"),
        ],
    )
    def test_phi_errors(self, tmp_path: Path, marked: str, match: str) -> None:
        with pytest.raises(ValueError, match=rf"item p1: .*{match}"):
            load_dataset(_write(tmp_path, PHI_HEADER + f"  - {{id: p1, marked: {marked}}}\n"))

    def test_phi_item_without_marked_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="needs `marked`"):
            load_dataset(_write(tmp_path, PHI_HEADER + "  - {id: p1, text: 'x'}\n"))

    @pytest.mark.parametrize(
        "body",
        ["", "items: []\n", "label_set: unknown@1\nitems: [{id: a}]\n", "label_set: routing_tool@1\nitems: []\n"],
    )
    def test_bad_files_raise_with_path(self, tmp_path: Path, body: str) -> None:
        with pytest.raises(ValueError, match=r"ds\.yaml"):
            load_dataset(_write(tmp_path, body))


class TestCommittedDatasets:
    @pytest.mark.parametrize("path", sorted(DATASETS_DIR.glob("*.yaml")), ids=lambda p: p.name)
    def test_every_dataset_validates(self, path: Path) -> None:
        assert load_dataset(path).items

    @pytest.mark.parametrize("path", sorted(DATASETS_DIR.glob("*.gold.yaml")), ids=lambda p: p.name)
    def test_gold_sets_are_gold_and_cover_every_label(self, path: Path) -> None:
        ds = load_dataset(path)
        assert {i.source for i in ds.items} == {"gold"}
        if isinstance(ds, PhiDataset):
            seen = {s.label for i in ds.items for s in i.spans}
            assert any(not i.spans for i in ds.items), "a PHI gold set needs documents without PHI"
        else:
            seen = {i.label for i in ds.items}
        assert seen == set(ds.label_set.label_ids)

    def test_ids_are_unique_across_all_datasets(self) -> None:
        ids = [i.id for p in DATASETS_DIR.glob("*.yaml") for i in load_dataset(p).items]
        assert len(ids) == len(set(ids))
