"""Synthetic generators: deterministic, fake-only, and the committed files match a fresh run."""

import ipaddress
import re
from pathlib import Path

import pytest

from evals.decision_bench.generate import SYNTHETIC, write_synthetic
from evals.decision_bench.generate.phi import generate_phi
from evals.decision_bench.generate.routing import TEMPLATES, generate_routing
from evals.decision_bench.schemas import DATASETS_DIR, load_dataset, load_label_set

RESERVED_IPS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]


def test_committed_synthetic_files_match_a_fresh_generation(tmp_path: Path) -> None:
    for path in write_synthetic(tmp_path):
        committed = DATASETS_DIR / path.name
        assert committed.read_text() == path.read_text(), (
            f"{committed.name} is stale: run `uv run python -m evals.decision_bench.generate`"
        )
    assert {p.name for p in tmp_path.iterdir()} == set(SYNTHETIC)


class TestRouting:
    @pytest.mark.parametrize("label_set", sorted(TEMPLATES))
    def test_templates_cover_the_label_set_exactly(self, label_set: str) -> None:
        assert set(TEMPLATES[label_set]) == set(load_label_set(f"{label_set}@1").label_ids)

    def test_same_seed_same_items_other_seed_differs(self) -> None:
        a = generate_routing("routing_tool", 10, seed=1)
        assert a == generate_routing("routing_tool", 10, seed=1)
        assert [i.text for i in a] != [i.text for i in generate_routing("routing_tool", 10, seed=2)]

    def test_texts_are_unique_and_balanced(self) -> None:
        items = generate_routing("routing_scope", 12, seed=0)
        assert len({i.text for i in items}) == len(items) == 12 * 4

    def test_asking_for_more_than_the_templates_can_make_raises(self) -> None:
        with pytest.raises(ValueError, match="distinct texts"):
            generate_routing("routing_scope", 500, seed=0)

    def test_unknown_label_set(self) -> None:
        with pytest.raises(ValueError, match="no templates"):
            generate_routing("routing_mood", 1, seed=0)


class TestPhi:
    ITEMS = generate_phi(130, seed=0)

    def test_deterministic(self) -> None:
        assert generate_phi(20, seed=3) == generate_phi(20, seed=3)

    def test_every_label_appears(self) -> None:
        seen = {s.label for item in self.ITEMS for s in item.spans}
        assert seen == set(load_label_set("phi_hipaa@1").label_ids)

    def _values(self, label: str) -> list[str]:
        return [i.text[s.start : s.end] for i in self.ITEMS for s in i.spans if s.label == label]

    def test_phone_and_fax_numbers_are_in_the_fictional_555_01xx_range(self) -> None:
        for value in self._values("phone") + self._values("fax"):
            assert re.search(r"555[ -]01\d\d$", value), value

    def test_emails_and_urls_use_reserved_example_domains(self) -> None:
        for value in self._values("email"):
            assert value.rsplit("@", 1)[1] in {"example.com", "example.org", "example.net"}
        for value in self._values("url"):
            assert value.startswith("https://portal.example.org/")

    def test_ips_are_documentation_addresses(self) -> None:
        for value in self._values("ip_address"):
            assert any(ipaddress.ip_address(value) in net for net in RESERVED_IPS), value

    def test_ssns_use_never_issued_area_numbers(self) -> None:
        for value in self._values("ssn"):
            assert re.fullmatch(r"9\d\d-\d\d-\d{4}", value), value

    def test_ages_are_over_89(self) -> None:
        assert all(int(v) >= 90 for v in self._values("age_over_89"))

    def test_synthetic_file_round_trips_through_the_loader(self) -> None:
        ds = load_dataset(DATASETS_DIR / "phi.synthetic.yaml")
        assert [i.text for i in ds.items] == [i.text for i in self.ITEMS]
