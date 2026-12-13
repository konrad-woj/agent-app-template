"""Every PHI dataset (gold and synthetic) uses only fake identifiers and follows the annotation rules.

Format references (see evals/decision_bench/README.md, "Where the rules come from"):
- phones: 555-0100 to 555-0199 are reserved for fictional use in the NANP
- SSNs: the SSA never issues area 000, 666 or 900–999; the IRS uses 9xx with groups 50–65, 70–88,
  90–92 and 94–99 for ITINs, so a fake 9xx number must use another group
- VINs: position 9 is a check digit (49 CFR 565.15); a fake VIN must fail it
- IPs: RFC 5737 documentation blocks; domains: RFC 2606 reserved example domains
"""

import ipaddress
import re
from pathlib import Path

import pytest

from evals.decision_bench.generate.phi import ITIN_GROUPS, is_valid_nanp_area_code, vin_check_digit
from evals.decision_bench.schemas import DATASETS_DIR, PhiDataset, load_dataset

PHI_FILES = sorted(DATASETS_DIR.glob("phi.*.yaml"))
TEST_NETS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]
RESERVED_DOMAIN = r"(?:[\w-]+\.)*example\.(?:com|org|net)"
CUE_OR_TITLE = re.compile(
    r"^(?:DOB|MRN|SSN|fax|tel|Dr\.|Mr\.|Mrs\.|Ms\.|Nurse|member ID|policy|account|acct|serial|VIN|plate|licen[cs]e|aged?)\b",
    re.IGNORECASE,
)


def _values(path: Path, *labels: str) -> list[tuple[str, str]]:
    ds = load_dataset(path)
    assert isinstance(ds, PhiDataset)
    return [(i.id, i.text[s.start : s.end]) for i in ds.items for s in i.spans if s.label in labels]


def test_vin_check_digit_matches_the_published_worked_examples() -> None:
    assert vin_check_digit("1M8GDM9AXKP042788") == "X"  # Wikipedia's worked example
    assert vin_check_digit("1" * 17) == "1"  # seventeen 1s check to 1


@pytest.mark.parametrize(("area", "ok"), [("212", True), ("415", True), ("797", False), ("911", False), ("123", False)])
def test_nanp_area_codes(area: str, ok: bool) -> None:
    assert is_valid_nanp_area_code(area) is ok


@pytest.mark.parametrize("path", PHI_FILES, ids=lambda p: p.name)
class TestFakeIdentifiers:
    def test_phones_and_faxes_are_fictional_555_01xx(self, path: Path) -> None:
        for item_id, value in _values(path, "phone", "fax"):
            digits = re.sub(r"\D", "", value)
            digits = digits[1:] if len(digits) == 11 and digits[0] == "1" else digits
            assert re.fullmatch(r"\d{3}55501\d\d", digits), (item_id, value)
            assert is_valid_nanp_area_code(digits[:3]), (item_id, value)

    def test_ssns_can_be_neither_an_ssn_nor_an_itin(self, path: Path) -> None:
        for item_id, value in _values(path, "ssn"):
            area, group, serial = value.split("-")
            assert area in {"000", "666"} or area.startswith("9") or group == "00" or serial == "0000", (item_id, value)
            if area.startswith("9"):
                assert int(group) not in ITIN_GROUPS, (item_id, value)

    def test_vins_fail_the_check_digit(self, path: Path) -> None:
        for item_id, value in _values(path, "vehicle_id"):
            if len(value) == 17:
                assert not set(value) & set("IOQ"), (item_id, value)
                assert value[8] != vin_check_digit(value), (item_id, value)

    def test_emails_urls_and_ips_use_reserved_ranges(self, path: Path) -> None:
        for item_id, value in _values(path, "email"):
            assert re.fullmatch(rf"[^@\s]+@{RESERVED_DOMAIN}", value), (item_id, value)
        for item_id, value in _values(path, "url"):
            assert re.match(rf"https?://{RESERVED_DOMAIN}(?:/|$)", value), (item_id, value)
        for item_id, value in _values(path, "ip_address"):
            assert any(ipaddress.ip_address(value) in net for net in TEST_NETS), (item_id, value)


@pytest.mark.parametrize("path", PHI_FILES, ids=lambda p: p.name)
class TestAnnotationRules:
    def test_spans_have_no_cue_words_titles_or_edge_punctuation(self, path: Path) -> None:
        ds = load_dataset(path)
        assert isinstance(ds, PhiDataset)
        for item in ds.items:
            for span in item.spans:
                value = item.text[span.start : span.end]
                assert value == value.strip(), (item.id, value)
                initials = re.fullmatch(r"(?:[A-Z]\.)+", value)  # "J.R." keeps its final period
                assert initials or value[-1] not in ".,;:)", (item.id, value)
                assert not CUE_OR_TITLE.match(value), (item.id, value)

    def test_ages_are_over_89(self, path: Path) -> None:
        for item_id, value in _values(path, "age_over_89"):
            assert (value.isdigit() and int(value) >= 90) or value == "nineties", (item_id, value)
