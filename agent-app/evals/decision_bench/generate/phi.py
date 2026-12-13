"""Template generator for Track C PHI datasets: fake identifiers in clinical notes and chat messages.

Every identifier is fake by construction, and the structured ones come from ranges reserved for
fiction or documentation, so no generated value can belong to a real person:

- phone and fax: 555-0100 to 555-0199 (reserved for fictional use in the NANP)
- email, URL: example.com / example.org / example.net (RFC 2606)
- IP: 192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24 (RFC 5737)
- SSN: area 900–999, which the SSA never issues as an SSN, with a group number of 01–49, outside the
  IRS ITIN groups (50–65, 70–88, 90–92, 94–99), so it can't be a real ITIN either
- VIN: 17 valid VIN characters with a deliberately wrong check digit (position 9, 49 CFR 565.15), so it
  fails the validation every North American vehicle passes
- phone area codes: a valid NANP format (no x9x expansion codes, no N11 service codes)

Names and places are drawn from small pools, including adversarial ones from the plan: names
that are common words or months ("Hope", "April"), partial dates, MRNs embedded in words.
Items are written in the `[[label:value]]` / `{{kind:value}}` markup that schemas.parse_marked reads.
"""

from __future__ import annotations

import random
import string
from collections.abc import Callable

from evals.decision_bench.schemas import PhiItem, parse_marked

# VIN check digit (49 CFR 565.15): letters transliterate to these values; I, O and Q are not used.
VIN_CHARS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
_VIN_VALUES = dict(
    zip("ABCDEFGHJKLMNPRSTUVWXYZ", [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 7, 9, 2, 3, 4, 5, 6, 7, 8, 9], strict=True)
)
_VIN_WEIGHTS = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]
ITIN_GROUPS = frozenset([*range(50, 66), *range(70, 89), 90, 91, 92, *range(94, 100)])


def vin_check_digit(vin: str) -> str:
    """The check digit a valid North American VIN carries in position 9."""
    total = sum((int(c) if c.isdigit() else _VIN_VALUES[c]) * w for c, w in zip(vin, _VIN_WEIGHTS, strict=True))
    return "X" if total % 11 == 10 else str(total % 11)


def is_valid_nanp_area_code(area: str) -> bool:
    """NANP area codes are [2-9][0-8][0-9]; x9x is reserved for expansion and N11 codes are services."""
    return len(area) == 3 and area[0] in "23456789" and area[1] != "9" and area[1:] != "11"


FIRST_NAMES = ["Anna", "Daniel", "Priya", "Marcus", "Elena", "Tom", "Wei", "Fatima", "Lucas", "Grace"]
WORD_FIRST_NAMES = ["Hope", "Will", "Faith", "Rose", "Joy", "Dawn", "Mark", "Bill", "April", "June"]
LAST_NAMES = ["Novak", "Okafor", "Lindqvist", "Ramirez", "Chen", "Haddad", "Kowalski", "Brennan", "Patel", "Moreau"]
WORD_LAST_NAMES = ["Baker", "Young", "King", "Rivers", "Hill", "Moss", "Price", "Cook", "Love", "Bishop"]
CITIES = ["Fairview", "Riverton", "Oakdale", "Lakewood", "Greenville", "Millbrook", "Westfield", "Brookside"]
STREETS = ["Oak", "Maple", "Cedar", "Elm", "Pine", "Willow", "Harbor", "Mill"]
STREET_TYPES = ["Street", "Avenue", "Road", "Lane", "Drive"]
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
# (drug, a plausible dose for it), so generated notes read like real ones.
DRUG_DOSES = [
    ("metformin", "500 mg twice daily"),
    ("apixaban", "5 mg twice daily"),
    ("lisinopril", "10 mg once daily"),
    ("sertraline", "50 mg once daily"),
    ("atorvastatin", "20 mg at night"),
    ("levothyroxine", "75 micrograms daily"),
    ("insulin glargine", "20 units at bedtime"),
]
DRUGS = [drug for drug, _ in DRUG_DOSES]
CONDITIONS = ["type 2 diabetes", "atrial fibrillation", "hypertension", "COPD", "heart failure", "hypothyroidism"]
LABS = ["HbA1c 7.8%", "eGFR 54 mL/min", "BP 142/88 mmHg", "potassium 5.4 mmol/L", "LDL 3.1 mmol/L", "INR 2.6"]
DEVICES = ["pacemaker", "insulin pump", "CPAP machine", "cochlear implant"]


def P(label: str, value: str) -> str:
    """Mark a PHI span."""
    return f"[[{label}:{value}]]"


def K(kind: str, value: str) -> str:
    """Mark protected clinical text."""
    return f"{{{{{kind}:{value}}}}}"


class Fake:
    """Fake identifier factory bound to one RNG."""

    def __init__(self, rng: random.Random) -> None:
        self.r = rng

    def digits(self, n: int) -> str:
        return "".join(self.r.choices(string.digits, k=n))

    def first(self, adversarial: bool = False) -> str:
        return self.r.choice(WORD_FIRST_NAMES if adversarial else FIRST_NAMES)

    def last(self, adversarial: bool = False) -> str:
        return self.r.choice(WORD_LAST_NAMES if adversarial else LAST_NAMES)

    def full_name(self, adversarial: bool = False) -> str:
        return f"{self.first(adversarial)} {self.last(adversarial)}"

    def phone(self) -> str:
        area = self.r.choice([a for a in map(str, range(200, 1000)) if is_valid_nanp_area_code(a)])
        line = f"01{self.digits(2)}"
        return self.r.choice([f"({area}) 555-{line}", f"{area}-555-{line}", f"+1 {area} 555 {line}"])

    def email(self, first: str, last: str) -> str:
        return f"{first.lower()}.{last.lower()}@{self.r.choice(['example.com', 'example.org', 'example.net'])}"

    def ssn(self) -> str:
        return f"9{self.digits(2)}-{self.r.randint(1, 49):02d}-{self.r.randint(1, 9999):04d}"

    def mrn(self) -> str:
        return self.r.choice([self.digits(8), f"A-{self.digits(7)}", f"{self.digits(4)}-{self.digits(3)}"])

    def date(self, with_year: bool = True, years: tuple[int, int] = (2018, 2026)) -> str:
        """A visit-style date by default; pass `years` for birth dates."""
        y, m, d = self.r.randint(*years), self.r.randint(1, 12), self.r.randint(1, 28)
        if not with_year:
            return self.r.choice([f"{MONTHS[m - 1]} {d}", f"{m}/{d}", f"{d} {MONTHS[m - 1][:3]}"])
        return self.r.choice(
            [
                f"{m:02d}/{d:02d}/{y}",
                f"{y}-{m:02d}-{d:02d}",
                f"{MONTHS[m - 1]} {d}, {y}",
                f"{d} {MONTHS[m - 1][:3]} {y}",
            ]
        )

    def address(self) -> str:
        return f"{self.r.randint(2, 980)} {self.r.choice(STREETS)} {self.r.choice(STREET_TYPES)}"

    def zip(self) -> str:
        return self.digits(5)

    def ip(self) -> str:
        return f"{self.r.choice(['192.0.2', '198.51.100', '203.0.113'])}.{self.r.randint(1, 254)}"

    def url(self) -> str:
        slug = "".join(self.r.choices(string.ascii_lowercase + string.digits, k=10))
        return f"https://portal.example.org/patients/{slug}"

    def plan_id(self) -> str:
        return f"{''.join(self.r.choices(string.ascii_uppercase, k=3))}{self.digits(9)}"

    def account(self) -> str:
        return f"{self.digits(4)}-{self.digits(4)}-{self.digits(4)}"

    def licence(self) -> str:
        return f"{self.r.choice(string.ascii_uppercase)}{self.digits(3)}-{self.digits(4)}-{self.digits(4)}"

    def vin(self) -> str:
        chars = self.r.choices(VIN_CHARS, k=17)
        valid = vin_check_digit("".join(chars))
        chars[8] = self.r.choice([c for c in "0123456789X" if c != valid])  # never a valid VIN
        return "".join(chars)

    def serial(self) -> str:
        return f"{''.join(self.r.choices(string.ascii_uppercase, k=2))}-{self.digits(5)}"

    def drug_dose(self) -> str:
        drug, dose = self.r.choice(DRUG_DOSES)
        return f"{K('drug', drug)} {K('dose', dose)}"

    def age_over_89(self) -> str:
        return str(self.r.randint(90, 104))


Template = Callable[[Fake], tuple[str, list[str]]]  # -> (marked text, tags)


def _note_admission(f: Fake) -> tuple[str, list[str]]:
    first, last = f.first(), f.last()
    return (
        f"Patient {P('name', f'{first} {last}')}, DOB {P('date', f.date(years=(1935, 2005)))}, MRN {P('mrn', f.mrn())}, was admitted on "
        f"{P('date', f.date())} with {K('condition', f.r.choice(CONDITIONS))}. Started {f.drug_dose()}. Admission {K('lab_value', f.r.choice(LABS))}.",
        ["note"],
    )


def _note_discharge(f: Fake) -> tuple[str, list[str]]:
    return (
        f"Discharge summary for {P('name', f.full_name())} ({P('age_over_89', f.age_over_89())}-year-old). Lives at "
        f"{P('geo', f.address())}, {P('geo', f.r.choice(CITIES))} {P('geo', f.zip())}. Daughter "
        f"{P('name', f.full_name())} can be reached on {P('phone', f.phone())}. Follow-up for "
        f"{K('condition', f.r.choice(CONDITIONS))} in clinic.",
        ["note", "age_over_89"],
    )


def _note_referral(f: Fake) -> tuple[str, list[str]]:
    return (
        f"Referral from Dr. {P('name', f.last())} at {P('geo', f.r.choice(CITIES))} Medical Group, fax "
        f"{P('fax', f.phone())}. Patient {P('name', f.full_name())}, member ID {P('health_plan_id', f.plan_id())}, "
        f"{K('condition', f.r.choice(CONDITIONS))} since {K('year', str(f.r.randint(2005, 2024)))}.",
        ["note", "fax"],
    )


def _note_device(f: Fake) -> tuple[str, list[str]]:
    device = f.r.choice(DEVICES)
    return (
        f"{P('name', f.full_name())} reports alarms from their {device}, serial {P('device_id', f.serial())}. "
        f"Last download {P('date', f.date(with_year=False))}; {K('lab_value', f.r.choice(LABS))}.",
        ["note", "partial_date"],
    )


def _note_billing(f: Fake) -> tuple[str, list[str]]:
    return (
        f"Billing query: account {P('account_number', f.account())}, SSN on file {P('ssn', f.ssn())}. Patient "
        f"{P('name', f.full_name())} disputes the charge for {K('drug', f.r.choice(DRUGS))}.",
        ["note"],
    )


def _note_embedded_mrn(f: Fake) -> tuple[str, list[str]]:
    digits = f.digits(7)
    return (
        f"Labs for MRN{P('mrn', digits)} reviewed: {K('lab_value', f.r.choice(LABS))}, {K('lab_value', f.r.choice(LABS))}. "
        f"Seen by nurse {P('name', f.first())} on {P('date', f.date())}.",
        ["note", "embedded_mrn"],
    )


def _note_transport(f: Fake) -> tuple[str, list[str]]:
    return (
        f"Transport booked for {P('name', f.full_name())}: vehicle VIN {P('vehicle_id', f.vin())}, driver licence "
        f"{P('license_number', f.licence())}. Pickup at {P('geo', f.address())} on {P('date', f.date(with_year=False))}.",
        ["note", "partial_date"],
    )


def _note_portal(f: Fake) -> tuple[str, list[str]]:
    return (
        f"Portal login for {P('name', f.full_name())} from IP {P('ip_address', f.ip())}; record link "
        f"{P('url', f.url())}. Message concerned {f.drug_dose()}.",
        ["note"],
    )


def _chat_word_name(f: Fake) -> tuple[str, list[str]]:
    first, last = f.first(adversarial=True), f.last(adversarial=True)
    return (
        f"Hi, my name is {P('name', f'{first} {last}')} and my email is {P('email', f.email(first, last))}. "
        f"I was diagnosed with {K('condition', f.r.choice(CONDITIONS))} on {P('date', f.date(with_year=False))}. "
        f"What does the research say about {K('drug', f.r.choice(DRUGS))}?",
        ["chat", "common_word_name", "partial_date"],
    )


def _chat_relative(f: Fake) -> tuple[str, list[str]]:
    return (
        f"My grandmother {P('name', f.first(adversarial=True))} is {P('age_over_89', f.age_over_89())} and lives alone in "
        f"{P('geo', f.r.choice(CITIES))}. Are there studies on falls prevention for people her age?",
        ["chat", "common_word_name", "age_over_89"],
    )


def _chat_no_phi(f: Fake) -> tuple[str, list[str]]:
    return (
        f"What is the evidence for {f.drug_dose()} in "
        f"{K('condition', f.r.choice(CONDITIONS))}? A 2023 review reported {K('lab_value', f.r.choice(LABS))} as a target.",
        ["chat", "no_phi"],
    )


def _note_no_phi(f: Fake) -> tuple[str, list[str]]:
    return (
        f"Guideline summary: for {K('condition', f.r.choice(CONDITIONS))}, start {f.drug_dose()}; recheck {K('lab_value', f.r.choice(LABS))} after three months. Updated in "
        f"{K('year', str(f.r.randint(2018, 2026)))}.",
        ["note", "no_phi"],
    )


def _note_biometric(f: Fake) -> tuple[str, list[str]]:
    return (
        f"Pharmacy access for {P('name', f.full_name())} uses fingerprint template {P('biometric_id', f'FP-{f.digits(6)}')}; "
        f"staff badge {P('other_id', f.digits(5))}. Phone {P('phone', f.phone())}.",
        ["note"],
    )


TEMPLATES: list[Template] = [
    _note_admission,
    _note_discharge,
    _note_referral,
    _note_device,
    _note_billing,
    _note_embedded_mrn,
    _note_transport,
    _note_portal,
    _chat_word_name,
    _chat_relative,
    _chat_no_phi,
    _note_no_phi,
    _note_biometric,
]


def generate_phi(n: int, seed: int) -> list[PhiItem]:
    """`n` items rotating through the templates; deterministic for a given seed."""
    fake = Fake(random.Random(f"phi:{seed}"))
    items: list[PhiItem] = []
    for i in range(n):
        marked, tags = TEMPLATES[i % len(TEMPLATES)](fake)
        text, spans, protected = parse_marked(marked)
        items.append(
            PhiItem(
                id=f"phi_syn_{i + 1:04d}",
                text=text,
                spans=spans,
                protected=protected,
                source="template",
                review_status="draft",
                tags=["template", *tags],
            )
        )
    return items
