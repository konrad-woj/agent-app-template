"""Mapping each PHI model's own entity types onto phi_hipaa@1, as the plan asks before scoring.

A type maps to None when HIPAA Safe Harbor (and our stricter i2b2 rules) don't treat it as PHI,
e.g. gender, occupation, states and countries are dropped where the model separates them. Where a
model lumps PHI and non-PHI together (Vela's GPE covers cities and countries), the type is kept:
the bake-off is recall-first, and the extra spans show up as lower precision.

Ages are PHI only from 90 up, so an age span is kept only when its number is 90 or more (or it
says "nineties").
"""

from __future__ import annotations

import re

from evals.decision_bench.clients import ScoredSpan

OPENMED: dict[str, str | None] = {
    "first_name": "name",
    "last_name": "name",
    "user_name": "name",
    "company_name": "name",  # employers are PHI in the gold sets; hospitals then count as false positives
    "date": "date",
    "date_of_birth": "date",
    "date_time": "date",
    "time": None,
    "age": "age_over_89",
    "street_address": "geo",
    "city": "geo",
    "county": "geo",
    "postcode": "geo",
    "coordinate": "geo",
    "state": None,
    "country": None,
    "phone_number": "phone",
    "fax_number": "fax",
    "email": "email",
    "ssn": "ssn",
    "tax_id": "ssn",
    "medical_record_number": "mrn",
    "health_plan_beneficiary_number": "health_plan_id",
    "account_number": "account_number",
    "bank_routing_number": "account_number",
    "credit_debit_card": "account_number",
    "customer_id": "account_number",
    "certificate_license_number": "license_number",
    "license_plate": "vehicle_id",
    "vehicle_identifier": "vehicle_id",
    "device_identifier": "device_id",
    "mac_address": "device_id",
    "url": "url",
    "ipv4": "ip_address",
    "ipv6": "ip_address",
    "biometric_identifier": "biometric_id",
    "employee_id": "other_id",
    "unique_id": "other_id",
    "api_key": None,
    "password": None,
    "pin": None,
    "cvv": None,
    "swift_bic": None,
    "http_cookie": None,
    "blood_type": None,
    "education_level": None,
    "employment_status": None,
    "gender": None,
    "language": None,
    "occupation": None,
    "political_view": None,
    "race_ethnicity": None,
    "religious_belief": None,
    "sexuality": None,
}

VELA: dict[str, str | None] = {
    "PERSON": "name",
    "ORGANIZATION": "name",
    "DATE_TIME": "date",
    "AGE": "age_over_89",
    "GPE": "geo",
    "STREET_ADDRESS": "geo",
    "ZIP_CODE": "geo",
    "PHONE_NUMBER": "phone",
    "EMAIL_ADDRESS": "email",
    "US_SSN": "ssn",
    "IP_ADDRESS": "ip_address",
    "DOMAIN_NAME": "url",
    "US_DRIVER_LICENSE": "license_number",
    "CREDIT_CARD": "account_number",
    "IBAN_CODE": "account_number",
    "TITLE": None,
    "NRP": None,
}

_AGE_NUMBER = re.compile(r"\d+")


def is_phi_age(text: str) -> bool:
    numbers = [int(n) for n in _AGE_NUMBER.findall(text)]
    return any(n >= 90 for n in numbers) or "nineties" in text.lower()


def trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) past whitespace at either edge (token classifiers include a leading space)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def map_span(
    text: str, start: int, end: int, model_label: str, score: float, table: dict[str, str | None]
) -> ScoredSpan | None:
    """The phi_hipaa span for one model span, or None when it isn't PHI (or is only whitespace)."""
    if model_label not in table:
        raise ValueError(f"no phi_hipaa mapping for model label {model_label!r}")
    label = table[model_label]
    start, end = trim(text, start, end)
    if label is None or start == end or (label == "age_over_89" and not is_phi_age(text[start:end])):
        return None
    return ScoredSpan(start=start, end=end, label=label, score=score)


def merge_adjacent(text: str, spans: list[ScoredSpan], max_gap: int = 1) -> list[ScoredSpan]:
    """Join same-label spans separated by at most `max_gap` non-word characters.

    Phase 0 saw OpenMed split "+49 30 1234567" into two phone spans, and token classifiers split
    "Anna" / "Novak" into first and last names; one redaction should cover the whole value.
    """
    merged: list[ScoredSpan] = []
    for span in sorted(spans, key=lambda s: s.start):
        if merged:
            last = merged[-1]
            gap = text[last.end : span.start]
            if span.label == last.label and len(gap) <= max_gap and not any(c.isalnum() for c in gap):
                merged[-1] = ScoredSpan(last.start, max(last.end, span.end), last.label, min(last.score, span.score))
                continue
        merged.append(span)
    return merged
