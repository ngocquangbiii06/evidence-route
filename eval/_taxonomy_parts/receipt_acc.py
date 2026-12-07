"""Receipt per-field and mismatch-detection accuracy sub-metric for ``eval.taxonomy``."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from vireceipt.verify import verify_receipt

from eval._taxonomy_parts.models import (
    _dedupe_preserve_order,
    _normalize_date_str,
    _normalize_text,
    _to_decimal_safe,
)
from evidence_route.contracts import EvidenceItem

_RECEIPT_EVIDENCE_ID_RE = re.compile(r"^EV_REC_(r\d{4})_([a-z0-9_]+)\Z", re.IGNORECASE)
_RECEIPT_FIELD_ALIASES: dict[str, str] = {
    "total": "total",
    "subtotal": "subtotal",
    "discount": "discount",
    "vat": "vat",
    "currency": "currency",
    "date": "date",
    "issued_date": "date",
    "issued_at.date": "date",
    "payment_method": "payment_method",
    "seller_name": "seller_name",
    "seller.name": "seller_name",
    "tax_code": "tax_code",
    "seller_tax_code": "tax_code",
    "seller.tax_code": "tax_code",
    "mst": "tax_code",
}
_CORE_RECEIPT_FIELDS: tuple[str, ...] = (
    "total",
    "currency",
    "date",
    "payment_method",
    "seller_name",
)
_ALL_RECEIPT_FIELDS: tuple[str, ...] = (
    "total",
    "subtotal",
    "discount",
    "vat",
    "currency",
    "date",
    "payment_method",
    "seller_name",
    "tax_code",
)
_NUMERIC_RECEIPT_FIELDS: frozenset[str] = frozenset({"total", "subtotal", "discount", "vat"})


def _normalize_receipt_field_key(raw: str) -> str:
    low = _normalize_text(raw)
    return _RECEIPT_FIELD_ALIASES.get(low, low)


def _parse_receipt_ev_id(ev: EvidenceItem) -> tuple[str, str] | None:
    match = _RECEIPT_EVIDENCE_ID_RE.fullmatch(ev.evidence_id)
    if match is not None:
        return match.group(1).lower(), _normalize_receipt_field_key(match.group(2))
    if ev.source_ref.startswith("receipt:"):
        rest = ev.source_ref[len("receipt:") :]
        rid, sep, field_part = rest.partition("#")
        if sep and rid.strip() and field_part.strip():
            return rid.strip().lower(), _normalize_receipt_field_key(field_part)
    return None


def _decimal_to_plain_str(val: Decimal) -> str:
    if val == val.to_integral_value():
        return str(val.to_integral_value())
    return format(val.normalize(), "f")


def _receipt_field_value_matches(
    field_name: str,
    expected: Any,
    actual: Decimal | str | None,
) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False

    if field_name in _NUMERIC_RECEIPT_FIELDS:
        exp_dec = _to_decimal_safe(expected)
        act_dec = _to_decimal_safe(actual)
        return exp_dec is not None and act_dec is not None and exp_dec == act_dec

    if field_name == "date":
        exp_date = _normalize_date_str(str(expected))
        act_date = _normalize_date_str(str(actual))
        return exp_date is not None and act_date is not None and exp_date == act_date

    act_str = _decimal_to_plain_str(actual) if isinstance(actual, Decimal) else str(actual)
    if field_name == "tax_code":
        return re.sub(r"\s+", "", str(expected)) == re.sub(r"\s+", "", act_str)

    return _normalize_text(str(expected)) == _normalize_text(act_str)


def _compute_fallback_vireceipt_issues(
    fixture_payload: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> list[str]:
    ocr_text = fixture_payload.get("ocr_text")
    verification = verify_receipt(
        dict(receipt),
        ocr_text=ocr_text if isinstance(ocr_text, str) else None,
    )
    raw_allow = fixture_payload.get("allow_ungrounded_fields", [])
    allow_ungrounded = (
        {str(f).strip() for f in raw_allow if str(f).strip()}
        if isinstance(raw_allow, list)
        else set()
    )
    vireceipt_codes: list[str] = []
    for issue in verification.issues:
        code = _normalize_text(issue.code)
        if code == "not_grounded" and allow_ungrounded:
            unsupported = set(verification.grounding.unsupported_fields)
            if unsupported.issubset(allow_ungrounded):
                continue
        vireceipt_codes.append(code)
    return _dedupe_preserve_order(vireceipt_codes)


def _extract_fixture_ground_truth(
    fixture_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], list[str], bool]:
    """Extract (field_values, field_mismatches, vireceipt_issues, expected_review) from fixture."""
    receipt = fixture_payload.get("receipt")
    if not isinstance(receipt, Mapping):
        return {}, [], [], False

    seller = receipt.get("seller") if isinstance(receipt.get("seller"), Mapping) else {}
    issued_at = receipt.get("issued_at") if isinstance(receipt.get("issued_at"), Mapping) else {}

    field_values: dict[str, Any] = {
        "total": receipt.get("total"),
        "subtotal": receipt.get("subtotal"),
        "discount": receipt.get("discount"),
        "vat": receipt.get("vat"),
        "currency": receipt.get("currency"),
        "date": issued_at.get("date") if isinstance(issued_at, Mapping) else None,
        "payment_method": receipt.get("payment_method"),
        "seller_name": seller.get("name") if isinstance(seller, Mapping) else None,
        "tax_code": seller.get("tax_code") if isinstance(seller, Mapping) else None,
    }

    raw_mismatches = fixture_payload.get("expected_field_mismatches", [])
    expected_mismatches = (
        [_normalize_receipt_field_key(str(f)) for f in raw_mismatches if str(f).strip()]
        if isinstance(raw_mismatches, list)
        else []
    )

    raw_issues = fixture_payload.get("expected_vireceipt_issues", [])
    expected_issues = (
        [_normalize_text(str(code)) for code in raw_issues if str(code).strip()]
        if isinstance(raw_issues, list)
        else []
    )

    if not expected_issues and not expected_mismatches:
        expected_issues = _compute_fallback_vireceipt_issues(fixture_payload, receipt)

    expected_review = bool(expected_mismatches or expected_issues)
    return (
        field_values,
        _dedupe_preserve_order(expected_mismatches),
        expected_issues,
        expected_review,
    )


def _warning_mentions_key(key: str, signals: Sequence[str]) -> bool:
    norm_key = _normalize_receipt_field_key(key)
    key_variants = {norm_key}
    for alias, target in _RECEIPT_FIELD_ALIASES.items():
        if target == norm_key:
            key_variants.add(alias)

    for raw in signals:
        low = _normalize_text(raw)
        if not low:
            continue
        tokens = set(re.split(r"[^a-z0-9_.]+", low))
        if any(var == low or var in tokens for var in key_variants):
            return True
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(var)}(?![a-z0-9])", low) for var in key_variants
        ):
            return True
    return False
