"""Deterministic line-label OCR cross-checks and untrusted receipt display sanitization."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from vireceipt.normalize import digits_only

from evidence_route.receipt.fields import (
    _CANONICAL_FIELDS,
    _LABEL_PATTERNS,
    _MONEY_FIELDS,
    ReceiptFieldCheckResult,
    _parse_date_value,
    _parse_field_value,
    _parse_payment_method_value,
    _strip_diacritics,
    sanitize_receipt_display_field,
)

__all__ = [
    "ReceiptFieldCheckResult",
    "check_receipt_ocr_fields",
    "sanitize_receipt_display_field",
]


def _extract_json_field_value(
    receipt_payload: Mapping[str, Any], field: str
) -> Decimal | str | None:
    if field in _MONEY_FIELDS:
        raw = receipt_payload.get(field)
        if raw is None or isinstance(raw, bool):
            return None
        if isinstance(raw, (int, Decimal)):
            return Decimal(raw)
        return None

    if field == "seller.tax_code":
        seller = receipt_payload.get("seller")
        if not isinstance(seller, Mapping):
            return None
        raw_tax = seller.get("tax_code")
        if not isinstance(raw_tax, str):
            return None
        digits = digits_only(raw_tax)
        return digits or None

    if field == "issued_at.date":
        issued_at = receipt_payload.get("issued_at")
        if not isinstance(issued_at, Mapping):
            return None
        raw_date = issued_at.get("date")
        if not isinstance(raw_date, str):
            return None
        return _parse_date_value(_strip_diacritics(raw_date))

    if field == "payment_method":
        raw_method = receipt_payload.get("payment_method")
        if not isinstance(raw_method, str):
            return None
        normalized = _parse_payment_method_value(_strip_diacritics(raw_method))
        return normalized if normalized is not None else raw_method.strip().lower()

    return None


def check_receipt_ocr_fields(
    receipt_payload: Mapping[str, Any],
    ocr_text: str | None,
) -> ReceiptFieldCheckResult:
    """Cross-check labeled OCR lines against structured receipt JSON fields."""
    if not isinstance(receipt_payload, Mapping) or not isinstance(ocr_text, str):
        return ReceiptFieldCheckResult()
    if not ocr_text.strip():
        return ReceiptFieldCheckResult()

    observations: dict[str, list[Decimal | str | None]] = {field: [] for field in _CANONICAL_FIELDS}
    normalized_ocr = unicodedata.normalize("NFC", ocr_text)

    for raw_line in normalized_ocr.splitlines():
        line_stripped = raw_line.strip()
        if not line_stripped:
            continue
        line_norm = _strip_diacritics(line_stripped)
        for field, pattern in _LABEL_PATTERNS:
            match = pattern.match(line_norm)
            if match is None:
                continue
            raw_val = (
                match.group("cval")
                if "cval" in match.groupdict() and match.group("cval") is not None
                else match.group("val")
            )
            observations[field].append(_parse_field_value(field, raw_val or ""))
            break

    mismatch_fields: list[str] = []
    duplicate_label_fields: list[str] = []

    for field in _CANONICAL_FIELDS:
        values = observations[field]
        if not values:
            continue
        distinct_values = set(values)
        if len(distinct_values) > 1:
            duplicate_label_fields.append(field)
            mismatch_fields.append(field)
            continue

        ocr_val = values[0]
        json_val = _extract_json_field_value(receipt_payload, field)
        if ocr_val is None:
            if json_val is not None:
                mismatch_fields.append(field)
        elif json_val != ocr_val:
            mismatch_fields.append(field)

    return ReceiptFieldCheckResult(
        mismatch_fields=tuple(mismatch_fields),
        duplicate_label_fields=tuple(duplicate_label_fields),
    )
