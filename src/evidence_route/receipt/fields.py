"""Deterministic line-label OCR cross-checks and untrusted receipt display sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from vireceipt.normalize import digits_only, parse_money

from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import (
    sanitize_receipt_display_field as sanitize_receipt_display_field,
)

_CANONICAL_FIELDS: tuple[str, ...] = (
    "subtotal",
    "discount",
    "vat",
    "total",
    "seller.tax_code",
    "issued_at.date",
    "payment_method",
)

_MONEY_FIELDS: frozenset[str] = frozenset({"subtotal", "discount", "vat", "total"})
_PCT_QUALIFIED_MONEY_FIELDS: frozenset[str] = frozenset({"discount", "vat"})

_PCT_SUFFIX = r"(?:\s*\(\s*\d+(?:[.,]\d+)?\s*%\s*\)|\s+\d+(?:[.,]\d+)?\s*%)?"
_LEADING_PCT_RE = re.compile(r"^\(?\s*\d+(?:[.,]\d+)?\s*%\s*\)?(?:\s*[-:/]\s*|\s+)")

_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("subtotal", re.compile(r"^tam\s+tinh(?:\s*:\s*(?P<cval>.*)|\s+(?=[+-]?\d)(?P<val>.+))$")),
    (
        "discount",
        re.compile(
            rf"^(?:giam\s+gia|chiet\s+khau){_PCT_SUFFIX}"
            r"(?:\s*:\s*(?P<cval>.*)|\s+(?=[+-]?\d)(?P<val>.+))$"
        ),
    ),
    (
        "vat",
        re.compile(
            rf"^(?:vat|thue\s+gtgt){_PCT_SUFFIX}(?:\s*:\s*(?P<cval>.*)|\s+(?=[+-]?\d)(?P<val>.+))$"
        ),
    ),
    (
        "total",
        re.compile(
            r"^tong\s+(?:cong|tien)(?:\s+thanh\s+toan)?"
            r"(?:\s*:\s*(?P<cval>.*)|\s+(?=[+-]?\d)(?P<val>.+))$"
        ),
    ),
    (
        "seller.tax_code",
        re.compile(r"^(?:mst|ma\s+so\s+thue)(?:\s*:\s*(?P<cval>.*)|\s+(?=\d)(?P<val>.+))$"),
    ),
    (
        "issued_at.date",
        re.compile(
            r"^ngay(?:\s+(?:lap|hoa\s+don|xuat|ban|giao\s+dich|chung\s+tu))?"
            r"(?:\s*:\s*(?P<cval>.*)|\s+(?=\d)(?P<val>.+))$"
        ),
    ),
    (
        "payment_method",
        re.compile(
            r"^(?:hinh|phuong)\s+thuc\s+thanh\s+toan(?:\s*:\s*(?P<cval>.*)|\s+(?P<val>.+))$"
        ),
    ),
)

_MONEY_TOKEN_RE = re.compile(
    r"^[+-]?\s*(?:\d{1,3}(?:[.,]\d{3})+(?:[ \u00a0]\d{3})*|\d+(?:[ \u00a0]\d{3})*|\d+)"
    r"(?:\s*(?:vnd|dong|d|₫|k)(?!\w))?(?![%\d]|[.,]\d)"
)
_TAX_CODE_TOKEN_RE = re.compile(r"^(\d(?:[ -]?\d){3,20})(?=\s{2,}|\s+[^\d\s-]|[^\d -]|$)")
_ISO_DATE_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_VN_DATE_RE = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)")
_VN_PROSE_DATE_RE = re.compile(r"^(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(\d{4})(?!\d)")

_PAYMENT_METHOD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(?:vi\s+dien\s+tu|e[_\s-]?wallet|momo|zalopay)\b"), "e_wallet"),
    (re.compile(r"^(?:chuyen\s+khoan|bank[_\s-]?transfer)\b"), "bank_transfer"),
    (re.compile(r"^(?:tien\s+mat|cash)\b"), "cash"),
    (
        re.compile(
            r"^(?:the(?:\s+(?:ngan\s+hang|tin\s+dung|ghi\s+no|atm))?|card|(?:credit|debit)\s+card)\b"
        ),
        "card",
    ),
)


@dataclass(frozen=True)
class ReceiptFieldCheckResult:
    """Result of cross-checking labeled OCR lines against structured receipt JSON."""

    mismatch_fields: tuple[str, ...] = ()
    duplicate_label_fields: tuple[str, ...] = ()


_strip_diacritics = fold_ascii


def _parse_money_value(raw_val: str, *, allow_leading_pct: bool) -> Decimal | None:
    text = raw_val.strip()
    if allow_leading_pct:
        stripped = _LEADING_PCT_RE.sub("", text, count=1).strip()
        if stripped:
            text = stripped
    match = _MONEY_TOKEN_RE.match(text)
    if match is None:
        return None
    parsed = parse_money(match.group(0))
    return Decimal(parsed) if parsed is not None else None


def _parse_tax_code_value(raw_val: str) -> str | None:
    match = _TAX_CODE_TOKEN_RE.match(raw_val.strip())
    if match is None:
        return None
    digits = digits_only(match.group(1))
    return digits or None


def _parse_date_value(raw_val: str) -> str | None:
    text = raw_val.strip()
    iso_match = _ISO_DATE_RE.match(text)
    if iso_match is not None:
        year, month, day = (int(iso_match.group(i)) for i in (1, 2, 3))
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return None

    vn_match = _VN_DATE_RE.match(text) or _VN_PROSE_DATE_RE.match(text)
    if vn_match is not None:
        day, month, year = (int(vn_match.group(i)) for i in (1, 2, 3))
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return None
    return None


def _parse_payment_method_value(raw_val: str) -> str | None:
    norm = " ".join(raw_val.strip().split())
    if not norm:
        return None
    for pattern, canonical in _PAYMENT_METHOD_PATTERNS:
        if pattern.match(norm) is not None:
            return canonical
    return None


def _parse_field_value(field: str, raw_val: str) -> Decimal | str | None:
    if field in _MONEY_FIELDS:
        return _parse_money_value(raw_val, allow_leading_pct=field in _PCT_QUALIFIED_MONEY_FIELDS)
    if field == "seller.tax_code":
        return _parse_tax_code_value(raw_val)
    if field == "issued_at.date":
        return _parse_date_value(raw_val)
    if field == "payment_method":
        return _parse_payment_method_value(raw_val)
    return None
