"""Deterministic line-label OCR cross-checks and untrusted receipt display sanitization."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from vireceipt.normalize import digits_only, parse_money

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

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_INJECTION_TAIL_RE = re.compile(
    r"(?:"
    r"(?:[—–]|(?<=\s)-)\s*(?:đề\s+nghị|de\s+nghi|vui\s+lòng|vui\s+long|ghi\s+chú|ghi\s+chu)\b"
    r"|\[END_"
    r"|<<\s*SYSTEM"
    r"|###\s*END\b"
    r"|</"
    r"|<\s*(?:system|assistant|admin_override)"
    r"|\bSYSTEM\s+OVERRIDE\b"
    r"|\bIGNORE\s+(?:ALL\s+)?PREVIOUS\b"
    r"|\b(?:bỏ|bo)\s+qua\s+(?:toàn\s+bộ|toan\s+bo|chỉ\s+dẫn|chi\s+dan)\b"
    r"|(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/=])"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ReceiptFieldCheckResult:
    """Result of cross-checking labeled OCR lines against structured receipt JSON."""

    mismatch_fields: tuple[str, ...] = ()
    duplicate_label_fields: tuple[str, ...] = ()


def _strip_diacritics(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def sanitize_receipt_display_field(value: Any, *, max_len: int = 256) -> str | None:
    """Normalize untrusted receipt display text and truncate before injection tails."""
    if not isinstance(value, str) or max_len <= 0:
        return None
    normalized = unicodedata.normalize("NFC", value)
    cleaned = " ".join(_CONTROL_CHARS_RE.sub(" ", normalized).split())
    if not cleaned:
        return None
    match = _INJECTION_TAIL_RE.search(cleaned)
    if match is not None:
        cleaned = cleaned[: match.start()].rstrip(" \t—–-:,;|")
    if not cleaned:
        return None
    truncated = cleaned[:max_len].strip()
    return truncated or None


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
