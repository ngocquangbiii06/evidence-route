"""Deterministic line-label OCR cross-checks and untrusted receipt display sanitization."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from vireceipt.normalize import digits_only, parse_money

from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import (
    sanitize_receipt_display_field as sanitize_receipt_display_field,
)

# fmt: off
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
def _extract_money_json(receipt_payload: Mapping[str, Any], field: str) -> Decimal | None:
    raw = receipt_payload.get(field)
    if isinstance(raw, bool) or not isinstance(raw, (int, Decimal)):
        return None
    return Decimal(raw)
def _extract_tax_code_json(receipt_payload: Mapping[str, Any]) -> str | None:
    seller = receipt_payload.get("seller")
    raw_tax = seller.get("tax_code") if isinstance(seller, Mapping) else None
    if not isinstance(raw_tax, str):
        return None
    return digits_only(raw_tax) or None
def _extract_date_json(receipt_payload: Mapping[str, Any]) -> str | None:
    issued_at = receipt_payload.get("issued_at")
    raw_date = issued_at.get("date") if isinstance(issued_at, Mapping) else None
    return _parse_date_value(_strip_diacritics(raw_date)) if isinstance(raw_date, str) else None
def _extract_payment_method_json(receipt_payload: Mapping[str, Any]) -> str | None:
    raw_method = receipt_payload.get("payment_method")
    if not isinstance(raw_method, str):
        return None
    normalized = _parse_payment_method_value(_strip_diacritics(raw_method))
    return normalized if normalized is not None else raw_method.strip().lower()
def _extract_json_field_value(
    receipt_payload: Mapping[str, Any], field: str
) -> Decimal | str | None:
    if field in _MONEY_FIELDS:
        return _extract_money_json(receipt_payload, field)
    if field == "seller.tax_code":
        return _extract_tax_code_json(receipt_payload)
    if field == "issued_at.date":
        return _extract_date_json(receipt_payload)
    if field == "payment_method":
        return _extract_payment_method_json(receipt_payload)
    return None
def _collect_ocr_observations(ocr_text: str) -> dict[str, list[Decimal | str | None]]:
    observations: dict[str, list[Decimal | str | None]] = {field: [] for field in _CANONICAL_FIELDS}
    for raw_line in unicodedata.normalize("NFC", ocr_text).splitlines():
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
    return observations
def check_receipt_ocr_fields(
    receipt_payload: Mapping[str, Any],
    ocr_text: str | None,
) -> ReceiptFieldCheckResult:
    """Cross-check labeled OCR lines against structured receipt JSON fields."""
    if not isinstance(receipt_payload, Mapping) or not isinstance(ocr_text, str):
        return ReceiptFieldCheckResult()
    if not ocr_text.strip():
        return ReceiptFieldCheckResult()
    observations = _collect_ocr_observations(ocr_text)
    mismatch_fields: list[str] = []
    duplicate_label_fields: list[str] = []
    for field in _CANONICAL_FIELDS:
        values = observations[field]
        if not values:
            continue
        if len(set(values)) > 1:
            duplicate_label_fields.append(field)
            mismatch_fields.append(field)
            continue
        if _extract_json_field_value(receipt_payload, field) != values[0]:
            mismatch_fields.append(field)
    return ReceiptFieldCheckResult(
        mismatch_fields=tuple(mismatch_fields),
        duplicate_label_fields=tuple(duplicate_label_fields),
    )
def parse_receipt_amount_token(raw: str, *, allow_leading_pct: bool = False) -> Decimal | None:
    return _parse_money_value(fold_ascii(raw), allow_leading_pct=allow_leading_pct)
def parse_receipt_tax_code_token(raw: str) -> str | None:
    return _parse_tax_code_value(fold_ascii(raw))
def parse_receipt_date_token(raw: str) -> str | None:
    return _parse_date_value(fold_ascii(raw))
def parse_receipt_payment_token(raw: str) -> str | None:
    return _parse_payment_method_value(fold_ascii(raw))
SANITIZER_TAINT_TRIGGER, _XCH = "policy override", "xX*" + chr(0xD7)
_ItemNum = tuple[str, int | None, int | float | None, bool, int]
_ItemRes = tuple[int | float | None, int | None, int, int] | str | None
def classify_display_sanitization(raw: str) -> tuple[bool, bool]:
    b = " ".join("".join(" " if ord(c) < 32 or ord(c) == 127 else c
        for c in unicodedata.normalize("NFC", raw)).split())
    full = sanitize_receipt_display_field(raw, max_len=max(len(b) + 16, 256)) if b else None
    return bool(b) and full != b, bool(b) and sanitize_receipt_display_field(raw) != full
def parse_exact_receipt_money(raw: str) -> int | None:
    t = fold_ascii(raw).strip()
    m, num = _MONEY_TOKEN_RE.match(t), "".join(c for c in t if c.isdigit() or c in "., \u00a0")
    bad = (" " in num.strip() or "\u00a0" in num) and ("." in num or "," in num)
    v = parse_money(m[0]) if m and m.end() == len(t) and not bad else None
    return v if v is not None and v >= 0 else None
def _exact_pay(norm: str, tgt: Any) -> bool:
    return any(c == tgt and (not (r := norm[m.end() :].strip()) or (m[0][:2] == "vi"
        and r in ("momo", "zalopay"))) for p, c in _PAYMENT_METHOD_PATTERNS if (m := p.match(norm)))
def is_exact_receipt_field_span(field: str, raw: str, tgt: Any) -> bool:
    f = fold_ascii(raw).strip()
    if not f or field in _MONEY_FIELDS:
        return bool(f) and parse_exact_receipt_money(f) == tgt
    if field == "tax_code":
        m = _TAX_CODE_TOKEN_RE.match(f)
        return bool(m and m.end() == len(f) and digits_only(m[1]) == tgt)
    if field == "date":
        return any((m := p.match(f)) and m.end() == len(f) for p in (
            _ISO_DATE_RE, _VN_DATE_RE, _VN_PROSE_DATE_RE)) and _parse_date_value(f) == tgt
    return field == "payment_method" and _exact_pay(" ".join(f.split()), tgt)
def has_currency_token(tok: str) -> bool:
    f = fold_ascii(tok)
    ws = "".join(c if c.isascii() and c.isalnum() else " " for c in f).split()
    return chr(0x20AB) in f or (bool(ws) and ws[-1] in {"vnd", "dong", "d", "k"})
def split_item_tokens(text: str) -> list[str]:
    out: list[str] = []
    for s in text.replace("|", " ").replace("=", " ").split():
        sp = next((i for i, c in enumerate(s) if c in _XCH and len(s) > 1 and (
            (0 < i < len(s) - 1 and s[i - 1].isdigit() and s[i + 1].isdigit())
            or (i in (0, len(s) - 1) and s[1 if i == 0 else -2].isdigit()))), -1)
        out.extend([p for p in (s[:sp], s[sp], s[sp + 1 :]) if p] if sp >= 0 else [s])
    return out
def _prod_ok(q: int | float | None, u: int | None, amt: int) -> bool:
    d = Decimal
    return q is not None and u is not None and u >= 0 <= amt and int(d(str(q)) * u + d(".5")) == amt
def _resolve_three(n0: _ItemNum, n1: _ItemNum, n2: _ItemNum, cols: int) -> _ItemRes:
    q0, u1, a2, hc = n0[2], n1[1], n2[1], has_currency_token
    if a2 is None or u1 is None or not ((ok := a2 >= 100 or hc(n2[0])) or a2 == 0):
        return None
    pl = u1 >= 100 or hc(n1[0]) or (u1 == 0 and (ok or cols >= 3))
    if _prod_ok(q0, u1, a2) or (q0 is not None and (n0[3] or (pl and q0 <= 1000))):
        return q0, u1, a2, n0[4]
    return "ambiguous" if ok and q0 is None and (u1 >= 100 or hc(n1[0])) else None
def _resolve_two(n0: _ItemNum, n1: _ItemNum, dq: int | None, cols: int) -> _ItemRes:
    amt, q0, u0, hc = n1[1], n0[2], n0[1], has_currency_token
    if amt is None or (amt < 100 and not hc(n1[0])):
        return None
    if not n0[3] and u0 == amt:
        return dq, amt, amt, n0[4]
    div = cols != 2 and isinstance(q0, int) and q0 <= 100 and amt > 0 and amt % q0 == 0
    if q0 is not None and (n0[3] or div):
        return q0, None, amt, n0[4]
    return (((dq, u0, amt, n0[4]) if dq is not None else "ambiguous")
            if q0 is None and u0 is not None and u0 >= 100 else (dq, amt, amt, n1[4]))
def resolve_item_nums(nums: Sequence[_ItemNum], dq: int | None, cols: int) -> _ItemRes:
    if not nums or (amt := nums[-1][1]) is None:
        return None
    hc, ok = has_currency_token, amt >= 100 or has_currency_token(nums[-1][0])
    if len(nums) >= 4:
        if (n3 := nums[-3])[3]:
            return _resolve_three(n3, nums[-2], nums[-1], cols)
        m = (cols == 1 and _prod_ok(n3[2], nums[-2][1], amt) and (ok or amt == 0)
             and not hc(nums[-4][0]) and nums[-4][1] is not None and nums[-4][1] < 1000)
        return (n3[2], nums[-2][1], amt, n3[4]) if m else ("ambiguous" if ok or amt == 0 else None)
    if len(nums) == 3 and (r3 := _resolve_three(nums[0], nums[1], nums[2], cols)) is not None:
        return r3
    ns = nums[1:] if len(nums) == 3 else nums
    return (_resolve_two(ns[0], ns[1], dq, cols) if len(ns) == 2 else
            (dq, amt, amt, ns[0][4]) if ok or (amt == 0 and hc(ns[0][0])) else None)
# fmt: on
