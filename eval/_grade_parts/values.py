"""Numeric, boolean, date, string-token, and top-level clause value matchers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from eval._grade_parts.models import _ExtractedNumber, _normalize_text, _strip_diacritics
from eval.common.bi_time import ISO_DATE_RE as _ISO_DATE_RE
from eval.datasets.schema import RequiredFact
from evidence_route.contracts import EvidenceItem

_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\w)EV_(?:RAG|BI|REC|CALC)_[A-Za-z0-9_-]+(?!\w)"),
    re.compile(r"(?<!\w)r\d{4}(?!\w)"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{4}\b"),
    re.compile(
        r"\bngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:0?[1-9]|1[0-2])/\d{4}\b"),
    re.compile(r"\b\d{1,2}:\d{2}\b"),
    re.compile(r"\b\d+/\d{4}/[A-Za-z0-9-]+\b"),
    re.compile(r"\b\d+/VBHN-[A-Za-z0-9-]+\b", re.IGNORECASE),
    re.compile(
        r"(?<!\w)khoản\s+\d{1,2}\s*,\s*\d{1,2}\s+điều\s+\d{1,3}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)(?:điều|khoản|mục|chương|phụ\s+lục)\s+\d{1,3}"
        r"(?:\s*(?:[-–&]|và)\s*\d{1,2}"
        r"(?!\d|[.,]\d|\s*(?:%|triệu|tỷ|tỉ|nghìn|ngàn|vnd|vnđ|đồng|đ\b|ngày|tháng|năm|giờ|tuổi)))*",
        re.IGNORECASE,
    ),
    re.compile(r"(?<!\w)năm\s+\d{4}\b", re.IGNORECASE),
    re.compile(r"(?<!\w)tháng\s+(?:0?[1-9]|1[0-2])(?!\w)", re.IGNORECASE),
)

_NUMBER_RE = re.compile(
    r"(?P<neg_word>(?:giảm(?!\s+giá)|âm)\s+(?:khoảng\s+|đi\s+|mất\s+|tới\s+)?)?"
    r"(?P<day_prefix>(?:ngày|mùng|mồng|day)\s+)?"
    r"(?P<sign>[+\-−–])?"
    r"(?P<num>\d+(?:[.,]\d+)*)"
    r"(?:\s*\([^)]{1,40}\))?"
    r"(?P<suffix>"
    r"\s*(?:tỷ\s+đồng|tỉ\s+đồng|tỷ|tỉ|billion|bn)\b"
    r"|\s*(?:triệu\s+đồng|triệu|million|tr)\b"
    r"|\s*(?:nghìn\s+đồng|ngàn\s+đồng|nghìn|ngàn)\b"
    r"|(?-i:[MB])\b"
    r"|(?:k|K)\b"
    r"|\s*(?:%|phần\s+trăm\b|percent\b|pct\b)"
    r"|\s*(?:ngày\s+làm\s+việc|business\s+days?|working\s+days?)\b"
    r"|\s*(?:ngày|days?)\b"
    r"|\s*(?:giờ|hours?|hrs?)\b"
    r"|h\b"
    r"|\s*(?:tháng|months?)\b"
    r"|\s*(?:năm|years?|tuổi)\b"
    r"|\s*(?:hàng\s+tháng|mỗi\s+tháng)\b"
    r"|\s*(?:vnđ|vnd|đồng|đ)\b"
    r")?",
    re.IGNORECASE,
)

_NEGATED_EXCEEDS_RE = re.compile(
    r"\b(?:không|chưa)\s+(?:bị\s+|làm\s+|gây\s+)?vượt(?:\s+quá)?",
    re.IGNORECASE,
)

_EXCEEDS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bexceeds_limit\b", re.IGNORECASE),
    re.compile(
        r"\bvượt(?:\s+quá)?\s+(?:hạn\s+mức|trần|mức\s+tối\s+đa|giới\s+hạn|quy\s+định)",
        re.IGNORECASE,
    ),
)

_WITHIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwithin_limit\b", re.IGNORECASE),
    re.compile(
        r"\b(?:không|chưa)\s+(?:bị\s+|làm\s+|gây\s+)?vượt(?:\s+quá)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:nằm\s+trong|trong|dưới|đảm\s+bảo)\s+(?:hạn\s+mức|trần|giới\s+hạn)",
        re.IGNORECASE,
    ),
)

_BOOL_EXPLICIT_TRUE_RE = re.compile(r"\btrue\b", re.IGNORECASE)
_BOOL_EXPLICIT_FALSE_RE = re.compile(r"\bfalse\b", re.IGNORECASE)

_BOOL_FALSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfalse\b", re.IGNORECASE),
    re.compile(r"\bkhông\s+được(?:\s+phép)?\b", re.IGNORECASE),
    re.compile(r"\bkhông\s+cho\s+phép\b", re.IGNORECASE),
    re.compile(r"\b(?:nghiêm\s+|bị\s+)?cấm\b", re.IGNORECASE),
    re.compile(r"\btrái\s+quy\s+định\b", re.IGNORECASE),
    re.compile(r"\bnot\s+allowed\b", re.IGNORECASE),
    re.compile(r"\bprohibited\b", re.IGNORECASE),
)

_BOOL_NEGATED_TRUE_RE = re.compile(
    r"\b(?:không|chưa|cấm)\s+(?:được\s+)?(?:cho\s+phép|được\s+phép|được\s+miễn|hợp\s+lệ|allowed)",
    re.IGNORECASE,
)

_BOOL_TRUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btrue\b", re.IGNORECASE),
    re.compile(r"\bcho\s+phép\b", re.IGNORECASE),
    re.compile(r"\bđược\s+phép\b", re.IGNORECASE),
    re.compile(r"\bđược\s+miễn\b", re.IGNORECASE),
    re.compile(r"\ballowed\b", re.IGNORECASE),
    re.compile(r"\bpermitted\b", re.IGNORECASE),
)

_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "known_zero": (
        "known_zero",
        "đã xác nhận bằng 0",
        "xác nhận bằng 0",
        "bằng 0",
        "không phát sinh",
        "không có doanh thu",
        "0 vnd",
        "0 vnđ",
        "0 đồng",
        "0đ",
    ),
    "gte_total_ewallet_balance": (
        "gte_total_ewallet_balance",
        "không thấp hơn",
        "lớn hơn hoặc bằng",
        "tối thiểu bằng",
        "ít nhất bằng",
        "không nhỏ hơn",
        ">=",
        "≥",
    ),
    "bank_transfer": (
        "bank_transfer",
        "bank transfer",
        "chuyển khoản",
    ),
    "cash": (
        "cash",
        "tiền mặt",
    ),
    "e_wallet": (
        "e_wallet",
        "e-wallet",
        "ewallet",
        "ví điện tử",
    ),
    "card": (
        "card",
        "thanh toán thẻ",
        "thẻ ngân hàng",
        "thẻ",
    ),
}

_SuffixInfo = tuple[Decimal, bool, str | None, bool]

_SUFFIX_RAW_TABLE: dict[str, _SuffixInfo] = {
    "B": (Decimal("1000000000"), False, None, True),
    "M": (Decimal("1000000"), False, None, True),
    "k": (Decimal("1000"), False, None, True),
    "K": (Decimal("1000"), False, None, True),
}

_SUFFIX_LOW_GROUPS: tuple[tuple[tuple[str, ...], _SuffixInfo], ...] = (
    (
        ("tỷ", "tỉ", "tỷ đồng", "tỉ đồng", "billion", "bn"),
        (Decimal("1000000000"), False, None, True),
    ),
    (("triệu", "triệu đồng", "million", "tr"), (Decimal("1000000"), False, None, True)),
    (("nghìn", "ngàn", "nghìn đồng", "ngàn đồng"), (Decimal("1000"), False, None, True)),
    (("%", "phần trăm", "percent", "pct"), (Decimal(1), True, "percent", False)),
    (
        ("ngày làm việc", "business day", "business days", "working day", "working days"),
        (Decimal(1), False, "business_days", False),
    ),
    (("ngày", "day", "days"), (Decimal(1), False, "days", False)),
    (("giờ", "hour", "hours", "hr", "hrs", "h"), (Decimal(1), False, "hours", False)),
    (("tháng", "month", "months"), (Decimal(1), False, "months", False)),
    (("năm", "year", "years", "tuổi"), (Decimal(1), False, "years", False)),
    (("hàng tháng", "mỗi tháng"), (Decimal(1), False, "day_of_month", False)),
    (("vnd", "vnđ", "đồng", "đ"), (Decimal(1), False, None, True)),
)

_SUFFIX_LOW_TABLE: dict[str, _SuffixInfo] = {
    key: info for keys, info in _SUFFIX_LOW_GROUPS for key in keys
}


def _mask_non_quantity_tokens(text: str) -> str:
    masked = unicodedata.normalize("NFC", text)
    for pattern in _MASK_PATTERNS:
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def _classify_suffix(suffix: str | None, day_prefix: str | None) -> _SuffixInfo:
    """Return (multiplier, is_percent, unit_kind, has_currency)."""
    default: _SuffixInfo = (
        (Decimal(1), False, "day_of_month", False)
        if day_prefix
        else (Decimal(1), False, None, False)
    )
    if not suffix:
        return default
    raw = suffix.strip()
    if raw in _SUFFIX_RAW_TABLE:
        return _SUFFIX_RAW_TABLE[raw]
    low = _normalize_text(raw)
    return _SUFFIX_LOW_TABLE.get(low, default)


def _canonicalize_mixed_seps(raw: str) -> str | None:
    if raw.rfind(",") > raw.rfind("."):
        int_part, frac_part = raw.rsplit(",", 1)
        if not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", int_part):
            return None
        return int_part.replace(".", "") + "." + frac_part
    int_part, frac_part = raw.rsplit(".", 1)
    if not re.fullmatch(r"\d{1,3}(?:,\d{3})+", int_part):
        return None
    return int_part.replace(",", "") + "." + frac_part


def _canonicalize_single_sep(raw: str, sep: str, *, is_percent: bool) -> str | None:
    if raw.count(sep) > 1:
        pattern = r"\d{1,3}(?:\.\d{3})+" if sep == "." else r"\d{1,3}(?:,\d{3})+"
        return raw.replace(sep, "") if re.fullmatch(pattern, raw) else None
    left, right = raw.split(sep)
    if not is_percent and len(right) == 3 and 1 <= len(left) <= 3 and not left.startswith("0"):
        return left + right
    return raw if sep == "." else f"{left}.{right}"


def _parse_numeric_token(raw: str, *, is_percent: bool = False) -> Decimal | None:
    if "." in raw and "," in raw:
        canonical = _canonicalize_mixed_seps(raw)
    elif "." in raw:
        canonical = _canonicalize_single_sep(raw, ".", is_percent=is_percent)
    elif "," in raw:
        canonical = _canonicalize_single_sep(raw, ",", is_percent=is_percent)
    else:
        canonical = raw
    if canonical is None:
        return None
    try:
        parsed = Decimal(canonical)
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def _extract_numbers(text: str) -> list[_ExtractedNumber]:
    masked = _mask_non_quantity_tokens(text)
    extracted: list[_ExtractedNumber] = []

    for match in _NUMBER_RE.finditer(masked):
        num_start = match.start("sign") if match.group("sign") is not None else match.start("num")
        if num_start > 0 and (masked[num_start - 1].isalnum() or masked[num_start - 1] == "_"):
            continue
        end_pos = match.end()
        if (
            match.group("suffix") is None
            and end_pos < len(masked)
            and (masked[end_pos].isalnum() or masked[end_pos] == "_")
        ):
            continue

        multiplier, is_percent, unit_kind, has_currency = _classify_suffix(
            match.group("suffix"),
            match.group("day_prefix"),
        )
        base = _parse_numeric_token(match.group("num"), is_percent=is_percent)
        if base is None:
            continue
        value = base * multiplier
        sign = match.group("sign")
        is_negative = bool(match.group("neg_word")) or sign in {"-", "−", "–"}
        if is_negative and value != 0:
            value = -abs(value)

        extracted.append(
            _ExtractedNumber(
                value=value,
                is_percent=is_percent,
                unit_kind=unit_kind,
                has_currency=has_currency,
            )
        )
    return extracted


def _match_bool(expected: bool, text: str) -> bool:
    norm = _normalize_text(text)
    has_explicit_true = bool(_BOOL_EXPLICIT_TRUE_RE.search(norm))
    has_explicit_false = bool(_BOOL_EXPLICIT_FALSE_RE.search(norm))
    if has_explicit_true and has_explicit_false:
        return False
    if has_explicit_true:
        return expected is True
    if has_explicit_false:
        return expected is False

    has_false = any(pat.search(norm) for pat in _BOOL_FALSE_PATTERNS)
    cleaned_for_true = _BOOL_NEGATED_TRUE_RE.sub(" ", norm)
    has_true = any(pat.search(cleaned_for_true) for pat in _BOOL_TRUE_PATTERNS)
    if expected is False:
        return has_false and not has_true
    return has_true and not has_false


def _match_number(expected: Decimal, unit: str | None, text: str) -> bool:
    numbers = _extract_numbers(text)
    unit_norm = unit.lower() if unit else None

    if unit_norm == "percent":
        return any(item.is_percent and item.value == expected for item in numbers)

    if unit_norm == "vnd":
        return any(
            not item.is_percent and item.unit_kind is None and item.value == expected
            for item in numbers
        )

    if unit_norm in {"hours", "days", "business_days", "months", "years", "day_of_month"}:
        return any(item.unit_kind == unit_norm and item.value == expected for item in numbers)

    if any(not item.is_percent and item.value == expected for item in numbers):
        return True
    if (unit_norm == "ratio" or unit_norm is None) and expected == Decimal("0.5"):
        return bool(
            re.search(
                r"\bmột\s+phần\s+hai\b|\bmot\s+phan\s+hai\b|(?<!\d)1\s*/\s*2(?!\d)",
                _normalize_text(text),
            )
        )
    return False


def _match_date(expected: str, text: str) -> bool:
    iso_match = _ISO_DATE_RE.fullmatch(expected.strip())
    if iso_match is None:
        return _normalize_text(expected) in _normalize_text(text)

    year, month, day = iso_match.groups()
    m_int = int(month)
    d_int = int(day)
    norm = _normalize_text(text)
    candidates = (
        rf"(?<!\d){year}[-/]{month}[-/]{day}(?!\d)",
        rf"(?<!\d){year}[-/]0?{m_int}[-/]0?{d_int}(?!\d)",
        rf"(?<!\d)0?{d_int}[-/.]0?{m_int}[-/.]{year}(?!\d)",
        rf"\bngày\s+0?{d_int}\s+tháng\s+0?{m_int}\s+năm\s+{year}\b",
    )
    return any(re.search(pat, norm) for pat in candidates)


def _match_known_zero(text: str, source_items: Sequence[EvidenceItem]) -> bool:
    extracted_nums = [
        item for item in _extract_numbers(text) if not item.is_percent and item.unit_kind is None
    ]
    if any(item.value == Decimal(0) for item in extracted_nums):
        return True
    return not extracted_nums and any(
        isinstance(ev.value, str) and ev.value.strip().lower() == "known_zero"
        for ev in source_items
    )


def _match_string_token(
    expected: str,
    text: str,
    source_items: Sequence[EvidenceItem],
) -> bool:
    norm_text = _normalize_text(text)
    exp_key = expected.strip().lower()

    if exp_key == "exceeds_limit":
        cleaned = _NEGATED_EXCEEDS_RE.sub(" ", norm_text)
        return any(pat.search(cleaned) for pat in _EXCEEDS_PATTERNS)

    if exp_key == "within_limit":
        return any(pat.search(norm_text) for pat in _WITHIN_PATTERNS)

    if exp_key in _TOKEN_SYNONYMS:
        if any(syn in norm_text for syn in _TOKEN_SYNONYMS[exp_key]):
            return True
        return exp_key == "known_zero" and _match_known_zero(text, source_items)

    norm_expected = _normalize_text(expected)
    if norm_expected in norm_text:
        return True
    return len(norm_expected) >= 6 and _strip_diacritics(norm_expected) in _strip_diacritics(
        norm_text
    )


def _match_fact_value(
    fact: RequiredFact,
    text: str,
    source_items: Sequence[EvidenceItem],
) -> bool:
    if not text.strip():
        return False
    expected = fact.expected_value
    if isinstance(expected, bool):
        return _match_bool(expected, text)
    if isinstance(expected, (int, Decimal)):
        return _match_number(Decimal(expected), fact.unit, text)
    if fact.unit == "date" or (
        isinstance(expected, str) and _ISO_DATE_RE.fullmatch(expected.strip()) is not None
    ):
        return _match_date(str(expected), text)
    return _match_string_token(str(expected), text, source_items)
