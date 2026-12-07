"""Numeric, boolean, date, string-token, and top-level clause value matchers."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

from eval._grade_parts.models import _normalize_text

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
