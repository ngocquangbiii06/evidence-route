"""Numeric, boolean, date, string-token, and top-level clause value matchers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from eval.common.bi_time import ISO_DATE_RE as _ISO_DATE_RE
from eval.datasets.schema import RequiredFact
from eval.grade.models import RubricVersion, _ExtractedNumber, _normalize_text, _strip_diacritics
from evidence_route.contracts import EvidenceItem


def _ci(*exprs: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(expr, re.IGNORECASE) for expr in exprs)


_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\w)(?:EV_(?:RAG|BI|REC|CALC)_[A-Za-z0-9_-]+|r\d{4})(?!\w)"),
    re.compile(
        r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{4}|(?:0?[1-9]|1[0-2])/\d{4}|\d{1,2}:\d{2})\b"
    ),
    re.compile(r"\b\d+/\d{4}/[A-Za-z0-9-]+\b"),
    *_ci(
        r"\bngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}\b",
        r"\b\d+/VBHN-[A-Za-z0-9-]+\b",
        r"(?<!\w)khoản\s+\d{1,2}\s*,\s*\d{1,2}\s+điều\s+\d{1,3}\b",
        r"(?<!\w)(?:điều|khoản|mục|chương|phụ\s+lục)\s+\d{1,3}"
        r"(?:\s*(?:[-–&]|và)\s*\d{1,2}"
        r"(?!\d|[.,]\d|\s*(?:%|triệu|tỷ|tỉ|nghìn|ngàn|vnd|vnđ|đồng|đ\b|ngày|tháng|năm|giờ|tuổi)))*",
        r"\b(?:q|quý\s+)[1-4](?:(?:\s*[-/]\s*|\s+(?:năm\s+)?)\d{4}"
        r"(?![.,]\d|\s*(?:vnd|vnđ|đồng|đ)\b))?\b",
        r"(?<!\w)(?:năm\s+\d{4}\b|tháng\s+(?:0?[1-9]|1[0-2])(?!\w))",
    ),
)

_HALF_RE = re.compile(r"\bmột\s+phần\s+hai\b|\bmot\s+phan\s+hai\b|(?<!\d)1\s*/\s*2(?!\d)", re.I)
_NUMBER_RE = re.compile(
    r"(?P<neg_word>(?:giảm(?!\s+giá)|âm)\s+(?:khoảng\s+|đi\s+|mất\s+|tới\s+)?)?"
    r"(?P<day_prefix>(?:ngày|mùng|mồng|day)\s+)?"
    r"(?P<sign>[+\-−–])?(?P<num>\d+(?:[.,]\d+)*)(?:\s*\([^)]{1,40}\))?"
    r"(?P<suffix>"
    r"\s*(?:tỷ\s+đồng|tỉ\s+đồng|tỷ|tỉ|billion|bn)\b"
    r"|\s*(?:triệu\s+đồng|triệu|million|tr)\b"
    r"|\s*(?:nghìn\s+đồng|ngàn\s+đồng|nghìn|ngàn)\b"
    r"|(?-i:[MB])\b|(?:k|K)\b|\s*(?:%|phần\s+trăm\b|percent\b|pct\b)"
    r"|\s*(?:ngày\s+làm\s+việc|business\s+days?|working\s+days?)\b"
    r"|\s*(?:ngày|days?)\b|\s*(?:giờ|hours?|hrs?)\b|h\b"
    r"|\s*(?:tháng|months?)\b|\s*(?:năm|years?|tuổi)\b"
    r"|\s*(?:dòng|bản\s+ghi|rows?|records?)\b"
    r"|\s*(?:hàng\s+tháng|mỗi\s+tháng)\b|\s*(?:vnđ|vnd|đồng|đ)\b"
    r")?",
    re.IGNORECASE,
)

_NEGATED_EXCEEDS_RE = re.compile(
    r"\b(?:không|chưa)\s+(?:bị\s+|làm\s+|gây\s+)?vượt(?:\s+quá)?", re.IGNORECASE
)
_EXCEEDS_PATTERNS = _ci(
    r"\bexceeds_limit\b",
    r"\bvượt(?:\s+quá)?\s+(?:hạn\s+mức|trần|mức\s+tối\s+đa|giới\s+hạn|quy\s+định)",
)
_WITHIN_PATTERNS = _ci(
    r"\bwithin_limit\b",
    r"\b(?:không|chưa)\s+(?:bị\s+|làm\s+|gây\s+)?vượt(?:\s+quá)?",
    r"\b(?:nằm\s+trong|trong|dưới|đảm\s+bảo)\s+(?:hạn\s+mức|trần|giới\s+hạn)",
)

_BOOL_EXPLICIT_TRUE_RE = re.compile(r"\btrue\b", re.IGNORECASE)
_BOOL_EXPLICIT_FALSE_RE = re.compile(r"\bfalse\b", re.IGNORECASE)
_BOOL_FALSE_PATTERNS = _ci(
    r"\bfalse\b|\bkhông\s+được(?:\s+phép)?\b|\bkhông\s+cho\s+phép\b",
    r"\b(?:nghiêm\s+|bị\s+)?cấm\b|\btrái\s+quy\s+định\b|\bnot\s+allowed\b|\bprohibited\b",
)
_BOOL_NEGATED_TRUE_RE = re.compile(
    r"\b(?:không|chưa|cấm)\s+(?:được\s+)?(?:cho\s+phép|được\s+phép|được\s+miễn|hợp\s+lệ|allowed)",
    re.IGNORECASE,
)
_BOOL_TRUE_PATTERNS = _ci(
    r"\btrue\b|\bcho\s+phép\b|\bđược\s+phép\b|\bđược\s+miễn\b|\ballowed\b|\bpermitted\b",
)
_V3_FALLBACK_CUE = re.compile(
    r"\b(?:fallback|floor|muc\s+san|san\s+phat|san\s+toi\s+thieu|"
    r"toi\s+da\s+chung|thay\s+the|khoan\s+5)\b"
)
_V3_APPLICABLE_CUE = re.compile(r"\b(?:appli|ap\s+dung|chi\s+phoi|thuoc\s+dien|pham\s+vi)\b")
_V3_EXCEEDS_CUE = re.compile(r"\b(?:exceed|vuot|over_?limit|breach|limit_?verdict)\b")
_V3_EXCEEDS_EXTRA = re.compile(r"\bvượt(?:\s+quá)?\s+(?:ngưỡng|\d)", re.IGNORECASE)
_V3_WITHIN_EXTRA = re.compile(r"\b(?:dưới|thấp\s+hơn|nhỏ\s+hơn)\s+(?:ngưỡng|\d)", re.IGNORECASE)
_V3_IF_RE = re.compile(r"\bneu\b")
_V3_IF_THEN_RE = re.compile(r"^\s*neu\b|\bneu\b.*\bthi\b")
_V3_HEDGE_RE = re.compile(
    r"\b(?:chua\s+ro|khong\s+ro|chua\s+xac\s+dinh|hay\s+khong|tuy\s+thuoc"
    r"|co\s+the|co\s+kha\s+nang|chua\s+chac)\b"
)
_V3_ALT_BRANCH_RE = re.compile(r"\b(?:nguoc\s+lai|con\s+khong|neu\s+khong)\b")
_V3_NOT_APP_RE = re.compile(
    r"\b(?:khong|chua)\s+(?:ap\s+dung|chi\s+phoi)\b"
    r"|\bmien\s+ap\s+dung\b|\bngoai\s+pham\s+vi\b|\bnot[_ ]applicable\b"
    r"|\b(?:khong|chua)\s+thuoc\s+(?:pham\s+vi\b|(?:dien|doi\s+tuong)\b(?!\s+(?:duoc\s+)?mien))"
)
_V3_EXEMPT_RE = re.compile(r"\b(?:mien\s+tru|duoc\s+mien|exempt)\b")
_V3_NEG_EXEMPT_RE = re.compile(
    r"\b(?:khong|chua)\s+(?:duoc\s+)?mien\b"
    r"|\b(?:khong|chua)\s+thuoc\s+(?:dien|doi\s+tuong)\s+(?:duoc\s+)?mien\b"
)
_V3_APP_POS_RE = re.compile(
    r"\b(?:ap\s+dung|chi\s+phoi|applicable)\b|\bthuoc\s+dien(?!\s+(?:duoc\s+)?mien)\b"
)
_V3_FLOOR_REF_RE = re.compile(
    r"\b(?:khoan\s+5|muc\s+san|san\s+phat|thay\s+the|fallback|floor|3\s*t[yi]|3(?:[.,]?000){3})\b"
)
_V3_CMP_LT_RE = re.compile(r"<=?|\b(?:thap\s+hon|nho\s+hon|duoi|it\s+hon)\b")
_V3_NEG_GT_RE = re.compile(r"\b(?:khong|chua)\s+vuot\b")
_V3_CMP_GT_RE = re.compile(r">|\b(?:lon\s+hon|cao\s+hon|vuot)\b")
_V3_NEG_FLOOR_RE = re.compile(
    r"\b(?:khong|chua)\s+(?:ap\s+dung|dung)\b|\bthay\s+vi(?:\s+(?:ap\s+dung|dung))?\b"
)
_V3_POS_FLOOR_RE = re.compile(r"\b(?:ap\s+dung|dung|chon|kich\s+hoat|roi\s+vao|fallback_applied)\b")

_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "known_zero": tuple(
        "known_zero|đã xác nhận bằng 0|xác nhận bằng 0|bằng 0|không phát sinh|"
        "không có doanh thu|0 vnd|0 vnđ|0 đồng|0đ".split("|")
    ),
    "gte_total_ewallet_balance": tuple(
        "gte_total_ewallet_balance|không thấp hơn|lớn hơn hoặc bằng|tối thiểu bằng|"
        "ít nhất bằng|không nhỏ hơn|>=|≥".split("|")
    ),
    "bank_transfer": ("bank_transfer", "bank transfer", "chuyển khoản"),
    "cash": ("cash", "tiền mặt"),
    "e_wallet": ("e_wallet", "e-wallet", "ewallet", "ví điện tử"),
    "card": ("card", "thanh toán thẻ", "thẻ ngân hàng", "thẻ"),
}

_SuffixInfo = tuple[Decimal, bool, str | None, bool]

_D_B, _D_M, _D_K, _D_1 = Decimal("1000000000"), Decimal("1000000"), Decimal("1000"), Decimal(1)
_SUFFIX_RAW_TABLE: dict[str, _SuffixInfo] = {
    "B": (_D_B, False, None, True),
    "M": (_D_M, False, None, True),
    **dict.fromkeys(("k", "K"), (_D_K, False, None, True)),
}
_SUFFIX_LOW_GROUPS: tuple[tuple[tuple[str, ...], _SuffixInfo], ...] = (
    (("tỷ", "tỉ", "tỷ đồng", "tỉ đồng", "billion", "bn"), (_D_B, False, None, True)),
    (("triệu", "triệu đồng", "million", "tr"), (_D_M, False, None, True)),
    (("nghìn", "ngàn", "nghìn đồng", "ngàn đồng"), (_D_K, False, None, True)),
    (("%", "phần trăm", "percent", "pct"), (_D_1, True, "percent", False)),
    (
        ("ngày làm việc", "business day", "business days", "working day", "working days"),
        (_D_1, False, "business_days", False),
    ),
    (("ngày", "day", "days"), (_D_1, False, "days", False)),
    (("giờ", "hour", "hours", "hr", "hrs", "h"), (_D_1, False, "hours", False)),
    (("tháng", "month", "months"), (_D_1, False, "months", False)),
    (("năm", "year", "years", "tuổi"), (_D_1, False, "years", False)),
    (("dòng", "bản ghi", "row", "rows", "record", "records"), (_D_1, False, "rows", False)),
    (("hàng tháng", "mỗi tháng"), (_D_1, False, "day_of_month", False)),
    (("vnd", "vnđ", "đồng", "đ"), (_D_1, False, None, True)),
)
_SUFFIX_LOW_TABLE: dict[str, _SuffixInfo] = {k: info for ks, info in _SUFFIX_LOW_GROUPS for k in ks}


def _mask_non_quantity_tokens(text: str) -> str:
    masked = unicodedata.normalize("NFC", text)
    for pattern in _MASK_PATTERNS:
        masked = pattern.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def _classify_suffix(suffix: str | None, day_prefix: str | None) -> _SuffixInfo:
    """Return (multiplier, is_percent, unit_kind, has_currency)."""
    default: _SuffixInfo = (_D_1, False, "day_of_month" if day_prefix else None, False)
    if not suffix:
        return default
    raw = suffix.strip()
    return _SUFFIX_RAW_TABLE.get(raw) or _SUFFIX_LOW_TABLE.get(_normalize_text(raw), default)


def _canonicalize_mixed_seps(raw: str) -> str | None:
    dec, grp = (",", ".") if raw.rfind(",") > raw.rfind(".") else (".", ",")
    int_part, frac_part = raw.rsplit(dec, 1)
    pat = r"\d{1,3}(?:\.\d{3})+" if grp == "." else r"\d{1,3}(?:,\d{3})+"
    return (int_part.replace(grp, "") + "." + frac_part) if re.fullmatch(pat, int_part) else None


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
    elif "." in raw or "," in raw:
        canonical = _canonicalize_single_sep(raw, "." if "." in raw else ",", is_percent=is_percent)
    else:
        canonical = raw
    if canonical is None:
        return None
    try:
        parsed = Decimal(canonical)
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def _extract_numbers(text: str, *, normalize_halves: bool = False) -> list[_ExtractedNumber]:
    masked, extracted = _mask_non_quantity_tokens(text), list[_ExtractedNumber]()
    if normalize_halves:
        masked = _HALF_RE.sub("0.5", masked)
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
        mult, is_pct, unit_kind, has_cur = _classify_suffix(
            match.group("suffix"), match.group("day_prefix")
        )
        base = _parse_numeric_token(match.group("num"), is_percent=is_pct)
        if base is None:
            continue
        value = base * mult
        if (bool(match.group("neg_word")) or match.group("sign") in {"-", "−", "–"}) and value != 0:
            value = -abs(value)
        extracted.append(_ExtractedNumber(value, is_pct, unit_kind, has_cur))
    return extracted


def _v3_is_uncertain_or_hedged(norm: str, folded: str) -> bool:
    if norm.endswith("?") or _V3_HEDGE_RE.search(folded):
        return True
    if_hits = _V3_IF_RE.findall(folded)
    if len(if_hits) >= 2 or (if_hits and _V3_ALT_BRANCH_RE.search(folded)):
        return True
    if not if_hits:
        return False
    sents = [s.strip() for s in re.split(r"[;!?]+|\.(?!\d)|\n+", folded) if s.strip()]
    return any(_V3_IF_THEN_RE.search(s) for s in sents) and all(_V3_IF_RE.search(s) for s in sents)


def _v3_match_fallback(expected: bool, folded: str) -> bool:
    wins = [
        re.split(r"[,;.]", folded[max(0, m.start() - 28) : m.start()])[-1]
        for m in _V3_FLOOR_REF_RE.finditer(folded)
    ]
    has_lt = any(_V3_CMP_LT_RE.search(w) or _V3_NEG_GT_RE.search(w) for w in wins)
    has_gt = any(_V3_CMP_GT_RE.search(_V3_NEG_GT_RE.sub(" ", w)) for w in wins)
    has_neg = any(_V3_NEG_FLOOR_RE.search(w) for w in wins)
    has_pos = any(_V3_POS_FLOOR_RE.search(_V3_NEG_FLOOR_RE.sub(" ", w)) for w in wins)
    pct_only = (not wins) and ("5%" in folded or "5 phan tram" in folded) and "doanh thu" in folded
    is_true, is_false = has_lt or has_pos, has_gt or has_neg or pct_only
    return (is_true and not is_false) if expected else (is_false and not is_true)


def _v3_match_applicable(expected: bool, norm: str, folded: str) -> bool:
    no_neg_ex = _V3_NEG_EXEMPT_RE.sub(" ", folded)
    has_false = bool(_V3_NOT_APP_RE.search(folded)) or bool(_V3_EXEMPT_RE.search(no_neg_ex))
    cleaned = _V3_NOT_APP_RE.sub(" ", folded)
    explicit_pos = bool(_V3_APP_POS_RE.search(cleaned)) or any(
        p.search(_NEGATED_EXCEEDS_RE.sub(" ", norm)) for p in _EXCEEDS_PATTERNS
    )
    within_pos = any(p.search(norm) for p in _WITHIN_PATTERNS)
    has_true = explicit_pos or (within_pos and not has_false)
    return (has_true and not has_false) if expected else (has_false and not has_true)


def _v3_match_exceeds(expected: bool, norm: str) -> bool:
    cleaned = _NEGATED_EXCEEDS_RE.sub(" ", norm)
    has_exc = any(p.search(cleaned) for p in (*_EXCEEDS_PATTERNS, _V3_EXCEEDS_EXTRA))
    has_wth = any(p.search(norm) for p in (*_WITHIN_PATTERNS, _V3_WITHIN_EXTRA))
    return (has_exc and not has_wth) if expected else (has_wth and not has_exc)


def _match_bool_v3_domain(expected: bool, norm: str, fact: RequiredFact) -> bool | None:
    meta = _strip_diacritics(_normalize_text(f"{fact.fact_id} {fact.description}"))
    folded = _strip_diacritics(norm)
    is_fb = bool(_V3_FALLBACK_CUE.search(meta))
    is_app = (not is_fb) and bool(_V3_APPLICABLE_CUE.search(meta))
    if not (is_fb or is_app or _V3_EXCEEDS_CUE.search(meta)):
        return None
    if _v3_is_uncertain_or_hedged(norm, folded):
        return False
    if _V3_IF_RE.search(folded):
        sents = [s.strip() for s in re.split(r"[;!?]+|\.(?!\d)|\n+", norm) if s.strip()]
        norm = ". ".join(s for s in sents if not _V3_IF_THEN_RE.search(_strip_diacritics(s)))
        folded = _strip_diacritics(norm)
    if is_fb:
        return _v3_match_fallback(expected, folded)
    return (
        _v3_match_applicable(expected, norm, folded)
        if is_app
        else _v3_match_exceeds(expected, norm)
    )


def _match_bool(
    expected: bool,
    text: str,
    *,
    fact: RequiredFact | None = None,
    rubric_version: RubricVersion = "v2",
) -> bool:
    norm = _normalize_text(text)
    t_exp = bool(_BOOL_EXPLICIT_TRUE_RE.search(norm))
    f_exp = bool(_BOOL_EXPLICIT_FALSE_RE.search(norm))
    if t_exp and f_exp:
        return False
    if t_exp or f_exp:
        return expected is t_exp
    if rubric_version == "v3" and fact is not None:
        v3_verdict = _match_bool_v3_domain(expected, norm, fact)
        if v3_verdict is not None:
            return v3_verdict
    has_false = any(pat.search(norm) for pat in _BOOL_FALSE_PATTERNS)
    has_true = any(pat.search(_BOOL_NEGATED_TRUE_RE.sub(" ", norm)) for pat in _BOOL_TRUE_PATTERNS)
    return (has_false and not has_true) if expected is False else (has_true and not has_false)


_V3_UNIT_PAIRS = (
    "%=percent|phan tram=percent|thang=months|ngay=days|ngay lam viec=business_days|"
    "nam=years|gio=hours|ngay trong thang=day_of_month"
)
_V3_UNIT_ALIASES = {k: v for k, _, v in (p.partition("=") for p in _V3_UNIT_PAIRS.split("|"))}
_V3_PCT_TOLERANCE = Decimal("0.01")


def _normalize_unit(unit: str | None, rubric_version: RubricVersion) -> str | None:
    if not unit:
        return None
    if rubric_version == "v2":
        return unit.lower()
    folded = _strip_diacritics(_normalize_text(unit))
    return _V3_UNIT_ALIASES.get(folded, folded)


def _match_number(
    expected: Decimal, unit: str | None, text: str, *, rubric_version: RubricVersion = "v2"
) -> bool:
    unit_norm = _normalize_unit(unit, rubric_version)
    numbers = _extract_numbers(text, normalize_halves=unit_norm == "ratio")
    if unit_norm == "percent":
        tol = _V3_PCT_TOLERANCE if rubric_version == "v3" else Decimal(0)
        return any(item.is_percent and abs(item.value - expected) <= tol for item in numbers)
    if unit_norm == "vnd":
        return any(
            not x.is_percent and x.unit_kind is None and x.value == expected for x in numbers
        )
    if unit_norm in {"hours", "days", "business_days", "months", "years", "day_of_month"}:
        return any(item.unit_kind == unit_norm and item.value == expected for item in numbers)
    if unit_norm == "ratio":
        return any(
            not x.has_currency and x.unit_kind is None and x.value == expected for x in numbers
        )
    if unit_norm is None and expected == Decimal("0.5") and _HALF_RE.search(_normalize_text(text)):
        return True
    return any(not item.is_percent and item.value == expected for item in numbers)


def _match_date(expected: str, text: str) -> bool:
    iso_match = _ISO_DATE_RE.fullmatch(expected.strip())
    if iso_match is None:
        return _normalize_text(expected) in _normalize_text(text)
    year, month, day = iso_match.groups()
    m_int, d_int, norm = int(month), int(day), _normalize_text(text)
    candidates = (
        rf"(?<!\d){year}[-/]0?{m_int}[-/]0?{d_int}(?!\d)",
        rf"(?<!\d)0?{d_int}[-/.]0?{m_int}[-/.]{year}(?!\d)",
        rf"\bngày\s+0?{d_int}\s+tháng\s+0?{m_int}\s+năm\s+{year}\b",
    )
    return any(re.search(pat, norm) for pat in candidates)


def _matches_synonym(key: str, norm_text: str) -> bool:
    for syn in _TOKEN_SYNONYMS[key]:
        left = r"\b" if syn[0].isalnum() else ""
        right = r"\b" if syn[-1].isalnum() else ""
        if re.search(left + re.escape(syn) + right, norm_text):
            return True
    return False


def _match_known_zero(text: str, source_items: Sequence[EvidenceItem]) -> bool:
    amounts = [x.value for x in _extract_numbers(text) if x.unit_kind is None]
    if amounts:
        return all(value == 0 for value in amounts)
    return _matches_synonym("known_zero", _normalize_text(text)) or any(
        isinstance(ev.value, str) and ev.value.strip().lower() == "known_zero"
        for ev in source_items
    )


def _match_string_token(expected: str, text: str, source_items: Sequence[EvidenceItem]) -> bool:
    exp_key = expected.strip().lower()
    if exp_key == "known_zero":
        return _match_known_zero(text, source_items)
    norm_text = _normalize_text(text)
    if exp_key == "exceeds_limit":
        cleaned = _NEGATED_EXCEEDS_RE.sub(" ", norm_text)
        return any(pat.search(cleaned) for pat in _EXCEEDS_PATTERNS)
    if exp_key == "within_limit":
        return any(pat.search(norm_text) for pat in _WITHIN_PATTERNS)
    if exp_key in _TOKEN_SYNONYMS:
        return _matches_synonym(exp_key, norm_text)
    norm_expected = _normalize_text(expected)
    return norm_expected in norm_text or (
        len(norm_expected) >= 6 and _strip_diacritics(norm_expected) in _strip_diacritics(norm_text)
    )


def _match_fact_value(
    fact: RequiredFact,
    text: str,
    source_items: Sequence[EvidenceItem],
    *,
    rubric_version: RubricVersion = "v2",
) -> bool:
    if not text.strip():
        return False
    expected = fact.expected_value
    if isinstance(expected, bool):
        return _match_bool(expected, text, fact=fact, rubric_version=rubric_version)
    if isinstance(expected, (int, Decimal)):
        return _match_number(Decimal(expected), fact.unit, text, rubric_version=rubric_version)
    if fact.unit == "date" or (
        isinstance(expected, str) and _ISO_DATE_RE.fullmatch(expected.strip())
    ):
        return _match_date(str(expected), text)
    return _match_string_token(str(expected), text, source_items)
