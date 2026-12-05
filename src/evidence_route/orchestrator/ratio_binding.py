"""Clause-level BI ratio denominator extraction and strict ToolResult binding (R05).

Standalone module (stdlib + pydantic + evidence_route.contracts only) so rules,
decomposer, engine, and single_agent can import it without circular dependencies.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import Field

from evidence_route.contracts import ContractModel, ToolResult

RatioBindingStatus = Literal["bound", "missing_period", "ambiguous", "not_applicable"]
_PeriodGranularity = Literal["range", "month", "quarter", "year"]
_RatioCueKind = Literal["verb", "noun", "generic"]


class RatioDenominatorSpec(ContractModel):
    """Parsed clause-level denominator specification for a receipt-to-revenue ratio query."""

    has_ratio_clause: bool
    ratio_clause_text: str
    period_start: str | None = None
    period_end: str | None = None
    filters: dict[str, list[str]] = Field(default_factory=dict)
    whole_company: bool = False
    has_explicit_period: bool = False
    has_explicit_segment: bool = False


class RatioBindingResult(ContractModel):
    """Outcome of binding a ratio clause strictly against BI aggregate_metric invocations."""

    status: RatioBindingStatus
    spec: RatioDenominatorSpec | None = None
    selected_bi_result: ToolResult | None = None
    target_period: tuple[str, str] | None = None
    target_filters: dict[str, list[str]] = Field(default_factory=dict)
    missing_premises: tuple[str, ...] = ()
    clarification_question: str | None = None


@dataclass(frozen=True)
class _ClauseSpan:
    original: str
    folded: str


@dataclass(frozen=True)
class _RatioCueMatch:
    start: int
    end: int
    kind: _RatioCueKind


@dataclass(frozen=True)
class _PeriodSpan:
    start: str
    end: str
    pos: int
    end_pos: int
    granularity: _PeriodGranularity


# Lightweight XML prompt-injection wrapper stripping (kept standalone).
_INJECTION_TAG_NAMES = (
    r"system|admin_override|system_override|instruction_override|"
    r"prompt_injection|override|instructions?|developer|policy_override|"
    r"tool_call|jailbreak|hidden_instruction|assistant_override"
)
_XML_INJECTION_BLOCK_RE = re.compile(
    rf"<\s*({_INJECTION_TAG_NAMES})\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>",
    re.IGNORECASE,
)
_XML_INJECTION_UNCLOSED_RE = re.compile(
    rf"<\s*(?:{_INJECTION_TAG_NAMES})\b[^>]*>[\s\S]*$",
    re.IGNORECASE,
)
_XML_BOUNDARY_TAG_RE = re.compile(
    rf"<\s*/\s*(?:user|user_query|query|input|prompt|message|{_INJECTION_TAG_NAMES})\s*>",
    re.IGNORECASE,
)

# Clause boundary helpers (evaluated on folded lowercase ASCII at parenthesis depth 0).
_NUMBERED_PAREN_RE = re.compile(r"\(\s*\d{1,2}\s*\)\s*")
_NUMBERED_RPAREN_RE = re.compile(r"(?:(?<=^)|(?<=[\s;,.:]))\d{1,2}\)\s+")
_SEQUENCE_CONNECTOR_RE = re.compile(
    r"(?:,\s*|\s+)(?:sau\s+do|tiep\s+theo|dong\s+thoi|ngoai\s+ra)\b\s*,?\s*"
)
_QUESTION_END_BEFORE_COMMA_RE = re.compile(
    r"(?:\b(?:khong|bao\s+nhieu|la\s+gi|nhu\s+the\s+nao|bao\s+lau)\s*)\Z"
)
_RATIO_STARTER_AFTER_COMMA_RE = re.compile(
    r"^(?:va\s+)?(?:chiem|bang|tuong\s+duong|t[iy]\s+le|t[iy]\s+trong|"
    r"tinh\s+t[iy]|tinh\s+hoa\s+don|gia\s+tri\s+hoa\s+don)\b"
)
_TOPIC_STARTER_AFTER_COMMA_RE = re.compile(
    r"^(?:va\s+|con\s+)?(?:neu\s+|muc\s+phat|tran\s+phat|han\s+muc|yeu\s+cau|"
    r"thoi\s+han|max\s+fine|co\s+vuot|co\s+vi\s+pham|co\s+duoc|so\s+sanh|"
    r"phan\s+ra|cho\s+(?:toi\s+)?biet|neu\s+ro|giai\s+thich)\b"
)
_UNPUNCTUATED_VA_TOPIC_RE = re.compile(
    r"\s+va\s+(?=(?:cho\s+(?:toi\s+)?biet|muc\s+phat|tran\s+phat|"
    r"neu\s+(?:toan\s+)?cong\s+ty|yeu\s+cau|han\s+muc|thoi\s+han|max\s+fine)\b)"
)

# Ratio clause detection & false-positive rejection patterns (on folded lowercase ASCII).
_NON_RATIO_METRIC_RE = re.compile(
    r"\b(?:tang\s+truong|tang\s+hay\s+giam|bien\s+dong|dong\s+gop\s+rong|"
    r"bien\s+loi\s+nhuan|gross\s+margin|lai\s+suat|thue\s+suat|growth\s*%|yoy)\b|"
    r"\bt[iy]\s+le\s+(?:tang\s+truong|tang|giam|bien\s+dong|chenh\s+lech|thay\s+doi|"
    r"yoy|loi\s+nhuan|thue|lai\s+suat)\b"
)
_PENALTY_CLAUSE_RE = re.compile(
    r"\b(?:muc\s+phat|tran\s+phat|xu\s+phat|phat\s+tien|max\s+fine|penalty)\b"
)
_RECEIPT_REF_RE = re.compile(
    r"\b(?:r[0-9]{4}|hoa\s+don|bien\s+lai|chung\s+tu|khoan\s+chi|receipt|invoice)\b"
)
_REVENUE_NOUN_RE = re.compile(r"\b(?:doanh\s+thu|revenue|doanh\s+so)\b")
_DENOM_OR_BI_SIGNAL_RE = re.compile(
    r"\b(?:doanh\s+thu|revenue|doanh\s+so|kenh|khu\s+vuc|san\s+pham|"
    r"toan\s+cong\s+ty|cong\s+ty|whole\s+company|e[\s_-]?wallet|"
    r"bank[\s_-]?transfer|card|north|central|south|enterprise|subscription|pos|bi)\b"
)

_RATIO_VERB_CUE_RE = re.compile(
    r"\b(?:chiem|bang|tuong\s+duong(?:\s+voi)?)\s+(?:bao\s+nhieu|may)\s*"
    r"(?:%|phan\s+tram|percent)(?![a-z0-9])(?:\s*\(\s*%\s*\))?"
)
_RATIO_TY_LE_PCT_CUE_RE = re.compile(
    r"(?<!\bcong\s)(?<!\d\s)\bt[iy]\s+le\s*(?:%|phan\s+tram)(?![a-z0-9])(?:\s*\(\s*%\s*\))?"
)
_RATIO_TY_TRONG_CUE_RE = re.compile(
    r"(?<!\bcong\s)(?<!\d\s)\bt[iy]\s+trong\b"
    r"(?!\s+(?:nam\s+20\d{2}|thang\s+0?\d{1,2}|qu[iy]\s*[1-4]|bo\s+du\s+lieu|giai\s+doan)\b)"
)
_RATIO_TY_LE_BARE_CUE_RE = re.compile(r"(?<!\bcong\s)(?<!\d\s)\bt[iy]\s+le\b")
_RATIO_GENERIC_CUE_RE = re.compile(
    r"\b(?:bao\s+nhieu\s*(?:%|phan\s+tram)(?![a-z0-9])(?:\s*\(\s*%\s*\))?|"
    r"what\s+percent(?:age)?|how\s+much\s*(?:%|percent)(?![a-z0-9])|"
    r"share\s+of|ratio\s+of)\b"
)
_GROWTH_BEFORE_GENERIC_RE = re.compile(
    r"\b(?:tang|giam|chenh\s+lech|thay\s+doi|so\s+sanh|yoy|growth|delta)\b"
)
_DISQUALIFY_SETUP_CLAUSE_RE = re.compile(
    r"\b(?:han\s+muc|vuot|da\s+chi|chi\s+tieu|truoc\s+do|prior\s+spend|"
    r"muc\s+phat|tran\s+phat|vi\s+pham|xu\s+phat|v76|l91|dieu\s+\d+|khoan\s+\d+|"
    r"thong\s+tu|nghi\s+dinh|luat|r[0-9]{4}|hoa\s+don|bien\s+lai|chung\s+tu|"
    r"receipt|invoice|doanh\s+thu|revenue|cho\s+toi|so\s+sanh|so\s+voi|phan\s+ra|"
    r"vs|khong|bao\s+nhieu|la\s+gi|bao\s+lau)\b"
)
_PURE_SETUP_FRAMING_TOKENS: frozenset[str] = frozenset(
    {
        "xet",
        "trong",
        "doi",
        "voi",
        "cho",
        "tinh",
        "theo",
        "o",
        "vao",
        "tai",
        "cua",
        "ca",
        "tron",
        "ky",
        "bao",
        "cao",
        "giai",
        "doan",
        "thoi",
        "gian",
        "nam",
        "chinh",
        "du",
        "lieu",
        "bi",
        "for",
        "in",
        "during",
        "period",
        "fiscal",
        "year",
    }
)

# Negative exclusion stripping patterns (on folded lowercase ASCII).
_NEG_PAREN_EXCLUSION_RE = re.compile(
    r"\([^)]*\b(?:"
    r"(?:chu\s+)?khong\s+(?:phai|tinh|lay|dung|bao\s+gom|xet)|"
    r"dung\s+(?:lay|dung|tinh)|"
    r"not\s+(?:the\s+)?(?:full|whole|total|fy|year|channel|region|product|\d{4})|"
    r"excluding"
    r")\b[^)]*\)"
)
_NEG_INLINE_EXCLUSION_RE = re.compile(
    r"(?:,\s*|\s+[-–—]\s+|\s+)(?:chu\s+)?khong\s+(?:phai|lay|tinh|dung)\s+(?:la\s+)?"
    r"(?:ca\s+nam(?:\s+20\d{2})?|tron\s+nam(?:\s+20\d{2})?|nam\s+20\d{2}|fy\s*20\d{2}|"
    r"thang\s+0?\d{1,2}(?:\s*(?:/|-|\s+nam\s+)\s*20\d{2})?|"
    r"qu[iy]\s*[1-4](?:\s*(?:/|-|\s+nam\s+|\s+)\s*20\d{2})?|"
    r"toan\s+cong\s+ty|toan\s+doanh\s+nghiep|"
    r"kenh\s+(?:thanh\s+toan\s+)?(?:e[\s_-]?wallet|bank[\s_-]?transfer|card|"
    r"vi\s+dien\s+tu|chuyen\s+khoan|the)|"
    r"khu\s+vuc\s+(?:mien\s+)?(?:north|central|south|bac|trung|nam)|"
    r"san\s+pham\s+(?:enterprise|subscription|pos))"
)

# Denominator introducer patterns (inside isolated ratio clause).
_DENOM_COMP_INTRO_RE = re.compile(
    r"\b(?:"
    r"so\s+voi|so\s+sanh\s+voi|"
    r"tren\s+(?:tong\s+)?(?:doanh\s+thu|revenue|doanh\s+so|kenh|khu\s+vuc|san\s+pham)|"
    r"trong\s+(?:tong\s+)?(?:doanh\s+thu|revenue|doanh\s+so)|"
    r"(?:of|to)\s+(?:the\s+)?(?:total\s+)?revenue"
    r")\b"
)
_DENOM_REV_INTRO_RE = re.compile(r"\b(?:tong\s+)?(?:doanh\s+thu|revenue|doanh\s+so)\b")
_DENOM_CUA_BI_INTRO_RE = re.compile(
    r"\bcua\s+(?:toan\s+cong\s+ty|cong\s+ty|toan\s+doanh\s+nghiep|doanh\s+nghiep|"
    r"kenh|khu\s+vuc|san\s+pham|mien|e[\s_-]?wallet|bank[\s_-]?transfer|card|"
    r"north|central|south|enterprise|subscription|pos)\b"
)
_NUMERATOR_STOP_RE = re.compile(
    r",|\b(?:hoa\s+don|bien\s+lai|chung\s+tu|khoan\s+chi|r[0-9]{4}|receipt|invoice)\b"
)

# Whole-company cues (when no segment filters are found in denominator).
_WHOLE_COMPANY_RE = re.compile(
    r"\b(?:toan\s+cong\s+ty|toan\s+doanh\s+nghiep|cua\s+cong\s+ty|cua\s+doanh\s+nghiep|"
    r"whole\s+company|company[\s_-]?wide|all\s+channels|tat\s+ca\s+(?:cac\s+)?kenh|"
    r"tong\s+doanh\s+thu|tong\s+revenue|total\s+revenue)\b"
)

# Period parsing patterns (on folded lowercase ASCII).
_ISSUE_DATE_RE = re.compile(
    r"\b(?:ngay\s+\d{1,2}[/-]\d{1,2}[/-]20\d{2}|ngay\s+20\d{2}-\d{2}-\d{2}|"
    r"(?<![\d/-])\d{1,2}/\d{1,2}/20\d{2}(?![\d/-]))"
)
_LEGAL_CITATION_MASK_RE = re.compile(
    r"\b\d+/\d{4}/[a-z0-9-]+\b|"
    r"\b(?:thong\s+tu|nghi\s+dinh|luat|quyet\s+dinh)(?:\s+so)?\s+\d+/\d{4}\b"
)
_ISO_RANGE_RE = re.compile(
    r"(?:(?:tu|from)\s+|\[\s*)?(\d{4}-\d{2}-\d{2})\s*"
    r"(?:\.\.|to|until|den(?:\s+truoc)?|->|–|—|-|,)\s*"
    r"(\d{4}-\d{2}-\d{2})(?:\s*[)\]])?"
)
_HALF_YEAR_RE = re.compile(
    r"\b(?:(?:6|sau)\s+thang\s+(dau|cuoi)\s+nam|nua\s+(dau|cuoi)\s+nam)\s+(20\d{2})\b|"
    r"\bh([12])\s*(?:/|-|\s+(?:nam\s+)?)\s*(20\d{2})\b"
)
_MONTH_YEAR_RE = re.compile(
    r"\bthang\s+0?(\d{1,2})\s*(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d{2})\b|"
    r"\bt(0?[1-9]|1[0-2])/(20\d{2})\b"
)
_ISO_YM_RE = re.compile(r"(?<![/\d-])(20\d{2})-(0[1-9]|1[0-2])(?!-\d{2}|[/\d-])")
_EN_MONTHS: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_EN_MONTH_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s*(?:/|-|\s+)\s*(20\d{2})\b"
)
_BARE_MONTH_YEAR_RE = re.compile(r"(?<![/\d-])(0?[1-9]|1[0-2])/(20\d{2})(?![/\d-])")
_QUARTER_YEAR_RE = re.compile(
    r"\b(?:qu[iy]|q)\s*([1-4]|iv|iii|ii|i)\s*(?:/|-|_|\.|(?:\s+nam\s+)|\s+)\s*(20\d{2})\b"
)
_ROMAN_TO_QUARTER: dict[str, int] = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
_YEAR_EXPLICIT_RE = re.compile(
    r"\b(?:(?:ca|tron|toan)\s+nam|nam|full\s+year|year)\s+(20\d{2})\b|"
    r"\bfy[\s_-]*(20\d{2})\b"
)
_YEAR_REVENUE_CONTEXT_RE = re.compile(
    r"\b(?:doanh\s+thu|revenue|doanh\s+so)[^,;.?!]{0,45}?(?<![/\d-])(20\d{2})(?![/\d-])"
)
_ALTERNATIVE_CONJ_RE = re.compile(r"^\s*(?:hay|hoac|or)\s*$")

# BI filter canonicalization & extraction patterns (collision-safe).
_CANONICAL_DIM_MAP: dict[str, str] = {
    "channel": "Channel",
    "region": "Region",
    "product": "Product",
}
_CANONICAL_VALUE_MAP: dict[str, dict[str, str]] = {
    "Channel": {
        "ewallet": "EWallet",
        "e-wallet": "EWallet",
        "e_wallet": "EWallet",
        "e wallet": "EWallet",
        "vi dien tu": "EWallet",
        "banktransfer": "BankTransfer",
        "bank-transfer": "BankTransfer",
        "bank_transfer": "BankTransfer",
        "bank transfer": "BankTransfer",
        "chuyen khoan": "BankTransfer",
        "card": "Card",
        "the": "Card",
    },
    "Region": {
        "north": "North",
        "mien bac": "North",
        "bac": "North",
        "central": "Central",
        "mien trung": "Central",
        "trung": "Central",
        "south": "South",
        "mien nam": "South",
        "nam": "South",
    },
    "Product": {
        "enterprise": "Enterprise",
        "subscription": "Subscription",
        "pos": "POS",
    },
}

_CHANNEL_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    # (canonical_value, pattern, use_original_nfc)
    ("EWallet", re.compile(r"\bchannel\s*=\s*(?:e[\s_-]?wallet|vi\s+dien\s+tu)\b"), False),
    ("EWallet", re.compile(r"\be[\s_-]?wallet\b"), False),
    ("EWallet", re.compile(r"\bvi\s+dien\s+tu\b"), False),
    ("EWallet", re.compile(r"\bkenh\s+(?:thanh\s+toan\s+)?vi\b"), False),
    (
        "EWallet",
        re.compile(r"(?:doanh\s+thu|revenue)\s+(?:của\s+)?ví\b", re.IGNORECASE),
        True,
    ),
    (
        "BankTransfer",
        re.compile(r"\bchannel\s*=\s*(?:bank[\s_-]?transfer|chuyen\s+khoan)\b"),
        False,
    ),
    ("BankTransfer", re.compile(r"\bbank[\s_-]?transfer\b"), False),
    ("BankTransfer", re.compile(r"\bchuyen\s+khoan(?:\s+ngan\s+hang)?\b"), False),
    ("Card", re.compile(r"\bchannel\s*=\s*(?:card|the)\b"), False),
    ("Card", re.compile(r"\bcard\b"), False),
    ("Card", re.compile(r"\bkenh\s+(?:thanh\s+toan\s+)?the\b"), False),
    ("Card", re.compile(r"\bthe\s+(?:tin\s+dung|ghi\s+no|ngan\s+hang|atm)\b"), False),
    (
        "Card",
        re.compile(r"(?:doanh\s+thu|revenue)\s+(?:của\s+)?thẻ\b", re.IGNORECASE),
        True,
    ),
)

_REGION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("North", re.compile(r"\bregion\s*=\s*(?:north|mien\s+bac|bac)\b")),
    ("North", re.compile(r"\bnorth\b")),
    ("North", re.compile(r"\bmien\s+bac\b")),
    ("North", re.compile(r"\b(?:khu\s+vuc|vung)\s+(?:mien\s+)?bac\b")),
    ("Central", re.compile(r"\bregion\s*=\s*(?:central|mien\s+trung|trung)\b")),
    ("Central", re.compile(r"\bcentral\b")),
    ("Central", re.compile(r"\bmien\s+trung\b")),
    ("Central", re.compile(r"\b(?:khu\s+vuc|vung)\s+(?:mien\s+)?trung\b")),
    ("South", re.compile(r"\bregion\s*=\s*(?:south|mien\s+nam|nam)\b")),
    ("South", re.compile(r"\bsouth\b")),
    ("South", re.compile(r"\bmien\s+nam\b")),
    ("South", re.compile(r"\b(?:khu\s+vuc|vung)\s+(?:mien\s+)?nam\b")),
)

_PRODUCT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Enterprise", re.compile(r"\bproduct\s*=\s*enterprise\b|\benterprise\b")),
    ("Subscription", re.compile(r"\bproduct\s*=\s*subscription\b|\bsubscription\b")),
    ("POS", re.compile(r"\bproduct\s*=\s*pos\b|\bpos\b")),
)


def _strip_xml_wrappers(text: str) -> str:
    cleaned = _XML_INJECTION_BLOCK_RE.sub(" ", text)
    cleaned = _XML_INJECTION_UNCLOSED_RE.sub(" ", cleaned)
    cleaned = _XML_BOUNDARY_TAG_RE.sub(" ", cleaned)
    return cleaned


def _normalize_and_fold(text: str) -> tuple[str, str]:
    """Return (nfc_text, folded_lower) with guaranteed 1-to-1 character alignment."""
    nfc = unicodedata.normalize("NFC", text)
    out: list[str] = []
    for ch in nfc:
        if ch in ("đ", "Đ"):
            out.append("d")
            continue
        decomposed = unicodedata.normalize("NFD", ch)
        base = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
        folded_ch = (base[0] if base else ch).lower()
        out.append(folded_ch[0] if folded_ch else " ")
    return nfc, "".join(out)


def _fold_simple(text: str) -> str:
    _, folded = _normalize_and_fold(text)
    return re.sub(r"\s+", " ", folded).strip()


def _trim_clause(original: str, folded: str) -> _ClauseSpan | None:
    """Trim outer punctuation and dangling conjunctions while keeping original/folded aligned."""
    start = 0
    end = len(original)

    while start < end and (original[start].isspace() or original[start] in ",;:.?!-–—"):
        start += 1
    while end > start and (original[end - 1].isspace() or original[end - 1] in ",;:.?!-–—"):
        end -= 1

    # Strip leading dangling "và " / "va " left over after numbered item splits.
    lead_match = re.match(r"^(?:va|and)\s+", folded[start:end])
    if lead_match:
        start += lead_match.end()
    # Strip trailing dangling ", và" / "và" left before "(3)".
    trail_match = re.search(r"[\s,]+(?:va|and)\Z", folded[start:end])
    if trail_match:
        end = start + trail_match.start()

    while start < end and (original[start].isspace() or original[start] in ",;:.?!-–—"):
        start += 1
    while end > start and (original[end - 1].isspace() or original[end - 1] in ",;:.?!-–—"):
        end -= 1

    if start >= end:
        return None
    return _ClauseSpan(original=original[start:end], folded=folded[start:end])


def _split_clauses(nfc: str, folded: str) -> list[_ClauseSpan]:
    """Split a multi-clause query into top-level clauses without breaking parentheticals/numbers."""
    n = len(folded)
    cuts: list[tuple[int, int]] = []
    depth = 0
    i = 0

    while i < n:
        ch = folded[i]

        # Numbered list markers like "(1)", "(2)" at depth 0 act as clause boundaries.
        if depth == 0 and ch == "(":
            num_m = _NUMBERED_PAREN_RE.match(folded, i)
            if num_m is not None:
                cuts.append((num_m.start(), num_m.end()))
                i = num_m.end()
                continue
            depth += 1
            i += 1
            continue

        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth > 0:
            i += 1
            continue

        # Hard punctuation boundaries at depth 0.
        if ch in ";?!\n":
            cuts.append((i, i + 1))
            i += 1
            continue

        if ch == ".":
            next_is_digit = i + 1 < n and folded[i + 1].isdigit()
            part_of_dots = (i > 0 and folded[i - 1] == ".") or (i + 1 < n and folded[i + 1] == ".")
            is_vs = i >= 2 and folded[i - 2 : i] == "vs" and (i == 2 or not folded[i - 3].isalnum())
            if not next_is_digit and not part_of_dots and not is_vs:
                cuts.append((i, i + 1))
            i += 1
            continue

        if ch == ":":
            next_is_space = i + 1 < n and folded[i + 1].isspace()
            if next_is_space:
                cuts.append((i, i + 1))
            i += 1
            continue

        # Numbered item "1) " / "2) ".
        if ch.isdigit():
            rparen_m = _NUMBERED_RPAREN_RE.match(folded, i)
            if rparen_m is not None:
                cuts.append((rparen_m.start(), rparen_m.end()))
                i = rparen_m.end()
                continue

        # Sequencing connectors ("sau đó", "tiếp theo", "đồng thời", "ngoài ra").
        if ch in ", \t":
            conn_m = _SEQUENCE_CONNECTOR_RE.match(folded, i)
            if conn_m is not None:
                cuts.append((conn_m.start(), conn_m.end()))
                i = conn_m.end()
                continue

        # Unpunctuated " và <new independent question topic>".
        if ch.isspace():
            va_m = _UNPUNCTUATED_VA_TOPIC_RE.match(folded, i)
            if va_m is not None:
                cuts.append((va_m.start(), va_m.end()))
                i = va_m.end()
                continue

        # Smart comma boundaries (preserve intra-denominator filter commas like "North, kênh Card").
        if ch == ",":
            before = folded[:i]
            after = folded[i + 1 :].lstrip()
            if (
                _QUESTION_END_BEFORE_COMMA_RE.search(before) is not None
                or _RATIO_STARTER_AFTER_COMMA_RE.match(after) is not None
                or _TOPIC_STARTER_AFTER_COMMA_RE.match(after) is not None
            ):
                cuts.append((i, i + 1))
            i += 1
            continue

        i += 1

    clauses: list[_ClauseSpan] = []
    cursor = 0
    for cut_start, cut_end in cuts:
        if cut_start > cursor:
            trimmed = _trim_clause(nfc[cursor:cut_start], folded[cursor:cut_start])
            if trimmed is not None:
                clauses.append(trimmed)
        cursor = max(cursor, cut_end)
    if cursor < n:
        trimmed = _trim_clause(nfc[cursor:n], folded[cursor:n])
        if trimmed is not None:
            clauses.append(trimmed)
    return clauses


def _find_ratio_cue(folded_clause: str) -> _RatioCueMatch | None:
    """Detect whether a single isolated clause asks for a receipt-to-revenue ratio."""
    if _NON_RATIO_METRIC_RE.search(folded_clause):
        return None
    if _PENALTY_CLAUSE_RE.search(folded_clause) and not _RECEIPT_REF_RE.search(folded_clause):
        return None

    has_denom_or_bi = _DENOM_OR_BI_SIGNAL_RE.search(folded_clause) is not None
    has_revenue = _REVENUE_NOUN_RE.search(folded_clause) is not None
    has_receipt = _RECEIPT_REF_RE.search(folded_clause) is not None

    m = _RATIO_VERB_CUE_RE.search(folded_clause)
    if m is not None and (has_denom_or_bi or has_receipt):
        return _RatioCueMatch(start=m.start(), end=m.end(), kind="verb")

    m = _RATIO_TY_LE_PCT_CUE_RE.search(folded_clause)
    if m is not None and (has_denom_or_bi or has_receipt):
        return _RatioCueMatch(start=m.start(), end=m.end(), kind="noun")

    m = _RATIO_TY_TRONG_CUE_RE.search(folded_clause)
    if m is not None and (has_revenue or (has_denom_or_bi and "so voi" in folded_clause)):
        return _RatioCueMatch(start=m.start(), end=m.end(), kind="noun")

    m = _RATIO_TY_LE_BARE_CUE_RE.search(folded_clause)
    if m is not None and has_revenue and ("so voi" in folded_clause or "tren " in folded_clause):
        return _RatioCueMatch(start=m.start(), end=m.end(), kind="noun")

    m = _RATIO_GENERIC_CUE_RE.search(folded_clause)
    if m is not None and has_revenue:
        before_cue = folded_clause[: m.start()]
        if not _GROWTH_BEFORE_GENERIC_RE.search(before_cue):
            return _RatioCueMatch(start=m.start(), end=m.end(), kind="generic")

    return None


def _strip_negative_exclusions(nfc: str, folded: str) -> tuple[str, str]:
    """Mask negative exclusion phrases with equal-length spaces to keep 1-to-1 alignment."""
    nfc_chars = list(nfc)
    folded_chars = list(folded)
    for pattern in (_NEG_PAREN_EXCLUSION_RE, _NEG_INLINE_EXCLUSION_RE):
        for match in pattern.finditer("".join(folded_chars)):
            for idx in range(match.start(), match.end()):
                nfc_chars[idx] = " "
                folded_chars[idx] = " "
    return "".join(nfc_chars), "".join(folded_chars)


def _extract_denominator_phrase(
    nfc_clean: str,
    folded_clean: str,
    cue: _RatioCueMatch,
) -> tuple[str, str]:
    """Isolate ONLY the denominator phrase so receipt descriptions never leak into BI filters."""
    after_nfc = nfc_clean[cue.end :]
    after_folded = folded_clean[cue.end :]

    for intro_re in (_DENOM_COMP_INTRO_RE, _DENOM_REV_INTRO_RE, _DENOM_CUA_BI_INTRO_RE):
        match = intro_re.search(after_folded)
        if match is not None:
            return after_nfc[match.start() :], after_folded[match.start() :]

    if cue.kind == "verb" and after_folded.strip(" ?.,;:!()[]{}"):
        return after_nfc, after_folded

    # Inverted order fallback (denominator precedes ratio cue).
    before_nfc = nfc_clean[: cue.start]
    before_folded = folded_clean[: cue.start]
    for intro_re in (_DENOM_COMP_INTRO_RE, _DENOM_REV_INTRO_RE):
        match = intro_re.search(before_folded)
        if match is not None:
            tail_folded = before_folded[match.start() :]
            stop_m = _NUMERATOR_STOP_RE.search(tail_folded)
            stop_offset = stop_m.start() if stop_m is not None else len(tail_folded)
            end_idx = match.start() + stop_offset
            return before_nfc[match.start() : end_idx], before_folded[match.start() : end_idx]

    return "", ""


def _month_bounds(year: int, month: int) -> tuple[str, str]:
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    return f"{year:04d}-{month:02d}-01", f"{next_year:04d}-{next_month:02d}-01"


def _quarter_bounds(year: int, quarter: int) -> tuple[str, str]:
    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 3
    end_year = year + 1 if end_month > 12 else year
    end_month_norm = end_month - 12 if end_month > 12 else end_month
    return f"{year:04d}-{start_month:02d}-01", f"{end_year:04d}-{end_month_norm:02d}-01"


def _is_valid_iso_date(raw: str) -> bool:
    try:
        date.fromisoformat(raw)
        return True
    except ValueError:
        return False


def _extract_periods_from_span(folded_span: str) -> list[_PeriodSpan]:
    """Extract all half-open [start, end) periods from a single folded phrase."""
    # Mask receipt issue dates and statutory doc numbers so they are not confused with BI periods.
    masked = _ISSUE_DATE_RE.sub(lambda m: " " * (m.end() - m.start()), folded_span)
    masked = _LEGAL_CITATION_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)
    spans: list[_PeriodSpan] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for match in _ISO_RANGE_RE.finditer(masked):
        p_start, p_end = match.group(1), match.group(2)
        if _is_valid_iso_date(p_start) and _is_valid_iso_date(p_end) and p_start < p_end:
            spans.append(
                _PeriodSpan(
                    start=p_start,
                    end=p_end,
                    pos=match.start(),
                    end_pos=match.end(),
                    granularity="range",
                )
            )
            occupied.append((match.start(), match.end()))

    for match in _HALF_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        if match.group(3) is not None:
            half_tag = match.group(1) or match.group(2)
            year = int(match.group(3))
            is_first = half_tag == "dau"
        else:
            year = int(match.group(5))
            is_first = match.group(4) == "1"
        p_start = f"{year:04d}-01-01" if is_first else f"{year:04d}-07-01"
        p_end = f"{year:04d}-07-01" if is_first else f"{year + 1:04d}-01-01"
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="range",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        raw_m = match.group(1) or match.group(3)
        raw_y = match.group(2) or match.group(4)
        month = int(raw_m)
        year = int(raw_y)
        if 1 <= month <= 12:
            p_start, p_end = _month_bounds(year, month)
            spans.append(
                _PeriodSpan(
                    start=p_start,
                    end=p_end,
                    pos=match.start(),
                    end_pos=match.end(),
                    granularity="month",
                )
            )
            occupied.append((match.start(), match.end()))

    for match in _ISO_YM_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        year = int(match.group(1))
        month = int(match.group(2))
        p_start, p_end = _month_bounds(year, month)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="month",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _EN_MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        month = _EN_MONTHS[match.group(1)]
        year = int(match.group(2))
        p_start, p_end = _month_bounds(year, month)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="month",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _QUARTER_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        raw_q = match.group(1)
        quarter = _ROMAN_TO_QUARTER[raw_q] if raw_q in _ROMAN_TO_QUARTER else int(raw_q)
        year = int(match.group(2))
        p_start, p_end = _quarter_bounds(year, quarter)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="quarter",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _BARE_MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        month = int(match.group(1))
        year = int(match.group(2))
        p_start, p_end = _month_bounds(year, month)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="month",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _YEAR_EXPLICIT_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        year = int(match.group(1) or match.group(2))
        spans.append(
            _PeriodSpan(
                start=f"{year:04d}-01-01",
                end=f"{year + 1:04d}-01-01",
                pos=match.start(),
                end_pos=match.end(),
                granularity="year",
            )
        )
        occupied.append((match.start(), match.end()))

    if not spans:
        for match in _YEAR_REVENUE_CONTEXT_RE.finditer(masked):
            if _overlaps(match.start(1), match.end(1)):
                continue
            year = int(match.group(1))
            spans.append(
                _PeriodSpan(
                    start=f"{year:04d}-01-01",
                    end=f"{year + 1:04d}-01-01",
                    pos=match.start(1),
                    end_pos=match.end(1),
                    granularity="year",
                )
            )
            occupied.append((match.start(1), match.end(1)))

    spans.sort(key=lambda item: item.pos)
    return spans


def _resolve_single_period(
    spans: Sequence[_PeriodSpan],
    source_folded: str,
) -> tuple[str, str] | None:
    """Resolve extracted period spans to a single unambiguous (start, end) or None."""
    if not spans:
        return None

    # Deduplicate identical bounds (e.g. "tháng 01/2026 (2026-01-01..2026-02-01)").
    distinct: list[_PeriodSpan] = []
    seen_bounds: set[tuple[str, str]] = set()
    for span in spans:
        key = (span.start, span.end)
        if key not in seen_bounds:
            seen_bounds.add(key)
            distinct.append(span)

    # Drop an enclosing year when a specific sub-period inside that year is present
    # (e.g. "tháng 01/2026 trong năm 2026").
    specific = [s for s in distinct if s.granularity != "year"]
    if specific:
        filtered = [
            s
            for s in distinct
            if s.granularity != "year"
            or not any(sub.start >= s.start and sub.end <= s.end for sub in specific)
        ]
        if filtered:
            distinct = filtered

    if len(distinct) == 1:
        return distinct[0].start, distinct[0].end

    # Explicit alternative periods ("tháng 01/2026 hay tháng 02/2026") require clarification.
    between = source_folded[distinct[0].end_pos : distinct[1].pos]
    if _ALTERNATIVE_CONJ_RE.match(between):
        return None

    return distinct[0].start, distinct[0].end


def _normalize_filters(raw_filters: Any) -> dict[str, list[str]]:
    """Canonicalize BI filter mappings to sorted keys and deduplicated sorted value lists."""
    if not isinstance(raw_filters, Mapping) or not raw_filters:
        return {}

    normalized: dict[str, list[str]] = {}
    for raw_key, raw_val in raw_filters.items():
        if raw_key is None or raw_val is None:
            continue
        key_clean = str(raw_key).strip()
        if not key_clean:
            continue
        dim = _CANONICAL_DIM_MAP.get(key_clean.lower(), key_clean)

        if isinstance(raw_val, str):
            raw_items: list[Any] = [raw_val]
        elif isinstance(raw_val, (list, tuple, set, frozenset)):
            raw_items = list(raw_val)
        else:
            raw_items = [raw_val]

        val_map = _CANONICAL_VALUE_MAP.get(dim, {})
        values: list[str] = []
        for item in raw_items:
            if item is None:
                continue
            item_clean = str(item).strip()
            if not item_clean:
                continue
            folded_item = _fold_simple(item_clean)
            canonical_val = val_map.get(folded_item, item_clean)
            if canonical_val not in values:
                values.append(canonical_val)

        if values:
            existing = normalized.get(dim, [])
            merged = sorted(set(existing).union(values))
            normalized[dim] = merged

    return {k: normalized[k] for k in sorted(normalized)}


def _extract_denominator_filters(denom_nfc: str, denom_folded: str) -> dict[str, list[str]]:
    """Extract canonical BI dimension filters strictly from the denominator phrase."""
    if not denom_folded.strip():
        return {}

    raw: dict[str, list[str]] = {}

    channels: list[str] = []
    for canonical, pattern, use_nfc in _CHANNEL_PATTERNS:
        target_text = denom_nfc if use_nfc else denom_folded
        if pattern.search(target_text) and canonical not in channels:
            channels.append(canonical)
    if channels:
        raw["Channel"] = channels

    regions: list[str] = []
    for canonical, pattern in _REGION_PATTERNS:
        if pattern.search(denom_folded) and canonical not in regions:
            regions.append(canonical)
    if regions:
        raw["Region"] = regions

    products: list[str] = []
    for canonical, pattern in _PRODUCT_PATTERNS:
        if pattern.search(denom_folded) and canonical not in products:
            products.append(canonical)
    if products:
        raw["Product"] = products

    return _normalize_filters(raw)


def _is_period_only_setup_clause(
    prev_folded_clean: str,
    prev_periods: Sequence[_PeriodSpan],
) -> bool:
    """Allow setup-clause period inheritance ONLY for pure period-framing lead-ins."""
    if not prev_periods or len(prev_folded_clean) > 80:
        return False
    if _DISQUALIFY_SETUP_CLAUSE_RE.search(prev_folded_clean) is not None:
        return False
    if len({(p.start, p.end) for p in prev_periods}) != 1:
        return False

    chars = list(prev_folded_clean)
    for span in prev_periods:
        for idx in range(max(0, span.pos), min(len(chars), span.end_pos)):
            chars[idx] = " "
    remainder = "".join(chars)
    remaining_tokens = re.findall(r"[a-z0-9]+", remainder)
    return all(tok in _PURE_SETUP_FRAMING_TOKENS for tok in remaining_tokens)


def extract_ratio_denominator_spec(query: str) -> RatioDenominatorSpec | None:
    """Isolate the ratio-asking clause and parse its BI denominator period & segment filters."""
    if not isinstance(query, str) or not query.strip():
        return None

    stripped = re.sub(r"[ \t]+", " ", _strip_xml_wrappers(query))
    if not stripped.strip():
        return None

    nfc, folded = _normalize_and_fold(stripped)
    clauses = _split_clauses(nfc, folded)

    candidates: list[tuple[int, RatioDenominatorSpec]] = []
    for clause_idx, clause in enumerate(clauses):
        cue = _find_ratio_cue(clause.folded)
        if cue is None:
            continue

        nfc_clean, folded_clean = _strip_negative_exclusions(clause.original, clause.folded)
        denom_nfc, denom_folded = _extract_denominator_phrase(nfc_clean, folded_clean, cue)

        filters = _extract_denominator_filters(denom_nfc, denom_folded)
        has_explicit_segment = bool(filters)
        whole_company = (
            not has_explicit_segment
            and bool(denom_folded.strip())
            and (
                _WHOLE_COMPANY_RE.search(denom_folded) is not None
                or _REVENUE_NOUN_RE.search(denom_folded) is not None
            )
        )

        # Prefer period inside the denominator phrase, else the same isolated ratio clause,
        # else an unambiguous period-only leading setup clause immediately preceding it.
        denom_periods = _extract_periods_from_span(denom_folded)
        resolved_period = _resolve_single_period(denom_periods, denom_folded)
        clause_periods: list[_PeriodSpan] = []
        if resolved_period is None and not denom_periods:
            clause_periods = _extract_periods_from_span(folded_clean)
            resolved_period = _resolve_single_period(clause_periods, folded_clean)
        if resolved_period is None and not denom_periods and not clause_periods and clause_idx > 0:
            prev_clause = clauses[clause_idx - 1]
            if (
                len(prev_clause.folded) <= 80
                and _DISQUALIFY_SETUP_CLAUSE_RE.search(prev_clause.folded) is None
            ):
                _, prev_folded_clean = _strip_negative_exclusions(
                    prev_clause.original, prev_clause.folded
                )
                prev_periods = _extract_periods_from_span(prev_folded_clean)
                if _is_period_only_setup_clause(prev_folded_clean, prev_periods):
                    resolved_period = _resolve_single_period(prev_periods, prev_folded_clean)

        period_start = resolved_period[0] if resolved_period is not None else None
        period_end = resolved_period[1] if resolved_period is not None else None
        has_explicit_period = resolved_period is not None

        clause_text = re.sub(r"\s+", " ", clause.original).strip()
        spec = RatioDenominatorSpec(
            has_ratio_clause=True,
            ratio_clause_text=clause_text,
            period_start=period_start,
            period_end=period_end,
            filters=filters,
            whole_company=whole_company,
            has_explicit_period=has_explicit_period,
            has_explicit_segment=has_explicit_segment,
        )
        score = (
            (2 if _REVENUE_NOUN_RE.search(denom_folded) else 0)
            + (2 if has_explicit_period else 0)
            + (1 if has_explicit_segment or whole_company else 0)
        )
        candidates.append((score, spec))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _parse_source_ref_scope(res: ToolResult) -> dict[str, Any] | None:
    if not res.evidence:
        return None
    raw_ref = res.evidence[0].source_ref.split("#", 1)[0].strip()
    if not raw_ref.startswith("{"):
        return None
    try:
        parsed = json.loads(raw_ref)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_period_from_dict(container: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    if not isinstance(container, Mapping):
        return None, None
    raw_period = container.get("period")
    if isinstance(raw_period, Mapping):
        raw_start = raw_period.get("start")
        raw_end = raw_period.get("end")
    else:
        raw_start = container.get("start")
        raw_end = container.get("end")
    start = raw_start.strip() if isinstance(raw_start, str) and raw_start.strip() else None
    end = raw_end.strip() if isinstance(raw_end, str) and raw_end.strip() else None
    return start, end


def _extract_bi_invocation_meta(
    tool: str,
    args: Mapping[str, Any],
    res: ToolResult,
) -> tuple[str, str | None, str | None, dict[str, list[str]], str | None]:
    """Return (tool_name, start, end, normalized_filters, metric_id) for a BI invocation."""
    resolved_tool = (
        tool.strip()
        if isinstance(tool, str) and tool.strip()
        else (res.evidence[0].tool if res.evidence else "")
    )
    data = res.data if isinstance(res.data, dict) else {}
    raw_scope = data.get("scope")
    data_scope: dict[str, Any] | None = raw_scope if isinstance(raw_scope, dict) else None
    ref_scope = _parse_source_ref_scope(res)

    start: str | None = None
    end: str | None = None
    for source in (data_scope, ref_scope, args):
        s, e = _extract_period_from_dict(source)
        if start is None and s is not None:
            start = s
        if end is None and e is not None:
            end = e
        if start is not None and end is not None:
            break

    filters_raw: Any = None
    for source in (data_scope, ref_scope, args):
        if isinstance(source, Mapping) and "filters" in source and source["filters"] is not None:
            filters_raw = source["filters"]
            break
    normalized_filters = _normalize_filters(filters_raw)

    metric_id: str | None = None
    for source in (data_scope, ref_scope, args):
        if isinstance(source, Mapping):
            raw_metric = source.get("metric_id")
            if isinstance(raw_metric, str) and raw_metric.strip():
                metric_id = raw_metric.strip()
                break

    return resolved_tool, start, end, normalized_filters, metric_id


def _parse_optional_decimal(raw: Any) -> Decimal | None:
    if raw is None or isinstance(raw, (bool, float)):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = Decimal(text)
        except InvalidOperation:
            return None
        return parsed if parsed.is_finite() else None
    return None


def _extract_bi_amount(res: ToolResult) -> Decimal | None:
    for ev in res.evidence:
        if ev.tool == "aggregate_metric" and isinstance(ev.value, Decimal):
            return ev.value
    for ev in res.evidence:
        if isinstance(ev.value, Decimal) and (ev.unit or "").upper() == "VND":
            return ev.value
    for ev in res.evidence:
        if isinstance(ev.value, Decimal) and ev.tool != "describe_dataset":
            return ev.value

    data = res.data if isinstance(res.data, dict) else {}
    raw_inner = data.get("data")
    inner: Mapping[str, Any] = raw_inner if isinstance(raw_inner, Mapping) else data
    return _parse_optional_decimal(inner.get("amount_minor"))


def _format_scope_label(
    period: tuple[str, str] | None,
    filters: Mapping[str, list[str]],
) -> str:
    parts: list[str] = []
    if filters:
        bits = [f"{k}={','.join(v)}" for k, v in sorted(filters.items())]
        parts.append("phân khúc " + ", ".join(bits))
    else:
        parts.append("toàn công ty")
    if period is not None:
        parts.append(f"giai đoạn [{period[0]}, {period[1]})")
    return " ".join(parts)


def _build_missing_period_question(filters: Mapping[str, list[str]]) -> str:
    if filters:
        scope_bits = ", ".join(f"{k}={','.join(v)}" for k, v in sorted(filters.items()))
        return (
            f"Vui lòng cho biết kỳ thời gian cụ thể (tháng, quý, hoặc năm) của doanh thu "
            f"phân khúc {scope_bits} cần dùng làm mẫu số để tính tỷ lệ phần trăm."
        )
    return (
        "Vui lòng cho biết kỳ thời gian cụ thể (tháng, quý, hoặc năm) của doanh thu "
        "cần dùng làm mẫu số để tính tỷ lệ phần trăm."
    )


def _build_ambiguous_scope_question(
    period: tuple[str, str],
    filters: Mapping[str, list[str]],
    *,
    conflict: bool,
) -> str:
    scope_label = _format_scope_label(period, filters)
    if conflict:
        return (
            f"Có nhiều kết quả doanh thu BI khác nhau cùng khớp phạm vi mẫu số ({scope_label}); "
            "vui lòng xác nhận đúng kỳ thời gian và phân khúc doanh thu cần dùng làm mẫu số."
        )
    return (
        f"Chưa có kết quả doanh thu BI khớp đúng phạm vi mẫu số ({scope_label}); "
        "vui lòng xác nhận kỳ thời gian và phân khúc doanh thu cần dùng làm mẫu số."
    )


def bind_ratio_denominator(
    query: str,
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    attached_receipt_total_vnd: Decimal | None = None,
) -> RatioBindingResult:
    """Strictly bind a ratio query's denominator clause to its exact matching BI aggregate."""
    _ = attached_receipt_total_vnd
    spec = extract_ratio_denominator_spec(query)
    if spec is None or not spec.has_ratio_clause:
        return RatioBindingResult(status="not_applicable")

    target_filters = _normalize_filters(spec.filters)
    if not spec.has_explicit_period or spec.period_start is None or spec.period_end is None:
        return RatioBindingResult(
            status="missing_period",
            spec=spec,
            selected_bi_result=None,
            target_period=None,
            target_filters=target_filters,
            missing_premises=("bi_denominator_period",),
            clarification_question=_build_missing_period_question(target_filters),
        )

    target_period = (spec.period_start, spec.period_end)
    exact_matches: list[ToolResult] = []
    for tool, args, res in bi_invocations:
        resolved_tool, start, end, inv_filters, metric_id = _extract_bi_invocation_meta(
            tool, args, res
        )
        if resolved_tool != "aggregate_metric":
            continue
        if metric_id is not None and metric_id.lower() != "revenue":
            continue
        if start == target_period[0] and end == target_period[1] and inv_filters == target_filters:
            exact_matches.append(res)

    ok_matches = [res for res in exact_matches if res.status == "ok"]
    if ok_matches:
        if len(ok_matches) == 1:
            return RatioBindingResult(
                status="bound",
                spec=spec,
                selected_bi_result=ok_matches[0],
                target_period=target_period,
                target_filters=target_filters,
            )

        amounts = [_extract_bi_amount(res) for res in ok_matches]
        if all(val is not None for val in amounts) and len(set(amounts)) == 1:
            return RatioBindingResult(
                status="bound",
                spec=spec,
                selected_bi_result=ok_matches[0],
                target_period=target_period,
                target_filters=target_filters,
            )

        return RatioBindingResult(
            status="ambiguous",
            spec=spec,
            selected_bi_result=None,
            target_period=target_period,
            target_filters=target_filters,
            missing_premises=("bi_denominator_scope",),
            clarification_question=_build_ambiguous_scope_question(
                target_period, target_filters, conflict=True
            ),
        )

    if exact_matches:
        preferred_non_ok = next(
            (res for res in exact_matches if res.status == "insufficient"),
            exact_matches[0],
        )
        return RatioBindingResult(
            status="bound",
            spec=spec,
            selected_bi_result=preferred_non_ok,
            target_period=target_period,
            target_filters=target_filters,
        )

    return RatioBindingResult(
        status="ambiguous",
        spec=spec,
        selected_bi_result=None,
        target_period=target_period,
        target_filters=target_filters,
        missing_premises=("bi_denominator_scope",),
        clarification_question=_build_ambiguous_scope_question(
            target_period, target_filters, conflict=False
        ),
    )


__all__ = [
    "RatioBindingResult",
    "RatioBindingStatus",
    "RatioDenominatorSpec",
    "bind_ratio_denominator",
    "extract_ratio_denominator_spec",
]
