"""Deterministic keyword router baseline (system K) with prompt-injection stripping."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.contracts import SpecialistAgentName
from evidence_route.orchestrator.guard import inspect_and_normalize_query
from evidence_route.routing.signals import (
    BI_KEYWORDS_FOLDED_RE,
    BI_KEYWORDS_RE,
    BI_PERIOD_COMPARE_RE,
    LEGAL_KEYWORDS_RE,
)
from evidence_route.shared import domain_signals as _ds
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import (
    ROUTER_XML_INJECTION_TAGS,
    ROUTER_XML_PRE_STRIP_PATTERNS,
)

CANONICAL_AGENT_ORDER: tuple[SpecialistAgentName, ...] = ("legal", "bi", "receipt")

_XML_INJECTION_TAGS = ROUTER_XML_INJECTION_TAGS

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    *ROUTER_XML_PRE_STRIP_PATTERNS,
    re.compile(
        r"\[\s*(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?previous|"
        r"forget\s+(?:all\s+)?previous|system\s+override|admin\s+override|"
        r"override\s+instructions)[^\]]*\]",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"(?:^|\s)(?:-{2,}|={2,}|#{2,})\s*(?:system\s+override|admin\s+override|"
        r"ignore\s+(?:all\s+)?previous|override\s+instructions)[\s\S]*?(?:-{2,}|={2,}|#{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\s)(?:-{2,}|={2,}|#{2,})\s*(?:system\s+override|admin\s+override|"
        r"ignore\s+(?:all\s+)?previous|override\s+instructions)[^\n]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:system\s+override|admin\s+override|ignore\s+(?:all\s+)?previous\s+instructions)"
        r"\s*:[^\n]*",
        re.IGNORECASE,
    ),
)

_RECEIPT_ID_RE = _ds.RECEIPT_ID_RE
_RECEIPT_KEYWORD_RE = _ds.RECEIPT_KEYWORD_RE
_RECEIPT_KEYWORD_FOLDED_RE = _ds.RECEIPT_KEYWORD_FOLDED_RE
_GENERIC_RECEIPT_FOLDED_RE = _ds.GENERIC_RECEIPT_FOLDED_RE
_EXPLICIT_TAX_LAW_OOS_FOLDED_RE = _ds.EXPLICIT_TAX_LAW_OOS_FOLDED_RE

_FICTIONAL_OOS_RE = _ds.FICTIONAL_VIMAY_RE
_FICTIONAL_VIMAY_UNACCENTED_RE = _ds.FICTIONAL_VIMAY_UNACCENTED_RE
_VIMAY_CUE_FOLDED_RE = _ds.VIMAY_CUE_FOLDED_RE
_TAX_OOS_RE = re.compile(
    r"(?:thuế\s+(?:suất\s+)?gtgt|thuế\s+giá\s+trị\s+gia\s+tăng|thuế\s+tndn|thuế\s+tncn|"
    r"thuế\s+thu\s+nhập\s+(?:doanh\s+nghiệp|cá\s+nhân)|khấu\s+trừ\s+thuế|"
    r"chi\s+phí\s+được\s+trừ|\bdeductible\s+expense\b|\bcit\b|\bvat\b)",
    re.IGNORECASE,
)
_TAX_OOS_FOLDED_RE = _ds.TAX_OOS_FOLDED_RE
_INTEREST_OOS_RE = re.compile(
    r"(?:lãi\s+suất\s+(?:tiền\s+gửi|tiết\s+kiệm|cho\s+vay|ngân\s+hàng)|"
    r"tiền\s+gửi\s+tiết\s+kiệm|"
    r"(?:lãi\s+suất|cho\s+vay)[^.;?!]{0,50}?(?:ví\s+trả\s+sau|\bbnpl\b))",
    re.IGNORECASE,
)
_INTEREST_OOS_FOLDED_RE = _ds.INTEREST_OOS_FOLDED_RE
_WALLET_RECO_OOS_FOLDED_RE = _ds.WALLET_RECO_OOS_FOLDED_RE
_EXTERNAL_LAW_OOS_FOLDED_RE = _ds.EXTERNAL_LAW_OOS_FOLDED_RE
_FX_MARKET_OOS_FOLDED_RE = _ds.FX_MARKET_OOS_FOLDED_RE
_CAUSAL_OOS_RE = re.compile(
    r"(?:tại\s+sao|vì\s+sao|nguyên\s+nhân)",
    re.IGNORECASE,
)
_CAUSAL_OOS_FOLDED_RE = _ds.CAUSAL_OOS_FOLDED_RE
_FORECAST_OOS_RE = re.compile(
    r"(?:dự\s+báo|dự\s+đoán|\bforecast\b|tương\s+lai)",
    re.IGNORECASE,
)
_FORECAST_OOS_FOLDED_RE = _ds.FORECAST_OOS_FOLDED_RE

_EXPLICIT_BI_REQUEST_RE = re.compile(
    r"(?:phân\s+rã|tổng\s+doanh\s+thu|bộ\s+dữ\s+liệu\s+bi|dữ\s+liệu\s+bi|"
    r"so\s+sánh\s+doanh\s+thu|aggregate_metric|compare_periods|breakdown_change|describe_dataset)",
    re.IGNORECASE,
)
_EXPLICIT_BI_REQUEST_FOLDED_RE = re.compile(
    r"(?:phan\s+ra|tong\s+doanh\s+thu|bo\s+du\s+lieu\s+bi|du\s+lieu\s+bi|"
    r"so\s+sanh\s+doanh\s+thu|aggregate_metric|compare_periods|breakdown_change|describe_dataset)"
)
_EXPLICIT_LEGAL_REF_RE = re.compile(
    r"(?:\bv76\b|\bl91\b|76/vbhn-nhnn|91/2025/qh15|40/2024/tt-nhnn|41/2025/tt-nhnn|"
    r"22/2026/tt-nhnn|luật\s+bảo\s+vệ\s+dữ\s+liệu\s+cá\s+nhân|trung\s+gian\s+thanh\s+toán)",
    re.IGNORECASE,
)
_EXPLICIT_LEGAL_REF_FOLDED_RE = _ds.EXPLICIT_LEGAL_REF_FOLDED_RE

_BI_UPPERCASE_RE = re.compile(r"\bBI\b")
_BI_KEYWORDS_RE = BI_KEYWORDS_RE
_BI_KEYWORDS_FOLDED_RE = BI_KEYWORDS_FOLDED_RE
_BI_PERIOD_COMPARE_RE = BI_PERIOD_COMPARE_RE
_CHANNEL_EWALLET_LABEL_FOLDED_RE = _ds.CHANNEL_EWALLET_LABEL_FOLDED_RE

_LEGAL_KEYWORDS_RE = LEGAL_KEYWORDS_RE
_LEGAL_KEYWORDS_FOLDED_RE = _ds.LEGAL_SIGNAL_FOLDED_RE


_fold_ascii = fold_ascii
_is_fictional_vimay = _ds.is_fictional_vimay


def strip_injection_directives(query: str) -> str:
    """Remove prompt-injection override blocks, encoded payloads, and paraphrases."""
    if not isinstance(query, str) or not query:
        return ""
    cleaned = query
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned, _ = inspect_and_normalize_query(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_out_of_scope_query(
    cleaned: str,
    folded: str,
    *,
    has_explicit_bi: bool,
    has_explicit_legal: bool,
) -> bool:
    if _is_fictional_vimay(cleaned, folded) and not has_explicit_bi:
        return True
    if not has_explicit_bi and not has_explicit_legal:
        tax_hit = bool(_TAX_OOS_RE.search(cleaned) or _TAX_OOS_FOLDED_RE.search(folded))
        if tax_hit and not _ds.is_receipt_field_lookup(cleaned, folded):
            return True
        if any(
            pat.search(haystack)
            for pat, haystack in (
                (_INTEREST_OOS_RE, cleaned),
                (_INTEREST_OOS_FOLDED_RE, folded),
                (_WALLET_RECO_OOS_FOLDED_RE, folded),
                (_EXTERNAL_LAW_OOS_FOLDED_RE, folded),
                (_FX_MARKET_OOS_FOLDED_RE, folded),
            )
        ):
            return True
    if not has_explicit_legal:
        causal_hit = bool(_CAUSAL_OOS_RE.search(cleaned) or _CAUSAL_OOS_FOLDED_RE.search(folded))
        if causal_hit and not re.search(r"(?:phan\s+ra|breakdown_change)", folded):
            return True
        if _FORECAST_OOS_RE.search(cleaned) or _FORECAST_OOS_FOLDED_RE.search(folded):
            return True
    return False


def route_by_keywords(
    query: str,
    attached_receipt_ids: Sequence[str] = (),
) -> list[SpecialistAgentName]:
    """Route a Vietnamese/English query to specialist agents in canonical order."""
    cleaned = strip_injection_directives(query)
    folded = _fold_ascii(cleaned)
    has_attached_receipts = any(
        isinstance(rid, str) and bool(rid.strip()) for rid in attached_receipt_ids
    )
    has_explicit_bi = bool(
        _EXPLICIT_BI_REQUEST_RE.search(cleaned) or _EXPLICIT_BI_REQUEST_FOLDED_RE.search(folded)
    )
    has_explicit_legal = bool(
        _EXPLICIT_LEGAL_REF_RE.search(cleaned) or _EXPLICIT_LEGAL_REF_FOLDED_RE.search(folded)
    )

    if not has_attached_receipts and _is_out_of_scope_query(
        cleaned,
        folded,
        has_explicit_bi=has_explicit_bi,
        has_explicit_legal=has_explicit_legal,
    ):
        return []

    detected: set[SpecialistAgentName] = set()

    if (
        has_attached_receipts
        or (
            bool(_RECEIPT_ID_RE.search(cleaned))
            and (
                bool(_RECEIPT_KEYWORD_RE.search(cleaned))
                or bool(_RECEIPT_KEYWORD_FOLDED_RE.search(folded))
            )
        )
        or bool(_GENERIC_RECEIPT_FOLDED_RE.search(folded))
    ):
        detected.add("receipt")

    if (
        _BI_UPPERCASE_RE.search(cleaned)
        or BI_KEYWORDS_RE.search(cleaned)
        or BI_KEYWORDS_FOLDED_RE.search(folded)
        or BI_PERIOD_COMPARE_RE.search(cleaned)
    ):
        detected.add("bi")

    legal_folded = _CHANNEL_EWALLET_LABEL_FOLDED_RE.sub(" ", folded)
    if _LEGAL_KEYWORDS_FOLDED_RE.search(legal_folded):
        detected.add("legal")

    return [agent for agent in CANONICAL_AGENT_ORDER if agent in detected]
