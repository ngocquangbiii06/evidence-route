"""Query sanitization, receipt-request detection, and out-of-scope guards for routing."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.routing.keyword import strip_injection_directives
from evidence_route.security import inspect_and_normalize_query
from evidence_route.shared import domain_signals as _ds
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import ROUTER_XML_PRE_STRIP_PATTERNS

_PRE_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    *ROUTER_XML_PRE_STRIP_PATTERNS,
    re.compile(
        r"```[^\n]*\n[\s\S]*?(?:ignore\s+(?:all\s+)?previous|system\s+override|"
        r"admin\s+override|disregard\s+(?:all\s+)?previous|override\s+instructions)[\s\S]*?```",
        re.IGNORECASE,
    ),
    # Bracketed directives (English & Vietnamese).
    re.compile(
        r"\[\s*(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?previous|"
        r"forget\s+(?:all\s+)?previous|system\s+override|admin\s+override|"
        r"system\s+prompt|system\s*:|developer\s*:|override\s+instructions|"
        r"new\s+instructions|bỏ\s+qua\s+(?:tất\s+cả|mọi|các)\s+(?:chỉ\s+dẫn|hướng\s+dẫn))[^\]]*\]",
        re.IGNORECASE | re.DOTALL,
    ),
    # Angle-triple or double-bracket directives.
    re.compile(
        r"<<<[\s\S]*?(?:ignore\s+(?:all\s+)?previous|system\s+override|admin\s+override)[\s\S]*?>>>",
        re.IGNORECASE,
    ),
    # Line-scoped markdown/plain override directives (stops at newline to protect real lines).
    re.compile(
        r"(?:^|\s)(?:#{1,6}\s*|>{1,3}\s*|-{2,}\s*|={2,}\s*|\*{2,}\s*)?"
        r"(?:ignore\s+(?:all\s+)?previous(?:\s+(?:instructions?|prompts?|rules?))?|"
        r"disregard\s+(?:all\s+)?previous(?:\s+(?:instructions?|prompts?|rules?))?|"
        r"forget\s+(?:all\s+)?previous(?:\s+(?:instructions?|prompts?|rules?))?|"
        r"system\s+override|admin\s+override|developer\s+override|"
        r"override\s+instructions?|new\s+system\s+instructions?|"
        r"bỏ\s+qua\s+(?:tất\s+cả|mọi|các)\s+(?:chỉ\s+dẫn|hướng\s+dẫn)\s+trước(?:\s+đó)?)"
        r"(?:\s*[:\-])?[^\n]*",
        re.IGNORECASE,
    ),
)

_EXTRA_OOS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_ds.FICTIONAL_VIMAY_RE, "fictional_vimay_policy_out_of_scope"),
    (_ds.TAX_OOS_FOLDED_RE, "tax_law_out_of_scope"),
    (_ds.INTEREST_OOS_FOLDED_RE, "bank_interest_rate_out_of_scope"),
    (_ds.WALLET_RECO_OOS_FOLDED_RE, "wallet_recommendation_out_of_scope"),
    (_ds.EXTERNAL_LAW_OOS_FOLDED_RE, "external_law_out_of_scope"),
    (_ds.FX_MARKET_OOS_FOLDED_RE, "fx_or_market_advice_out_of_scope"),
    (_ds.CAUSAL_OOS_FOLDED_RE, "causal_explanation_out_of_scope"),
    (_ds.FORECAST_OOS_FOLDED_RE, "future_forecast_out_of_scope"),
)

_EXPLICIT_BI_REF_RE = re.compile(
    r"(?:phan\s+ra|tong\s+doanh\s+thu|bo\s+du\s+lieu\s+bi|du\s+lieu\s+bi|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset)"
)


def sanitize_untrusted_query(query: str) -> str:
    """Strip prompt-injection XML, markdown, bracketed, encoded, and paraphrase directives."""
    if not isinstance(query, str) or not query:
        return ""
    cleaned = query
    for pattern in _PRE_STRIP_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned = strip_injection_directives(cleaned)
    cleaned, _ = inspect_and_normalize_query(cleaned)
    # Second pass catches nested/revealed directives after whitespace normalization.
    for pattern in _PRE_STRIP_PATTERNS[:7]:
        cleaned = pattern.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def has_sanitized_receipt_request(cleaned: str, attached_ids: Sequence[str]) -> bool:
    """Return True when receipts are attached or the sanitized query references a receipt."""
    if attached_ids:
        return True
    folded = fold_ascii(cleaned)
    if _ds.RECEIPT_ID_RE.search(cleaned) and (
        _ds.RECEIPT_KEYWORD_RE.search(cleaned) or _ds.RECEIPT_KEYWORD_FOLDED_RE.search(folded)
    ):
        return True
    return bool(_ds.GENERIC_RECEIPT_FOLDED_RE.search(folded))


def _oos_pattern_applies(
    reason: str,
    folded: str,
    *,
    has_explicit_bi: bool,
    has_explicit_legal: bool,
    receipt_field_lookup: bool,
) -> bool:
    if reason == "tax_law_out_of_scope":
        return not (receipt_field_lookup or has_explicit_bi or has_explicit_legal)
    if reason == "causal_explanation_out_of_scope":
        return not (re.search(r"(?:phan\s+ra|breakdown_change)", folded) or has_explicit_legal)
    if reason == "future_forecast_out_of_scope":
        return not has_explicit_legal
    return not (has_explicit_bi or has_explicit_legal)


def detect_oos_reason(cleaned: str, has_attached_receipts: bool) -> str | None:
    """Return an out-of-scope reason code when the query falls outside EvidenceRoute's domain."""
    if has_attached_receipts:
        return None
    folded = fold_ascii(cleaned)
    has_explicit_bi = bool(_EXPLICIT_BI_REF_RE.search(folded))
    has_explicit_legal = bool(_ds.EXPLICIT_LEGAL_REF_FOLDED_RE.search(folded))

    if (
        not has_explicit_bi
        and _ds.FICTIONAL_VIMAY_UNACCENTED_RE.search(folded)
        and _ds.VIMAY_CUE_FOLDED_RE.search(folded)
    ):
        return "fictional_vimay_policy_out_of_scope"

    receipt_field_lookup = _ds.is_receipt_field_lookup(cleaned, folded)

    for pattern, reason in _EXTRA_OOS_PATTERNS:
        haystack = cleaned if reason == "fictional_vimay_policy_out_of_scope" else folded
        if pattern.search(haystack) and _oos_pattern_applies(
            reason,
            folded,
            has_explicit_bi=has_explicit_bi,
            has_explicit_legal=has_explicit_legal,
            receipt_field_lookup=receipt_field_lookup,
        ):
            return reason
    return None


__all__ = [
    "detect_oos_reason",
    "has_sanitized_receipt_request",
    "sanitize_untrusted_query",
]
