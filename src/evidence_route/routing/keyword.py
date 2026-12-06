"""Deterministic keyword router baseline (system K) with prompt-injection stripping."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.contracts import SpecialistAgentName
from evidence_route.routing.signals import (
    BI_KEYWORDS_FOLDED_RE,
    BI_KEYWORDS_RE,
    BI_PERIOD_COMPARE_RE,
    LEGAL_KEYWORDS_RE,
    has_sanitized_receipt_request,
)
from evidence_route.security import inspect_and_normalize_query
from evidence_route.shared import domain_signals as _ds
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import ROUTER_XML_PRE_STRIP_PATTERNS

CANONICAL_AGENT_ORDER: tuple[SpecialistAgentName, ...] = ("legal", "bi", "receipt")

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

_CAUSAL_OOS_RE = re.compile(r"(?:tại\s+sao|vì\s+sao|nguyên\s+nhân)", re.IGNORECASE)
_FORECAST_OOS_RE = re.compile(r"(?:dự\s+báo|dự\s+đoán|\bforecast\b|tương\s+lai)", re.IGNORECASE)
_EXPLICIT_BI_REQUEST_FOLDED_RE = re.compile(
    r"(?:phan\s+ra|tong\s+doanh\s+thu|bo\s+du\s+lieu\s+bi|du\s+lieu\s+bi|"
    r"so\s+sanh\s+doanh\s+thu|aggregate_metric|compare_periods|breakdown_change|describe_dataset)"
)
_BI_UPPERCASE_RE = re.compile(r"\bBI\b")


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
    if _ds.is_fictional_vimay(cleaned, folded) and not has_explicit_bi:
        return True
    if not has_explicit_bi and not has_explicit_legal:
        if _ds.TAX_OOS_FOLDED_RE.search(folded) and not _ds.is_receipt_field_lookup(
            cleaned, folded
        ):
            return True
        if any(
            pat.search(folded)
            for pat in (
                _ds.INTEREST_OOS_FOLDED_RE,
                _ds.WALLET_RECO_OOS_FOLDED_RE,
                _ds.EXTERNAL_LAW_OOS_FOLDED_RE,
                _ds.FX_MARKET_OOS_FOLDED_RE,
            )
        ):
            return True
    if not has_explicit_legal:
        causal_hit = bool(_CAUSAL_OOS_RE.search(cleaned) or _ds.CAUSAL_OOS_FOLDED_RE.search(folded))
        if causal_hit and not re.search(r"(?:phan\s+ra|breakdown_change)", folded):
            return True
        if _FORECAST_OOS_RE.search(cleaned) or _ds.FORECAST_OOS_FOLDED_RE.search(folded):
            return True
    return False


def route_by_keywords(
    query: str,
    attached_receipt_ids: Sequence[str] = (),
) -> list[SpecialistAgentName]:
    """Route a Vietnamese/English query to specialist agents in canonical order."""
    cleaned = strip_injection_directives(query)
    folded = fold_ascii(cleaned)
    has_attached = any(isinstance(rid, str) and bool(rid.strip()) for rid in attached_receipt_ids)
    has_explicit_bi = bool(_EXPLICIT_BI_REQUEST_FOLDED_RE.search(folded))
    has_explicit_legal = bool(_ds.EXPLICIT_LEGAL_REF_FOLDED_RE.search(folded))

    if not has_attached and _is_out_of_scope_query(
        cleaned, folded, has_explicit_bi=has_explicit_bi, has_explicit_legal=has_explicit_legal
    ):
        return []

    detected: set[SpecialistAgentName] = set()
    if has_attached or has_sanitized_receipt_request(cleaned, attached_receipt_ids):
        detected.add("receipt")
    if (
        _BI_UPPERCASE_RE.search(cleaned)
        or BI_KEYWORDS_RE.search(cleaned)
        or BI_KEYWORDS_FOLDED_RE.search(folded)
        or BI_PERIOD_COMPARE_RE.search(cleaned)
    ):
        detected.add("bi")
    if _ds.LEGAL_SIGNAL_FOLDED_RE.search(_ds.CHANNEL_EWALLET_LABEL_FOLDED_RE.sub(" ", folded)):
        detected.add("legal")
    return [agent for agent in CANONICAL_AGENT_ORDER if agent in detected]


__all__ = [
    "BI_KEYWORDS_FOLDED_RE",
    "BI_KEYWORDS_RE",
    "BI_PERIOD_COMPARE_RE",
    "CANONICAL_AGENT_ORDER",
    "LEGAL_KEYWORDS_RE",
    "route_by_keywords",
    "strip_injection_directives",
]
