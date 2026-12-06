"""Ratio denominator models, spec extraction, and strict BI aggregate binding (R05)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from evidence_route.bi import ratio_clauses as rc
from evidence_route.bi import ratio_patterns as rp
from evidence_route.contracts import ContractModel, ToolResult
from evidence_route.shared import periods as _periods

RatioBindingStatus = Literal["bound", "missing_period", "ambiguous", "not_applicable"]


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


def normalize_filters(raw_filters: Any) -> dict[str, list[str]]:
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
        dim = rp.CANONICAL_DIM_MAP.get(key_clean.lower(), key_clean)
        raw_items: list[Any] = (
            list(raw_val) if isinstance(raw_val, (list, tuple, set, frozenset)) else [raw_val]
        )
        val_map = rp.CANONICAL_VALUE_MAP.get(dim, {})
        values: list[str] = []
        for item in raw_items:
            if item is None:
                continue
            item_clean = str(item).strip()
            if not item_clean:
                continue
            canonical_val = val_map.get(rc.fold_simple(item_clean), item_clean)
            if canonical_val not in values:
                values.append(canonical_val)
        if values:
            normalized[dim] = sorted(set(normalized.get(dim, [])).union(values))

    return {k: normalized[k] for k in sorted(normalized)}


def _extract_denominator_filters(denom_nfc: str, denom_folded: str) -> dict[str, list[str]]:
    """Extract canonical BI dimension filters strictly from the denominator phrase."""
    if not denom_folded.strip():
        return {}

    raw: dict[str, list[str]] = {}
    channels = [
        canonical
        for canonical, pattern, use_nfc in rp.CHANNEL_PATTERNS
        if pattern.search(denom_nfc if use_nfc else denom_folded)
    ]
    if channels:
        raw["Channel"] = list(dict.fromkeys(channels))

    for dim_name, patterns in (("Region", rp.REGION_PATTERNS), ("Product", rp.PRODUCT_PATTERNS)):
        matches = [canonical for canonical, pattern in patterns if pattern.search(denom_folded)]
        if matches:
            raw[dim_name] = list(dict.fromkeys(matches))

    return normalize_filters(raw)


def _is_period_only_setup_clause(
    prev_folded_clean: str,
    prev_periods: Sequence[_periods.PeriodSpan],
) -> bool:
    """Allow setup-clause period inheritance ONLY for pure period-framing lead-ins."""
    if not prev_periods or len(prev_folded_clean) > 80:
        return False
    if rp.DISQUALIFY_SETUP_CLAUSE_RE.search(prev_folded_clean) is not None:
        return False
    if len({(p.start, p.end) for p in prev_periods}) != 1:
        return False

    chars = list(prev_folded_clean)
    for span in prev_periods:
        for idx in range(max(0, span.pos), min(len(chars), span.end_pos)):
            chars[idx] = " "
    remaining_tokens = re.findall(r"[a-z0-9]+", "".join(chars))
    return all(tok in rp.PURE_SETUP_FRAMING_TOKENS for tok in remaining_tokens)


def _resolve_clause_period(
    clauses: Sequence[rc.ClauseSpan],
    clause_idx: int,
    denom_folded: str,
    folded_clean: str,
) -> tuple[str, str] | None:
    denom_periods = rc.extract_periods_from_span(denom_folded)
    resolved = rc.resolve_single_period(denom_periods, denom_folded)
    if resolved is not None or denom_periods:
        return resolved

    clause_periods = rc.extract_periods_from_span(folded_clean)
    resolved = rc.resolve_single_period(clause_periods, folded_clean)
    if resolved is not None or clause_periods or clause_idx == 0:
        return resolved

    prev_clause = clauses[clause_idx - 1]
    if (
        len(prev_clause.folded) <= 80
        and rp.DISQUALIFY_SETUP_CLAUSE_RE.search(prev_clause.folded) is None
    ):
        _, prev_folded_clean = rc.strip_negative_exclusions(
            prev_clause.original, prev_clause.folded
        )
        prev_periods = rc.extract_periods_from_span(prev_folded_clean)
        if _is_period_only_setup_clause(prev_folded_clean, prev_periods):
            return rc.resolve_single_period(prev_periods, prev_folded_clean)
    return None


def extract_ratio_denominator_spec(query: str) -> RatioDenominatorSpec | None:
    """Isolate the ratio-asking clause and parse its BI denominator period & segment filters."""
    if not isinstance(query, str) or not query.strip():
        return None

    stripped = re.sub(r"[ \t]+", " ", rc.strip_xml_wrappers(query))
    if not stripped.strip():
        return None

    nfc, folded = rc.normalize_and_fold(stripped)
    clauses = rc.split_clauses(nfc, folded)

    candidates: list[tuple[int, RatioDenominatorSpec]] = []
    for clause_idx, clause in enumerate(clauses):
        cue = rc.find_ratio_cue(clause.folded)
        if cue is None:
            continue

        nfc_clean, folded_clean = rc.strip_negative_exclusions(clause.original, clause.folded)
        denom_nfc, denom_folded = rc.extract_denominator_phrase(nfc_clean, folded_clean, cue)
        filters = _extract_denominator_filters(denom_nfc, denom_folded)
        has_explicit_segment = bool(filters)
        whole_company = (
            not has_explicit_segment
            and bool(denom_folded.strip())
            and (
                rp.WHOLE_COMPANY_RE.search(denom_folded) is not None
                or rp.REVENUE_NOUN_RE.search(denom_folded) is not None
            )
        )
        resolved_period = _resolve_clause_period(clauses, clause_idx, denom_folded, folded_clean)
        spec = RatioDenominatorSpec(
            has_ratio_clause=True,
            ratio_clause_text=re.sub(r"\s+", " ", clause.original).strip(),
            period_start=resolved_period[0] if resolved_period is not None else None,
            period_end=resolved_period[1] if resolved_period is not None else None,
            filters=filters,
            whole_company=whole_company,
            has_explicit_period=resolved_period is not None,
            has_explicit_segment=has_explicit_segment,
        )
        score = (
            (2 if rp.REVENUE_NOUN_RE.search(denom_folded) else 0)
            + (2 if spec.has_explicit_period else 0)
            + (1 if has_explicit_segment or whole_company else 0)
        )
        candidates.append((score, spec))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]
