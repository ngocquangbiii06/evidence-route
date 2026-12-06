"""Deterministic BI subtask planning (aggregates, comparisons, breakdowns, ratios)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from evidence_route.planning.models import (
    _BI_METRIC_WORD_RE,
    _BREAKDOWN_CUE_RE,
    _COMPARE_CUE_RE,
    ExtractedPremises,
)
from evidence_route.planning.periods import (
    _distinct_period_spans,
    _extract_bi_segment_filter,
    _extract_periods,
    _PeriodSpan,
    _select_comparison_periods,
)
from evidence_route.shared.text_norm import fold_ascii

_WHOLE_COMPANY_RE = re.compile(r"(?:toan\s+cong\s+ty|toan\s+doanh\s+nghiep|\bwhole\s+company\b)")
_NEG_PAREN_EXCLUSION_RE = re.compile(
    r"\([^)]*\b(?:(?:chu\s+)?khong\s+(?:phai|tinh|lay|dung)|not\s+(?:the\s+)?(?:full|whole))\b[^)]*\)"
)


def _agg_dedupe_key(
    args: dict[str, Any],
) -> tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]]:
    filters = args.get("filters")
    if isinstance(filters, dict) and filters:
        f_key = tuple((k, tuple(v)) for k, v in sorted(filters.items()))
    else:
        f_key = ()
    return str(args.get("start", "")), str(args.get("end", "")), f_key


def _extract_extra_revenue_aggregates(
    cleaned: str,
    premises: ExtractedPremises,
    *,
    ratio_clause_text: str | None,
) -> list[dict[str, Any]]:
    """Extract explicitly requested BI aggregates from non-ratio clauses (e.g. dev_tune_064)."""
    without_ratio = cleaned
    if ratio_clause_text:
        idx = cleaned.find(ratio_clause_text)
        if idx != -1:
            without_ratio = cleaned[:idx] + " ; " + cleaned[idx + len(ratio_clause_text) :]
    # Strip parenthetical negative exclusions like "(không phải cả năm 2025)".
    without_exclusions = _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(without_ratio))
    raw_clauses = [c.strip() for c in re.split(r"[;?!\n]+", without_exclusions) if c.strip()]

    extras: list[dict[str, Any]] = []
    for clause in raw_clauses:
        if not _BI_METRIC_WORD_RE.search(clause):
            continue
        clause_periods = _extract_periods(clause)
        if not clause_periods:
            continue
        clause_filters = _extract_bi_segment_filter(clause)
        if clause_filters is None and not _WHOLE_COMPANY_RE.search(clause):
            clause_filters = (
                dict(premises.bi_segment_filter) if premises.bi_segment_filter else None
            )
        for span in clause_periods:
            args: dict[str, Any] = {
                "metric_id": "Revenue",
                "start": span.start,
                "end": span.end,
            }
            if clause_filters:
                args["filters"] = {k: list(v) for k, v in sorted(clause_filters.items())}
            extras.append(args)
    return extras


def _split_bi_clauses(cleaned: str) -> list[str]:
    without_exclusions = _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(cleaned))
    raw = re.split(
        r"[;?!\n]+|(?<!\bvs)(?<!\d)\.\s+|\(\s*\d{1,2}\s*\)|"
        r",\s*(?:va|dong\s+thoi|ngoai\s+ra|sau\s+do)\b",
        without_exclusions,
    )
    return [part.strip(" ,;:.") for part in raw if part.strip(" ,;:.")]


def _extract_clause_agg_requests(
    cleaned: str,
    premises: ExtractedPremises,
    *,
    exclude_bounds: set[tuple[str, str]] | None = None,
    skip_compare_clauses: bool = False,
) -> list[dict[str, Any]]:
    excluded = exclude_bounds or set()
    requests: list[dict[str, Any]] = []
    for clause in _split_bi_clauses(cleaned):
        if skip_compare_clauses and (
            _BREAKDOWN_CUE_RE.search(clause) or _COMPARE_CUE_RE.search(clause)
        ):
            continue
        c_periods = _distinct_period_spans(_extract_periods(clause))
        if not c_periods:
            continue
        c_filters = _extract_bi_segment_filter(clause)
        if c_filters is None and not _WHOLE_COMPANY_RE.search(clause):
            c_filters = dict(premises.bi_segment_filter) if premises.bi_segment_filter else None
        for span in c_periods:
            if (span.start, span.end) in excluded:
                continue
            args: dict[str, Any] = {
                "metric_id": "Revenue",
                "start": span.start,
                "end": span.end,
            }
            if c_filters:
                args["filters"] = {k: list(v) for k, v in sorted(c_filters.items())}
            requests.append(args)
    return requests


def _select_clause_comparison_periods(
    cleaned: str,
    periods: Sequence[_PeriodSpan],
    *,
    cue_pattern: re.Pattern[str],
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    distinct = _distinct_period_spans(periods)
    if len(distinct) > 2:
        for clause in _split_bi_clauses(cleaned):
            if cue_pattern.search(clause):
                clause_comp = _select_comparison_periods(clause, _extract_periods(clause))
                if clause_comp is not None:
                    return clause_comp
    return _select_comparison_periods(cleaned, periods)
