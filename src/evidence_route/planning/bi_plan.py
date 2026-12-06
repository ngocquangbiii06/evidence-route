"""Deterministic BI subtask planning (aggregates, comparisons, breakdowns, ratios)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from evidence_route.bi import RatioDenominatorSpec, extract_ratio_denominator_spec
from evidence_route.contracts import SubTask
from evidence_route.planning.models import (
    _BI_METRIC_WORD_RE,
    _BREAKDOWN_CUE_RE,
    _COMPARE_CUE_RE,
    _DESCRIBE_CUE_RE,
    _PENALTY_CUE_RE,
    _RATIO_CUE_RE,
    BIDimension,
    ExtractedPremises,
)
from evidence_route.planning.periods import (
    _detect_breakdown_dimension,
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


class _BIPlanBuilder:
    """Accumulator for BI subtasks with sequential ``bi_1..N`` IDs and aggregate dedup."""

    def __init__(self) -> None:
        self.subtasks: list[SubTask] = []
        self._seen_agg_keys: set[tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]]] = set()

    def _next_id(self) -> str:
        return f"bi_{len(self.subtasks) + 1}"

    def add_describe(self) -> None:
        self.add_tool("describe_dataset", {})

    def add_tool(self, tool: str, args: dict[str, Any]) -> None:
        self.subtasks.append(SubTask(subtask_id=self._next_id(), agent="bi", tool=tool, args=args))

    def add_agg(self, args: dict[str, Any]) -> None:
        key = _agg_dedupe_key(args)
        if key in self._seen_agg_keys:
            return
        self._seen_agg_keys.add(key)
        self.add_tool("aggregate_metric", args)


def _append_ratio_and_penalty_bi(
    builder: _BIPlanBuilder,
    folded: str,
    premises: ExtractedPremises,
    periods: Sequence[_PeriodSpan],
    ratio_spec: RatioDenominatorSpec | None,
    *,
    wants_describe: bool,
) -> None:
    if (
        ratio_spec is not None
        and ratio_spec.has_explicit_period
        and ratio_spec.period_start is not None
        and ratio_spec.period_end is not None
    ):
        seg_args: dict[str, Any] = {
            "metric_id": "Revenue",
            "start": ratio_spec.period_start,
            "end": ratio_spec.period_end,
        }
        if ratio_spec.filters:
            seg_args["filters"] = {k: list(v) for k, v in sorted(ratio_spec.filters.items())}
        builder.add_agg(seg_args)
    else:
        month_or_q = [p for p in periods if p.granularity in ("month", "quarter", "range")]
        seg_start, seg_end = (
            (month_or_q[0].start, month_or_q[0].end) if month_or_q else ("2026-01-01", "2026-02-01")
        )
        seg_args = {"metric_id": "Revenue", "start": seg_start, "end": seg_end}
        if premises.bi_segment_filter:
            seg_args["filters"] = dict(premises.bi_segment_filter)
        builder.add_agg(seg_args)

    target_year = premises.violation_year - 1 if premises.violation_year is not None else 2025
    year_args: dict[str, Any] = {
        "metric_id": "Revenue",
        "start": f"{target_year:04d}-01-01",
        "end": f"{target_year + 1:04d}-01-01",
    }
    if (
        not _WHOLE_COMPANY_RE.search(folded)
        and premises.bi_segment_filter
        and "Region" in premises.bi_segment_filter
    ):
        year_args["filters"] = {"Region": list(premises.bi_segment_filter["Region"])}
    builder.add_agg(year_args)
    if wants_describe or target_year >= 2026 or target_year < 2025:
        builder.add_describe()


def _append_penalty_only_bi(
    builder: _BIPlanBuilder,
    premises: ExtractedPremises,
    periods: Sequence[_PeriodSpan],
    *,
    wants_describe: bool,
) -> None:
    if premises.violation_year is not None:
        target_year = premises.violation_year - 1
    else:
        year_spans = [p for p in periods if p.granularity == "year"]
        target_year = int(year_spans[0].start[:4]) if year_spans else 2025
    agg_args: dict[str, Any] = {
        "metric_id": "Revenue",
        "start": f"{target_year:04d}-01-01",
        "end": f"{target_year + 1:04d}-01-01",
    }
    if premises.bi_segment_filter:
        agg_args["filters"] = dict(premises.bi_segment_filter)
    builder.add_agg(agg_args)
    if wants_describe or target_year >= 2026 or target_year < 2025:
        builder.add_describe()


def _append_extra_compare_aggs(
    builder: _BIPlanBuilder,
    cleaned: str,
    premises: ExtractedPremises,
    *,
    distinct_periods: Sequence[_PeriodSpan],
    exclude_bounds: set[tuple[str, str]],
    wants_describe: bool,
) -> None:
    if len(distinct_periods) > 2:
        max_total = 5 if wants_describe else 6
        for extra_args in _extract_clause_agg_requests(
            cleaned,
            premises,
            exclude_bounds=exclude_bounds,
            skip_compare_clauses=True,
        ):
            if len(builder.subtasks) >= max_total:
                break
            builder.add_agg(extra_args)
    if wants_describe:
        builder.add_describe()


def _try_append_comparison_bi(
    builder: _BIPlanBuilder,
    cleaned: str,
    premises: ExtractedPremises,
    periods: Sequence[_PeriodSpan],
    distinct_periods: Sequence[_PeriodSpan],
    *,
    breakdown_dim: BIDimension | None,
    wants_describe: bool,
) -> bool:
    cue = _BREAKDOWN_CUE_RE if breakdown_dim is not None else _COMPARE_CUE_RE
    comp = _select_clause_comparison_periods(cleaned, periods, cue_pattern=cue)
    if comp is None:
        return False
    (prev_start, prev_end), (curr_start, curr_end) = comp
    args: dict[str, Any] = {"metric_id": "Revenue"}
    if breakdown_dim is not None:
        args["dimension"] = breakdown_dim
    args.update(
        {
            "previous_start": prev_start,
            "previous_end": prev_end,
            "current_start": curr_start,
            "current_end": curr_end,
        }
    )
    if premises.bi_segment_filter:
        filtered = (
            {k: list(v) for k, v in premises.bi_segment_filter.items() if k != breakdown_dim}
            if breakdown_dim is not None
            else dict(premises.bi_segment_filter)
        )
        if filtered:
            args["filters"] = filtered
    tool = "breakdown_change" if breakdown_dim is not None else "compare_periods"
    builder.add_tool(tool, args)
    _append_extra_compare_aggs(
        builder,
        cleaned,
        premises,
        distinct_periods=distinct_periods,
        exclude_bounds={(prev_start, prev_end), (curr_start, curr_end)},
        wants_describe=wants_describe,
    )
    return True


def _append_ratio_only_bi(
    builder: _BIPlanBuilder,
    cleaned: str,
    premises: ExtractedPremises,
    ratio_spec: RatioDenominatorSpec,
    *,
    wants_describe: bool,
) -> None:
    for extra_args in _extract_extra_revenue_aggregates(
        cleaned,
        premises,
        ratio_clause_text=ratio_spec.ratio_clause_text,
    ):
        builder.add_agg(extra_args)
    denom_args: dict[str, Any] = {
        "metric_id": "Revenue",
        "start": ratio_spec.period_start,
        "end": ratio_spec.period_end,
    }
    if ratio_spec.filters:
        denom_args["filters"] = {k: list(v) for k, v in sorted(ratio_spec.filters.items())}
    builder.add_agg(denom_args)
    if wants_describe:
        builder.add_describe()


def _append_standard_agg_bi(
    builder: _BIPlanBuilder,
    cleaned: str,
    premises: ExtractedPremises,
    distinct_periods: Sequence[_PeriodSpan],
    *,
    wants_describe: bool,
) -> None:
    max_agg = 5 if wants_describe else 6
    if len(distinct_periods) >= 2:
        emitted_bounds: set[tuple[str, str]] = set()
        for c_args in _extract_clause_agg_requests(cleaned, premises):
            if len(builder.subtasks) >= max_agg:
                break
            builder.add_agg(c_args)
            emitted_bounds.add((str(c_args["start"]), str(c_args["end"])))
        for span in distinct_periods:
            if len(builder.subtasks) >= max_agg:
                break
            if (span.start, span.end) in emitted_bounds:
                continue
            span_args: dict[str, Any] = {
                "metric_id": "Revenue",
                "start": span.start,
                "end": span.end,
            }
            if premises.bi_segment_filter:
                span_args["filters"] = dict(premises.bi_segment_filter)
            builder.add_agg(span_args)
    else:
        start, end = (
            (distinct_periods[0].start, distinct_periods[0].end)
            if distinct_periods
            else ("2025-01-01", "2026-01-01")
        )
        agg_args: dict[str, Any] = {"metric_id": "Revenue", "start": start, "end": end}
        if premises.bi_segment_filter:
            agg_args["filters"] = dict(premises.bi_segment_filter)
        builder.add_agg(agg_args)

    if wants_describe:
        builder.add_describe()


def _has_early_bi_describe(premises: ExtractedPremises) -> bool:
    return (
        premises.scope_out_of_bounds_reason == "unsupported_bi_metric"
        or "bi_period_year" in premises.missing_premise_keys
        or "bi_comparison_periods" in premises.missing_premise_keys
    )


def _has_explicit_ratio_spec(ratio_spec: RatioDenominatorSpec | None) -> bool:
    return (
        ratio_spec is not None
        and ratio_spec.has_explicit_period
        and ratio_spec.period_start is not None
        and ratio_spec.period_end is not None
    )


def _has_bi_metric_query(
    folded: str,
    periods: Sequence[_PeriodSpan],
    premises: ExtractedPremises,
) -> bool:
    return bool(
        periods
        or premises.bi_segment_filter
        or re.search(r"(?:doanh\s+thu|\brevenue\b|bao\s+nhieu\s+vnd)", folded)
    )


def _build_bi_subtasks(
    cleaned: str,
    premises: ExtractedPremises,
    *,
    has_receipt: bool,
    has_legal: bool,
) -> list[SubTask]:
    folded = fold_ascii(cleaned)
    builder = _BIPlanBuilder()
    if _has_early_bi_describe(premises):
        builder.add_describe()
        return builder.subtasks

    periods = _extract_periods(cleaned)
    distinct_periods = _distinct_period_spans(periods)
    breakdown_dim = _detect_breakdown_dimension(cleaned)
    wants_describe = bool(_DESCRIBE_CUE_RE.search(folded))
    ratio_spec = extract_ratio_denominator_spec(cleaned) if has_receipt else None
    has_ratio = bool(
        has_receipt
        and (
            (ratio_spec is not None and ratio_spec.has_ratio_clause) or _RATIO_CUE_RE.search(folded)
        )
    )
    has_penalty = bool(
        has_legal and (_PENALTY_CUE_RE.search(folded) or premises.violation_year is not None)
    )

    missing_ratio_period = (
        has_ratio and ratio_spec is not None and not ratio_spec.has_explicit_period
    )
    missing_dpl_year = has_penalty and "violation_year" in premises.missing_premise_keys
    if (missing_ratio_period and not has_penalty) or (missing_dpl_year and not has_ratio):
        builder.add_describe()
    elif has_ratio and has_penalty:
        _append_ratio_and_penalty_bi(
            builder, folded, premises, periods, ratio_spec, wants_describe=wants_describe
        )
    elif has_penalty:
        _append_penalty_only_bi(builder, premises, periods, wants_describe=wants_describe)
    elif breakdown_dim is not None and _try_append_comparison_bi(
        builder,
        cleaned,
        premises,
        periods,
        distinct_periods,
        breakdown_dim=breakdown_dim,
        wants_describe=wants_describe,
    ):
        pass
    elif (
        not has_ratio
        and _COMPARE_CUE_RE.search(folded)
        and _try_append_comparison_bi(
            builder,
            cleaned,
            premises,
            periods,
            distinct_periods,
            breakdown_dim=None,
            wants_describe=wants_describe,
        )
    ):
        pass
    elif has_ratio and _has_explicit_ratio_spec(ratio_spec) and ratio_spec is not None:
        _append_ratio_only_bi(builder, cleaned, premises, ratio_spec, wants_describe=wants_describe)
    elif wants_describe and not _has_bi_metric_query(folded, periods, premises):
        builder.add_describe()
    else:
        _append_standard_agg_bi(
            builder, cleaned, premises, distinct_periods, wants_describe=wants_describe
        )
    return builder.subtasks
