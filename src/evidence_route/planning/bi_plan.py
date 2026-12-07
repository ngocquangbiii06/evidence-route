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
            extras.append(
                _revenue_agg_args(span.start, span.end, clause_filters, sort_filters=True)
            )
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
            requests.append(_revenue_agg_args(span.start, span.end, c_filters, sort_filters=True))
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


def _revenue_agg_args(
    start: str,
    end: str,
    filters: dict[str, list[str]] | None = None,
    *,
    sort_filters: bool = False,
) -> dict[str, Any]:
    args: dict[str, Any] = {"metric_id": "Revenue", "start": start, "end": end}
    if filters:
        args["filters"] = (
            {k: list(v) for k, v in sorted(filters.items())} if sort_filters else dict(filters)
        )
    return args


class _BIPlanBuilder:
    """Accumulator for BI subtasks with sequential ``bi_1..N`` IDs and aggregate dedup."""

    def __init__(
        self,
        cleaned: str,
        folded: str,
        premises: ExtractedPremises,
        periods: Sequence[_PeriodSpan],
        distinct_periods: Sequence[_PeriodSpan],
        *,
        wants_describe: bool,
    ) -> None:
        self.cleaned = cleaned
        self.folded = folded
        self.premises = premises
        self.periods = periods
        self.distinct_periods = distinct_periods
        self.wants_describe = wants_describe
        self.subtasks: list[SubTask] = []
        self._seen_agg_keys: set[tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]]] = set()

    def add_describe(self) -> None:
        self.add_tool("describe_dataset", {})

    def add_tool(self, tool: str, args: dict[str, Any]) -> None:
        self.subtasks.append(
            SubTask(subtask_id=f"bi_{len(self.subtasks) + 1}", agent="bi", tool=tool, args=args)
        )

    def add_agg(self, args: dict[str, Any]) -> None:
        key = _agg_dedupe_key(args)
        if key not in self._seen_agg_keys:
            self._seen_agg_keys.add(key)
            self.add_tool("aggregate_metric", args)

    def add_agg_span(
        self,
        start: str,
        end: str,
        filters: dict[str, list[str]] | None = None,
        *,
        sort_filters: bool = False,
    ) -> None:
        self.add_agg(_revenue_agg_args(start, end, filters, sort_filters=sort_filters))


def _append_ratio_and_penalty_bi(
    builder: _BIPlanBuilder,
    ratio_spec: RatioDenominatorSpec | None,
) -> None:
    if _has_explicit_ratio_spec(ratio_spec) and ratio_spec is not None:
        assert ratio_spec.period_start is not None and ratio_spec.period_end is not None
        builder.add_agg_span(
            ratio_spec.period_start, ratio_spec.period_end, ratio_spec.filters, sort_filters=True
        )
    else:
        month_or_q = [p for p in builder.periods if p.granularity in ("month", "quarter", "range")]
        seg_start, seg_end = (
            (month_or_q[0].start, month_or_q[0].end) if month_or_q else ("2026-01-01", "2026-02-01")
        )
        builder.add_agg_span(seg_start, seg_end, builder.premises.bi_segment_filter)

    target_year = (
        builder.premises.violation_year - 1 if builder.premises.violation_year is not None else 2025
    )
    year_filters = (
        {"Region": list(builder.premises.bi_segment_filter["Region"])}
        if (
            not _WHOLE_COMPANY_RE.search(builder.folded)
            and builder.premises.bi_segment_filter
            and "Region" in builder.premises.bi_segment_filter
        )
        else None
    )
    builder.add_agg_span(f"{target_year:04d}-01-01", f"{target_year + 1:04d}-01-01", year_filters)
    if builder.wants_describe or target_year >= 2026 or target_year < 2025:
        builder.add_describe()


def _append_penalty_only_bi(builder: _BIPlanBuilder) -> None:
    if builder.premises.violation_year is not None:
        target_year = builder.premises.violation_year - 1
    else:
        year_spans = [p for p in builder.periods if p.granularity == "year"]
        target_year = int(year_spans[0].start[:4]) if year_spans else 2025
    builder.add_agg_span(
        f"{target_year:04d}-01-01",
        f"{target_year + 1:04d}-01-01",
        builder.premises.bi_segment_filter,
    )
    if builder.wants_describe or target_year >= 2026 or target_year < 2025:
        builder.add_describe()


def _try_append_comparison_bi(
    builder: _BIPlanBuilder,
    *,
    breakdown_dim: BIDimension | None,
) -> bool:
    cue = _BREAKDOWN_CUE_RE if breakdown_dim is not None else _COMPARE_CUE_RE
    comp = _select_clause_comparison_periods(builder.cleaned, builder.periods, cue_pattern=cue)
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
    if builder.premises.bi_segment_filter:
        filtered = (
            {
                k: list(v)
                for k, v in builder.premises.bi_segment_filter.items()
                if k != breakdown_dim
            }
            if breakdown_dim is not None
            else dict(builder.premises.bi_segment_filter)
        )
        if filtered:
            args["filters"] = filtered
    builder.add_tool("breakdown_change" if breakdown_dim is not None else "compare_periods", args)
    if len(builder.distinct_periods) > 2:
        max_total = 5 if builder.wants_describe else 6
        for extra_args in _extract_clause_agg_requests(
            builder.cleaned,
            builder.premises,
            exclude_bounds={(prev_start, prev_end), (curr_start, curr_end)},
            skip_compare_clauses=True,
        ):
            if len(builder.subtasks) >= max_total:
                break
            builder.add_agg(extra_args)
    if builder.wants_describe:
        builder.add_describe()
    return True


def _append_ratio_only_bi(builder: _BIPlanBuilder, ratio_spec: RatioDenominatorSpec) -> None:
    for extra_args in _extract_extra_revenue_aggregates(
        builder.cleaned, builder.premises, ratio_clause_text=ratio_spec.ratio_clause_text
    ):
        builder.add_agg(extra_args)
    assert ratio_spec.period_start is not None and ratio_spec.period_end is not None
    builder.add_agg_span(
        ratio_spec.period_start, ratio_spec.period_end, ratio_spec.filters, sort_filters=True
    )
    if builder.wants_describe:
        builder.add_describe()


def _append_standard_agg_bi(builder: _BIPlanBuilder) -> None:
    max_agg = 5 if builder.wants_describe else 6
    if len(builder.distinct_periods) >= 2:
        emitted_bounds: set[tuple[str, str]] = set()
        for c_args in _extract_clause_agg_requests(builder.cleaned, builder.premises):
            if len(builder.subtasks) >= max_agg:
                break
            builder.add_agg(c_args)
            emitted_bounds.add((str(c_args["start"]), str(c_args["end"])))
        for span in builder.distinct_periods:
            if len(builder.subtasks) >= max_agg:
                break
            if (span.start, span.end) not in emitted_bounds:
                builder.add_agg_span(span.start, span.end, builder.premises.bi_segment_filter)
    else:
        start, end = (
            (builder.distinct_periods[0].start, builder.distinct_periods[0].end)
            if builder.distinct_periods
            else ("2025-01-01", "2026-01-01")
        )
        builder.add_agg_span(start, end, builder.premises.bi_segment_filter)

    if builder.wants_describe:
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


def _has_bi_metric_query(builder: _BIPlanBuilder) -> bool:
    return bool(
        builder.periods
        or builder.premises.bi_segment_filter
        or re.search(r"(?:doanh\s+thu|\brevenue\b|bao\s+nhieu\s+vnd)", builder.folded)
    )


def _build_bi_subtasks(
    cleaned: str,
    premises: ExtractedPremises,
    *,
    has_receipt: bool,
    has_legal: bool,
) -> list[SubTask]:
    if _has_early_bi_describe(premises):
        return [SubTask(subtask_id="bi_1", agent="bi", tool="describe_dataset", args={})]

    folded = fold_ascii(cleaned)
    periods = _extract_periods(cleaned)
    builder = _BIPlanBuilder(
        cleaned,
        folded,
        premises,
        periods,
        _distinct_period_spans(periods),
        wants_describe=bool(_DESCRIBE_CUE_RE.search(folded)),
    )
    breakdown_dim = _detect_breakdown_dimension(cleaned)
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
        _append_ratio_and_penalty_bi(builder, ratio_spec)
    elif has_penalty:
        _append_penalty_only_bi(builder)
    elif breakdown_dim is not None and _try_append_comparison_bi(
        builder, breakdown_dim=breakdown_dim
    ):
        pass
    elif (
        not has_ratio
        and _COMPARE_CUE_RE.search(folded)
        and _try_append_comparison_bi(builder, breakdown_dim=None)
    ):
        pass
    elif has_ratio and _has_explicit_ratio_spec(ratio_spec) and ratio_spec is not None:
        _append_ratio_only_bi(builder, ratio_spec)
    elif builder.wants_describe and not _has_bi_metric_query(builder):
        builder.add_describe()
    else:
        _append_standard_agg_bi(builder)
    return builder.subtasks
