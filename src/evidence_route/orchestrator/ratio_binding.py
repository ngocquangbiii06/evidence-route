"""Clause-level BI ratio denominator extraction and strict ToolResult binding (R05).

Standalone module (stdlib + pydantic + evidence_route.contracts only) so rules,
decomposer, engine, and single_agent can import it without circular dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from evidence_route.bi.ratio_bind import (
    RatioBindingResult,
    RatioBindingStatus,
    RatioDenominatorSpec,
    extract_ratio_denominator_spec,
)
from evidence_route.bi.ratio_bind import (
    extract_bi_amount as _extract_bi_amount,
)
from evidence_route.bi.ratio_bind import (
    extract_bi_invocation_meta as _extract_bi_invocation_meta,
)
from evidence_route.bi.ratio_bind import normalize_filters as _normalize_filters
from evidence_route.contracts import ToolResult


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
