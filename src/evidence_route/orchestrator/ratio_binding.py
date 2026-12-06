"""Clause-level BI ratio denominator extraction and strict ToolResult binding (R05).

Standalone module (stdlib + pydantic + evidence_route.contracts only) so rules,
decomposer, engine, and single_agent can import it without circular dependencies.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

from evidence_route.bi.ratio_bind import (
    RatioBindingResult,
    RatioBindingStatus,
    RatioDenominatorSpec,
    extract_ratio_denominator_spec,
)
from evidence_route.bi.ratio_bind import normalize_filters as _normalize_filters
from evidence_route.contracts import ToolResult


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
