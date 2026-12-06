"""Ratio denominator models, spec extraction, and strict BI aggregate binding (R05)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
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


def extract_bi_invocation_meta(
    tool: str,
    args: Mapping[str, Any],
    res: ToolResult,
) -> tuple[str, str | None, str | None, dict[str, list[str]], str | None]:
    """Return ``(tool_name, start, end, normalized_filters, metric_id)`` for a BI invocation."""
    resolved_tool = (
        tool.strip()
        if isinstance(tool, str) and tool.strip()
        else (res.evidence[0].tool if res.evidence else "")
    )
    data = res.data if isinstance(res.data, dict) else {}
    raw_scope = data.get("scope")
    data_scope: dict[str, Any] | None = raw_scope if isinstance(raw_scope, dict) else None
    ref_scope = _parse_source_ref_scope(res)
    sources = (data_scope, ref_scope, args)

    start: str | None = None
    end: str | None = None
    for source in sources:
        s, e = _extract_period_from_dict(source)
        start = start if start is not None else s
        end = end if end is not None else e
        if start is not None and end is not None:
            break

    filters_raw = next(
        (
            source["filters"]
            for source in sources
            if isinstance(source, Mapping) and source.get("filters") is not None
        ),
        None,
    )
    metric_id = next(
        (
            raw_metric.strip()
            for source in sources
            if isinstance(source, Mapping)
            and isinstance(raw_metric := source.get("metric_id"), str)
            and raw_metric.strip()
        ),
        None,
    )
    return resolved_tool, start, end, normalize_filters(filters_raw), metric_id


def _parse_optional_decimal(raw: Any) -> Decimal | None:
    parsed: Decimal | None = None
    if isinstance(raw, Decimal):
        parsed = raw
    elif isinstance(raw, int) and not isinstance(raw, bool):
        parsed = Decimal(raw)
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = Decimal(raw.strip())
        except InvalidOperation:
            parsed = None
    return parsed if parsed is not None and parsed.is_finite() else None


def extract_bi_amount(res: ToolResult) -> Decimal | None:
    """Extract the numeric amount from a BI ``ToolResult`` evidence item or payload."""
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


def _ambiguous_binding_result(
    spec: RatioDenominatorSpec,
    target_period: tuple[str, str],
    target_filters: dict[str, list[str]],
    *,
    conflict: bool,
) -> RatioBindingResult:
    return RatioBindingResult(
        status="ambiguous",
        spec=spec,
        selected_bi_result=None,
        target_period=target_period,
        target_filters=target_filters,
        missing_premises=("bi_denominator_scope",),
        clarification_question=_build_ambiguous_scope_question(
            target_period, target_filters, conflict=conflict
        ),
    )


def _select_matching_bi_result(
    spec: RatioDenominatorSpec,
    exact_matches: Sequence[ToolResult],
    target_period: tuple[str, str],
    target_filters: dict[str, list[str]],
) -> RatioBindingResult:
    ok_matches = [res for res in exact_matches if res.status == "ok"]
    if ok_matches:
        amounts = [extract_bi_amount(res) for res in ok_matches]
        if len(ok_matches) == 1 or (
            all(val is not None for val in amounts) and len(set(amounts)) == 1
        ):
            return RatioBindingResult(
                status="bound",
                spec=spec,
                selected_bi_result=ok_matches[0],
                target_period=target_period,
                target_filters=target_filters,
            )
        return _ambiguous_binding_result(spec, target_period, target_filters, conflict=True)

    if exact_matches:
        preferred = next(
            (res for res in exact_matches if res.status == "insufficient"),
            exact_matches[0],
        )
        return RatioBindingResult(
            status="bound",
            spec=spec,
            selected_bi_result=preferred,
            target_period=target_period,
            target_filters=target_filters,
        )

    return _ambiguous_binding_result(spec, target_period, target_filters, conflict=False)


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

    target_filters = normalize_filters(spec.filters)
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
        resolved_tool, start, end, inv_filters, metric_id = extract_bi_invocation_meta(
            tool, args, res
        )
        if resolved_tool != "aggregate_metric":
            continue
        if metric_id is not None and metric_id.lower() != "revenue":
            continue
        if start == target_period[0] and end == target_period[1] and inv_filters == target_filters:
            exact_matches.append(res)

    return _select_matching_bi_result(spec, exact_matches, target_period, target_filters)
