"""BI analytics payload normalizers producing frozen EvidenceRoute ToolResult values."""

from __future__ import annotations

from decimal import InvalidOperation
from typing import Any

from evidence_route.bi.payloads import (
    BI_SOURCE_VERSION,
    append_coverage_unknown_if_unconfirmed,
    build_bi_evidence,
    canonical_scope_ref,
    extract_base_ev_suffix,
    extract_scope_and_data,
    make_bi_evidence_id,
    normalize_warnings,
    sanitize_id_token,
    to_decimal,
)
from evidence_route.contracts import EvidenceItem, ToolResult


def normalize_describe_dataset(
    raw_payload: dict[str, Any],
    *,
    run_id: str,
    source_version: str,
) -> ToolResult:
    """Normalize a ``describe_dataset`` payload into a ``ToolResult``."""
    raw_row_count = raw_payload.get("row_count")
    if raw_row_count is None or isinstance(raw_row_count, bool):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:describe_dataset:row_count"],
        )
    try:
        row_count = to_decimal(raw_row_count)
    except (InvalidOperation, ValueError) as exc:
        return ToolResult(
            status="error",
            warnings=[f"INVALID_BI_PAYLOAD:describe_dataset:{exc}"],
        )

    raw_contract_id = raw_payload.get("contract_id")
    contract_id = (
        raw_contract_id.strip()
        if isinstance(raw_contract_id, str) and raw_contract_id.strip()
        else "unknown"
    )
    hash_token = sanitize_id_token(source_version)[:16]
    if not hash_token.strip("_-"):
        hash_token = BI_SOURCE_VERSION[:16]
    evidence_id = f"EV_BI_desc_{hash_token}"

    coverage = raw_payload.get("coverage")
    coverage_quote = (
        f", coverage=[{coverage.get('start')}, {coverage.get('end')})"
        if isinstance(coverage, dict) and "start" in coverage and "end" in coverage
        else ""
    )
    item = build_bi_evidence(
        evidence_id=evidence_id,
        run_id=run_id,
        tool="describe_dataset",
        source_ref=f"contract:{contract_id}",
        source_version=source_version,
        value=row_count,
        unit="rows",
        quote=f"contract={contract_id}, row_count={row_count}{coverage_quote}",
    )
    return ToolResult(
        status="ok",
        evidence=[item],
        data=dict(raw_payload),
        warnings=normalize_warnings(raw_payload.get("warnings")),
    )


def normalize_aggregate_metric(
    raw_payload: dict[str, Any],
    *,
    run_id: str,
    source_version: str,
) -> ToolResult:
    """Normalize an ``aggregate_metric`` payload into a ``ToolResult``."""
    validated = extract_scope_and_data(raw_payload, "aggregate_metric")
    if isinstance(validated, ToolResult):
        return validated
    scope, data = validated
    try:
        value = to_decimal(data.get("amount_minor"))
    except (InvalidOperation, ValueError) as exc:
        return ToolResult(
            status="error",
            warnings=[f"INVALID_BI_PAYLOAD:aggregate_metric:{exc}"],
        )

    ev_suffix = extract_base_ev_suffix(raw_payload)
    scope_ref = canonical_scope_ref(scope)
    scope_unit = scope.get("unit") if isinstance(scope.get("unit"), str) else None
    obs_status = data.get("status")
    coverage_confirmed = bool(data.get("coverage_confirmed", False))

    warnings = normalize_warnings(raw_payload.get("warnings"))
    if not coverage_confirmed or obs_status in ("no_observations", "no_valid_values"):
        tool_status = "insufficient"
        if not coverage_confirmed and "COVERAGE_UNKNOWN" not in warnings:
            warnings.append("COVERAGE_UNKNOWN")
        if obs_status in ("no_observations", "no_valid_values") and obs_status not in warnings:
            warnings.append(str(obs_status))
    elif obs_status in ("observed", "known_zero") and coverage_confirmed:
        tool_status = "ok"
    else:
        tool_status = "insufficient"
        tag = f"UNEXPECTED_BI_STATUS:{obs_status}"
        if tag not in warnings:
            warnings.append(tag)

    metric_id = scope.get("metric_id", "metric")
    item = build_bi_evidence(
        evidence_id=make_bi_evidence_id(ev_suffix),
        run_id=run_id,
        tool="aggregate_metric",
        source_ref=scope_ref,
        source_version=source_version,
        value=value,
        unit=scope_unit,
        quote=f"{metric_id}={value} {scope_unit or ''} ({obs_status})".strip(),
    )
    return ToolResult(
        status=tool_status,
        evidence=[item],
        data=dict(raw_payload),
        warnings=warnings,
    )


def _build_compare_evidence(
    *,
    raw_payload: dict[str, Any],
    scope: dict[str, Any],
    run_id: str,
    source_version: str,
    prev_val: Any,
    curr_val: Any,
    delta_val: Any,
    growth_val: Any,
) -> list[EvidenceItem]:
    ev_suffix = extract_base_ev_suffix(raw_payload)
    scope_ref = canonical_scope_ref(scope)
    scope_unit = scope.get("unit") if isinstance(scope.get("unit"), str) else None
    metric_id = scope.get("metric_id", "metric")
    unit_suffix = scope_unit or ""
    specs = (
        ("_prev", "previous", prev_val, f"{metric_id} previous={prev_val} {unit_suffix}"),
        ("_curr", "current", curr_val, f"{metric_id} current={curr_val} {unit_suffix}"),
        ("_delta", "delta", delta_val, f"{metric_id} delta={delta_val} {unit_suffix}"),
    )
    evidence: list[EvidenceItem] = [
        build_bi_evidence(
            evidence_id=make_bi_evidence_id(ev_suffix, part),
            run_id=run_id,
            tool="compare_periods",
            source_ref=f"{scope_ref}#{fragment}",
            source_version=source_version,
            value=val,
            unit=scope_unit,
            quote=quote.strip(),
        )
        for part, fragment, val, quote in specs
    ]
    if growth_val is not None:
        evidence.append(
            build_bi_evidence(
                evidence_id=make_bi_evidence_id(ev_suffix, "_growth"),
                run_id=run_id,
                tool="compare_periods",
                source_ref=f"{scope_ref}#growth_pct",
                source_version=source_version,
                value=growth_val,
                unit="percent",
                quote=f"{metric_id} growth_pct={growth_val}%",
            )
        )
    return evidence


def normalize_compare_periods(
    raw_payload: dict[str, Any],
    *,
    run_id: str,
    source_version: str,
) -> ToolResult:
    """Normalize a ``compare_periods`` payload into a ``ToolResult``."""
    validated = extract_scope_and_data(raw_payload, "compare_periods")
    if isinstance(validated, ToolResult):
        return validated
    scope, data = validated
    previous = data.get("previous")
    current = data.get("current")
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:compare_periods:missing_periods"],
        )

    try:
        prev_val = to_decimal(previous.get("amount_minor"))
        curr_val = to_decimal(current.get("amount_minor"))
        delta_val = to_decimal(data.get("delta_minor"))
        growth_val = to_decimal(data.get("growth_pct"))
    except (InvalidOperation, ValueError) as exc:
        return ToolResult(
            status="error",
            warnings=[f"INVALID_BI_PAYLOAD:compare_periods:{exc}"],
        )

    evidence = _build_compare_evidence(
        raw_payload=raw_payload,
        scope=scope,
        run_id=run_id,
        source_version=source_version,
        prev_val=prev_val,
        curr_val=curr_val,
        delta_val=delta_val,
        growth_val=growth_val,
    )
    warnings = normalize_warnings(raw_payload.get("warnings"))
    append_coverage_unknown_if_unconfirmed(warnings, previous, current)
    tool_status = "insufficient" if "COVERAGE_UNKNOWN" in warnings or delta_val is None else "ok"
    return ToolResult(
        status=tool_status,
        evidence=evidence,
        data=dict(raw_payload),
        warnings=warnings,
    )
