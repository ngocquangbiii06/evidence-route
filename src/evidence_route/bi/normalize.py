"""BI analytics payload normalizers producing frozen EvidenceRoute ToolResult values."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from evidence_route.bi.payloads import (
    BI_ALLOWED_TOOLS,
    BI_SOURCE_VERSION,
    build_bi_evidence,
    canonical_scope_ref,
    extract_base_ev_suffix,
    extract_scope_and_data,
    extract_source_version,
    make_bi_evidence_id,
    make_group_evidence_id,
    normalize_warnings,
    sanitize_id_token,
    slugify_group_label,
    to_decimal,
)
from evidence_route.contracts import EvidenceItem, ToolResult, ToolStatus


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
    coverage_confirmed = data.get("coverage_confirmed") is True

    warnings = normalize_warnings(raw_payload.get("warnings"))
    status: ToolStatus = "insufficient"
    if not coverage_confirmed or obs_status in ("no_observations", "no_valid_values"):
        if not coverage_confirmed and "COVERAGE_UNKNOWN" not in warnings:
            warnings.append("COVERAGE_UNKNOWN")
        if obs_status in ("no_observations", "no_valid_values") and obs_status not in warnings:
            warnings.append(str(obs_status))
    elif obs_status in ("observed", "known_zero"):
        if value is not None and (obs_status != "known_zero" or value == 0):
            status = "ok"
    else:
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
    return ToolResult(status=status, evidence=[item], data=dict(raw_payload), warnings=warnings)


def _valid_change_amount(status: Any, amount: Any, *, required: bool = True) -> bool:
    if status in ("no_observations", "no_valid_values"):
        return False
    if status == "known_zero":
        return to_decimal(amount) == 0
    return not required or to_decimal(amount) is not None


def _change_status(
    warnings: list[str],
    data: dict[str, Any],
    delta: Decimal | None,
    groups: list[Any] | None = None,
) -> ToolStatus:
    sides = ("previous", "current")
    periods = [p if isinstance(p := data.get(side), dict) else {} for side in sides]
    confirmed = all(p.get("coverage_confirmed") is True for p in periods)
    if not confirmed or any(
        group.get(f"{side}_coverage_confirmed", True) is not True
        for group in groups or ()
        for side in sides
    ):
        if "COVERAGE_UNKNOWN" not in warnings:
            warnings.append("COVERAGE_UNKNOWN")
    if "COVERAGE_UNKNOWN" in warnings or delta is None:
        return "insufficient"
    try:
        for period in periods:
            if not _valid_change_amount(period.get("status"), period.get("amount_minor")):
                return "insufficient"
        for group in groups or ():
            if to_decimal(group.get("delta_minor")) is None:
                return "insufficient"
            for side in sides:
                if not _valid_change_amount(
                    group.get(f"{side}_status"), group.get(f"{side}_minor"), required=False
                ):
                    return "insufficient"
    except (InvalidOperation, ValueError):
        return "insufficient"
    return "ok"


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
    status = _change_status(warnings, data, delta_val)
    return ToolResult(status=status, evidence=evidence, data=dict(raw_payload), warnings=warnings)


def _append_breakdown_group_evidence(
    evidence: list[EvidenceItem],
    *,
    groups: list[Any],
    ev_suffix: str,
    scope_ref: str,
    scope_unit: str | None,
    dimension: Any,
    run_id: str,
    source_version: str,
) -> ToolResult | None:
    for idx, group in enumerate(groups):
        if not isinstance(group, dict):
            return ToolResult(
                status="error",
                warnings=[f"INVALID_BI_PAYLOAD:breakdown_change:group_{idx}"],
            )
        try:
            grp_delta = to_decimal(group.get("delta_minor"))
            grp_contrib = to_decimal(group.get("net_contribution_pct"))
        except (InvalidOperation, ValueError) as exc:
            return ToolResult(
                status="error",
                warnings=[f"INVALID_BI_PAYLOAD:breakdown_change:group_{idx}:{exc}"],
            )

        label = group.get("label")
        label_text = "null" if label is None else str(label)
        slug = slugify_group_label(label)
        evidence.append(
            build_bi_evidence(
                evidence_id=make_group_evidence_id(ev_suffix, idx, slug, "_delta"),
                run_id=run_id,
                tool="breakdown_change",
                source_ref=f"{scope_ref}#group:{dimension}={label_text}.delta",
                source_version=source_version,
                value=grp_delta,
                unit=scope_unit,
                quote=f"{dimension}={label_text} delta={grp_delta} {scope_unit or ''}".strip(),
            )
        )
        if grp_contrib is not None:
            evidence.append(
                build_bi_evidence(
                    evidence_id=make_group_evidence_id(ev_suffix, idx, slug, "_contrib"),
                    run_id=run_id,
                    tool="breakdown_change",
                    source_ref=f"{scope_ref}#group:{dimension}={label_text}.net_contribution_pct",
                    source_version=source_version,
                    value=grp_contrib,
                    unit="percent",
                    quote=f"{dimension}={label_text} net_contribution_pct={grp_contrib}%",
                )
            )
    return None


def _build_breakdown_overall_evidence(
    *,
    ev_suffix: str,
    scope_ref: str,
    scope_unit: str | None,
    metric_id: Any,
    overall_delta: Any,
    overall_growth: Any,
    run_id: str,
    source_version: str,
) -> list[EvidenceItem]:
    evidence = [
        build_bi_evidence(
            evidence_id=make_bi_evidence_id(ev_suffix, "_delta"),
            run_id=run_id,
            tool="breakdown_change",
            source_ref=f"{scope_ref}#overall.delta",
            source_version=source_version,
            value=overall_delta,
            unit=scope_unit,
            quote=f"{metric_id} overall delta={overall_delta} {scope_unit or ''}".strip(),
        )
    ]
    if overall_growth is not None:
        evidence.append(
            build_bi_evidence(
                evidence_id=make_bi_evidence_id(ev_suffix, "_growth"),
                run_id=run_id,
                tool="breakdown_change",
                source_ref=f"{scope_ref}#overall.growth_pct",
                source_version=source_version,
                value=overall_growth,
                unit="percent",
                quote=f"{metric_id} overall growth_pct={overall_growth}%",
            )
        )
    return evidence


def normalize_breakdown_change(
    raw_payload: dict[str, Any],
    *,
    run_id: str,
    source_version: str,
) -> ToolResult:
    """Normalize a ``breakdown_change`` payload into a ``ToolResult``."""
    validated = extract_scope_and_data(raw_payload, "breakdown_change")
    if isinstance(validated, ToolResult):
        return validated
    scope, data = validated
    overall = data.get("overall")
    groups = data.get("groups")
    if not isinstance(overall, dict) or not isinstance(groups, list):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:breakdown_change:missing_overall_or_groups"],
        )

    try:
        overall_delta = to_decimal(overall.get("delta_minor"))
        overall_growth = to_decimal(overall.get("growth_pct"))
    except (InvalidOperation, ValueError) as exc:
        return ToolResult(
            status="error",
            warnings=[f"INVALID_BI_PAYLOAD:breakdown_change:{exc}"],
        )

    ev_suffix = extract_base_ev_suffix(raw_payload)
    scope_ref = canonical_scope_ref(scope)
    scope_unit = scope.get("unit") if isinstance(scope.get("unit"), str) else None
    evidence = _build_breakdown_overall_evidence(
        ev_suffix=ev_suffix,
        scope_ref=scope_ref,
        scope_unit=scope_unit,
        metric_id=scope.get("metric_id", "metric"),
        overall_delta=overall_delta,
        overall_growth=overall_growth,
        run_id=run_id,
        source_version=source_version,
    )
    group_err = _append_breakdown_group_evidence(
        evidence,
        groups=groups,
        ev_suffix=ev_suffix,
        scope_ref=scope_ref,
        scope_unit=scope_unit,
        dimension=scope.get("dimension", "dimension"),
        run_id=run_id,
        source_version=source_version,
    )
    if group_err is not None:
        return group_err

    warnings = normalize_warnings(raw_payload.get("warnings"))
    status = _change_status(warnings, overall, overall_delta, groups)
    return ToolResult(status=status, evidence=evidence, data=dict(raw_payload), warnings=warnings)


def normalize_bi_result(
    tool_name: str,
    raw_payload: dict[str, Any],
    *,
    run_id: str,
) -> ToolResult:
    """Normalize a raw bi-analyst-mcp tool payload into a frozen ToolResult with EV_BI_* IDs."""
    if tool_name not in BI_ALLOWED_TOOLS:
        return ToolResult(status="error", warnings=[f"UNKNOWN_BI_TOOL:{tool_name}"])
    if not isinstance(raw_payload, dict):
        return ToolResult(status="error", warnings=[f"INVALID_BI_PAYLOAD:{tool_name}"])

    source_version = extract_source_version(raw_payload)
    normalizers = {
        "describe_dataset": normalize_describe_dataset,
        "aggregate_metric": normalize_aggregate_metric,
        "compare_periods": normalize_compare_periods,
        "breakdown_change": normalize_breakdown_change,
    }
    return normalizers[tool_name](raw_payload, run_id=run_id, source_version=source_version)
