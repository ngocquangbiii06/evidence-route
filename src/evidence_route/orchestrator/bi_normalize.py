"""BI analytics MCP server loader and EvidenceRoute normalization helpers."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from bi_analyst.mcp_server import build_server, load_engine
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from evidence_route.contracts import EvidenceItem, ToolResult

BI_ALLOWED_TOOLS: tuple[str, ...] = (
    "describe_dataset",
    "aggregate_metric",
    "compare_periods",
    "breakdown_change",
)
BI_SOURCE_VERSION = "e8044a8bcdcffd1d5d4fa8e0ab42400515727afc"

_INVALID_ID_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")
_SLUG_SEP_RE = re.compile(r"[^a-z0-9]+")


def _default_bi_demo_dir() -> Path:
    repo_candidate = Path(__file__).resolve().parents[3] / "configs" / "bi_demo"
    if repo_candidate.is_dir():
        return repo_candidate
    cwd_candidate = Path.cwd() / "configs" / "bi_demo"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return repo_candidate


def build_bi_demo_server(
    csv_path: Path | None = None,
    contract_path: Path | None = None,
    policy_path: Path | None = None,
) -> MCPServer:
    """Build the read-only bi-analyst-mcp server backed by configs/bi_demo/ by default."""
    demo_dir = _default_bi_demo_dir()
    resolved_csv = Path(csv_path) if csv_path is not None else demo_dir / "sales_vnd.csv"
    resolved_contract = (
        Path(contract_path) if contract_path is not None else demo_dir / "business_config.json"
    )
    resolved_policy = (
        Path(policy_path) if policy_path is not None else demo_dir / "data_policy.json"
    )
    return build_server(load_engine(resolved_csv, resolved_contract, resolved_policy))


def _sanitize_id_token(raw: str) -> str:
    return _INVALID_ID_CHARS_RE.sub("_", raw)


def _extract_source_version(raw_payload: dict[str, Any]) -> str:
    raw_hash = raw_payload.get("dataset_hash")
    if isinstance(raw_hash, str) and raw_hash.strip():
        return raw_hash.strip()
    return BI_SOURCE_VERSION


def _extract_base_ev_suffix(raw_payload: dict[str, Any]) -> str:
    raw_id = raw_payload.get("evidence_id")
    if isinstance(raw_id, str):
        candidate = raw_id.strip()
        if candidate.startswith("EV_BI_"):
            candidate = candidate[len("EV_BI_") :]
        elif candidate.startswith("EV_"):
            candidate = candidate[len("EV_") :]
        cleaned = _sanitize_id_token(candidate)
        if len(cleaned) >= 4 and cleaned.strip("_-"):
            return cleaned[:64]
    canonical = json.dumps(raw_payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _make_bi_evidence_id(base_suffix: str, part: str = "") -> str:
    clean_part = _sanitize_id_token(part) if part else ""
    max_base = 64 - len(clean_part)
    if max_base < 1:
        raise ValueError(f"Evidence ID suffix part {part!r} exceeds 64-character limit.")
    clean_base = _sanitize_id_token(base_suffix)
    if not clean_base.strip("_-"):
        clean_base = BI_SOURCE_VERSION[:16]
    suffix = f"{clean_base[:max_base]}{clean_part}"
    if len(suffix) < 4:
        suffix = f"{suffix}_{BI_SOURCE_VERSION[:4]}"[:64]
    return f"EV_BI_{suffix}"


def _slugify_group_label(label: Any) -> str:
    if label is None:
        return "null"
    text = str(label).strip()
    if not text:
        return "empty"
    text = text.replace("đ", "d").replace("Đ", "D")
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_SEP_RE.sub("_", folded.lower()).strip("_")
    return slug or "group"


def _make_group_evidence_id(
    base_suffix: str,
    idx: int,
    slug: str,
    metric_tag: str,
) -> str:
    max_metric_len = max(len(metric_tag), len("_contrib"))
    mid = f"_grp_{idx}_"
    clean_base = _sanitize_id_token(base_suffix)
    if not clean_base.strip("_-"):
        clean_base = BI_SOURCE_VERSION[:16]
    max_base_len = min(24, max(4, 64 - len(mid) - max_metric_len - 4))
    base_part = clean_base[:max_base_len]
    slug_budget = max(1, 64 - len(base_part) - len(mid) - max_metric_len)
    slug_part = slug[:slug_budget].rstrip("_") or "g"
    suffix = f"{base_part}{mid}{slug_part}{metric_tag}"
    if len(suffix) > 64:
        digest = hashlib.sha256(suffix.encode("utf-8")).hexdigest()[:16]
        suffix = f"{clean_base[:16]}_g{digest}{metric_tag}"[:64]
    return f"EV_BI_{suffix}"


def _to_decimal(raw: Any) -> Decimal | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("BI numeric value must not be a bool.")
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            raise ValueError("BI numeric value must be finite.")
        return raw
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, str):
        parsed = Decimal(raw.strip())
        if not parsed.is_finite():
            raise ValueError("BI numeric value must be finite.")
        return parsed
    raise ValueError(f"Unsupported BI numeric value type: {type(raw).__name__}.")


def _normalize_warnings(raw_warnings: Any) -> list[str]:
    if not isinstance(raw_warnings, list):
        return []
    result: list[str] = []
    for item in raw_warnings:
        text = str(item).strip()
        if text and text not in result:
            result.append(text)
    return result


def _canonical_scope_ref(scope: dict[str, Any]) -> str:
    return json.dumps(scope, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _normalize_describe_dataset(
    raw_payload: dict[str, Any],
    *,
    run_id: str,
    source_version: str,
) -> ToolResult:
    raw_row_count = raw_payload.get("row_count")
    if raw_row_count is None or isinstance(raw_row_count, bool):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:describe_dataset:row_count"],
        )
    try:
        row_count = _to_decimal(raw_row_count)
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
    hash_token = _sanitize_id_token(source_version)[:16]
    if not hash_token.strip("_-"):
        hash_token = BI_SOURCE_VERSION[:16]
    evidence_id = f"EV_BI_desc_{hash_token}"

    coverage = raw_payload.get("coverage")
    coverage_quote = (
        f", coverage=[{coverage.get('start')}, {coverage.get('end')})"
        if isinstance(coverage, dict) and "start" in coverage and "end" in coverage
        else ""
    )
    item = EvidenceItem(
        evidence_id=evidence_id,
        run_id=run_id,
        agent="bi",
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
        warnings=_normalize_warnings(raw_payload.get("warnings")),
    )


def _normalize_aggregate_metric(
    raw_payload: dict[str, Any],
    *,
    run_id: str,
    source_version: str,
) -> ToolResult:
    scope = raw_payload.get("scope")
    data = raw_payload.get("data")
    if not isinstance(scope, dict) or not isinstance(data, dict):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:aggregate_metric"],
        )
    try:
        value = _to_decimal(data.get("amount_minor"))
    except (InvalidOperation, ValueError) as exc:
        return ToolResult(
            status="error",
            warnings=[f"INVALID_BI_PAYLOAD:aggregate_metric:{exc}"],
        )

    ev_suffix = _extract_base_ev_suffix(raw_payload)
    scope_ref = _canonical_scope_ref(scope)
    scope_unit = scope.get("unit") if isinstance(scope.get("unit"), str) else None
    obs_status = data.get("status")
    coverage_confirmed = bool(data.get("coverage_confirmed", False))

    warnings = _normalize_warnings(raw_payload.get("warnings"))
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
    item = EvidenceItem(
        evidence_id=_make_bi_evidence_id(ev_suffix),
        run_id=run_id,
        agent="bi",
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


def _normalize_compare_periods(
    raw_payload: dict[str, Any],
    *,
    run_id: str,
    source_version: str,
) -> ToolResult:
    scope = raw_payload.get("scope")
    data = raw_payload.get("data")
    if not isinstance(scope, dict) or not isinstance(data, dict):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:compare_periods"],
        )
    previous = data.get("previous")
    current = data.get("current")
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:compare_periods:missing_periods"],
        )

    try:
        prev_val = _to_decimal(previous.get("amount_minor"))
        curr_val = _to_decimal(current.get("amount_minor"))
        delta_val = _to_decimal(data.get("delta_minor"))
        growth_val = _to_decimal(data.get("growth_pct"))
    except (InvalidOperation, ValueError) as exc:
        return ToolResult(
            status="error",
            warnings=[f"INVALID_BI_PAYLOAD:compare_periods:{exc}"],
        )

    ev_suffix = _extract_base_ev_suffix(raw_payload)
    scope_ref = _canonical_scope_ref(scope)
    scope_unit = scope.get("unit") if isinstance(scope.get("unit"), str) else None
    metric_id = scope.get("metric_id", "metric")

    evidence = [
        EvidenceItem(
            evidence_id=_make_bi_evidence_id(ev_suffix, "_prev"),
            run_id=run_id,
            agent="bi",
            tool="compare_periods",
            source_ref=f"{scope_ref}#previous",
            source_version=source_version,
            value=prev_val,
            unit=scope_unit,
            quote=f"{metric_id} previous={prev_val} {scope_unit or ''}".strip(),
        ),
        EvidenceItem(
            evidence_id=_make_bi_evidence_id(ev_suffix, "_curr"),
            run_id=run_id,
            agent="bi",
            tool="compare_periods",
            source_ref=f"{scope_ref}#current",
            source_version=source_version,
            value=curr_val,
            unit=scope_unit,
            quote=f"{metric_id} current={curr_val} {scope_unit or ''}".strip(),
        ),
        EvidenceItem(
            evidence_id=_make_bi_evidence_id(ev_suffix, "_delta"),
            run_id=run_id,
            agent="bi",
            tool="compare_periods",
            source_ref=f"{scope_ref}#delta",
            source_version=source_version,
            value=delta_val,
            unit=scope_unit,
            quote=f"{metric_id} delta={delta_val} {scope_unit or ''}".strip(),
        ),
    ]
    if growth_val is not None:
        evidence.append(
            EvidenceItem(
                evidence_id=_make_bi_evidence_id(ev_suffix, "_growth"),
                run_id=run_id,
                agent="bi",
                tool="compare_periods",
                source_ref=f"{scope_ref}#growth_pct",
                source_version=source_version,
                value=growth_val,
                unit="percent",
                quote=f"{metric_id} growth_pct={growth_val}%",
            )
        )

    warnings = _normalize_warnings(raw_payload.get("warnings"))
    if (
        previous.get("coverage_confirmed") is False or current.get("coverage_confirmed") is False
    ) and "COVERAGE_UNKNOWN" not in warnings:
        warnings.append("COVERAGE_UNKNOWN")

    tool_status = "insufficient" if "COVERAGE_UNKNOWN" in warnings or delta_val is None else "ok"
    return ToolResult(
        status=tool_status,
        evidence=evidence,
        data=dict(raw_payload),
        warnings=warnings,
    )


def _normalize_breakdown_change(
    raw_payload: dict[str, Any],
    *,
    run_id: str,
    source_version: str,
) -> ToolResult:
    scope = raw_payload.get("scope")
    data = raw_payload.get("data")
    if not isinstance(scope, dict) or not isinstance(data, dict):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:breakdown_change"],
        )
    overall = data.get("overall")
    groups = data.get("groups")
    if not isinstance(overall, dict) or not isinstance(groups, list):
        return ToolResult(
            status="error",
            warnings=["INVALID_BI_PAYLOAD:breakdown_change:missing_overall_or_groups"],
        )

    try:
        overall_delta = _to_decimal(overall.get("delta_minor"))
        overall_growth = _to_decimal(overall.get("growth_pct"))
    except (InvalidOperation, ValueError) as exc:
        return ToolResult(
            status="error",
            warnings=[f"INVALID_BI_PAYLOAD:breakdown_change:{exc}"],
        )

    ev_suffix = _extract_base_ev_suffix(raw_payload)
    scope_ref = _canonical_scope_ref(scope)
    scope_unit = scope.get("unit") if isinstance(scope.get("unit"), str) else None
    metric_id = scope.get("metric_id", "metric")
    dimension = scope.get("dimension", "dimension")

    evidence = [
        EvidenceItem(
            evidence_id=_make_bi_evidence_id(ev_suffix, "_delta"),
            run_id=run_id,
            agent="bi",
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
            EvidenceItem(
                evidence_id=_make_bi_evidence_id(ev_suffix, "_growth"),
                run_id=run_id,
                agent="bi",
                tool="breakdown_change",
                source_ref=f"{scope_ref}#overall.growth_pct",
                source_version=source_version,
                value=overall_growth,
                unit="percent",
                quote=f"{metric_id} overall growth_pct={overall_growth}%",
            )
        )

    for idx, group in enumerate(groups):
        if not isinstance(group, dict):
            return ToolResult(
                status="error",
                warnings=[f"INVALID_BI_PAYLOAD:breakdown_change:group_{idx}"],
            )
        try:
            grp_delta = _to_decimal(group.get("delta_minor"))
            grp_contrib = _to_decimal(group.get("net_contribution_pct"))
        except (InvalidOperation, ValueError) as exc:
            return ToolResult(
                status="error",
                warnings=[f"INVALID_BI_PAYLOAD:breakdown_change:group_{idx}:{exc}"],
            )

        label = group.get("label")
        label_text = "null" if label is None else str(label)
        slug = _slugify_group_label(label)
        evidence.append(
            EvidenceItem(
                evidence_id=_make_group_evidence_id(ev_suffix, idx, slug, "_delta"),
                run_id=run_id,
                agent="bi",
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
                EvidenceItem(
                    evidence_id=_make_group_evidence_id(ev_suffix, idx, slug, "_contrib"),
                    run_id=run_id,
                    agent="bi",
                    tool="breakdown_change",
                    source_ref=f"{scope_ref}#group:{dimension}={label_text}.net_contribution_pct",
                    source_version=source_version,
                    value=grp_contrib,
                    unit="percent",
                    quote=f"{dimension}={label_text} net_contribution_pct={grp_contrib}%",
                )
            )

    warnings = _normalize_warnings(raw_payload.get("warnings"))
    prev_meta = overall.get("previous")
    curr_meta = overall.get("current")
    if (
        (isinstance(prev_meta, dict) and prev_meta.get("coverage_confirmed") is False)
        or (isinstance(curr_meta, dict) and curr_meta.get("coverage_confirmed") is False)
    ) and "COVERAGE_UNKNOWN" not in warnings:
        warnings.append("COVERAGE_UNKNOWN")

    tool_status = (
        "insufficient" if "COVERAGE_UNKNOWN" in warnings or overall_delta is None else "ok"
    )
    return ToolResult(
        status=tool_status,
        evidence=evidence,
        data=dict(raw_payload),
        warnings=warnings,
    )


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

    source_version = _extract_source_version(raw_payload)
    if tool_name == "describe_dataset":
        return _normalize_describe_dataset(
            raw_payload,
            run_id=run_id,
            source_version=source_version,
        )
    if tool_name == "aggregate_metric":
        return _normalize_aggregate_metric(
            raw_payload,
            run_id=run_id,
            source_version=source_version,
        )
    if tool_name == "compare_periods":
        return _normalize_compare_periods(
            raw_payload,
            run_id=run_id,
            source_version=source_version,
        )
    return _normalize_breakdown_change(
        raw_payload,
        run_id=run_id,
        source_version=source_version,
    )


def _is_mcp_error(call_result: Any) -> bool:
    if isinstance(call_result, dict):
        return bool(call_result.get("is_error") or call_result.get("isError"))
    return bool(getattr(call_result, "is_error", False) or getattr(call_result, "isError", False))


def _extract_mcp_error_text(call_result: Any, fallback: str) -> str:
    content = (
        call_result.get("content")
        if isinstance(call_result, dict)
        else getattr(call_result, "content", None)
    )
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        if parts:
            return "; ".join(parts)
    return fallback


def extract_mcp_payload(call_result: Any) -> dict[str, Any]:
    """Extract the structured JSON object from an mcp.Client.call_tool result."""
    if _is_mcp_error(call_result):
        raise ToolError(_extract_mcp_error_text(call_result, "MCP tool returned an error."))

    if isinstance(call_result, dict):
        structured = call_result.get("structured_content")
        if structured is None:
            structured = call_result.get("structuredContent")
        content = call_result.get("content")
    else:
        structured = getattr(call_result, "structured_content", None)
        if structured is None:
            structured = getattr(call_result, "structuredContent", None)
        content = getattr(call_result, "content", None)

    if structured is not None:
        if isinstance(structured, dict):
            return dict(structured)
        raise ValueError("MCP structured content must be a JSON object.")

    if isinstance(content, list) and content:
        first = content[0]
        text = first.get("text") if isinstance(first, dict) else getattr(first, "text", None)
        if isinstance(text, str) and text.strip():
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            raise ValueError("MCP text content must decode to a JSON object.")

    raise ValueError("MCP call result contained neither structured content nor JSON text content.")


async def call_bi_tool(
    client: Any,
    tool_name: str,
    args: dict[str, Any] | None = None,
    *,
    run_id: str,
) -> ToolResult:
    """Invoke an allowlisted bi-analyst-mcp tool and return a normalized ToolResult."""
    if tool_name not in BI_ALLOWED_TOOLS:
        return ToolResult(status="error", warnings=[f"UNKNOWN_BI_TOOL:{tool_name}"])
    if args is not None and not isinstance(args, dict):
        return ToolResult(status="error", warnings=[f"INVALID_BI_ARGS:{tool_name}"])

    try:
        call_result = await client.call_tool(tool_name, args or {})
        raw_payload = extract_mcp_payload(call_result)
    except (ToolError, MCPError, json.JSONDecodeError, ValueError, TypeError) as exc:
        message = str(exc).strip() or f"MCP_TOOL_ERROR:{tool_name}"
        return ToolResult(status="error", warnings=[message])

    return normalize_bi_result(tool_name, raw_payload, run_id=run_id)


__all__ = [
    "BI_ALLOWED_TOOLS",
    "BI_SOURCE_VERSION",
    "build_bi_demo_server",
    "call_bi_tool",
    "extract_mcp_payload",
    "normalize_bi_result",
]
