"""BI analytics MCP server loader and EvidenceRoute normalization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bi_analyst.mcp_server import build_server, load_engine
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from evidence_route.bi.normalize import normalize_bi_result
from evidence_route.bi.payloads import BI_ALLOWED_TOOLS, BI_SOURCE_VERSION
from evidence_route.contracts import ToolResult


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
