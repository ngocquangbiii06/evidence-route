"""Role-enforced MCP tool dispatcher with attachment locks, timeouts, and replay."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import anyio
import yaml
from mcp import Client, ClientSession, StdioServerParameters, types
from mcp.server import Server
from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from evidence_route.contracts import ToolResult
from evidence_route.orchestrator.replay import (
    ReplayStore,
    compute_replay_key,
)

DEFAULT_AGENTS_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "agents.yaml"
DEFAULT_TOOL_TIMEOUT_MS = 10_000
DEFAULT_REPLAY_VERSION = "v2"
RECEIPT_ID_RE = re.compile(r"^r[0-9]{4}\Z")
RECEIPT_ATTACHMENT_TOOLS: frozenset[str] = frozenset({"receipt_get", "receipt_extract_image"})
_TOOL_RESULT_FIELDS: frozenset[str] = frozenset({"status", "evidence", "data", "warnings"})
_VALID_TOOL_STATUSES: frozenset[str] = frozenset({"ok", "review", "insufficient", "error"})
_SERVER_PLACEHOLDER_RUN_IDS: frozenset[str] = frozenset(
    {"", "placeholder", "mcp_legal", "mcp_receipt", "run_local"}
)


@runtime_checkable
class ToolInvoker(Protocol):
    """Async callable interface for dispatching a tool call to a specialist backend."""

    async def __call__(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        run_id: str,
    ) -> ToolResult | dict[str, Any] | str: ...


ResultNormalizer = Callable[[str, dict[str, Any], dict[str, Any], str], ToolResult]


def load_agent_allowlists(
    config_path: Path | str | None = None,
    *,
    enable_live_receipt_extract: bool = False,
) -> tuple[dict[str, set[str]], dict[str, set[str]], int]:
    """Load role allowlists, per-agent tool maps, and default timeout from configs/agents.yaml."""
    path = Path(config_path) if config_path is not None else DEFAULT_AGENTS_CONFIG_PATH
    raw_config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise ValueError(f"Expected YAML mapping in {path}.")

    agents_section = raw_config.get("agents")
    if not isinstance(agents_section, dict):
        raise ValueError(f"Missing 'agents' mapping in {path}.")

    agent_tools: dict[str, set[str]] = {}
    role_allowlists: dict[str, set[str]] = {}
    single_agent_union: set[str] = set()

    for agent_name, agent_cfg in agents_section.items():
        if not isinstance(agent_cfg, dict):
            continue
        allowed = {str(tool) for tool in agent_cfg.get("allowed_tools", [])}
        if enable_live_receipt_extract and agent_name == "receipt":
            allowed.update(str(tool) for tool in agent_cfg.get("opt_in_live_tools", []))
        agent_tools[str(agent_name)] = set(allowed)
        role_allowlists[str(agent_name)] = set(allowed)
        single_agent_union.update(allowed)

    role_allowlists["single_agent"] = single_agent_union

    budgets = raw_config.get("budgets")
    timeout_ms = DEFAULT_TOOL_TIMEOUT_MS
    if isinstance(budgets, dict) and isinstance(budgets.get("tool_timeout_ms"), int):
        timeout_ms = int(budgets["tool_timeout_ms"])

    return role_allowlists, agent_tools, timeout_ms


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def _extract_call_tool_result(call_result: types.CallToolResult) -> tuple[bool, Any]:
    """Extract error status and decoded payload from an MCP CallToolResult."""
    text_parts: list[str] = []
    for block in call_result.content:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            text_parts.append(text)
    combined_text = "\n".join(text_parts).strip()

    if call_result.is_error:
        return True, combined_text or "MCP tool execution failed."

    if combined_text:
        try:
            return False, json.loads(combined_text)
        except json.JSONDecodeError:
            if call_result.structured_content is not None:
                return False, call_result.structured_content
            return False, combined_text

    if call_result.structured_content is not None:
        return False, call_result.structured_content

    return False, {}


def _inject_missing_run_ids(payload: dict[str, Any], run_id: str) -> dict[str, Any]:
    evidence = payload.get("evidence")
    if not isinstance(evidence, list):
        return payload
    patched: list[Any] = []
    for item in evidence:
        if isinstance(item, dict) and (
            "run_id" not in item
            or item.get("run_id") is None
            or (isinstance(item.get("run_id"), str) and not item["run_id"].strip())
        ):
            patched.append({**item, "run_id": run_id})
        else:
            patched.append(item)
    return {**payload, "evidence": patched}


def _bind_placeholder_run_ids(result: ToolResult, run_id: str) -> ToolResult:
    """Bind blank/server-placeholder EvidenceItem.run_id values without masking foreign runs."""
    if not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")
    if not result.evidence:
        return result
    rebound = [
        item.model_copy(update={"run_id": run_id})
        if item.run_id.strip() in _SERVER_PLACEHOLDER_RUN_IDS
        else item
        for item in result.evidence
    ]
    return result.model_copy(update={"evidence": rebound})


class MCPToolPool:
    """Dispatches specialist MCP tool calls with strict role allowlists and replay support."""

    def __init__(
        self,
        *,
        allowlists: Mapping[str, Collection[str]] | None = None,
        agent_tools: Mapping[str, Collection[str]] | None = None,
        config_path: Path | str | None = None,
        enable_live_receipt_extract: bool = False,
        servers: Mapping[str, Any] | None = None,
        invokers: Mapping[str, Callable[..., Any]] | None = None,
        normalizers: Mapping[str, ResultNormalizer] | None = None,
        replay_store: ReplayStore | None = None,
        replay_only: bool = False,
        record_replay: bool = False,
        replay_version: str = DEFAULT_REPLAY_VERSION,
        default_timeout_ms: int | None = None,
    ) -> None:
        if allowlists is None:
            loaded_roles, loaded_agents, loaded_timeout = load_agent_allowlists(
                config_path=config_path,
                enable_live_receipt_extract=enable_live_receipt_extract,
            )
            self.allowlists: dict[str, set[str]] = loaded_roles
            self.agent_tools: dict[str, set[str]] = (
                {str(k): {str(t) for t in v} for k, v in agent_tools.items()}
                if agent_tools is not None
                else loaded_agents
            )
            self.default_timeout_ms = (
                default_timeout_ms if default_timeout_ms is not None else loaded_timeout
            )
        else:
            self.allowlists = {str(k): {str(t) for t in v} for k, v in allowlists.items()}
            if agent_tools is not None:
                self.agent_tools = {str(k): {str(t) for t in v} for k, v in agent_tools.items()}
            else:
                derived_agents = {
                    role: set(tools)
                    for role, tools in self.allowlists.items()
                    if role != "single_agent"
                }
                if derived_agents:
                    self.agent_tools = derived_agents
                else:
                    _, loaded_agents, _ = load_agent_allowlists(
                        config_path=config_path,
                        enable_live_receipt_extract=enable_live_receipt_extract,
                    )
                    self.agent_tools = loaded_agents
            self.default_timeout_ms = (
                default_timeout_ms if default_timeout_ms is not None else DEFAULT_TOOL_TIMEOUT_MS
            )

        self.servers: dict[str, Any] = dict(servers or {})
        self.invokers: dict[str, Callable[..., Any]] = dict(invokers or {})
        self.normalizers: dict[str, ResultNormalizer] = dict(normalizers or {})
        self.replay_store = replay_store
        self.replay_only = replay_only
        self.record_replay = record_replay
        self.replay_version = replay_version

    async def __aenter__(self) -> MCPToolPool:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def is_authorized(self, *, role: str, agent: str, tool: str) -> bool:
        """Check whether role is allowed to invoke tool and tool belongs to agent."""
        allowed_for_role = self.allowlists.get(role)
        if allowed_for_role is None or tool not in allowed_for_role:
            return False
        allowed_for_agent = self.agent_tools.get(agent)
        if allowed_for_agent is None or tool not in allowed_for_agent:
            return False
        return True

    async def _invoke_custom_handler(
        self,
        handler: Callable[..., Any],
        tool: str,
        args: dict[str, Any],
        *,
        run_id: str,
    ) -> Any:
        sig = inspect.signature(handler)
        accepts_run_id = "run_id" in sig.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
        )
        raw = handler(tool, args, run_id=run_id) if accepts_run_id else handler(tool, args)
        if inspect.isawaitable(raw):
            return await raw
        return raw

    async def _invoke_mcp_target(
        self,
        target: Any,
        tool: str,
        args: dict[str, Any],
    ) -> types.CallToolResult:
        if isinstance(target, (MCPServer, Server, StdioServerParameters, str)):
            async with Client(target) as client:
                return await client.call_tool(tool, args)
        if isinstance(target, (Client, ClientSession)) or callable(
            getattr(target, "call_tool", None)
        ):
            result = target.call_tool(tool, args)
            if inspect.isawaitable(result):
                return await result
            return result
        async with Client(target) as client:
            return await client.call_tool(tool, args)

    def _normalize_result(
        self,
        *,
        agent: str,
        tool: str,
        args: dict[str, Any],
        raw: Any,
        run_id: str,
    ) -> ToolResult:
        if isinstance(raw, ToolResult):
            return _bind_placeholder_run_ids(raw, run_id)

        if isinstance(raw, types.CallToolResult):
            is_error, extracted = _extract_call_tool_result(raw)
            if is_error:
                return ToolResult(
                    status="error",
                    evidence=[],
                    data={"error": str(extracted)},
                    warnings=["MCP_TOOL_ERROR"],
                )
            raw = extracted

        if isinstance(raw, str):
            stripped = raw.strip()
            if stripped:
                try:
                    raw = json.loads(stripped)
                except json.JSONDecodeError:
                    return ToolResult(
                        status="error",
                        evidence=[],
                        data={"raw": raw},
                        warnings=["INVALID_TOOL_RESULT"],
                    )
            else:
                raw = {}

        if isinstance(raw, dict):
            normalizer = self.normalizers.get(agent)
            if normalizer is not None:
                normalized = normalizer(tool, raw, args, run_id)
                return _bind_placeholder_run_ids(normalized, run_id)

            if raw.get("status") in _VALID_TOOL_STATUSES and set(raw.keys()).issubset(
                _TOOL_RESULT_FIELDS
            ):
                patched = _inject_missing_run_ids(raw, run_id)
                try:
                    parsed = ToolResult.model_validate_json(
                        json.dumps(patched, ensure_ascii=False, default=_json_default)
                    )
                except ValidationError as exc:
                    return ToolResult(
                        status="error",
                        evidence=[],
                        data={"error": str(exc)},
                        warnings=["INVALID_TOOL_RESULT"],
                    )
                return _bind_placeholder_run_ids(parsed, run_id)

            return ToolResult(status="ok", evidence=[], data=raw, warnings=[])

        return ToolResult(
            status="error",
            evidence=[],
            data={"raw_type": type(raw).__name__},
            warnings=["INVALID_TOOL_RESULT"],
        )

    async def call_tool(
        self,
        *,
        role: str,
        agent: str,
        tool: str,
        args: dict[str, Any],
        run_id: str,
        attached_receipt_ids: Sequence[str] = (),
        timeout_ms: int | None = None,
    ) -> ToolResult:
        """Enforce role allowlists and receipt attachment locks, then replay or invoke tool."""
        if not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")

        if not self.is_authorized(role=role, agent=agent, tool=tool):
            return ToolResult(
                status="error",
                evidence=[],
                data={},
                warnings=["UNAUTHORIZED_TOOL_CALL"],
            )

        if tool in RECEIPT_ATTACHMENT_TOOLS:
            receipt_id = args.get("receipt_id")
            attached_set = {rid for rid in attached_receipt_ids if isinstance(rid, str)}
            if (
                not isinstance(receipt_id, str)
                or not RECEIPT_ID_RE.fullmatch(receipt_id)
                or receipt_id not in attached_set
            ):
                return ToolResult(
                    status="error",
                    evidence=[],
                    data={},
                    warnings=["RECEIPT_NOT_ATTACHED_TO_REQUEST"],
                )

        replay_key = compute_replay_key(
            "tool",
            f"{agent}.{tool}",
            args,
            version=self.replay_version,
        )

        if self.replay_store is not None:
            cached = self.replay_store.get_tool(replay_key, run_id=run_id)
            if cached is not None:
                return cached
            if self.replay_only:
                return ToolResult(
                    status="error",
                    evidence=[],
                    data={"replay_key": replay_key},
                    warnings=["REPLAY_CACHE_MISS"],
                )
        elif self.replay_only:
            return ToolResult(
                status="error",
                evidence=[],
                data={"replay_key": replay_key},
                warnings=["REPLAY_CACHE_MISS"],
            )

        invoker = self.invokers.get(agent)
        server = self.servers.get(agent)
        if invoker is None and server is None:
            return ToolResult(
                status="error",
                evidence=[],
                data={"agent": agent, "tool": tool},
                warnings=["TOOL_BACKEND_NOT_CONFIGURED"],
            )

        effective_timeout_ms = timeout_ms if timeout_ms is not None else self.default_timeout_ms
        if effective_timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive.")

        call_args = dict(args)
        try:
            with anyio.fail_after(effective_timeout_ms / 1000.0):
                if invoker is not None:
                    raw = await self._invoke_custom_handler(invoker, tool, call_args, run_id=run_id)
                else:
                    raw = await self._invoke_mcp_target(server, tool, call_args)
        except TimeoutError:
            return ToolResult(
                status="error",
                evidence=[],
                data={"timeout_ms": effective_timeout_ms},
                warnings=["TOOL_TIMEOUT"],
            )
        except Exception as exc:
            return ToolResult(
                status="error",
                evidence=[],
                data={"error": str(exc)},
                warnings=["TOOL_INVOCATION_ERROR"],
            )

        result = self._normalize_result(
            agent=agent,
            tool=tool,
            args=args,
            raw=raw,
            run_id=run_id,
        )

        if (
            self.replay_store is not None
            and self.record_replay
            and result.status != "error"
            and all(ev.run_id == run_id for ev in result.evidence)
        ):
            self.replay_store.put_tool(replay_key, result)

        return result
