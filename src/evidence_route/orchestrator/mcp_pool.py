"""Role-enforced MCP tool dispatcher with attachment locks, timeouts, and replay."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import anyio
import yaml
from mcp import Client, ClientSession, StdioServerParameters, types
from mcp.server import Server
from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from evidence_route.contracts import ToolResult
from evidence_route.llm.replay import ReplayStore, compute_replay_key
from evidence_route.receipt.ocr_pipeline import close_call_stage_scope, open_call_stage_scope
from evidence_route.shared.json_utils import json_default as _json_default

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


def _extract_call_tool_result(call_result: types.CallToolResult) -> tuple[bool, Any]:
    """Extract error status and decoded payload from an MCP CallToolResult."""
    combined_text = "\n".join(
        t for b in call_result.content if isinstance(t := getattr(b, "text", None), str)
    ).strip()
    if call_result.is_error:
        return True, combined_text or "MCP tool execution failed."
    if combined_text:
        try:
            return False, json.loads(combined_text)
        except json.JSONDecodeError:
            sc = call_result.structured_content
            return False, sc if sc is not None else combined_text
    sc = call_result.structured_content
    return False, sc if sc is not None else {}


def _inject_missing_run_ids(payload: dict[str, Any], run_id: str) -> dict[str, Any]:
    evidence = payload.get("evidence")
    if not isinstance(evidence, list):
        return payload
    patched = [
        {**item, "run_id": run_id}
        if isinstance(item, dict)
        and (
            "run_id" not in item
            or (isinstance(item.get("run_id"), str) and not item["run_id"].strip())
        )
        else item
        for item in evidence
    ]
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


def _tool_error(warning: str, data: dict[str, Any] | None = None) -> ToolResult:
    return ToolResult(status="error", evidence=[], data=data or {}, warnings=[warning])


def _copy_tool_map(mapping: Mapping[str, Collection[str]]) -> dict[str, set[str]]:
    return {str(k): {str(t) for t in v} for k, v in mapping.items()}


def _decode_raw_payload(raw: Any) -> tuple[Any, ToolResult | None]:
    if isinstance(raw, types.CallToolResult):
        is_error, extracted = _extract_call_tool_result(raw)
        if is_error:
            return None, _tool_error("MCP_TOOL_ERROR", {"error": str(extracted)})
        raw = extracted
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}, None
        try:
            return json.loads(stripped), None
        except json.JSONDecodeError:
            return None, _tool_error("INVALID_TOOL_RESULT", {"raw": raw})
    return raw, None


# fmt: off
def _stdio_local_ocr_mode(target: StdioServerParameters) -> bool:
    cli_mode: str | None = None
    raw, i = [str(a) for a in (target.args or ())], 0
    while i < len(raw) and raw[i] != "--":
        k, sep, v = raw[i].partition("=")
        if k.startswith("--backend") and "--backend-mode".startswith(k):
            cli_mode = v.strip() if sep else (raw[i + 1].strip() if i + 1 < len(raw) else "")
            i += 1 - bool(sep)
        i += 1
    if cli_mode is not None:
        return cli_mode.lower() != "fixture_json"
    env = target.env if isinstance(target.env, Mapping) else os.environ
    return any((m := str(v).strip().lower()) != "" and m != "fixture_json"
        for ek, v in env.items() if str(ek).upper() == "EVIDENCE_ROUTE_RECEIPT_BACKEND_MODE")
# fmt: on


async def _call_in_process(handler: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(handler) or inspect.iscoroutinefunction(type(handler).__call__):
        return await handler(*args, **kwargs)
    result = await asyncio.to_thread(handler, *args, **kwargs)
    return await result if inspect.isawaitable(result) else result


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
        agent_cache_descriptors: Mapping[str, Any] | None = None,
    ) -> None:
        if allowlists is None:
            roles, agents, loaded_timeout = load_agent_allowlists(
                config_path=config_path, enable_live_receipt_extract=enable_live_receipt_extract
            )
            self.allowlists = roles
            self.agent_tools = _copy_tool_map(agent_tools) if agent_tools is not None else agents
            self.default_timeout_ms = (
                default_timeout_ms if default_timeout_ms is not None else loaded_timeout
            )
        else:
            self.allowlists = _copy_tool_map(allowlists)
            derived = {r: set(t) for r, t in self.allowlists.items() if r != "single_agent"}
            if agent_tools is not None:
                self.agent_tools = _copy_tool_map(agent_tools)
            elif derived:
                self.agent_tools = derived
            else:
                self.agent_tools = load_agent_allowlists(
                    config_path=config_path, enable_live_receipt_extract=enable_live_receipt_extract
                )[1]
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
        self._agent_cache_descriptors: dict[str, Any] = dict(agent_cache_descriptors or {})

    # fmt: off
    def _cache_key_fn(self, agent: str) -> Callable[..., Any] | None:
        desc = self._agent_cache_descriptors.get(agent)
        for t in (desc, self.invokers.get(agent), self.servers.get(agent)):
            if t is not None and not isinstance(t, str):
                if callable(fn := getattr(t, "cache_key_for_call", None)):
                    return fn
                if callable(t) and t is desc:
                    return t
        return None
    def _is_uncached_external_local_ocr(self, agent: str) -> bool:
        target = self.servers.get(agent)
        return (self.invokers.get(agent) is None and self._cache_key_fn(agent) is None
                and isinstance(target, StdioServerParameters) and _stdio_local_ocr_mode(target))
    def _effective_replay_version(self, agent: str, tool: str = "",
        args: Mapping[str, Any] | None = None, *,
        attached_receipt_ids: Sequence[str] | None = None) -> str:
        if (fn := self._cache_key_fn(agent)) is not None:
            kw = ({"attached_receipt_ids": attached_receipt_ids}
                  if inspect.signature(fn).parameters.get("attached_receipt_ids") else {})
            if isinstance(dyn := fn(tool, args or {}, **kw), str) and dyn:
                return f"{self.replay_version}:{dyn}"
        desc = self._agent_cache_descriptors.get(agent)
        if agent == "legal" and isinstance(desc, str) and desc and desc != "bm25:default":
            return f"{self.replay_version}:{desc}"
        return self.replay_version
    def _lookup_replay(self, agent: str, tool: str, args: dict[str, Any], run_id: str,
        attached_receipt_ids: Sequence[str]) -> tuple[str | None, ToolResult | None]:
        if self._is_uncached_external_local_ocr(agent):
            return None, None
        ver = self._effective_replay_version(
            agent, tool, args, attached_receipt_ids=attached_receipt_ids)
        key = compute_replay_key("tool", f"{agent}.{tool}", args, version=ver)
        cached = self.replay_store.get_tool(key, run_id=run_id) if self.replay_store else None
        return key, cached
    # fmt: on

    async def __aenter__(self) -> MCPToolPool:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def is_authorized(self, *, role: str, agent: str, tool: str) -> bool:
        """Check whether role is allowed to invoke tool and tool belongs to agent."""
        role_tools, agent_tools = self.allowlists.get(role), self.agent_tools.get(agent)
        return (
            role_tools is not None
            and tool in role_tools
            and agent_tools is not None
            and tool in agent_tools
        )

    async def _invoke_custom_handler(
        self, handler: Callable[..., Any], tool: str, args: dict[str, Any],
        *, run_id: str, attached_receipt_ids: Sequence[str] = (),
    ) -> Any:  # fmt: skip
        sig = inspect.signature(handler)
        accepts_run_id = "run_id" in sig.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
        )
        kw: dict[str, Any] = {"run_id": run_id} if accepts_run_id else {}
        if sig.parameters.get("attached_receipt_ids") is not None:
            kw["attached_receipt_ids"] = attached_receipt_ids
        return await _call_in_process(handler, tool, args, **kw)

    async def _invoke_mcp_target(
        self, target: Any, tool: str, args: dict[str, Any]
    ) -> types.CallToolResult:
        if isinstance(target, (MCPServer, Server, StdioServerParameters, str)):
            async with Client(target) as client:
                return await client.call_tool(tool, args)
        if isinstance(target, (Client, ClientSession)) or callable(
            getattr(target, "call_tool", None)
        ):
            return await _call_in_process(target.call_tool, tool, args)
        async with Client(target) as client:
            return await client.call_tool(tool, args)

    def _normalize_dict_result(
        self, agent: str, tool: str, args: dict[str, Any], raw: dict[str, Any], run_id: str
    ) -> ToolResult:
        normalizer = self.normalizers.get(agent)
        if normalizer is not None:
            return _bind_placeholder_run_ids(normalizer(tool, raw, args, run_id), run_id)
        if raw.get("status") in _VALID_TOOL_STATUSES and set(raw).issubset(_TOOL_RESULT_FIELDS):
            patched = _inject_missing_run_ids(raw, run_id)
            try:
                parsed = ToolResult.model_validate_json(
                    json.dumps(patched, ensure_ascii=False, default=_json_default)
                )
            except ValidationError as exc:
                return _tool_error("INVALID_TOOL_RESULT", {"error": str(exc)})
            return _bind_placeholder_run_ids(parsed, run_id)
        return ToolResult(status="ok", evidence=[], data=raw, warnings=[])

    def _normalize_result(
        self, *, agent: str, tool: str, args: dict[str, Any], raw: Any, run_id: str
    ) -> ToolResult:
        if isinstance(raw, ToolResult):
            return _bind_placeholder_run_ids(raw, run_id)
        decoded, decode_err = _decode_raw_payload(raw)
        if decode_err is not None:
            return decode_err
        if isinstance(decoded, dict):
            return self._normalize_dict_result(agent, tool, args, decoded, run_id)
        return _tool_error("INVALID_TOOL_RESULT", {"raw_type": type(decoded).__name__})

    def _validate_call_policy(
        self,
        role: str,
        agent: str,
        tool: str,
        args: dict[str, Any],
        attached_receipt_ids: Sequence[str],
    ) -> ToolResult | None:
        if not self.is_authorized(role=role, agent=agent, tool=tool):
            return _tool_error("UNAUTHORIZED_TOOL_CALL")
        if tool in RECEIPT_ATTACHMENT_TOOLS:
            receipt_id = args.get("receipt_id")
            attached_set = {rid for rid in attached_receipt_ids if isinstance(rid, str)}
            if (
                not isinstance(receipt_id, str)
                or not RECEIPT_ID_RE.fullmatch(receipt_id)
                or receipt_id not in attached_set
            ):
                return _tool_error("RECEIPT_NOT_ATTACHED_TO_REQUEST")
        return None

    async def _invoke_backend(
        self, agent: str, tool: str, args: dict[str, Any], run_id: str, timeout_ms: int | None,
        *, attached_receipt_ids: Sequence[str] = (),
    ) -> tuple[Any, ToolResult | None]:  # fmt: skip
        invoker, server = self.invokers.get(agent), self.servers.get(agent)
        if invoker is None and server is None:
            return None, _tool_error("TOOL_BACKEND_NOT_CONFIGURED", {"agent": agent, "tool": tool})
        eff_timeout = timeout_ms if timeout_ms is not None else self.default_timeout_ms
        if eff_timeout <= 0:
            raise ValueError("timeout_ms must be positive.")
        call_args = dict(args)
        try:
            with anyio.fail_after(eff_timeout / 1000.0):
                raw = (
                    await self._invoke_custom_handler(
                        invoker, tool, call_args, run_id=run_id,
                        attached_receipt_ids=attached_receipt_ids,
                    )
                    if invoker is not None
                    else await self._invoke_mcp_target(server, tool, call_args)
                )  # fmt: skip
        except TimeoutError:
            return None, _tool_error("TOOL_TIMEOUT", {"timeout_ms": eff_timeout})
        except Exception as exc:
            return None, _tool_error("TOOL_INVOCATION_ERROR", {"error": str(exc)})
        return raw, None

    async def call_tool(
        self, *, role: str, agent: str, tool: str, args: dict[str, Any], run_id: str,
        attached_receipt_ids: Sequence[str] = (), timeout_ms: int | None = None,
    ) -> ToolResult:  # fmt: skip
        """Enforce role allowlists and receipt attachment locks, then replay or invoke tool."""
        if not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
        policy_err = self._validate_call_policy(role, agent, tool, args, attached_receipt_ids)
        if policy_err is not None:
            return policy_err
        stage_tok = open_call_stage_scope()
        try:
            replay_key, cached = self._lookup_replay(
                agent, tool, args, run_id, attached_receipt_ids
            )
            if cached is not None:
                return cached
            if self.replay_only:
                return _tool_error("REPLAY_CACHE_MISS", {"replay_key": replay_key or ""})
            raw, invoke_err = await self._invoke_backend(
                agent, tool, args, run_id, timeout_ms, attached_receipt_ids=attached_receipt_ids
            )
            if invoke_err is not None:
                return invoke_err
            result = self._normalize_result(
                agent=agent, tool=tool, args=args, raw=raw, run_id=run_id
            )
            if (replay_key is not None and self.replay_store is not None and self.record_replay
                and result.status != "error" and all(ev.run_id == run_id for ev in result.evidence)
            ):  # fmt: skip
                self.replay_store.put_tool(replay_key, result)
            return result
        finally:
            close_call_stage_scope(stage_tok)
