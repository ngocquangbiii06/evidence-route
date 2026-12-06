"""Claude (Anthropic Messages API) adapter implementing the EvidenceRoute LLMClient protocol."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

import anthropic
from pydantic import BaseModel

from evidence_route.contracts import LLMMessage
from evidence_route.llm.base import LLMClientError, _normalize_schema

ANTHROPIC_DEFAULT_MODEL = "claude-haiku-5-5"
ANTHROPIC_DEFAULT_EFFORT = "low"
ANTHROPIC_DEFAULT_MAX_TOKENS = 8000
ANTHROPIC_HTTP_TIMEOUT_SECONDS = 120.0

# USD per 1M tokens: (input, output) for prompts <= 100K tokens, then for longer prompts.
_PRICING: dict[str, tuple[tuple[Decimal, Decimal], tuple[Decimal, Decimal]]] = {
    "claude-haiku-5-5": (
        (Decimal("0.10"), Decimal("0.50")),
        (Decimal("0.50"), Decimal("2.50")),
    ),
}
_LONG_PROMPT_TOKENS = 100_000
_PER_MILLION = Decimal(1_000_000)


def anthropic_cache_params(*, effort: str, max_tokens: int) -> dict[str, Any]:
    """Replay cache parameters shared by the live Claude client and offline replay readers."""
    return {"provider": "anthropic", "effort": effort, "max_tokens": max_tokens}


def _schema_has_open_object(node: Any) -> bool:
    """True when any object in the schema accepts arbitrary keys (unsupported by JSON outputs)."""
    if isinstance(node, Mapping):
        if node.get("additionalProperties") not in (None, False):
            return True
        if node.get("type") == "object" and not node.get("properties"):
            return True
        return any(_schema_has_open_object(value) for value in node.values())
    if isinstance(node, list):
        return any(_schema_has_open_object(item) for item in node)
    return False


def _convert_tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    if "input_schema" in tool:
        return dict(tool)
    function = tool.get("function", tool)
    converted: dict[str, Any] = {
        "name": function["name"],
        "input_schema": function.get("parameters") or {"type": "object", "properties": {}},
    }
    if function.get("description"):
        converted["description"] = function["description"]
    return {
        key: converted[key] for key in ("name", "description", "input_schema") if key in converted
    }


def _estimate_cost_usd(model: str, usage: Any) -> Decimal | None:
    cards = _PRICING.get(model)
    if cards is None:
        return None
    cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", None) or 0
    total_in = usage.input_tokens + cache_read + cache_write
    rate_in, rate_out = cards[1] if total_in > _LONG_PROMPT_TOKENS else cards[0]
    cost = (
        Decimal(usage.input_tokens) * rate_in
        + Decimal(cache_read) * rate_in * Decimal("0.1")
        + Decimal(cache_write) * rate_in * Decimal("1.25")
        + Decimal(usage.output_tokens) * rate_out
    ) / _PER_MILLION
    return cost.normalize()


def _convert_messages_to_anthropic(
    messages: Sequence[LLMMessage],
    assistant_blocks: Mapping[tuple[str, ...], list[Any]],
) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []
    open_tool_ids: set[str] = set()

    def flush_results() -> None:
        if pending_results:
            converted.append({"role": "user", "content": list(pending_results)})
            pending_results.clear()

    for msg in messages:
        if msg.role == "tool":
            if not msg.tool_call_id or msg.tool_call_id not in open_tool_ids:
                raise LLMClientError(
                    "Tool message needs a tool_call_id matching a preceding assistant "
                    f"tool call (got {msg.tool_call_id!r})."
                )
            pending_results.append(
                {"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": msg.content}
            )
            continue
        flush_results()
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
        elif msg.role == "user":
            converted.append({"role": "user", "content": msg.content})
        elif msg.tool_calls:
            key = tuple(tc.id for tc in msg.tool_calls)
            open_tool_ids = set(key)
            raw = assistant_blocks.get(key)
            if raw is None:
                raw = [{"type": "text", "text": msg.content}] if msg.content else []
                raw += [
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                    for tc in msg.tool_calls
                ]
            converted.append({"role": "assistant", "content": raw})
        elif msg.content:
            converted.append({"role": "assistant", "content": msg.content})
    flush_results()
    return "\n\n".join(system_parts), converted


def _build_anthropic_request(
    *,
    model: str,
    effort: str,
    max_tokens: int,
    messages: Sequence[LLMMessage],
    tools: Sequence[dict[str, Any]] | None,
    schema: type[BaseModel] | dict[str, Any] | None,
    assistant_blocks: Mapping[tuple[str, ...], list[Any]],
) -> dict[str, Any]:
    system, converted = _convert_messages_to_anthropic(messages, assistant_blocks)
    output_config: dict[str, Any] = {"effort": effort}
    schema_spec = _normalize_schema(schema)
    if schema_spec is not None:
        _, schema_dict = schema_spec
        if _schema_has_open_object(schema_dict):
            instruction = (
                "Reply with exactly one JSON object and nothing else (no prose, no code "
                "fences). It must match this JSON Schema:\n"
                + json.dumps(schema_dict, ensure_ascii=False, sort_keys=True)
            )
            system = f"{system}\n\n{instruction}" if system else instruction
        else:
            output_config["format"] = {
                "type": "json_schema",
                "schema": anthropic.transform_schema(schema_dict),
            }

    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": converted,
        "output_config": output_config,
    }
    if system:
        request["system"] = system
    if tools:
        request["tools"] = [_convert_tool(tool) for tool in tools]
    return request
