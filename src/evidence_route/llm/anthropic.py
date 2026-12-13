"""Claude (Anthropic Messages API) adapter implementing the EvidenceRoute LLMClient protocol."""

from __future__ import annotations

import json
import time
import warnings
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

import anthropic
from pydantic import BaseModel

from evidence_route.contracts import LLMMessage, LLMResponse, LLMToolCall, LLMUsage
from evidence_route.llm.base import (
    DEFAULT_DATA_VERSION,
    DEFAULT_MAX_RETRIES,
    DEFAULT_PROMPT_VERSION,
    ClockFn,
    LLMClientError,
    LLMRateLimitError,
    TokenBucketPacer,
    _normalize_schema,
    _parse_structured_content,
    _ReplayCachedLLMClient,
    _require_non_empty_str,
)
from evidence_route.llm.replay import ReplayStore, scrub_secrets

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


_SCHEMA_MAPS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_SCHEMA_CHILDREN = frozenset(
    "items additionalItems prefixItems anyOf oneOf allOf not if then else contains propertyNames "
    "additionalProperties unevaluatedItems unevaluatedProperties contentSchema".split()
)


def strip_schema_titles(schema: Any) -> Any:
    """Remove schema annotations without altering property names or literal JSON values."""
    if isinstance(schema, list):
        return [strip_schema_titles(item) for item in schema]
    if not isinstance(schema, Mapping):
        return schema
    result = dict(schema)
    result.pop("title", None)
    for key, value in schema.items():
        if key in _SCHEMA_MAPS and isinstance(value, Mapping):
            result[key] = {name: strip_schema_titles(sub) for name, sub in value.items()}
        elif key in _SCHEMA_CHILDREN:
            result[key] = strip_schema_titles(value)
    return result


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


def _tool_result(msg: LLMMessage, open_tool_ids: set[str]) -> dict[str, Any]:
    if not msg.tool_call_id or msg.tool_call_id not in open_tool_ids:
        raise LLMClientError(
            "Tool message needs a tool_call_id matching a preceding assistant "
            f"tool call (got {msg.tool_call_id!r})."
        )
    return {"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": msg.content}


class AnthropicLLMClient(_ReplayCachedLLMClient):
    """Claude client via the official ``anthropic`` SDK, with replay cache and pacing.

    Claude models reject sampling parameters, so no ``temperature`` is sent; runs are kept
    comparable by pinning the model and ``effort`` and by recording replies in the replay store.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = ANTHROPIC_DEFAULT_MODEL,
        effort: str = ANTHROPIC_DEFAULT_EFFORT,
        max_tokens: int = ANTHROPIC_DEFAULT_MAX_TOKENS,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        data_version: str = DEFAULT_DATA_VERSION,
        replay_store: ReplayStore | None = None,
        read_replay: bool = True,
        record_replay: bool = True,
        pacer: TokenBucketPacer | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_seconds: float = ANTHROPIC_HTTP_TIMEOUT_SECONDS,
        client: Any | None = None,
        clock: ClockFn | None = None,
    ) -> None:
        self._api_key = _require_non_empty_str(api_key, "api_key")
        self.model = _require_non_empty_str(model, "model")
        if self.model not in _PRICING:
            warnings.warn(
                f"Model {self.model!r} is not in _PRICING; estimated cost will be None.",
                UserWarning,
                stacklevel=2,
            )
        self.effort = effort
        self.max_tokens = max_tokens
        self.prompt_version = prompt_version
        self.data_version = data_version
        self.replay_store = replay_store
        self.read_replay = bool(read_replay)
        self.record_replay = bool(record_replay)
        self.pacer = pacer
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._clock: ClockFn = clock if clock is not None else time.monotonic
        # Raw assistant content (incl. thinking blocks) keyed by its tool_use ids, so a
        # multi-turn tool loop sends earlier turns back unchanged.
        self._assistant_blocks: OrderedDict[tuple[str, ...], list[Any]] = OrderedDict()
        self.params: dict[str, Any] = anthropic_cache_params(effort=effort, max_tokens=max_tokens)

    def __repr__(self) -> str:
        return (
            f"AnthropicLLMClient(model={self.model!r}, effort={self.effort!r}, "
            f"max_tokens={self.max_tokens}, sampling='provider default')"
        )

    def _on_replay_hit(self, response: LLMResponse, cached: dict[str, Any]) -> None:
        raw_blocks = cached.get("anthropic_content")
        if response.tool_calls and isinstance(raw_blocks, list):
            self._remember_blocks(response.tool_calls, raw_blocks)

    def _remember_blocks(self, calls: Sequence[LLMToolCall], blocks: list[Any]) -> None:
        key = tuple(tc.id for tc in calls)
        self._assistant_blocks[key] = blocks
        self._assistant_blocks.move_to_end(key)
        if len(self._assistant_blocks) > 256:
            self._assistant_blocks.popitem(last=False)

    def _tool_turn_blocks(self, key: tuple[str, ...], msg: LLMMessage) -> list[Any]:
        if key in self._assistant_blocks:
            self._assistant_blocks.move_to_end(key)
            return self._assistant_blocks[key]
        raw: list[Any] = [{"type": "text", "text": msg.content}] if msg.content else []
        raw.extend(
            {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
            for tc in msg.tool_calls
        )
        return raw

    def _sdk_client(self) -> Any:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                api_key=self._api_key,
                max_retries=self.max_retries,
                timeout=self.timeout_seconds,
            )
        return self._client

    def _convert_messages(self, messages: Sequence[LLMMessage]) -> tuple[str, list[dict[str, Any]]]:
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
                pending_results.append(_tool_result(msg, open_tool_ids))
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
                raw = self._tool_turn_blocks(key, msg)
                converted.append({"role": "assistant", "content": raw})
            elif msg.content:
                converted.append({"role": "assistant", "content": msg.content})
        flush_results()
        return "\n\n".join(system_parts), converted

    def _build_request(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
    ) -> dict[str, Any]:
        system, converted = self._convert_messages(messages)
        output_config: dict[str, Any] = {"effort": self.effort}
        schema_spec = _normalize_schema(schema)
        if schema_spec is not None:
            _, schema_dict = schema_spec
            if _schema_has_open_object(schema_dict):
                instruction = (
                    "Reply with exactly one JSON object and nothing else (no prose, no code "
                    "fences). It must match this JSON Schema:\n"
                    + json.dumps(
                        strip_schema_titles(schema_dict),
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
                system = f"{system}\n\n{instruction}" if system else instruction
            else:
                output_config["format"] = {
                    "type": "json_schema",
                    "schema": anthropic.transform_schema(schema_dict),
                }

        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": converted,
            "output_config": output_config,
        }
        if system:
            request["system"] = system
        if tools:
            request["tools"] = [_convert_tool(tool) for tool in tools]
        return request

    async def _create(self, request: dict[str, Any]) -> Any:
        if self.pacer is not None:
            await self.pacer.acquire()
        secrets = (self._api_key,)
        try:
            return await self._sdk_client().messages.create(**request)
        except anthropic.RateLimitError as exc:
            raise LLMRateLimitError(
                scrub_secrets(f"Claude rate limit after retries: {exc.message}", secrets=secrets)
            ) from None
        except anthropic.APIStatusError as exc:
            raise LLMClientError(
                scrub_secrets(f"Claude API error {exc.status_code}: {exc.message}", secrets=secrets)
            ) from None
        except anthropic.APIConnectionError as exc:
            raise LLMClientError(
                scrub_secrets(f"Claude connection error: {exc}", secrets=secrets)
            ) from None

    def _to_llm_response(
        self,
        message: Any,
        schema: type[BaseModel] | dict[str, Any] | None,
        latency_ms: int,
    ) -> LLMResponse:
        texts: list[str] = []
        tool_calls: list[LLMToolCall] = []
        if message.stop_reason != "refusal":
            for block in message.content:
                if block.type == "text":
                    texts.append(block.text)
                elif block.type == "tool_use":
                    arguments = block.input if isinstance(block.input, dict) else {}
                    tool_calls.append(
                        LLMToolCall(id=block.id, name=block.name, arguments=arguments)
                    )
        if tool_calls:
            self._remember_blocks(tool_calls, list(message.content))

        content = "".join(texts) if texts else None
        parsed: dict[str, Any] | None = None
        if schema is not None and content is not None:
            try:
                parsed = _parse_structured_content(content, schema, secrets=(self._api_key,))
            except LLMClientError:
                parsed = None

        usage = message.usage
        cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
        cache_write = getattr(usage, "cache_creation_input_tokens", None) or 0
        return LLMResponse(
            content=content,
            parsed=parsed,
            tool_calls=tool_calls,
            usage=LLMUsage(
                tokens_in=usage.input_tokens + cache_read + cache_write,
                tokens_out=usage.output_tokens,
                cost_usd=_estimate_cost_usd(self.model, usage),
            ),
            model=message.model or self.model,
            latency_ms=latency_ms,
        )

    async def _complete_uncached(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
        *,
        cache_key: str,
    ) -> LLMResponse:
        request = self._build_request(messages, tools, schema)
        started = float(self._clock())
        message = await self._create(request)
        latency_ms = self._elapsed_ms(started)
        response = self._to_llm_response(message, schema, latency_ms)

        if self.replay_store is not None and self.record_replay:
            payload: dict[str, Any] = {"response": response.model_dump(mode="json")}
            if response.tool_calls:
                # Thinking blocks must go back unchanged in a tool loop, so keep them for
                # continuations that start from this cached turn.
                payload["anthropic_content"] = [
                    block.model_dump(mode="json", exclude_none=True) for block in message.content
                ]
            self._record_replay_payload(cache_key, payload, secrets=(self._api_key,))
        return response
