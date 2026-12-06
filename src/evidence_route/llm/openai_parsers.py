"""OpenAI-compatible request message serialization and response/tool-call parsing."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, ValidationError

from evidence_route.contracts import LLMMessage, LLMResponse, LLMToolCall, LLMUsage
from evidence_route.llm.base import LLMClientError, _parse_structured_content, scrub_secrets
from evidence_route.shared.json_utils import json_default as _json_default


def _serialize_message_for_api(msg: LLMMessage) -> dict[str, Any]:
    content: str | None = msg.content
    if msg.role == "assistant" and msg.tool_calls:
        content = msg.content if msg.content else None
    out: dict[str, Any] = {"role": msg.role, "content": content}
    if msg.name is not None:
        out["name"] = msg.name
    if msg.tool_call_id is not None:
        out["tool_call_id"] = msg.tool_call_id
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(
                        tc.arguments,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        default=_json_default,
                    ),
                },
            }
            for tc in msg.tool_calls
        ]
    return out


def _decode_tool_call_args(
    name: str,
    raw_args: Any,
    *,
    secrets: Sequence[str],
) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if not isinstance(raw_args, str):
        raise LLMClientError(f"Tool call {name!r} has unsupported arguments type.")
    stripped_args = raw_args.strip()
    if not stripped_args:
        return {}
    try:
        decoded = json.loads(stripped_args)
    except json.JSONDecodeError:
        raise LLMClientError(
            scrub_secrets(
                f"Tool call {name!r} returned invalid JSON arguments.",
                secrets=secrets,
            )
        ) from None
    if not isinstance(decoded, dict):
        raise LLMClientError(f"Tool call {name!r} arguments must decode to a dict.")
    return decoded


def _parse_openai_tool_calls(
    raw_tool_calls: Any,
    *,
    secrets: Sequence[str] = (),
) -> list[LLMToolCall]:
    if not raw_tool_calls:
        return []
    if not isinstance(raw_tool_calls, list):
        raise LLMClientError("LLM response tool_calls must be a list.")

    parsed_calls: list[LLMToolCall] = []
    for index, raw_call in enumerate(raw_tool_calls):
        if not isinstance(raw_call, Mapping):
            raise LLMClientError(f"Malformed tool_call at index {index}.")
        call_id = str(raw_call.get("id") or f"call_{index + 1}")
        function_obj = raw_call.get("function")
        if isinstance(function_obj, Mapping):
            name = function_obj.get("name")
            raw_args = function_obj.get("arguments", {})
        else:
            name = raw_call.get("name")
            raw_args = raw_call.get("arguments", {})

        if not isinstance(name, str) or not name.strip():
            raise LLMClientError(f"Tool call {call_id!r} missing function name.")

        args_dict = _decode_tool_call_args(name, raw_args, secrets=secrets)
        parsed_calls.append(LLMToolCall(id=call_id, name=name, arguments=args_dict))
    return parsed_calls


def _coerce_non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return 0


def _extract_message_content(raw_content: Any) -> str | None:
    if isinstance(raw_content, list):
        parts = [
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        ]
        return "".join(parts)
    if raw_content is None or isinstance(raw_content, str):
        return raw_content
    return str(raw_content)


def _extract_parsed_output(
    message: Mapping[str, Any],
    content: str | None,
    schema: type[BaseModel] | Mapping[str, Any] | None,
    *,
    secrets: Sequence[str],
) -> dict[str, Any] | None:
    raw_parsed = message.get("parsed")
    if not isinstance(raw_parsed, Mapping):
        return _parse_structured_content(content, schema, secrets=secrets)
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        try:
            return schema.model_validate(raw_parsed).model_dump(mode="json")
        except ValidationError as exc:
            raise LLMClientError(
                f"LLM parsed output failed schema validation: {exc.error_count()} error(s)."
            ) from None
    return dict(raw_parsed)


def _extract_openai_usage(body: Mapping[str, Any]) -> LLMUsage:
    raw_usage = body.get("usage")
    if not isinstance(raw_usage, Mapping):
        raw_usage = {}
    raw_in = (
        raw_usage.get("prompt_tokens")
        if raw_usage.get("prompt_tokens") is not None
        else raw_usage.get("input_tokens")
    )
    raw_out = (
        raw_usage.get("completion_tokens")
        if raw_usage.get("completion_tokens") is not None
        else raw_usage.get("output_tokens")
    )
    cost_usd: Decimal | None = None
    raw_cost = raw_usage.get("cost_usd")
    if raw_cost is not None and not isinstance(raw_cost, bool):
        try:
            parsed_cost = Decimal(str(raw_cost))
            if parsed_cost.is_finite() and parsed_cost >= Decimal("0"):
                cost_usd = parsed_cost
        except InvalidOperation:
            cost_usd = None

    return LLMUsage(
        tokens_in=max(0, _coerce_non_negative_int(raw_in)),
        tokens_out=max(0, _coerce_non_negative_int(raw_out)),
        cost_usd=cost_usd,
    )


def _parse_openai_response(
    body: Mapping[str, Any],
    *,
    default_model: str,
    schema: type[BaseModel] | Mapping[str, Any] | None,
    latency_ms: int,
    secrets: Sequence[str] = (),
) -> LLMResponse:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMClientError("OpenAI-compatible response contained no choices.")

    first_choice = choices[0]
    if not isinstance(first_choice, Mapping):
        raise LLMClientError("OpenAI-compatible response choice was not an object.")

    message = first_choice.get("message")
    if not isinstance(message, Mapping):
        raise LLMClientError("OpenAI-compatible response choice contained no message.")

    content = _extract_message_content(message.get("content"))
    tool_calls = _parse_openai_tool_calls(message.get("tool_calls"), secrets=secrets)
    parsed = _extract_parsed_output(message, content, schema, secrets=secrets)
    usage = _extract_openai_usage(body)

    raw_model = body.get("model")
    resolved_model = (
        raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else default_model
    )

    return LLMResponse(
        content=content,
        parsed=parsed,
        tool_calls=tool_calls,
        usage=usage,
        model=resolved_model,
        cache_hit=False,
        latency_ms=max(0, latency_ms),
    )
