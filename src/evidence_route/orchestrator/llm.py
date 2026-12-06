"""OpenAI-compatible LLM client, deterministic replay client, cache keys, and pacing."""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import anyio
import httpx
from pydantic import BaseModel, ValidationError

from evidence_route.contracts import (
    LLMClient,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
)
from evidence_route.orchestrator.replay import (
    STRIPPED_REPLAY_FIELDS,
    ReplayStore,
    compute_replay_key,
    sanitize_replay_payload,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_PROMPT_VERSION = "v2"
DEFAULT_DATA_VERSION = "v2"
DEFAULT_MAX_RETRIES = 3
DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
LOCKED_TEMPERATURE = 0.0

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 503})

_EXTRA_SENSITIVE_FIELDS: frozenset[str] = frozenset(
    {
        "api-key",
        "apikey",
        "secret_key",
        "secret-key",
        "access_token",
        "access-token",
        "refresh_token",
        "refresh-token",
    }
)
_ALL_STRIPPED_FIELDS: frozenset[str] = STRIPPED_REPLAY_FIELDS | _EXTRA_SENSITIVE_FIELDS

_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]{4,}")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}\b")
_HEADER_SECRET_RE = re.compile(
    r"""(?i)(["']?\b(?:authorization|x-api-key|x_api_key|api_key|api-key)\b["']?\s*[:=]\s*)"""
    r"""(?:"[^"]*"|'[^']*'|Bearer\s+[^\s,;}\]]+|[^\s,;}\]]+)"""
)
_HEADERS_BLOCK_RE = re.compile(
    r"""(?i)(["']?\bheaders\b["']?\s*[:=]\s*)"""
    r"""(?:\{[^}]*\}|\[[^\]]*\]|"[^"]*"|'[^']*'|[^\s,;}\]]+)"""
)
_OCR_TEXT_RE = re.compile(
    r"""(?i)(["']?\bocr_text\b["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,}\]]+)"""
)
_SCHEMA_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```\Z", re.DOTALL | re.IGNORECASE)

ClockFn = Callable[[], float]
SleepFn = Callable[[float], Awaitable[None]]
FallbackFn = Callable[
    [
        Sequence[LLMMessage],
        Sequence[dict[str, Any]] | None,
        type[BaseModel] | dict[str, Any] | None,
    ],
    LLMResponse | Awaitable[LLMResponse],
]


class LLMClientError(RuntimeError):
    """Raised when an LLM client call fails (messages are always secret-scrubbed)."""


class LLMRateLimitError(LLMClientError):
    """Raised when rate-limit retries are exhausted."""


class ReplayCacheMissError(RuntimeError):
    """Raised when replay-only mode encounters an uncached LLM request."""


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def _is_sensitive_field(key: Any) -> bool:
    normalized = str(key).strip().lower()
    return normalized in _ALL_STRIPPED_FIELDS or (
        normalized.replace("_", "-") in _ALL_STRIPPED_FIELDS
    )


def scrub_secrets(text: str, *, secrets: Sequence[str] = ()) -> str:
    """Redact API keys, auth headers, bearer tokens, and ocr_text snippets from a string."""
    scrubbed = text
    secret_values = sorted(
        {secret for secret in secrets if isinstance(secret, str) and secret.strip()},
        key=len,
        reverse=True,
    )
    for secret in secret_values:
        scrubbed = scrubbed.replace(secret, "[REDACTED]")
    scrubbed = _HEADERS_BLOCK_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _HEADER_SECRET_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _BEARER_RE.sub("Bearer [REDACTED]", scrubbed)
    scrubbed = _OCR_TEXT_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _SK_KEY_RE.sub("[REDACTED]", scrubbed)
    return scrubbed


def scrub_replay_payload(obj: Any, *, secrets: Sequence[str] = ()) -> Any:
    """Remove forbidden fields and redact secret strings before persisting to ReplayStore."""
    sanitized = sanitize_replay_payload(obj)

    def _walk(node: Any) -> Any:
        if isinstance(node, Mapping):
            cleaned: dict[str, Any] = {}
            for key, value in node.items():
                if _is_sensitive_field(key) or scrub_secrets(str(key), secrets=secrets) != str(key):
                    continue
                cleaned[str(key)] = _walk(value)
            return cleaned
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, tuple):
            return [_walk(item) for item in node]
        if isinstance(node, str):
            return scrub_secrets(node, secrets=secrets)
        if isinstance(node, (bytes, bytearray, memoryview)):
            return None
        return node

    return _walk(sanitized)


def _normalize_schema(
    schema: type[BaseModel] | Mapping[str, Any] | None,
) -> tuple[str, dict[str, Any]] | None:
    if schema is None:
        return None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        raw_name = schema.__name__
        schema_dict = schema.model_json_schema()
    elif isinstance(schema, Mapping):
        raw_name = str(schema.get("title") or "response_schema")
        schema_dict = dict(schema)
    else:
        raise TypeError(f"Unsupported schema type: {type(schema).__name__}.")
    safe_name = _SCHEMA_NAME_RE.sub("_", raw_name).strip("_") or "response_schema"
    return safe_name[:64], schema_dict


def _normalize_messages(messages: Sequence[LLMMessage]) -> list[dict[str, Any]]:
    if not messages:
        raise ValueError("messages must be a non-empty sequence.")
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, LLMMessage):
            validated = msg
        elif isinstance(msg, Mapping):
            validated = LLMMessage.model_validate(msg)
        else:
            raise TypeError(f"Expected LLMMessage, got {type(msg).__name__}.")
        dumped = validated.model_dump(mode="json")
        if not validated.tool_calls:
            dumped.pop("tool_calls", None)
        normalized.append(dumped)
    return normalized


def _normalize_client_params(
    params: Mapping[str, Any] | None,
    *,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    if params is not None:
        for key, value in params.items():
            if _is_sensitive_field(key):
                continue
            normalized[str(key)] = value
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer.")
        normalized.setdefault("max_tokens", max_tokens)
    # Evaluation protocol (§5) locks temperature to 0.0 across all systems.
    normalized["temperature"] = LOCKED_TEMPERATURE
    return normalized


def compute_llm_cache_key(
    *,
    model: str,
    params: Mapping[str, Any],
    prompt_version: str,
    tools: Sequence[dict[str, Any]] | None,
    schema: type[BaseModel] | Mapping[str, Any] | None,
    messages: Sequence[LLMMessage],
    data_version: str = DEFAULT_DATA_VERSION,
) -> str:
    """Compute a deterministic SHA-256 cache key per plan §5.

    Covers ``(model, params, prompt_version, tool_schema, normalized_messages, data_version)``.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string.")
    if not isinstance(prompt_version, str) or not prompt_version.strip():
        raise ValueError("prompt_version must be a non-empty string.")
    if not isinstance(data_version, str) or not data_version.strip():
        raise ValueError("data_version must be a non-empty string.")

    schema_spec = _normalize_schema(schema)
    canonical_schema_json: str | None = None
    if schema_spec is not None:
        canonical_schema_json = json.dumps(
            schema_spec[1],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=_json_default,
        )

    normalized_tools: list[dict[str, Any]] | None = None
    if tools:
        normalized_tools = [dict(tool) for tool in tools]

    payload: dict[str, Any] = {
        "model": model.strip(),
        "params": dict(params),
        "prompt_version": prompt_version.strip(),
        "tool_schema": {
            "tools": normalized_tools,
            "schema_json": canonical_schema_json,
        },
        "messages": _normalize_messages(messages),
        "data_version": data_version.strip(),
    }
    return compute_replay_key(
        "llm",
        model.strip(),
        payload,
        version=f"{prompt_version.strip()}:{data_version.strip()}",
    )


def parse_retry_after(
    value: str | int | float | None,
    *,
    now: float | None = None,
    max_delay_seconds: float | None = None,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header (numeric seconds or HTTP-date) into delay seconds."""
    if value is None or isinstance(value, bool):
        return None

    delay: float | None = None
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0:
            return None
        delay = numeric
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            numeric = float(stripped)
        except ValueError:
            try:
                parsed_dt = parsedate_to_datetime(stripped)
            except (TypeError, ValueError, OverflowError):
                return None
            if parsed_dt is None:
                return None
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=UTC)
            current_epoch = time.time() if now is None else float(now)
            delay = max(0.0, parsed_dt.timestamp() - current_epoch)
        else:
            if not math.isfinite(numeric) or numeric < 0.0:
                return None
            delay = numeric
    else:
        return None

    if max_delay_seconds is not None:
        return min(delay, float(max_delay_seconds))
    return delay


class TokenBucketPacer:
    """Async token-bucket rate limiter with injectable clock and sleep for deterministic tests."""

    def __init__(
        self,
        requests_per_second: float = 2.0,
        capacity: float | None = None,
        *,
        clock: ClockFn | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        if (
            isinstance(requests_per_second, bool)
            or not isinstance(requests_per_second, (int, float))
            or not math.isfinite(requests_per_second)
            or requests_per_second <= 0.0
        ):
            raise ValueError("requests_per_second must be a positive finite number.")

        resolved_capacity = (
            max(1.0, float(requests_per_second)) if capacity is None else float(capacity)
        )
        if (
            isinstance(capacity, bool)
            or not math.isfinite(resolved_capacity)
            or resolved_capacity <= 0.0
        ):
            raise ValueError("capacity must be a positive finite number.")

        self.requests_per_second = float(requests_per_second)
        self.capacity = resolved_capacity
        self.clock: ClockFn = clock if clock is not None else time.monotonic
        self.sleep: SleepFn = sleep if sleep is not None else anyio.sleep
        self._tokens = self.capacity
        self._last_refill = float(self.clock())
        self._lock = anyio.Lock()

    async def acquire(self, tokens: float = 1.0) -> float:
        """Consume ``tokens`` from the bucket, sleeping until available. Returns wait seconds."""
        if (
            isinstance(tokens, bool)
            or not isinstance(tokens, (int, float))
            or not math.isfinite(tokens)
            or tokens <= 0.0
        ):
            raise ValueError("tokens must be a positive finite number.")
        requested = float(tokens)
        if requested > self.capacity:
            raise ValueError(
                f"Requested {requested} tokens exceeds bucket capacity {self.capacity}."
            )

        async with self._lock:
            now = float(self.clock())
            elapsed = max(0.0, now - self._last_refill)
            if elapsed > 0.0:
                self._tokens = min(
                    self.capacity,
                    self._tokens + elapsed * self.requests_per_second,
                )
                self._last_refill = now

            if self._tokens >= requested:
                self._tokens -= requested
                return 0.0

            deficit = requested - self._tokens
            wait_seconds = deficit / self.requests_per_second
            await self.sleep(wait_seconds)

            now_after = float(self.clock())
            effective_elapsed = max(wait_seconds, max(0.0, now_after - self._last_refill))
            refilled = min(
                self.capacity,
                self._tokens + effective_elapsed * self.requests_per_second,
            )
            self._tokens = max(0.0, refilled - requested)
            self._last_refill = max(now_after, self._last_refill + wait_seconds)
            return wait_seconds


def _deserialize_llm_response(payload: Mapping[str, Any]) -> LLMResponse:
    raw: Any = payload.get("response", payload) if "response" in payload else payload
    cleaned = sanitize_replay_payload(raw)
    if not isinstance(cleaned, Mapping):
        raise ValueError("Cached LLM replay payload must be a JSON object.")
    response = LLMResponse.model_validate(cleaned)
    return response.model_copy(update={"cache_hit": True})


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


def _parse_structured_content(
    content: str | None,
    schema: type[BaseModel] | Mapping[str, Any] | None,
    *,
    secrets: Sequence[str] = (),
) -> dict[str, Any] | None:
    if schema is None or content is None:
        return None
    stripped = content.strip()
    if not stripped:
        return None

    candidate = stripped
    fence_match = _CODE_FENCE_RE.fullmatch(stripped)
    if fence_match is not None:
        candidate = fence_match.group(1).strip()

    try:
        loaded = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMClientError(
            scrub_secrets(
                f"LLM response content is not valid JSON for requested schema: {exc.msg}",
                secrets=secrets,
            )
        ) from None

    if isinstance(schema, type) and issubclass(schema, BaseModel):
        try:
            validated = schema.model_validate(loaded)
        except ValidationError as exc:
            raise LLMClientError(
                scrub_secrets(
                    f"LLM structured output failed schema validation: {exc.error_count()} error(s)",
                    secrets=secrets,
                )
            ) from None
        return validated.model_dump(mode="json")

    if not isinstance(loaded, dict):
        raise LLMClientError("LLM structured output must be a JSON object.")
    return loaded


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

        if isinstance(raw_args, str):
            stripped_args = raw_args.strip()
            if not stripped_args:
                args_dict: dict[str, Any] = {}
            else:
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
                args_dict = decoded
        elif isinstance(raw_args, Mapping):
            args_dict = dict(raw_args)
        else:
            raise LLMClientError(f"Tool call {name!r} has unsupported arguments type.")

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

    raw_content = message.get("content")
    if isinstance(raw_content, list):
        parts = [
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        ]
        content: str | None = "".join(parts)
    elif raw_content is None or isinstance(raw_content, str):
        content = raw_content
    else:
        content = str(raw_content)

    tool_calls = _parse_openai_tool_calls(message.get("tool_calls"), secrets=secrets)

    raw_parsed = message.get("parsed")
    if isinstance(raw_parsed, Mapping):
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            try:
                parsed: dict[str, Any] | None = schema.model_validate(raw_parsed).model_dump(
                    mode="json"
                )
            except ValidationError as exc:
                raise LLMClientError(
                    f"LLM parsed output failed schema validation: {exc.error_count()} error(s)."
                ) from None
        else:
            parsed = dict(raw_parsed)
    else:
        parsed = _parse_structured_content(content, schema, secrets=secrets)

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
    tokens_in = _coerce_non_negative_int(raw_in)
    tokens_out = _coerce_non_negative_int(raw_out)
    cost_usd: Decimal | None = None
    raw_cost = raw_usage.get("cost_usd")
    if raw_cost is not None and not isinstance(raw_cost, bool):
        try:
            parsed_cost = Decimal(str(raw_cost))
            if parsed_cost.is_finite() and parsed_cost >= Decimal("0"):
                cost_usd = parsed_cost
        except InvalidOperation:
            cost_usd = None

    raw_model = body.get("model")
    resolved_model = (
        raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else default_model
    )

    return LLMResponse(
        content=content,
        parsed=parsed,
        tool_calls=tool_calls,
        usage=LLMUsage(
            tokens_in=max(0, tokens_in),
            tokens_out=max(0, tokens_out),
            cost_usd=cost_usd,
        ),
        model=resolved_model,
        cache_hit=False,
        latency_ms=max(0, latency_ms),
    )


def _extract_scrubbed_http_error(
    response: httpx.Response,
    *,
    secrets: Sequence[str] = (),
) -> str:
    detail = ""
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, Mapping):
        err_obj = payload.get("error")
        if isinstance(err_obj, Mapping):
            raw_msg = err_obj.get("message") or err_obj.get("code") or ""
            detail = str(raw_msg)
        elif err_obj is not None:
            detail = str(err_obj)
    if not detail:
        detail = response.reason_phrase or "HTTP error"

    cleaned = scrub_secrets(detail, secrets=secrets).strip()
    if len(cleaned) > 240:
        cleaned = cleaned[:237] + "..."
    return f"LLM endpoint returned HTTP {response.status_code}: {cleaned}"


class ReplayLLMClient:
    """Offline default LLM client backed exclusively by ReplayStore and optional fallback."""

    def __init__(
        self,
        *,
        replay_store: ReplayStore | None = None,
        model: str = DEFAULT_MODEL,
        params: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        data_version: str = DEFAULT_DATA_VERSION,
        replay_only: bool | None = None,
        record_replay: bool = False,
        fallback_fn: FallbackFn | None = None,
        clock: ClockFn | None = None,
        cache_params: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if not isinstance(prompt_version, str) or not prompt_version.strip():
            raise ValueError("prompt_version must be a non-empty string.")
        if not isinstance(data_version, str) or not data_version.strip():
            raise ValueError("data_version must be a non-empty string.")

        self.replay_store = replay_store if replay_store is not None else ReplayStore()
        self.model = model.strip()
        # cache_params lets the reader use the exact key params of the client that recorded
        # the replies (Claude records without temperature, which it rejects).
        self.params = (
            dict(cache_params)
            if cache_params is not None
            else _normalize_client_params(params, max_tokens=max_tokens)
        )
        self.prompt_version = prompt_version.strip()
        self.data_version = data_version.strip()
        self.fallback_fn = fallback_fn
        self.replay_only = (fallback_fn is None) if replay_only is None else bool(replay_only)
        self.record_replay = bool(record_replay)
        self._clock: ClockFn = clock if clock is not None else time.monotonic

    def __repr__(self) -> str:
        return (
            f"ReplayLLMClient(model={self.model!r}, params={self.params!r}, "
            f"replay_only={self.replay_only})"
        )

    def cache_key_for(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> str:
        return compute_llm_cache_key(
            model=self.model,
            params=self.params,
            prompt_version=self.prompt_version,
            tools=tools,
            schema=schema,
            messages=messages,
            data_version=self.data_version,
        )

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> LLMResponse:
        cache_key = self.cache_key_for(messages, tools=tools, schema=schema)
        cached = self.replay_store.get_llm(cache_key)
        if cached is not None:
            return _deserialize_llm_response(cached)

        if self.replay_only or self.fallback_fn is None:
            raise ReplayCacheMissError(
                f"LLM replay cache miss for model={self.model!r}, key={cache_key}."
            )

        started = float(self._clock())
        raw_result = self.fallback_fn(messages, tools, schema)
        if inspect.isawaitable(raw_result):
            response = await raw_result
        else:
            response = raw_result
        if not isinstance(response, LLMResponse):
            raise TypeError(
                f"fallback_fn must return an LLMResponse, got {type(response).__name__}."
            )

        elapsed_ms = max(0, int((float(self._clock()) - started) * 1000))
        if response.latency_ms == 0 and elapsed_ms > 0:
            response = response.model_copy(update={"latency_ms": elapsed_ms})

        if self.record_replay:
            scrubbed = scrub_replay_payload(response.model_dump(mode="json"))
            if isinstance(scrubbed, dict):
                self.replay_store.put_llm(cache_key, scrubbed)

        return response


class OpenAICompatLLMClient:
    """OpenAI-compatible async HTTP client with replay cache, pacing, and locked temperature=0."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        params: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        data_version: str = DEFAULT_DATA_VERSION,
        replay_store: ReplayStore | None = None,
        read_replay: bool = True,
        record_replay: bool = True,
        pacer: TokenBucketPacer | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_base_seconds: float = 0.5,
        max_retry_delay_seconds: float = 60.0,
        timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
        clock: ClockFn | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be a non-empty string.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if not isinstance(prompt_version, str) or not prompt_version.strip():
            raise ValueError("prompt_version must be a non-empty string.")
        if not isinstance(data_version, str) or not data_version.strip():
            raise ValueError("data_version must be a non-empty string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be a positive finite number.")

        self._api_key = api_key.strip()
        self.model = model.strip()
        self.base_url = cleaned_url
        self.params = _normalize_client_params(params, max_tokens=max_tokens)
        self.prompt_version = prompt_version.strip()
        self.data_version = data_version.strip()
        self.replay_store = replay_store
        self.read_replay = bool(read_replay)
        self.record_replay = bool(record_replay)
        self.pacer = pacer
        self.max_retries = max_retries
        self.retry_backoff_base_seconds = max(0.0, float(retry_backoff_base_seconds))
        self.max_retry_delay_seconds = max(0.0, float(max_retry_delay_seconds))
        self.timeout_seconds = float(timeout_seconds)
        self._transport = transport
        self._external_http_client = http_client
        self._managed_http_client: httpx.AsyncClient | None = None
        self._clock: ClockFn = (
            clock if clock is not None else (pacer.clock if pacer is not None else time.monotonic)
        )
        self._sleep: SleepFn = (
            sleep if sleep is not None else (pacer.sleep if pacer is not None else anyio.sleep)
        )

    def __repr__(self) -> str:
        return (
            f"OpenAICompatLLMClient(model={self.model!r}, base_url={self.base_url!r}, "
            f"temperature={self.params['temperature']!r})"
        )

    async def __aenter__(self) -> OpenAICompatLLMClient:
        if self._external_http_client is None and self._managed_http_client is None:
            self._managed_http_client = httpx.AsyncClient(
                transport=self._transport,
                timeout=self.timeout_seconds,
            )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._managed_http_client is not None:
            await self._managed_http_client.aclose()
            self._managed_http_client = None

    def cache_key_for(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> str:
        return compute_llm_cache_key(
            model=self.model,
            params=self.params,
            prompt_version=self.prompt_version,
            tools=tools,
            schema=schema,
            messages=messages,
            data_version=self.data_version,
        )

    def _build_request_payload(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, value in self.params.items():
            if key in {"model", "messages", "tools", "response_format"}:
                continue
            payload[key] = value
        payload["model"] = self.model
        payload["messages"] = [_serialize_message_for_api(msg) for msg in messages]
        # Always force temperature=0.0 in outbound payload (§5).
        payload["temperature"] = LOCKED_TEMPERATURE

        if tools:
            payload["tools"] = [dict(tool) for tool in tools]

        schema_spec = _normalize_schema(schema)
        if schema_spec is not None:
            schema_name, schema_dict = schema_spec
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema_dict,
                    "strict": True,
                },
            }
        return payload

    async def _post_with_retries(
        self,
        http_client: httpx.AsyncClient,
        payload: dict[str, Any],
    ) -> httpx.Response:
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        secrets = (self._api_key,)

        for attempt in range(self.max_retries + 1):
            if self.pacer is not None:
                await self.pacer.acquire()
            try:
                response = await http_client.post(endpoint, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                raise LLMClientError(
                    scrub_secrets(
                        f"HTTP transport error calling LLM endpoint ({type(exc).__name__}): {exc}",
                        secrets=secrets,
                    )
                ) from None

            if response.status_code in RETRYABLE_STATUS_CODES:
                if attempt >= self.max_retries:
                    error_msg = _extract_scrubbed_http_error(response, secrets=secrets)
                    if response.status_code == 429:
                        raise LLMRateLimitError(
                            f"{error_msg} (exhausted {self.max_retries} retries)"
                        )
                    raise LLMClientError(f"{error_msg} (exhausted {self.max_retries} retries)")

                retry_after = parse_retry_after(
                    response.headers.get("retry-after"),
                    max_delay_seconds=self.max_retry_delay_seconds,
                )
                if retry_after is not None:
                    delay = retry_after
                else:
                    delay = min(
                        self.retry_backoff_base_seconds * (2**attempt),
                        self.max_retry_delay_seconds,
                    )
                await self._sleep(delay)
                continue

            if response.status_code < 200 or response.status_code >= 300:
                raise LLMClientError(_extract_scrubbed_http_error(response, secrets=secrets))

            return response

        raise LLMClientError("LLM request failed after exhausting retries.")

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> LLMResponse:
        cache_key = self.cache_key_for(messages, tools=tools, schema=schema)
        if self.replay_store is not None and self.read_replay:
            cached = self.replay_store.get_llm(cache_key)
            if cached is not None:
                return _deserialize_llm_response(cached)

        payload = self._build_request_payload(messages, tools=tools, schema=schema)
        started = float(self._clock())

        client = self._external_http_client or self._managed_http_client
        if client is not None:
            http_response = await self._post_with_retries(client, payload)
        else:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=self.timeout_seconds,
            ) as ephemeral_client:
                http_response = await self._post_with_retries(ephemeral_client, payload)

        latency_ms = max(0, int((float(self._clock()) - started) * 1000))
        secrets = (self._api_key,)

        try:
            body = http_response.json()
        except ValueError:
            raise LLMClientError("LLM endpoint returned invalid JSON payload.") from None
        if not isinstance(body, Mapping):
            raise LLMClientError("LLM endpoint returned non-object JSON payload.")

        llm_response = _parse_openai_response(
            body,
            default_model=self.model,
            schema=schema,
            latency_ms=latency_ms,
            secrets=secrets,
        )

        if self.replay_store is not None and self.record_replay:
            scrubbed = scrub_replay_payload(
                llm_response.model_dump(mode="json"),
                secrets=secrets,
            )
            if isinstance(scrubbed, dict):
                self.replay_store.put_llm(cache_key, scrubbed)

        return llm_response


def resolve_llm_provider(model: str | None, environ: Mapping[str, str]) -> str:
    """Pick ``anthropic`` or ``openai`` from ``LLM_PROVIDER`` or the model name."""
    explicit = environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit in {"anthropic", "openai"}:
        return explicit
    if explicit:
        raise ValueError(
            f"Unsupported LLM_PROVIDER {explicit!r}; expected 'anthropic' or 'openai'."
        )
    return "anthropic" if (model or "").strip().startswith("claude-") else "openai"


def resolve_llm_api_key(provider: str, environ: Mapping[str, str]) -> str:
    """Read the API key for ``provider`` from the environment (empty string when unset)."""
    name = "ANTHROPIC_API_KEY" if provider == "anthropic" else "LLM_API_KEY"
    return environ.get(name, "").strip()


def build_default_llm_client(
    *,
    mode: str | None = None,
    replay_store: ReplayStore | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    params: Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    data_version: str = DEFAULT_DATA_VERSION,
    replay_only: bool | None = None,
    read_replay: bool = True,
    record_replay: bool | None = None,
    fallback_fn: FallbackFn | None = None,
    pacer: TokenBucketPacer | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
    environ: Mapping[str, str] | None = None,
) -> LLMClient:
    """Build the default LLMClient from ``EVIDENCE_ROUTE_MODE`` (offline replay by default).

    Returns ``OpenAICompatLLMClient`` only when mode is explicitly ``"live"`` and an API key
    is configured; otherwise returns ``ReplayLLMClient`` which performs zero network calls.
    """
    env = environ if environ is not None else os.environ
    raw_mode = mode if mode is not None else env.get("EVIDENCE_ROUTE_MODE", "offline")
    effective_mode = raw_mode.strip().lower() or "offline"
    if effective_mode not in {"offline", "live"}:
        raise ValueError(
            f"Unsupported EVIDENCE_ROUTE_MODE {raw_mode!r}; expected 'offline' or 'live'."
        )

    resolved_store = replay_store if replay_store is not None else ReplayStore()
    provider = resolve_llm_provider(model or env.get("LLM_MODEL"), env)
    default_model = "claude-haiku-5-5" if provider == "anthropic" else DEFAULT_MODEL
    resolved_model = (model or env.get("LLM_MODEL") or default_model).strip()
    resolved_api_key = (
        api_key if api_key is not None else resolve_llm_api_key(provider, env)
    ).strip()

    anthropic_cache: dict[str, Any] | None = None
    anthropic_effort = ""
    anthropic_max_tokens = 0
    if provider == "anthropic":
        from evidence_route.orchestrator.anthropic_llm import (
            ANTHROPIC_DEFAULT_EFFORT,
            ANTHROPIC_DEFAULT_MAX_TOKENS,
            anthropic_cache_params,
        )

        anthropic_effort = str((params or {}).get("effort") or ANTHROPIC_DEFAULT_EFFORT)
        anthropic_max_tokens = (
            max_tokens if max_tokens is not None else ANTHROPIC_DEFAULT_MAX_TOKENS
        )
        anthropic_cache = anthropic_cache_params(
            effort=anthropic_effort, max_tokens=anthropic_max_tokens
        )

    if effective_mode == "live" and resolved_api_key and provider == "anthropic":
        from evidence_route.orchestrator.anthropic_llm import AnthropicLLMClient

        return AnthropicLLMClient(
            api_key=resolved_api_key,
            model=resolved_model,
            effort=anthropic_effort,
            max_tokens=anthropic_max_tokens,
            prompt_version=prompt_version,
            data_version=data_version,
            replay_store=resolved_store,
            read_replay=bool(read_replay),
            record_replay=True if record_replay is None else record_replay,
            pacer=pacer if pacer is not None else TokenBucketPacer(),
            max_retries=max_retries,
        )

    if effective_mode == "live" and resolved_api_key:
        resolved_base_url = (base_url or env.get("LLM_BASE_URL") or DEFAULT_BASE_URL).strip()
        return OpenAICompatLLMClient(
            api_key=resolved_api_key,
            model=resolved_model,
            base_url=resolved_base_url,
            params=params,
            max_tokens=max_tokens,
            prompt_version=prompt_version,
            data_version=data_version,
            replay_store=resolved_store,
            read_replay=bool(read_replay),
            record_replay=True if record_replay is None else record_replay,
            pacer=pacer if pacer is not None else TokenBucketPacer(),
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )

    return ReplayLLMClient(
        replay_store=resolved_store,
        model=resolved_model,
        params=params,
        max_tokens=max_tokens,
        prompt_version=prompt_version,
        data_version=data_version,
        replay_only=replay_only,
        record_replay=False if record_replay is None else record_replay,
        fallback_fn=fallback_fn,
        cache_params=anthropic_cache,
    )


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_DATA_VERSION",
    "DEFAULT_HTTP_TIMEOUT_SECONDS",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MODEL",
    "DEFAULT_PROMPT_VERSION",
    "LOCKED_TEMPERATURE",
    "RETRYABLE_STATUS_CODES",
    "LLMClientError",
    "LLMRateLimitError",
    "OpenAICompatLLMClient",
    "ReplayCacheMissError",
    "ReplayLLMClient",
    "TokenBucketPacer",
    "build_default_llm_client",
    "compute_llm_cache_key",
    "parse_retry_after",
    "resolve_llm_api_key",
    "resolve_llm_provider",
    "scrub_replay_payload",
    "scrub_secrets",
]
