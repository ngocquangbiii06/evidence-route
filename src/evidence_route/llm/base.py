"""Shared LLM constants, exceptions, normalization, cache keys, pacing, and replay base."""

from __future__ import annotations

import copy
import json
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC
from email.utils import parsedate_to_datetime
from functools import lru_cache
from typing import Any

import anyio
from pydantic import BaseModel, ValidationError

from evidence_route.contracts import LLMMessage, LLMResponse
from evidence_route.llm.replay import (
    ReplayStore,
    _is_sensitive_field,
    compute_replay_key,
    sanitize_replay_payload,
)
from evidence_route.llm.replay import (
    scrub_replay_payload as scrub_replay_payload,
)
from evidence_route.llm.replay import (
    scrub_secrets as scrub_secrets,
)
from evidence_route.shared.json_utils import ReplayCacheMissError as ReplayCacheMissError
from evidence_route.shared.json_utils import json_default

_json_default = json_default

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_PROMPT_VERSION = "v3"
DEFAULT_DATA_VERSION = "v2"
DEFAULT_MAX_RETRIES = 3
DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
LOCKED_TEMPERATURE = 0.0

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 503})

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


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


def _require_positive_finite(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number.")
    return float(value)


@lru_cache(maxsize=16)
def _model_schema(model: type[BaseModel]) -> dict[str, Any]:
    return model.model_json_schema()


def _normalize_schema(
    schema: type[BaseModel] | Mapping[str, Any] | None,
) -> tuple[str, dict[str, Any]] | None:
    if schema is None:
        return None
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        raw_name = schema.__name__
        schema_dict = copy.deepcopy(_model_schema(schema))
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
    clean_model = _require_non_empty_str(model, "model")
    clean_prompt_version = _require_non_empty_str(prompt_version, "prompt_version")
    clean_data_version = _require_non_empty_str(data_version, "data_version")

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
        "model": clean_model,
        "params": dict(params),
        "prompt_version": clean_prompt_version,
        "tool_schema": {
            "tools": normalized_tools,
            "schema_json": canonical_schema_json,
        },
        "messages": _normalize_messages(messages),
        "data_version": clean_data_version,
    }
    return compute_replay_key(
        "llm",
        clean_model,
        payload,
        version=f"{clean_prompt_version}:{clean_data_version}",
    )


def _parse_numeric_delay(value: int | float) -> float | None:
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        return None
    return numeric


def _parse_str_retry_after(raw: str, *, now: float | None) -> float | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return _parse_numeric_delay(float(stripped))
    except ValueError:
        pass
    try:
        parsed_dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed_dt is None:
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=UTC)
    current_epoch = time.time() if now is None else float(now)
    return max(0.0, parsed_dt.timestamp() - current_epoch)


def parse_retry_after(
    value: str | int | float | None,
    *,
    now: float | None = None,
    max_delay_seconds: float | None = None,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header (numeric seconds or HTTP-date) into delay seconds."""
    delay: float | None = None
    if not isinstance(value, bool):
        if isinstance(value, (int, float)):
            delay = _parse_numeric_delay(value)
        elif isinstance(value, str):
            delay = _parse_str_retry_after(value, now=now)
    if delay is None:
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
        self.requests_per_second = _require_positive_finite(
            requests_per_second, "requests_per_second"
        )
        self.capacity = (
            max(1.0, self.requests_per_second)
            if capacity is None
            else _require_positive_finite(capacity, "capacity")
        )
        self.clock: ClockFn = clock if clock is not None else time.monotonic
        self.sleep: SleepFn = sleep if sleep is not None else anyio.sleep
        self._tokens = self.capacity
        self._last_refill = float(self.clock())
        self._lock = anyio.Lock()

    async def acquire(self, tokens: float = 1.0) -> float:
        """Consume ``tokens`` from the bucket, sleeping until available. Returns wait seconds."""
        requested = _require_positive_finite(tokens, "tokens")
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


class _ReplayCachedLLMClient:
    """Shared cache-key, replay read/write, and timing orchestration for LLM clients."""

    model: str
    params: dict[str, Any]
    prompt_version: str
    data_version: str
    replay_store: ReplayStore | None
    read_replay: bool
    record_replay: bool
    _clock: ClockFn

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

    def _elapsed_ms(self, started: float) -> int:
        return max(0, int((float(self._clock()) - started) * 1000))

    def _on_replay_hit(self, response: LLMResponse, cached: dict[str, Any]) -> None:
        return None

    def _record_replay_payload(
        self,
        cache_key: str,
        payload: Mapping[str, Any],
        *,
        secrets: Sequence[str] = (),
    ) -> None:
        if self.replay_store is None or not self.record_replay:
            return
        scrubbed = scrub_replay_payload(payload, secrets=secrets)
        if isinstance(scrubbed, dict):
            self.replay_store.put_llm(cache_key, scrubbed)

    async def _complete_uncached(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
        *,
        cache_key: str,
    ) -> LLMResponse:
        raise NotImplementedError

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
                cached_response = _deserialize_llm_response(cached)
                self._on_replay_hit(cached_response, cached)
                return cached_response
        return await self._complete_uncached(messages, tools, schema, cache_key=cache_key)
