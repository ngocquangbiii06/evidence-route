"""Shared LLM constants, exceptions, normalization, cache keys, pacing, and replay base."""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import LLMMessage, LLMResponse
from evidence_route.llm.replay import (
    _is_sensitive_field,
)
from evidence_route.llm.replay import (
    scrub_replay_payload as scrub_replay_payload,
)
from evidence_route.llm.replay import (
    scrub_secrets as scrub_secrets,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_PROMPT_VERSION = "v2"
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


class ReplayCacheMissError(RuntimeError):
    """Raised when replay-only mode encounters an uncached LLM request."""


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
