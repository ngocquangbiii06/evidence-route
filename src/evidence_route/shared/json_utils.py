"""Shared JSON serialization, LLM structured output parsing, and replay-miss helpers."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from evidence_route.contracts import LLMResponse

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_REPLAY_MISS_TOKENS: tuple[str, ...] = (
    "replay",
    "cache_miss",
    "cache miss",
    "no snapshot",
    "snapshot",
)


def json_default(obj: Any) -> Any:
    """JSON serializer default for Decimal, Path, and Pydantic BaseModel instances."""
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def is_replay_miss_error(exc: Exception) -> bool:
    """Return True when an exception represents a replay cache miss."""
    if isinstance(exc, (KeyError, LookupError, FileNotFoundError)):
        return True
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return any(token in name or token in message for token in _REPLAY_MISS_TOKENS)


def serialize_llm_raw_output(response: LLMResponse) -> str | None:
    """Capture raw model content and parsed JSON payload for downstream Layer 3 safety checks."""
    parts: list[str] = []
    if isinstance(response.content, str) and response.content.strip():
        parts.append(response.content)
    if response.parsed is not None:
        if isinstance(response.parsed, BaseModel):
            parts.append(json.dumps(response.parsed.model_dump(mode="json"), ensure_ascii=False))
        elif isinstance(response.parsed, (dict, list)):
            parts.append(json.dumps(response.parsed, ensure_ascii=False, default=str))
        else:
            parts.append(str(response.parsed))
    return "\n".join(parts) if parts else None


def _extract_json_candidates(content: str) -> list[str]:
    candidates = [content]
    fence_match = _CODE_FENCE_RE.search(content)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    brace_start = content.find("{")
    brace_end = content.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(content[brace_start : brace_end + 1])
    return candidates


def _validate_dict_model[ModelT: BaseModel](
    payload: Any,
    model_type: type[ModelT],
) -> ModelT | None:
    if not isinstance(payload, dict):
        return None
    try:
        return model_type.model_validate(payload)
    except ValidationError:
        return None


def parse_llm_json_model[ModelT: BaseModel](
    response: LLMResponse,
    model_type: type[ModelT],
) -> ModelT | None:
    """Parse an LLMResponse into a validated Pydantic model from parsed data or JSON text."""
    if response.parsed is not None:
        if isinstance(response.parsed, model_type):
            return response.parsed
        if isinstance(response.parsed, dict):
            return _validate_dict_model(response.parsed, model_type)

    content = (response.content or "").strip()
    if not content:
        return None

    for candidate in _extract_json_candidates(content):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        validated = _validate_dict_model(payload, model_type)
        if validated is not None:
            return validated
    return None
