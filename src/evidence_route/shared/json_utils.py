"""Shared JSON serialization, LLM structured output parsing, and replay-miss helpers."""

from __future__ import annotations

import contextlib
import decimal
import json
import os
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from evidence_route.contracts import LLMResponse

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class ReplayCacheMissError(RuntimeError):
    """Raised when replay-only mode encounters an uncached LLM request."""


def is_replay_miss_error(exc: BaseException) -> bool:
    return isinstance(exc, ReplayCacheMissError)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Replace a file only after syncing and closing its temporary sibling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def exact_decimal_context(prec: int = 38) -> Iterator[decimal.Context]:
    """Isolate decimal arithmetic while preserving higher caller precision."""
    eff_prec = max(prec, decimal.getcontext().prec)
    with decimal.localcontext(decimal.Context(prec=eff_prec)) as ctx:
        yield ctx


def json_default(obj: Any) -> Any:
    """JSON serializer default for Decimal, Path, and Pydantic BaseModel instances."""
    if isinstance(obj, decimal.Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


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
