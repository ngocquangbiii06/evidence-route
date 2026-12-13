"""Deterministic hash-keyed replay storage and payload sanitization."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import ToolResult
from evidence_route.shared.json_utils import atomic_write_bytes
from evidence_route.shared.json_utils import json_default as _json_default

DEFAULT_REPLAY_DIR = Path(__file__).resolve().parents[3] / "data" / "replay"

STRIPPED_REPLAY_FIELDS: frozenset[str] = frozenset(
    {
        "ocr_text",
        "raw_ocr",
        "image_bytes",
        "raw_image",
        "image_base64",
        "authorization",
        "api_key",
        "x-api-key",
        "x_api_key",
        "headers",
    }
)

VOLATILE_KEY_FIELDS: frozenset[str] = frozenset(
    {
        "run_id",
        "trace_id",
        "request_id",
        "started_ms",
        "latency_ms",
    }
)

_REPLAY_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}\Z")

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

_BEARER_RE = re.compile(r"\bBearer\s+[a-z0-9._~+/=-]{4,}", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}\b")
_HEADER_SECRET_RE = re.compile(
    r"""(["']?\b(?:authorization|x-api-key|x_api_key|api[-_]key)\b["']?\s*[:=]\s*)"""
    r"""(?:"[^"]*"|'[^']*'|\[[^\]\r\n]*\]|(?:Bearer\s+)?[^\s,;}\]]+)""",
    re.IGNORECASE,
)
_HEADERS_BLOCK_RE = re.compile(
    r"""(["']?\bheaders\b["']?\s*[:=]\s*)"""
    r"""(?:\{[^}]*\}|\[[^\]]*\]|"[^"]*"|'[^']*'|[^\s,;}\]]+)""",
    re.IGNORECASE,
)
_OCR_TEXT_RE = re.compile(
    r"""(["']?\bocr_text\b["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|\[[^\]\r\n]*\]|[^\s,}\]]+)""",
    re.IGNORECASE,
)


def _normalize_field_name(key: Any) -> str:
    return str(key).strip().lower()


def _matches_field_set(key: Any, fields: frozenset[str]) -> bool:
    normalized = _normalize_field_name(key)
    return normalized in fields or (normalized.replace("_", "-") in fields)


def _is_stripped_field(key: Any) -> bool:
    return _matches_field_set(key, STRIPPED_REPLAY_FIELDS)


def _is_sensitive_field(key: Any) -> bool:
    return _matches_field_set(key, _ALL_STRIPPED_FIELDS)


def _is_volatile_or_stripped_field(key: Any) -> bool:
    normalized = _normalize_field_name(key)
    return normalized in VOLATILE_KEY_FIELDS or _is_stripped_field(key)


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
                name = str(key)
                if (
                    _is_sensitive_field(name.replace("-", "_"))
                    or scrub_secrets(name, secrets=secrets) != name
                ):
                    continue
                cleaned[name] = _walk(value)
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


def sanitize_replay_payload(obj: Any) -> Any:
    """Recursively remove sensitive and untrusted fields before persisting replay JSON."""
    if isinstance(obj, BaseModel):
        return sanitize_replay_payload(obj.model_dump(mode="json"))
    if isinstance(obj, Mapping):
        sanitized: dict[str, Any] = {}
        for key, value in obj.items():
            if _is_stripped_field(key):
                continue
            sanitized[str(key)] = sanitize_replay_payload(value)
        return sanitized
    if isinstance(obj, list):
        return [sanitize_replay_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(sanitize_replay_payload(item) for item in obj)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return None
    return obj


def _canonicalize_for_key(obj: Any) -> Any:
    """Normalize a payload into a deterministic JSON-compatible structure for hashing."""
    if isinstance(obj, BaseModel):
        return _canonicalize_for_key(obj.model_dump(mode="json"))
    if isinstance(obj, Mapping):
        return {
            str(key): _canonicalize_for_key(value)
            for key, value in obj.items()
            if not _is_volatile_or_stripped_field(key)
        }
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_key(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        normalized_items = [_canonicalize_for_key(item) for item in obj]
        return sorted(
            normalized_items,
            key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
        )
    if isinstance(obj, (Decimal, Path)):
        return str(obj) if isinstance(obj, Decimal) else obj.as_posix()
    return None if isinstance(obj, (bytes, bytearray, memoryview)) else obj


def _write_replay_json(path: Path, payload: Any) -> Path:
    body = json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2, default=_json_default)
    atomic_write_bytes(path, (body + "\n").encode("utf-8"))
    return path


def compute_replay_key(
    kind: str,
    name: str,
    payload: dict[str, Any],
    *,
    version: str = "v1",
) -> str:
    """Compute a deterministic SHA-256 key over canonical JSON without volatile metadata."""
    if not kind.strip():
        raise ValueError("kind must be a non-empty string.")
    if not name.strip():
        raise ValueError("name must be a non-empty string.")
    if not version.strip():
        raise ValueError("version must be a non-empty string.")

    canonical_input = {
        "kind": kind,
        "name": name,
        "payload": _canonicalize_for_key(payload),
        "version": version,
    }
    encoded = json.dumps(
        canonical_input,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def rebind_tool_result_run_id(result: ToolResult, run_id: str) -> ToolResult:
    """Return a copy of ToolResult with every EvidenceItem bound to the active run_id."""
    if not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")
    rebound_evidence = [item.model_copy(update={"run_id": run_id}) for item in result.evidence]
    return result.model_copy(update={"evidence": rebound_evidence})


class ReplayStore:
    """File-backed replay store for sanitized tool results and LLM responses."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else DEFAULT_REPLAY_DIR
        self.tools_dir = self.base_dir / "tools"
        self.llm_dir = self.base_dir / "llm"

    @staticmethod
    def _validate_key(key: str) -> str:
        if not isinstance(key, str) or not _REPLAY_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid replay key {key!r}.")
        return key

    def _tool_path(self, key: str) -> Path:
        return self.tools_dir / f"{self._validate_key(key)}.json"

    def _llm_path(self, key: str) -> Path:
        return self.llm_dir / f"{self._validate_key(key)}.json"

    def get_tool(self, key: str, *, run_id: str) -> ToolResult | None:
        """Load a cached ToolResult and rebind all EvidenceItem.run_id to run_id."""
        if not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
        path = self._tool_path(key)
        if not path.is_file():
            return None
        raw_text = path.read_text(encoding="utf-8")
        result = ToolResult.model_validate_json(raw_text)
        return rebind_tool_result_run_id(result, run_id)

    def put_tool(self, key: str, result: ToolResult) -> Path:
        """Sanitize and persist a ToolResult snapshot under tools/<key>.json."""
        path = self._tool_path(key)
        sanitized = scrub_replay_payload(result)
        return _write_replay_json(path, sanitized)

    def get_llm(self, key: str) -> dict[str, Any] | None:
        """Load a cached LLM payload dictionary if present."""
        path = self._llm_path(key)
        if not path.is_file():
            return None
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected JSON object in replay file {path}.")
        return loaded

    def put_llm(self, key: str, payload: dict[str, Any]) -> Path:
        """Sanitize and persist an LLM response payload under llm/<key>.json."""
        path = self._llm_path(key)
        sanitized = scrub_replay_payload(payload)
        if not isinstance(sanitized, dict):
            raise ValueError("LLM replay payload must serialize to a JSON object.")
        return _write_replay_json(path, sanitized)
