"""Deterministic hash-keyed replay storage and payload sanitization."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import ToolResult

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


def _normalize_field_name(key: Any) -> str:
    return str(key).strip().lower()


def _is_stripped_field(key: Any) -> bool:
    normalized = _normalize_field_name(key)
    return normalized in STRIPPED_REPLAY_FIELDS or (
        normalized.replace("_", "-") in STRIPPED_REPLAY_FIELDS
    )


def _is_volatile_or_stripped_field(key: Any) -> bool:
    normalized = _normalize_field_name(key)
    return normalized in VOLATILE_KEY_FIELDS or _is_stripped_field(key)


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
        cleaned: dict[str, Any] = {}
        for key, value in obj.items():
            if _is_volatile_or_stripped_field(key):
                continue
            cleaned[str(key)] = _canonicalize_for_key(value)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_key(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        normalized_items = [_canonicalize_for_key(item) for item in obj]
        return sorted(
            normalized_items,
            key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
        )
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return None
    return obj


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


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
        path.parent.mkdir(parents=True, exist_ok=True)
        sanitized = sanitize_replay_payload(result.model_dump(mode="json"))
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                sanitized,
                handle,
                sort_keys=True,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            )
            handle.write("\n")
        return path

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
        path.parent.mkdir(parents=True, exist_ok=True)
        sanitized = sanitize_replay_payload(payload)
        if not isinstance(sanitized, dict):
            raise ValueError("LLM replay payload must serialize to a JSON object.")
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                sanitized,
                handle,
                sort_keys=True,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            )
            handle.write("\n")
        return path
