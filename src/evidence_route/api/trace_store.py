"""Bounded sanitized trace store and trace payload scrubbing for EvidenceRoute API."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from evidence_route.api.schemas import StoredTraceRecord
from evidence_route.llm import scrub_secrets

_FORBIDDEN_TRACE_KEYS: frozenset[str] = frozenset((
    "ocr_text authorization api_key apikey x_api_key headers secret_key "
    "access_token refresh_token raw_image image_bytes image_base64 cookie set_cookie "
    "raw_ocr ocr_lines"
).split())  # fmt: skip


def _normalize_key(key: Any) -> str:
    return str(key).strip().lower().replace("-", "_")


def _scrub_string(value: str, *, secrets: Sequence[str] = ()) -> str:
    """Redact OCR notes through the end of the line, preserving surrounding whitespace."""
    text = scrub_secrets(value, secrets=secrets)
    if "ocr" not in text.lower():
        return text
    parts: list[str] = []
    cursor = keep = 0
    words = text.split()
    for i, word in enumerate(words[:-2]):
        cursor = text.index(word, cursor) + len(word)
        if cursor <= keep or word[-3:].upper().replace("İ", "I") != "GHI":
            continue
        marker = words[i + 2]
        if words[i + 1].lower() != "chú" or marker[:3].lower() != "ocr":
            continue
        if marker[3:4].isalnum() or marker[3:4] == "_":
            continue
        parts.extend((text[keep : cursor - 3], "[REDACTED]"))
        end = text.index(marker, cursor + 1) + 3
        keep = text.find("\n", end)
        if keep < 0:
            return "".join(parts)
    return "".join([*parts, text[keep:]])


def collect_runtime_secrets() -> tuple[str, ...]:
    """Collect configured API secret values from the process environment for scrubbing."""
    keys = ("ANTHROPIC_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY")
    return tuple(val for key in keys if (val := os.environ.get(key, "").strip()))


def sanitize_trace_data(obj: Any, *, secrets: Sequence[str] = ()) -> Any:
    """Recursively strip forbidden keys/binary blobs and redact secrets from trace payloads."""
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="python")
    if isinstance(obj, Mapping):
        return {str(k): sanitize_trace_data(v, secrets=secrets)
            for k, v in obj.items() if _normalize_key(k) not in _FORBIDDEN_TRACE_KEYS}  # fmt: skip
    if isinstance(obj, list | tuple):
        return [sanitize_trace_data(item, secrets=secrets) for item in obj]
    if isinstance(obj, str):
        return _scrub_string(obj, secrets=secrets)
    return None if isinstance(obj, bytes | bytearray | memoryview) else obj


def sanitize_trace_record(
    record: StoredTraceRecord, *, secrets: Sequence[str] = ()
) -> StoredTraceRecord:
    raw = record.model_dump(mode="python", exclude={"field_regions"})
    raw["field_regions"] = record.verified_regions()
    cleaned = sanitize_trace_data(raw, secrets=secrets)
    return StoredTraceRecord.model_validate(cleaned)


class TraceStore:
    """Thread-safe bounded OrderedDict trace store with FIFO eviction and mandatory scrubbing."""

    def __init__(self, max_entries: int = 256) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer.")
        self._max_entries = max_entries
        self._entries: OrderedDict[str, StoredTraceRecord] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def put(self, record: StoredTraceRecord, *, secrets: Sequence[str] = ()) -> StoredTraceRecord:
        sanitized = sanitize_trace_record(record, secrets=secrets)
        with self._lock:
            if sanitized.trace_id not in self._entries:
                while len(self._entries) >= self._max_entries:
                    self._entries.popitem(last=False)
            self._entries[sanitized.trace_id] = sanitized
        return sanitized.model_copy(deep=True)

    def upsert_resolved(
        self, record: StoredTraceRecord, *, secrets: Sequence[str] = ()
    ) -> StoredTraceRecord:
        """Update trace record in place if cached, or re-insert via put() if FIFO-evicted."""
        return self.put(record, secrets=secrets)

    def get(self, trace_id: str) -> StoredTraceRecord | None:
        with self._lock:
            record = self._entries.get(trace_id)
        return record.model_copy(deep=True) if record is not None else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


__all__ = ["TraceStore", "collect_runtime_secrets", "sanitize_trace_data", "sanitize_trace_record"]
