"""Bounded sanitized trace store and trace payload scrubbing for EvidenceRoute API."""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from evidence_route.api.schemas import StoredTraceRecord
from evidence_route.llm import scrub_secrets

_OCR_NOTE_RE = re.compile(r"(?i)ghi\s+chú\s+ocr\b[^\n]*")
_FORBIDDEN_TRACE_KEYS: frozenset[str] = frozenset((
    "ocr_text authorization api_key apikey x_api_key headers secret_key "
    "access_token refresh_token raw_image image_bytes image_base64 cookie set_cookie"
).split())  # fmt: skip


def _normalize_key(key: Any) -> str:
    return str(key).strip().lower().replace("-", "_")


def _scrub_string(value: str, *, secrets: Sequence[str] = ()) -> str:
    return _OCR_NOTE_RE.sub("[REDACTED]", scrub_secrets(value, secrets=secrets))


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
    cleaned = sanitize_trace_data(record.model_dump(mode="python"), secrets=secrets)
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
        return sanitized

    def upsert_resolved(
        self, record: StoredTraceRecord, *, secrets: Sequence[str] = ()
    ) -> StoredTraceRecord:
        """Update trace record in place if cached, or re-insert via put() if FIFO-evicted."""
        return self.put(record, secrets=secrets)

    def get(self, trace_id: str) -> StoredTraceRecord | None:
        with self._lock:
            return self._entries.get(trace_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


__all__ = ["TraceStore", "collect_runtime_secrets", "sanitize_trace_data", "sanitize_trace_record"]
