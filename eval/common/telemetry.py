"""Shared host-side telemetry, replay isolation, and secret-scrubbing helpers."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import (
    LLMClient,
    LLMMessage,
    LLMResponse,
)
from evidence_route.orchestrator.replay import ReplayStore


def normalize_cache_hits(raw_hits: Any) -> int:
    """Return a validated non-negative integer cache-hit count."""
    if isinstance(raw_hits, int) and not isinstance(raw_hits, bool) and raw_hits >= 0:
        return raw_hits
    return 0


def normalize_cost_usd(raw_cost: Any) -> float:
    """Return a validated finite non-negative USD cost float."""
    if isinstance(raw_cost, (int, float, Decimal)) and not isinstance(raw_cost, bool):
        cost_val = float(raw_cost)
        if math.isfinite(cost_val) and cost_val >= 0.0:
            return cost_val
    return 0.0


class CaseIsolatedReplayStore(ReplayStore):
    """ReplayStore scoping LLM cache keys by (active_case_id, call_seq) via SHA-256."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        super().__init__(base_dir=base_dir)
        self._active_case_id: str | None = None
        self._call_seq: int = 0
        self._pending_get_key: str | None = None

    def set_active_case(self, case_id: str) -> None:
        self._active_case_id = case_id
        self._call_seq = 0
        self._pending_get_key = None

    def _scoped_key(self, key: str, seq: int) -> str:
        if not self._active_case_id:
            return key
        raw = f"{self._active_case_id}\0{seq}\0{key}".encode()
        return hashlib.sha256(raw).hexdigest()

    def get_llm(self, key: str) -> dict[str, Any] | None:
        self._call_seq += 1
        self._pending_get_key = key
        result = super().get_llm(self._scoped_key(key, self._call_seq))
        if result is not None:
            self._pending_get_key = None
        return result

    def put_llm(self, key: str, payload: dict[str, Any]) -> Path:
        if self._pending_get_key != key:
            self._call_seq += 1
        self._pending_get_key = None
        return super().put_llm(self._scoped_key(key, self._call_seq), payload)


@dataclass
class RunTelemetry:
    """Per-run LLM call, cache-hit, and USD cost counters."""

    calls: int = 0
    cache_hits: int = 0
    cost_usd: float = 0.0


class CountingLLMClient:
    """Shared LLMClient wrapper recording per-run cache hits and exact reported USD cost."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.total_calls = 0
        self.total_cache_hits = 0
        self.total_cost_usd = 0.0
        self._active_run: RunTelemetry | None = None

    @contextmanager
    def capture(self) -> Iterator[RunTelemetry]:
        if self._active_run is not None:
            raise RuntimeError("Concurrent telemetry capture on _CountingLLMClient is unsupported.")
        telemetry = RunTelemetry()
        self._active_run = telemetry
        try:
            yield telemetry
        finally:
            self._active_run = None

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> LLMResponse:
        response = await self.inner.complete(messages, tools=tools, schema=schema)
        is_cached = bool(getattr(response, "cache_hit", getattr(response, "cached", False)))
        call_cost = normalize_cost_usd(response.usage.cost_usd)

        self.total_calls += 1
        if is_cached:
            self.total_cache_hits += 1
        self.total_cost_usd = math.fsum((self.total_cost_usd, call_cost))

        if self._active_run is not None:
            self._active_run.calls += 1
            if is_cached:
                self._active_run.cache_hits += 1
            self._active_run.cost_usd = math.fsum((self._active_run.cost_usd, call_cost))

        return response


__all__ = [
    "CaseIsolatedReplayStore",
    "CountingLLMClient",
    "RunTelemetry",
    "normalize_cache_hits",
    "normalize_cost_usd",
]
