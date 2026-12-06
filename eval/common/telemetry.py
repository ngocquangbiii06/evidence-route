"""Shared host-side telemetry, replay isolation, and secret-scrubbing helpers."""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import (
    EvidenceItem,
    FinalResponse,
    LLMClient,
    LLMMessage,
    LLMResponse,
    TraceStep,
)
from evidence_route.orchestrator.llm import scrub_secrets
from evidence_route.orchestrator.replay import ReplayStore

ENV_SECRET_KEYS: tuple[str, ...] = ("LLM_API_KEY", "ANTHROPIC_API_KEY")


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


def collect_env_secrets(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Extract non-empty LLM API key values from ``environ`` in deterministic order."""
    env = environ if environ is not None else os.environ
    found: list[str] = []
    for key in ENV_SECRET_KEYS:
        val = env.get(key, "")
        if isinstance(val, str):
            stripped = val.strip()
            if stripped and stripped not in found:
                found.append(stripped)
    return tuple(found)


def merge_secrets(existing: Sequence[str], extra: Sequence[str]) -> tuple[str, ...]:
    """Combine secret tuples while preserving order and deduplicating values."""
    merged = list(existing)
    for item in extra:
        if item and item not in merged:
            merged.append(item)
    return tuple(merged)


def extract_client_secrets(
    llm_client: Any,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Collect secrets from an LLM client instance and environment mapping."""
    client_secrets: list[str] = []
    api_key = getattr(llm_client, "_api_key", None)
    if isinstance(api_key, str) and api_key.strip():
        client_secrets.append(api_key.strip())
    return merge_secrets(client_secrets, collect_env_secrets(environ))


def scrub_text_secrets(text: str, *, secrets: Sequence[str] = ()) -> str:
    """Scrub secret strings from free-form text using the orchestrator redactor."""
    return scrub_secrets(text, secrets=secrets)


def scrub_trace_steps(
    trace: Sequence[TraceStep],
    *,
    secrets: Sequence[str] = (),
) -> list[TraceStep]:
    """Scrub secret strings from trace step statuses without altering valid structure."""
    scrubbed_steps: list[TraceStep] = []
    for step in trace:
        cleaned_status = scrub_secrets(step.status, secrets=secrets).strip()
        if cleaned_status and cleaned_status != step.status:
            scrubbed_steps.append(step.model_copy(update={"status": cleaned_status}))
        else:
            scrubbed_steps.append(step)
    return scrubbed_steps


def scrub_final_response(
    response: FinalResponse,
    *,
    secrets: Sequence[str] = (),
) -> FinalResponse:
    """Scrub secret strings from FinalResponse fields while keeping contract validity."""
    cleaned_rc = scrub_secrets(response.reason_code, secrets=secrets).strip() or "redacted"
    cleaned_q = response.clarification_question
    if cleaned_q is not None:
        q_scrubbed = scrub_secrets(cleaned_q, secrets=secrets)
        cleaned_q = q_scrubbed if q_scrubbed.strip() else "[REDACTED]"
    cleaned_claims = []
    claims_changed = False
    for claim in response.claims:
        c_text = scrub_secrets(claim.text, secrets=secrets).strip() or "[REDACTED]"
        if c_text != claim.text:
            cleaned_claims.append(claim.model_copy(update={"text": c_text}))
            claims_changed = True
        else:
            cleaned_claims.append(claim)
    cleaned_trace_id = (
        scrub_secrets(response.trace_id, secrets=secrets).strip() or response.trace_id
    )
    if (
        cleaned_rc == response.reason_code
        and cleaned_q == response.clarification_question
        and not claims_changed
        and cleaned_trace_id == response.trace_id
    ):
        return response
    return response.model_copy(
        update={
            "reason_code": cleaned_rc,
            "clarification_question": cleaned_q,
            "claims": cleaned_claims,
            "trace_id": cleaned_trace_id,
        }
    )


def scrub_evidence_items(
    evidence: Sequence[EvidenceItem],
    *,
    secrets: Sequence[str] = (),
) -> list[EvidenceItem]:
    """Scrub secret strings from EvidenceItem quotes, refs, units, and string values."""
    cleaned: list[EvidenceItem] = []
    for ev in evidence:
        updates: dict[str, Any] = {}
        cleaned_ref = scrub_secrets(ev.source_ref, secrets=secrets).strip() or "[REDACTED]"
        if cleaned_ref != ev.source_ref:
            updates["source_ref"] = cleaned_ref
        if ev.quote is not None:
            cleaned_quote = scrub_secrets(ev.quote, secrets=secrets)
            if cleaned_quote != ev.quote:
                updates["quote"] = cleaned_quote
        if isinstance(ev.value, str):
            cleaned_val = scrub_secrets(ev.value, secrets=secrets)
            if cleaned_val != ev.value:
                updates["value"] = cleaned_val
        if ev.unit is not None:
            cleaned_unit = scrub_secrets(ev.unit, secrets=secrets)
            if cleaned_unit != ev.unit:
                updates["unit"] = cleaned_unit
        cleaned.append(ev.model_copy(update=updates) if updates else ev)
    return cleaned


__all__ = [
    "ENV_SECRET_KEYS",
    "CaseIsolatedReplayStore",
    "CountingLLMClient",
    "RunTelemetry",
    "collect_env_secrets",
    "extract_client_secrets",
    "merge_secrets",
    "normalize_cache_hits",
    "normalize_cost_usd",
    "scrub_evidence_items",
    "scrub_final_response",
    "scrub_text_secrets",
    "scrub_trace_steps",
]
