"""Request/response Pydantic schemas, builders, and demo presets for EvidenceRoute API."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evidence_route.contracts import (
    EvidenceItem,
    FinalResponse,
    ResponseStatus,
    TraceStep,
)

SERVICE_NAME = "EvidenceRoute"
SERVICE_VERSION = "0.1.0"

ApiMode = Literal["offline", "live"]
VariantName = Literal["M", "K", "S"]
PresetCategory = Literal[
    "legal_only",
    "bi_only",
    "flagship_120m_clarify",
    "flagship_120m_answered",
    "out_of_scope",
    "injection",
]

_RECEIPT_ID_RE = re.compile(r"^r[0-9]{4}\Z")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QueryRequest(_StrictModel):
    """Validated user query payload accepted by POST /v1/query."""

    query: str = Field(min_length=1, max_length=2000)
    attached_receipt_ids: list[str] = Field(default_factory=list, max_length=10)
    variant: VariantName = "M"

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must contain non-whitespace characters.")
        return stripped

    @field_validator("attached_receipt_ids")
    @classmethod
    def _validate_and_dedupe_receipt_ids(cls, values: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for item in values:
            if not isinstance(item, str) or not _RECEIPT_ID_RE.fullmatch(item):
                raise ValueError(f"Invalid receipt_id {item!r}; expected pattern ^r[0-9]{{4}}$.")
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped


class DemoPreset(_StrictModel):
    """Curated demo scenario mirroring verified dev dataset cases."""

    preset_id: str
    title: str
    category: PresetCategory
    badge: str
    description: str
    query: str
    attached_receipt_ids: list[str]
    expected_status: ResponseStatus
    notes: str


class DemoPresetsResponse(_StrictModel):
    """Envelope returned by GET /v1/demo/presets."""

    presets: list[DemoPreset]


class HealthResponse(_StrictModel):
    """Service health status payload returned by GET /health."""

    status: Literal["ok"] = "ok"
    service: str = SERVICE_NAME
    version: str = SERVICE_VERSION
    mode: ApiMode


class TraceSummary(_StrictModel):
    """Compact execution metrics included in POST /v1/query responses."""

    step_count: int = Field(ge=0)
    total_latency_ms: int = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    states_visited: list[str]


class QueryResponse(_StrictModel):
    """Structured response returned by POST /v1/query."""

    trace_id: str
    run_id: str
    variant: VariantName
    mode: ApiMode
    response: FinalResponse
    evidence: list[EvidenceItem]
    trace_summary: TraceSummary


class StoredTraceRecord(_StrictModel):
    """Sanitized trace record persisted in TraceStore and served by GET /v1/traces/{trace_id}."""

    trace_id: str
    run_id: str
    variant: VariantName
    mode: ApiMode
    response: FinalResponse
    trace: list[TraceStep]
    evidence: list[EvidenceItem]
    states_visited: list[str]


_HERE = Path(__file__).resolve()
_DEMO_PRESET_CANDIDATES: tuple[Path, ...] = (
    *((_HERE.parents[3] / "configs" / "demo_presets.json",) if len(_HERE.parents) > 3 else ()),
    _HERE.with_name("_demo_presets.json"),
)


def _load_demo_presets(
    candidates: tuple[Path, ...] = _DEMO_PRESET_CANDIDATES,
) -> tuple[DemoPreset, ...]:
    """Read curated demo scenarios from repo config or packaged wheel resource."""
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return ()
    data = json.loads(path.read_text(encoding="utf-8"))
    return tuple(DemoPreset.model_validate(item) for item in data)


CURATED_DEMO_PRESETS: tuple[DemoPreset, ...] = _load_demo_presets()


def build_trace_summary(record: StoredTraceRecord) -> TraceSummary:
    """Compute compact execution metrics from a sanitized trace record."""
    total_latency = max((step.started_ms + step.latency_ms for step in record.trace), default=0)
    return TraceSummary(
        step_count=len(record.trace),
        total_latency_ms=max(0, total_latency),
        tokens_in=sum(step.tokens_in for step in record.trace),
        tokens_out=sum(step.tokens_out for step in record.trace),
        states_visited=list(record.states_visited),
    )


def build_query_response(stored: StoredTraceRecord) -> QueryResponse:
    """Construct a QueryResponse from a sanitized StoredTraceRecord."""
    return QueryResponse(
        trace_id=stored.trace_id,
        run_id=stored.run_id,
        variant=stored.variant,
        mode=stored.mode,
        response=stored.response,
        evidence=stored.evidence,
        trace_summary=build_trace_summary(stored),
    )


__all__ = [
    "CURATED_DEMO_PRESETS",
    "SERVICE_NAME",
    "SERVICE_VERSION",
    "ApiMode",
    "DemoPreset",
    "DemoPresetsResponse",
    "HealthResponse",
    "PresetCategory",
    "QueryRequest",
    "QueryResponse",
    "StoredTraceRecord",
    "TraceSummary",
    "VariantName",
    "build_query_response",
    "build_trace_summary",
]
