"""Request/response Pydantic schemas, builders, and demo presets for EvidenceRoute API."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from evidence_route import __version__
from evidence_route import approval as _ap
from evidence_route import contracts as _c
from evidence_route.receipt import RECEIPT_ID_RE as _RECEIPT_ID_RE
from evidence_route.receipt import ReceiptFieldRegion
from evidence_route.reconciliation import contracts as _rc
from evidence_route.shared.json_utils import exact_decimal_context

SERVICE_NAME = "EvidenceRoute"
SERVICE_VERSION = __version__

ApiMode = Literal["offline", "live"]
VariantName = Literal["M", "K", "S"]
PresetCategory = Literal["legal_only", "bi_only", "flagship_120m_clarify",
    "flagship_120m_answered", "out_of_scope", "injection"]  # fmt: skip


def _to_decimal(raw: object) -> Decimal:
    if isinstance(raw, Decimal):
        return raw
    if isinstance(raw, int) and not isinstance(raw, bool) and raw.bit_length() <= 64:
        return Decimal(raw)
    if isinstance(raw, str) and 0 < len(s := raw.strip()) <= 64:
        try:
            return Decimal(s)
        except InvalidOperation:
            pass
    raise ValueError("Invalid decimal amount.")


def _parse_bounded_vnd(raw: object) -> Decimal:
    with exact_decimal_context(38):
        val = _to_decimal(raw)
        exp = val.as_tuple().exponent
        if isinstance(exp, int) and exp >= -4 and val.copy_abs() <= Decimal("1e18"):
            return val
    raise ValueError("Amount must be finite with magnitude <= 1e18 and <= 4 decimal places.")


def _validate_api_iso_date(raw: str) -> str:
    if len(raw) != 10 or raw[4] != "-" or raw[7] != "-":
        raise ValueError("booking_date must use YYYY-MM-DD format.")
    try:
        return date.fromisoformat(raw).isoformat()
    except ValueError:
        raise ValueError("booking_date must be a valid YYYY-MM-DD date.") from None


BoundedVndDecimal = Annotated[Decimal, BeforeValidator(_parse_bounded_vnd)]
ApiIsoDateStr = Annotated[str, AfterValidator(_validate_api_iso_date)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QueryRequest(_StrictModel):
    query: str = Field(min_length=1, max_length=2000)
    attached_receipt_ids: list[str] = Field(default_factory=list, max_length=10)
    variant: VariantName = "M"

    @field_validator("query")
    @classmethod
    def _validate_non_blank_query(cls, value: str) -> str:
        if not (stripped := value.strip()):
            raise ValueError("query must contain non-whitespace characters.")
        return stripped

    @field_validator("attached_receipt_ids")
    @classmethod
    def _validate_and_dedupe_receipt_ids(cls, values: list[str]) -> list[str]:
        for item in values:
            if not isinstance(item, str) or not _RECEIPT_ID_RE.fullmatch(item):
                raise ValueError("Invalid receipt_id; expected pattern ^r[0-9]{4}$.")
        return list(dict.fromkeys(values))


class DemoPreset(_StrictModel):
    preset_id: str
    title: str
    category: PresetCategory
    badge: str
    description: str
    query: str
    attached_receipt_ids: list[str]
    expected_status: _c.ResponseStatus
    notes: str


class DemoPresetsResponse(_StrictModel):
    presets: list[DemoPreset]


class HealthResponse(_StrictModel):
    status: Literal["ok"] = "ok"
    service: str = SERVICE_NAME
    version: str = SERVICE_VERSION
    mode: ApiMode


class TraceSummary(_StrictModel):
    step_count: int = Field(ge=0)
    total_latency_ms: int = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    states_visited: list[str]


class EvidenceRegionResponse(ReceiptFieldRegion):
    """Frozen API view sharing the receipt contract's geometry and evidence binding."""


def verified_field_regions(
    run_id: str,
    response: _c.FinalResponse,
    evidence: Sequence[_c.EvidenceItem],
    regions: Mapping[str, object],
) -> dict[str, EvidenceRegionResponse]:
    if response.status != "answered" or not regions:
        return {}
    verified = {e.evidence_id for e in evidence if e.run_id == run_id and e.value is not None}
    result: dict[str, EvidenceRegionResponse] = {}
    for eid, raw in regions.items():
        if eid not in verified:
            continue
        try:
            region = EvidenceRegionResponse.model_validate(raw)
        except ValidationError:
            continue
        if region.evidence_id == eid:
            result[eid] = region
    return result


class QueryResponse(_StrictModel):
    trace_id: str
    run_id: str
    variant: VariantName
    mode: ApiMode
    response: _c.FinalResponse
    evidence: list[_c.EvidenceItem]
    trace_summary: TraceSummary
    field_regions: dict[str, EvidenceRegionResponse] = Field(default_factory=dict)


class StoredTraceRecord(_StrictModel):
    trace_id: str
    run_id: str
    variant: VariantName
    mode: ApiMode
    response: _c.FinalResponse
    trace: list[_c.TraceStep]
    evidence: list[_c.EvidenceItem]
    field_regions: dict[str, EvidenceRegionResponse] = Field(default_factory=dict)
    states_visited: list[str]

    def verified_regions(self) -> dict[str, EvidenceRegionResponse]:
        return verified_field_regions(self.run_id, self.response, self.evidence, self.field_regions)


class ApprovalSummaryResponse(_StrictModel):
    approval_id: str
    trace_id: str
    run_id: str
    status: _ap.ApprovalStatus
    risk_level: _ap.RiskLevel
    risk_reasons: list[_ap.RiskReasonCode]
    approvable: bool
    sanitized_query: str
    attached_receipt_ids: list[str]
    created_at_utc: str
    decided_at_utc: str | None = None
    reviewer_id: str | None = None


class ApprovalDetailResponse(ApprovalSummaryResponse):
    evidence_ids: list[str]
    sanitized_candidate_claims: list[_c.Claim]
    reviewer_note: str = ""


class ApprovalListResponse(_StrictModel):
    items: list[ApprovalSummaryResponse]


class ApprovalDecisionRequest(_StrictModel):
    decision: _ap.ApprovalDecisionKind
    reviewer_id: _c.NonEmptyStr = Field(max_length=128)
    note: str = Field(default="", max_length=2000)

    @field_validator("decision", mode="before")
    @classmethod
    def _norm_dec(cls, v: object) -> object:
        return "approved" if v == "approve" else ("rejected" if v == "reject" else v)


class ApprovalDecisionResponse(_StrictModel):
    approval: ApprovalDetailResponse
    resolved_response: _c.FinalResponse
    resolved_evidence: list[_c.EvidenceItem] = Field(default_factory=list)


class AuditVerifyResponse(_StrictModel):
    valid: bool
    entry_count: int = Field(ge=0)
    head_hash: str
    failed_line: int | None = None
    failed_seq: int | None = None
    error_code: str | None = None


class ReconcileLedgerRowInput(_StrictModel):
    entry_id: _c.NonEmptyStr
    booking_date: ApiIsoDateStr
    amount_vnd: BoundedVndDecimal
    channel: _c.NonEmptyStr
    reference_receipt_id: str | None = None

    @field_validator("reference_receipt_id")
    @classmethod
    def _strip_ref(cls, v: str | None) -> str | None:
        return (v.strip() or None) if v is not None else None


class ReconcileRequest(_StrictModel):
    receipt_id: str
    ledger_entries: list[ReconcileLedgerRowInput] = Field(default_factory=list, max_length=200)
    tolerance_vnd: BoundedVndDecimal = Field(default=Decimal("0"), ge=Decimal("0"))
    max_date_window_days: int = Field(default=3, ge=0, le=365)

    @field_validator("receipt_id")
    @classmethod
    def _val_rid(cls, v: str) -> str:
        if not isinstance(v, str) or not _RECEIPT_ID_RE.fullmatch(v):
            raise ValueError("Invalid receipt_id; expected pattern ^r[0-9]{4}$.")
        return v

    @field_validator("max_date_window_days", mode="before")
    @classmethod
    def _reject_bool_window(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("max_date_window_days must be an integer, not a boolean.")
        return v


class ReconcileResponse(_StrictModel):
    trace_id: str
    run_id: str
    receipt_id: str
    reconciliation_status: _rc.ReconciliationStatus
    matched_entry_id: str | None = None
    receipt_total_vnd: Decimal | None = None
    ledger_amount_vnd: Decimal | None = None
    delta_vnd: Decimal | None = None
    response: _c.FinalResponse
    evidence: list[_c.EvidenceItem]


_HERE = Path(__file__).resolve()
_DEMO_PRESET_CANDIDATES: tuple[Path, ...] = (
    *((_HERE.parents[3] / "configs" / "demo_presets.json",) if len(_HERE.parents) > 3 else ()),
    _HERE.with_name("_demo_presets.json"),
)


def _load_demo_presets(
    candidates: tuple[Path, ...] = _DEMO_PRESET_CANDIDATES,
) -> tuple[DemoPreset, ...]:
    if (path := next((p for p in candidates if p.is_file()), None)) is None:
        return ()
    return tuple(DemoPreset.model_validate(x) for x in json.loads(path.read_text("utf-8")))


CURATED_DEMO_PRESETS: tuple[DemoPreset, ...] = _load_demo_presets()


def build_trace_summary(record: StoredTraceRecord) -> TraceSummary:
    lat = max((s.started_ms + s.latency_ms for s in record.trace), default=0)
    return TraceSummary(step_count=len(record.trace), total_latency_ms=max(0, lat),
        tokens_in=sum(s.tokens_in for s in record.trace),
        tokens_out=sum(s.tokens_out for s in record.trace),
        states_visited=list(record.states_visited))  # fmt: skip


def build_query_response(stored: StoredTraceRecord) -> QueryResponse:
    return QueryResponse(trace_id=stored.trace_id, run_id=stored.run_id, variant=stored.variant,
        mode=stored.mode, response=stored.response, evidence=stored.evidence,
        field_regions=stored.verified_regions(),
        trace_summary=build_trace_summary(stored))  # fmt: skip


def build_approval_summary(r: _ap.ApprovalRequestRecord) -> ApprovalSummaryResponse:
    return ApprovalSummaryResponse(approval_id=r.approval_id, trace_id=r.trace_id, run_id=r.run_id,
        status=r.status, risk_level=r.risk_level, risk_reasons=list(r.risk_reasons),
        approvable=r.release_bundle.approvable, sanitized_query=r.sanitized_query,
        attached_receipt_ids=list(r.attached_receipt_ids), created_at_utc=r.created_at_utc,
        decided_at_utc=r.decided_at_utc, reviewer_id=r.reviewer_id)  # fmt: skip


def build_approval_detail(r: _ap.ApprovalRequestRecord) -> ApprovalDetailResponse:
    b = r.release_bundle
    evs = r.resolved_evidence if r.status != "pending" else (
        b.release_evidence if b.approvable else ())  # fmt: skip
    claims = list(b.release_response.claims) if b.approvable and b.release_response else []
    return ApprovalDetailResponse(**build_approval_summary(r).model_dump(),
        evidence_ids=[e.evidence_id for e in evs], sanitized_candidate_claims=claims,
        reviewer_note=r.reviewer_note_sanitized)  # fmt: skip


__all__ = [
    "CURATED_DEMO_PRESETS", "SERVICE_NAME", "SERVICE_VERSION", "ApiMode",
    "ApprovalDecisionRequest", "ApprovalDecisionResponse", "ApprovalDetailResponse",
    "ApprovalListResponse", "ApprovalSummaryResponse", "AuditVerifyResponse", "DemoPreset",
    "DemoPresetsResponse", "EvidenceRegionResponse", "HealthResponse", "PresetCategory",
    "QueryRequest", "QueryResponse", "verified_field_regions",
    "ReconcileLedgerRowInput", "ReconcileRequest", "ReconcileResponse", "StoredTraceRecord",
    "TraceSummary", "VariantName", "build_approval_detail", "build_approval_summary",
    "build_query_response", "build_trace_summary",
]  # fmt: skip
