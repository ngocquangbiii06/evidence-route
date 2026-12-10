"""Risk-based human approval contracts, GovernanceContext, and GovernanceHook protocol."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, model_validator

from evidence_route import contracts as _c
from evidence_route.audit.models import AuditToolCall
from evidence_route.reconciliation.contracts import FiniteDecimal

RiskReasonCode = Literal[
    "untrusted_metadata_directive", "source_taint_detected", "low_confidence_review",
    "high_amount_threshold", "reconciliation_mismatch",
]  # fmt: skip
RiskLevel = Literal["low", "medium", "high", "critical"]
ApprovalStatus = Literal["pending", "approved", "rejected"]
ApprovalDecisionKind = Literal["approved", "rejected"]
HARD_ABSTAIN_REASONS: frozenset[str] = frozenset({
    "prompt_leak_blocked", "guard_direct_override", "out_of_scope",
    "unattached_receipt_requested", "max_steps_exceeded", "cannot_certify_review_receipt",
})  # fmt: skip
ReverifyCleanFn = Callable[
    [Sequence[_c.ToolResult]], tuple[_c.FinalResponse, list[_c.EvidenceItem]]
]


def is_hard_abstain_reason(reason_code: str) -> bool:
    """Return True iff ``reason_code`` must stay abstained and never escalate to approval."""
    return (
        reason_code == "prompt_leak_blocked" or reason_code == "guard_direct_override"
        or reason_code == "out_of_scope" or reason_code == "unattached_receipt_requested"
        or reason_code == "max_steps_exceeded" or reason_code == "cannot_certify_review_receipt"
    )  # fmt: skip


class ApprovalPolicy(_c.ContractModel):
    enabled: bool = True
    amount_threshold_vnd: FiniteDecimal = Field(default=Decimal("100000000"), ge=Decimal("0"))
    flag_review_status: bool = True
    flag_source_taint: bool = True
    flag_metadata_directives: bool = True
    flag_reconciliation_mismatch: bool = True

    @classmethod
    def disabled(cls) -> ApprovalPolicy:
        return cls(enabled=False)

    @classmethod
    def standard(cls) -> ApprovalPolicy:
        return cls(enabled=True)


class SanitizedReleaseBundle(_c.ContractModel):
    approvable: bool
    release_response: _c.FinalResponse | None = None
    release_evidence: tuple[_c.EvidenceItem, ...] = ()

    @model_validator(mode="after")
    def _validate_bundle(self) -> SanitizedReleaseBundle:
        resp = self.release_response
        if self.approvable and (resp is None or resp.status != "answered" or not resp.claims):
            raise ValueError("approvable=True requires an answered release_response.")
        if not self.approvable and (resp is not None or self.release_evidence):
            raise ValueError("approvable=False forbids release_response and release_evidence.")
        return self


class ApprovalRequestRecord(_c.ContractModel):
    approval_id: _c.NonEmptyStr
    trace_id: _c.NonEmptyStr
    run_id: _c.NonEmptyStr
    created_at_utc: _c.NonEmptyStr
    status: ApprovalStatus = "pending"
    risk_level: RiskLevel
    risk_reasons: tuple[RiskReasonCode, ...] = Field(min_length=1)
    sanitized_query: str
    attached_receipt_ids: tuple[str, ...] = ()
    flagged_fields: tuple[str, ...] = ()
    original_status: _c.ResponseStatus
    original_reason_code: _c.NonEmptyStr
    release_bundle: SanitizedReleaseBundle
    decided_at_utc: str | None = None
    decision: ApprovalDecisionKind | None = None
    reviewer_id: str | None = None
    reviewer_note_sanitized: str = ""
    resolved_response: _c.FinalResponse | None = None
    resolved_evidence: tuple[_c.EvidenceItem, ...] = ()

    @model_validator(mode="after")
    def _validate_lifecycle(self) -> ApprovalRequestRecord:
        if self.status == "pending":
            if any(v is not None for v in (self.decision, self.decided_at_utc, self.reviewer_id)):
                raise ValueError("status='pending' forbids decision/decided_at_utc/reviewer_id.")
            return self
        if self.decision != self.status or not all(
            v and v.strip() for v in (self.reviewer_id, self.decided_at_utc)
        ):
            raise ValueError(f"status={self.status!r} requires decision, reviewer_id, decided_at.")
        if self.status == "approved" and not self.release_bundle.approvable:
            raise ValueError("Cannot approve a non-approvable release_bundle.")
        return self


@dataclass(frozen=True)
class GovernanceContext:
    run_id: str
    trace_id: str
    query: str
    sanitized_query: str
    attached_receipt_ids: tuple[str, ...]
    guard_verdict: _c.GuardVerdict
    final_response: _c.FinalResponse
    verified_evidence: tuple[_c.EvidenceItem, ...]
    tool_results: tuple[_c.ToolResult, ...]
    audit_tool_calls: tuple[AuditToolCall, ...]
    reverify_clean_fn: ReverifyCleanFn | None = None
    reconciliation_status: str | None = None


@runtime_checkable
class GovernanceHook(Protocol):
    def finalize_governance(
        self, ctx: GovernanceContext
    ) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]: ...
