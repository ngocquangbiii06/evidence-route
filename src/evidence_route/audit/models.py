"""Flat hash-chained audit log contracts and AuditSink protocol for EvidenceRoute v3.3."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, StrictInt, model_validator

from evidence_route import contracts as _c

GENESIS_PREV_HASH: str = "0" * 64
AuditEventKind = Literal["query_evaluated", "approval_queued", "approval_decided"]
AuditToolOutcome = Literal["executed", "blocked", "skipped"]
AuditScalar = str | int | bool | None


def is_sha256_hex(val: str) -> bool:
    """Return True iff ``val`` is a 64-character lowercase SHA-256 hex digest."""
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


class AuditIntegrityError(RuntimeError):
    """Raised when an append-only audit log fails hash-chain or format verification."""


class AuditToolCall(_c.ContractModel):
    subtask_id: _c.NonEmptyStr
    agent: _c.AgentName | None = None
    tool: _c.NonEmptyStr
    outcome: AuditToolOutcome
    tool_status: str | None = None
    sanitized_args: dict[str, AuditScalar | list[AuditScalar]] = Field(default_factory=dict)


class AuditApprovalDecision(_c.ContractModel):
    approval_id: _c.NonEmptyStr
    decision: Literal["approved", "rejected"]
    reviewer_id: _c.NonEmptyStr
    note_sanitized: str = ""


class AuditEntry(_c.ContractModel):
    seq: StrictInt = Field(ge=1)
    timestamp_utc: _c.NonEmptyStr
    event_kind: AuditEventKind
    trace_id: _c.NonEmptyStr
    run_id: _c.NonEmptyStr
    sanitized_query: str
    tool_calls: tuple[AuditToolCall, ...] = ()
    evidence_ids: tuple[_c.EvidenceId, ...] = ()
    policy_status: _c.ResponseStatus
    reason_code: _c.NonEmptyStr
    risk_reasons: tuple[_c.NonEmptyStr, ...] = ()
    approval_decision: AuditApprovalDecision | None = None
    prev_hash: _c.NonEmptyStr
    entry_hash: _c.NonEmptyStr

    @model_validator(mode="after")
    def _validate_hashes(self) -> AuditEntry:
        if not is_sha256_hex(self.prev_hash) or not is_sha256_hex(self.entry_hash):
            raise ValueError("prev_hash and entry_hash must be 64-char lowercase SHA-256 hex.")
        if self.seq == 1 and self.prev_hash != GENESIS_PREV_HASH:
            raise ValueError("seq=1 requires prev_hash == GENESIS_PREV_HASH.")
        return self


class AuditVerificationReport(_c.ContractModel):
    valid: bool
    entry_count: StrictInt = Field(ge=0)
    head_hash: str = GENESIS_PREV_HASH
    failed_line: int | None = None
    failed_seq: int | None = None
    error_code: str | None = None


@runtime_checkable
class AuditSink(Protocol):
    def append_event(
        self, *, event_kind: AuditEventKind, trace_id: str, run_id: str, query: str,
        tool_calls: Sequence[AuditToolCall], evidence_ids: Sequence[str],
        policy_status: _c.ResponseStatus, reason_code: str, risk_reasons: Sequence[str] = (),
        approval_decision: AuditApprovalDecision | None = None,
    ) -> AuditEntry: ...  # fmt: skip
