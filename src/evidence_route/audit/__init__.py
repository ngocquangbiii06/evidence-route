"""Append-only SHA-256 hash-chained audit log package for EvidenceRoute v3.3."""

from evidence_route.audit.chain import (
    AppendOnlyAuditLogger,
    canonical_entry_line_bytes,
    canonical_entry_payload_bytes,
    collect_audit_secrets,
    compute_entry_hash,
    scrub_audit_args,
    scrub_audit_text,
    verify_audit_chain,
)
from evidence_route.audit.cli import run_cli
from evidence_route.audit.models import (
    GENESIS_PREV_HASH,
    AuditApprovalDecision,
    AuditEntry,
    AuditEventKind,
    AuditIntegrityError,
    AuditScalar,
    AuditSink,
    AuditToolCall,
    AuditToolOutcome,
    AuditVerificationReport,
    is_sha256_hex,
)

__all__ = [
    "GENESIS_PREV_HASH", "AppendOnlyAuditLogger", "AuditApprovalDecision", "AuditEntry",
    "AuditEventKind", "AuditIntegrityError", "AuditScalar", "AuditSink", "AuditToolCall",
    "AuditToolOutcome", "AuditVerificationReport", "canonical_entry_line_bytes",
    "canonical_entry_payload_bytes", "collect_audit_secrets", "compute_entry_hash", "is_sha256_hex",
    "run_cli", "scrub_audit_args", "scrub_audit_text", "verify_audit_chain",
]  # fmt: skip
