import hashlib
import hmac
import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from threading import Lock
from typing import Any
from unicodedata import category, normalize

from pydantic import ValidationError

import evidence_route.audit.models as models
from evidence_route.audit.models import AuditScalar, AuditVerificationReport
from evidence_route.contracts import ResponseStatus

_SENSITIVE_PARTS = (
    "rawocr", "ocr", "apikey", "authorization", "secret", "token", "password", "passwd",
)  # fmt: skip
_SCALAR_TYPES = (str, int, Decimal, type(None))


def collect_audit_secrets(extra_secrets: Sequence[str] = ()) -> tuple[str, ...]:
    candidates = (
        os.environ.get("ANTHROPIC_API_KEY", ""), os.environ.get("LLM_API_KEY", ""),
        os.environ.get("OPENAI_API_KEY", ""), *extra_secrets,
    )  # fmt: skip
    trimmed = {s for item in candidates if len(s := _clean_text(item).strip()) >= 6}
    return tuple(sorted(trimmed, key=len, reverse=True))


def _clean_text(text: str) -> str:
    chars = (ch for ch in text.replace("\n", " ") if category(ch) not in {"Cc", "Cf", "Cs"})
    return normalize("NFC", "".join(chars))


def scrub_audit_text(text: str, *, secrets: Sequence[str] = (), max_len: int = 2048) -> str:
    text = _clean_text(text)
    normalized = {s for secret in secrets if len(s := _clean_text(secret).strip()) >= 6}
    for secret in sorted(normalized, key=lambda secret: (-len(secret), secret)):
        text = text.replace(secret, "[REDACTED]")
    return text[:max_len]


def _scrub_scalar(value: AuditScalar | Decimal, secrets: Sequence[str]) -> AuditScalar:
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        if value == 0:
            return "0"
        if abs(value.adjusted()) > 256:
            return scrub_audit_text(str(value)[:256], secrets=secrets, max_len=256)
        value = format(value, "f")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
    if isinstance(value, str):
        return scrub_audit_text(value, secrets=secrets, max_len=256)
    return value


def scrub_audit_args(
    raw_args: Mapping[Any, Any] | None, *, secrets: Sequence[str] = ()
) -> dict[str, AuditScalar | list[AuditScalar]]:
    """Keep flat JSON-safe arguments and discard nested content in its entirety."""
    result: dict[str, AuditScalar | list[AuditScalar]] = {}
    for key, value in (raw_args or {}).items():
        key_str = key if isinstance(key, str) else str(key)
        compact = "".join(ch for ch in _clean_text(key_str).lower() if ch.isalnum())
        if any(part in compact for part in _SENSITIVE_PARTS):
            continue
        key = scrub_audit_text(key_str, secrets=secrets, max_len=256)
        if isinstance(value, _SCALAR_TYPES):
            result[key] = _scrub_scalar(value, secrets)
        elif isinstance(value, list | tuple):
            scalars = (item for item in value if isinstance(item, _SCALAR_TYPES))
            result[key] = [_scrub_scalar(item, secrets) for item in scalars]
    return result


def canonical_entry_payload_bytes(entry_dict_without_hash: Mapping[str, Any]) -> bytes:
    payload = dict(entry_dict_without_hash)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def canonical_entry_line_bytes(entry: models.AuditEntry) -> bytes:
    return canonical_entry_payload_bytes(entry.model_dump(mode="json"))


def compute_entry_hash(entry: models.AuditEntry | Mapping[str, Any]) -> str:
    payload = entry.model_dump(mode="json") if isinstance(entry, models.AuditEntry) else dict(entry)
    payload.pop("entry_hash", None)
    return hashlib.sha256(canonical_entry_payload_bytes(payload)).hexdigest()


def _verify_line(line: bytes, index: int, head: str) -> tuple[models.AuditEntry | None, str | None]:
    try:
        entry = models.AuditEntry.model_validate_json(line)
    except ValidationError:
        return None, "invalid_json_or_schema"
    if line != canonical_entry_line_bytes(entry) + b"\n":
        return entry, "non_canonical_bytes"
    if entry.seq != index:
        return entry, "seq_mismatch"
    if entry.prev_hash != head:
        return entry, "prev_hash_mismatch"
    if not hmac.compare_digest(compute_entry_hash(entry), entry.entry_hash):
        return entry, "entry_hash_mismatch"
    return entry, None


def _read_verified(
    path: Path, min_entries: int = 0, expected_head_hash: str | None = None
) -> tuple[AuditVerificationReport, list[models.AuditEntry]]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raw = b""
    except OSError:
        return AuditVerificationReport(valid=False, entry_count=0, error_code="read_error"), []
    entries: list[models.AuditEntry] = []
    head, failed_line, failed_seq = models.GENESIS_PREV_HASH, None, None
    for index, line in enumerate(raw.splitlines(keepends=True), start=1):
        entry, error = _verify_line(line, index, head)
        if error is not None:
            failed_line, failed_seq = index, entry.seq if entry is not None else None
            break
        assert entry is not None
        entries.append(entry)
        head = entry.entry_hash
    else:
        error = "below_min_entries" if not 0 <= min_entries <= len(entries) else None
        if error is None and expected_head_hash not in (None, head):
            error = "head_hash_mismatch"
    return AuditVerificationReport(
        valid=error is None, entry_count=len(entries), head_hash=head,
        failed_line=failed_line, failed_seq=failed_seq, error_code=error,
    ), entries  # fmt: skip


def verify_audit_chain(
    path: Path, *, min_entries: int = 0, expected_head_hash: str | None = None
) -> AuditVerificationReport:
    return _read_verified(path, min_entries, expected_head_hash)[0]


def _require_valid(report: AuditVerificationReport) -> None:
    if not report.valid:
        raise models.AuditIntegrityError(f"{report.error_code} at audit line {report.failed_line}")


class AppendOnlyAuditLogger:
    """Serialize appends from threads sharing this logger instance."""

    def __init__(self, path: Path, *, extra_secrets: Sequence[str] = ()) -> None:
        self._path = path
        self._secrets = collect_audit_secrets(extra_secrets)
        self._lock = Lock()
        report = verify_audit_chain(path)
        _require_valid(report)
        self._seq, self._head_hash = report.entry_count, report.head_hash
        self._write_failed = False

    def append_event(
        self, *, event_kind: models.AuditEventKind, trace_id: str, run_id: str, query: str,
        tool_calls: Sequence[models.AuditToolCall], evidence_ids: Sequence[str],
        policy_status: ResponseStatus, reason_code: str, risk_reasons: Sequence[str] = (),
        approval_decision: models.AuditApprovalDecision | None = None,
    ) -> models.AuditEntry:  # fmt: skip
        calls = []
        for call in tool_calls:
            sid = scrub_audit_text(call.subtask_id, secrets=self._secrets, max_len=128).strip()
            tl = scrub_audit_text(call.tool, secrets=self._secrets, max_len=128).strip()
            args = scrub_audit_args(call.sanitized_args, secrets=self._secrets)
            calls.append(call.model_copy(update={
                "subtask_id": sid or "[REDACTED]", "tool": tl or "[REDACTED]",
                "sanitized_args": args,
            }))  # fmt: skip
        if approval_decision is not None:
            note = scrub_audit_text(approval_decision.note_sanitized, secrets=self._secrets)
            reviewer = scrub_audit_text(
                approval_decision.reviewer_id, secrets=self._secrets, max_len=256
            ).strip()
            approval_decision = approval_decision.model_copy(
                update={"reviewer_id": reviewer or "[REDACTED]", "note_sanitized": note}
            )
        sanitized_query = scrub_audit_text(query, secrets=self._secrets)
        with self._lock:
            if self._write_failed:
                raise models.AuditIntegrityError("Reopen the logger after a failed audit write.")
            entry = models.AuditEntry(
                timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                seq=self._seq + 1, event_kind=event_kind, trace_id=trace_id, run_id=run_id,
                sanitized_query=sanitized_query, tool_calls=tuple(calls), reason_code=reason_code,
                policy_status=policy_status, evidence_ids=tuple(evidence_ids),
                risk_reasons=tuple(risk_reasons), approval_decision=approval_decision,
                prev_hash=self._head_hash, entry_hash=models.GENESIS_PREV_HASH,
            )  # fmt: skip
            entry = entry.model_copy(update={"entry_hash": compute_entry_hash(entry)})
            line = canonical_entry_line_bytes(entry) + b"\n"
            self._write_failed = True
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("ab") as stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            self._seq, self._head_hash = entry.seq, entry.entry_hash
            self._write_failed = False
            return entry

    def verify_live(self) -> AuditVerificationReport:
        with self._lock:
            return verify_audit_chain(
                self._path, min_entries=self._seq, expected_head_hash=self._head_hash
            )

    def read_entries(self) -> list[models.AuditEntry]:
        with self._lock:
            report, entries = _read_verified(self._path, self._seq, self._head_hash)
            _require_valid(report)
            return entries
