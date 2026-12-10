"""Persistence, sanitization, and tamper detection for the audit chain."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from evidence_route.audit import (
    GENESIS_PREV_HASH,
    AppendOnlyAuditLogger,
    AuditApprovalDecision,
    AuditEntry,
    AuditIntegrityError,
    AuditToolCall,
    collect_audit_secrets,
    run_cli,
    scrub_audit_args,
    scrub_audit_text,
    verify_audit_chain,
)


def _append(logger: AppendOnlyAuditLogger, query: str = "Check receipt") -> AuditEntry:
    return logger.append_event(
        event_kind="query_evaluated",
        trace_id="trace",
        run_id="run",
        query=query,
        tool_calls=(),
        evidence_ids=(),
        policy_status="answered",
        reason_code="verified",
    )


@pytest.mark.parametrize("create", [False, True])
def test_empty_genesis(tmp_path: Path, create: bool) -> None:
    path = tmp_path / "audit.jsonl"
    if create:
        path.touch()
    report = verify_audit_chain(path, expected_head_hash=GENESIS_PREV_HASH)
    assert report.valid and report.entry_count == 0 and report.head_hash == GENESIS_PREV_HASH
    assert verify_audit_chain(path, min_entries=1).error_code == "below_min_entries"
    assert verify_audit_chain(path, expected_head_hash="a" * 64).error_code == "head_hash_mismatch"
    assert AppendOnlyAuditLogger(path).read_entries() == []


def test_reopen_recovers_sequence_and_head(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    first = _append(AppendOnlyAuditLogger(path))
    reopened = AppendOnlyAuditLogger(path)
    second = _append(reopened)
    assert (first.seq, first.prev_hash) == (1, GENESIS_PREV_HASH)
    assert (second.seq, second.prev_hash) == (2, first.entry_hash)
    assert reopened.read_entries() == [first, second]
    assert verify_audit_chain(path, min_entries=2, expected_head_hash=second.entry_hash).valid


def test_first_append_creates_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "audit" / "log.jsonl"
    logger = AppendOnlyAuditLogger(path)
    assert not path.parent.exists()
    entry = _append(logger)
    assert verify_audit_chain(path, min_entries=1, expected_head_hash=entry.entry_hash).valid
    assert logger.read_entries() == [entry]


@pytest.mark.parametrize(
    ("mutation", "code", "line"),
    [
        ("whitespace", "non_canonical_bytes", 2),
        ("payload", "entry_hash_mismatch", 2),
        ("link", "prev_hash_mismatch", 2),
        ("first", "seq_mismatch", 1),
        ("middle", "seq_mismatch", 2),
        ("swap", "seq_mismatch", 2),
        ("partial", "non_canonical_bytes", 3),
        ("damaged", "invalid_json_or_schema", 3),
        ("bom", "invalid_json_or_schema", 1),
        ("crlf", "non_canonical_bytes", 2),
    ],
)
def test_invalid_chain_fails_closed(tmp_path: Path, mutation: str, code: str, line: int) -> None:
    path = tmp_path / "audit.jsonl"
    logger = AppendOnlyAuditLogger(path)
    first, second, _ = [_append(logger) for _ in range(3)]
    a, b, c = path.read_bytes().splitlines(keepends=True)
    mutations = {
        "whitespace": a + b" " + b + c,
        "payload": a + b.replace(b"Check receipt", b"Check invoice") + c,
        "link": a + b.replace(first.entry_hash.encode(), second.entry_hash.encode()) + c,
        "first": b + c,
        "middle": a + c,
        "swap": a + c + b,
        "partial": a + b + c[:-1],
        "damaged": a + b + b"{}\n",
        "bom": b"\xef\xbb\xbf" + a + b + c,
        "crlf": a + b[:-1] + b"\r\n" + c,
    }
    path.write_bytes(mutations[mutation])
    report = verify_audit_chain(path)
    assert not report.valid
    assert (report.error_code, report.failed_line, report.entry_count) == (code, line, line - 1)
    with pytest.raises(AuditIntegrityError, match=code):
        logger.read_entries()
    with pytest.raises(AuditIntegrityError, match=code):
        AppendOnlyAuditLogger(path)


def test_truncation_requires_an_anchor(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    logger = AppendOnlyAuditLogger(path)
    _append(logger)
    tail = _append(logger)
    path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    assert verify_audit_chain(path).valid
    assert verify_audit_chain(path, min_entries=2).error_code == "below_min_entries"
    assert (
        verify_audit_chain(path, expected_head_hash=tail.entry_hash).error_code
        == "head_hash_mismatch"
    )


def test_scrubs_flat_args_and_drops_nested_content() -> None:
    scrubbed = scrub_audit_args(
        {
            "ocr_text": "raw",
            "name-OCR_TEXT": "raw",
            "raw_ocr": "raw",
            "clientSecret": "raw",
            "refresh-token": "raw",
            "OCR\x00Text": "raw",
            "nested": {"ocr_text": "nested", "name": "ignored"},
            "list": [Decimal("1.20"), True, None, {"raw_ocr": "nested"}, ["nested"]],
            "amount": Decimal("120.00"),
            "quantity": 2,
            "label": "e\u0301\nword\x00",
            "long": "x" * 300,
        }
    )
    assert scrubbed == {
        "list": ["1.2", True, None], "amount": "120", "quantity": 2,
        "label": "\u00e9 word", "long": "x" * 256,
    }  # fmt: skip


@pytest.mark.parametrize(
    "key", ["receipt_raw_ocr", "ocr text", "api.key", "authorization_header", "db_passwd"]
)
def test_scrub_args_drops_compound_sensitive_keys(key: str) -> None:
    assert scrub_audit_args({key: "sensitive", "receipt_id": "r0001"}) == {"receipt_id": "r0001"}


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        ("NaN", None),
        ("sNaN", None),
        ("-Infinity", None),
        ("-0.00", "0"),
        ("1E+10000", "1E+10000"),
        ("1E-10000", "1E-10000"),
        ("123456789012345678901234567890.0100", "123456789012345678901234567890.01"),
    ],
)
def test_scrub_args_preserves_finite_decimal_precision(number: str, expected: str | None) -> None:
    with localcontext() as context:
        context.prec = 5
        assert scrub_audit_args({"amount": Decimal(number)}) == {"amount": expected}


def test_scrub_args_coerces_non_string_keys() -> None:
    assert scrub_audit_args({7: "kept"}) == {"7": "kept"}


def test_scrub_args_preserves_tuple_scalars() -> None:
    args = {"values": (Decimal("1.20"), True, None, "text", {"name": "nested"}, ("nested",))}
    assert scrub_audit_args(args) == {"values": ["1.2", True, None, "text"]}


def test_collect_secrets_checks_length_after_cleaning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", " " + "\u200b" * 5 + "a ")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    secrets = (" my-secret-val ", "\x00\x00\x00\x00\x00a")
    assert collect_audit_secrets(secrets) == ("my-secret-val",)


def test_scrub_text_checks_secret_length_after_cleaning() -> None:
    secrets = (" my-secret-val ", "\x00\x00\x00\x00\x00a")
    assert scrub_audit_text("a my-secret-val", secrets=secrets) == "a [REDACTED]"


@pytest.mark.parametrize(
    ("reviewer", "expected_reviewer"),
    [
        ("  before extra-secret after  ", "before [REDACTED] after"),
        ("\x00", "[REDACTED]"),
        ("r" * 300, "r" * 256),
    ],
)
def test_env_and_extra_secrets_redacted_before_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reviewer: str, expected_reviewer: str
) -> None:
    path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("ANTHROPIC_API_KEY", " demo-secret ")
    monkeypatch.setenv("LLM_API_KEY", "demo-secret-long")
    monkeypatch.setenv("OPENAI_API_KEY", "other-value")
    logger = AppendOnlyAuditLogger(path, extra_secrets=("extra-secret",))
    entry = logger.append_event(
        event_kind="approval_decided", trace_id="trace", run_id="run",
        query="e\u0301\ndemo-secret-long and demo-secret\x00",
        tool_calls=(AuditToolCall(
            subtask_id="sub", tool="lookup", outcome="executed",
            sanitized_args={"ocr_text": "raw", "other-value": ["aextra-secretb"]},
        ),),
        evidence_ids=(), policy_status="answered", reason_code="verified",
        approval_decision=AuditApprovalDecision(
            approval_id="approve", decision="approved", reviewer_id=reviewer,
            note_sanitized="before other-value after",
        ),
    )  # fmt: skip
    assert entry.sanitized_query == "\u00e9 [REDACTED] and [REDACTED]"
    assert entry.tool_calls[0].sanitized_args == {"[REDACTED]": ["a[REDACTED]b"]}
    assert entry.approval_decision is not None
    assert entry.approval_decision.reviewer_id == expected_reviewer
    assert entry.approval_decision.note_sanitized == "before [REDACTED] after"
    raw = path.read_bytes()
    for secret in (b"demo-secret", b"other-value", b"extra-secret", b"ocr_text"):
        assert secret not in raw
    assert logger.read_entries() == [entry]


def test_concurrent_appends_are_contiguous(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    logger = AppendOnlyAuditLogger(path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda n: _append(logger, str(n)), range(32)))
    entries = logger.read_entries()
    assert [entry.seq for entry in entries] == list(range(1, 33))
    assert {entry.sanitized_query for entry in entries} == {str(n) for n in range(32)}
    assert verify_audit_chain(path, min_entries=32).valid


def test_sync_error_blocks_further_appends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "audit.jsonl"
    logger = AppendOnlyAuditLogger(path)
    _append(logger)

    def fail_sync(_fd: int) -> None:
        raise OSError("sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError, match="sync failed"):
            _append(logger)

    before = path.read_bytes()
    with pytest.raises(AuditIntegrityError, match="failed audit write"):
        _append(logger)
    assert path.read_bytes() == before
    assert _append(AppendOnlyAuditLogger(path)).seq == 3


def test_cli_valid_and_tampered(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "audit.jsonl"
    entry = _append(AppendOnlyAuditLogger(path))
    assert (
        run_cli(
            ["verify", str(path), "--min-entries", "1", "--expected-head-hash", entry.entry_hash]
        )
        == 0
    )
    assert "valid" in capsys.readouterr().out
    path.write_bytes(b" " + path.read_bytes())
    assert run_cli(["verify", str(path), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is False and report["error_code"] == "non_canonical_bytes"


@pytest.mark.parametrize("directory", [False, True])
def test_cli_verify_requires_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], directory: bool
) -> None:
    path = tmp_path / "audit.jsonl"
    if directory:
        path.mkdir()
    assert run_cli(["verify", str(path)]) == 1
    assert capsys.readouterr().out.strip() == "Audit chain invalid (file_not_found)"
    assert run_cli(["verify", str(path), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is False
    assert report["entry_count"] == 0
    assert report["error_code"] == "file_not_found"
