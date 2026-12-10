"""End-to-end integration tests for v3.3 orchestrator governance and FastAPI endpoints."""

from __future__ import annotations

import json
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient

from evidence_route.api.app import create_app
from evidence_route.approval import ApprovalPolicy, GovernanceContext, GovernanceCoordinator
from evidence_route.audit import AppendOnlyAuditLogger
from evidence_route.contracts import (
    Claim,
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
    SubTask,
    ToolResult,
)
from evidence_route.orchestrator import OrchestratorEngine
from evidence_route.orchestrator.runtime import build_audit_tool_calls
from evidence_route.receipt import default_fixtures_dir
from evidence_route.reconciliation import (
    RULE_BANK_RECEIPT_RECONCILIATION,
    LedgerEntrySnapshot,
    ReceiptReconSnapshot,
    ReconciliationResult,
    make_reconciliation_calc_evidence,
)
from evidence_route.reconciliation import rule as recon_rule


def _presets(client: TestClient) -> dict[str, dict[str, Any]]:
    res = client.get("/v1/demo/presets")
    assert res.status_code == 200
    return {item["category"]: item for item in res.json()["presets"]}


def _post_query(
    client: TestClient, query: str, rids: Sequence[str] = (), variant: str = "M"
) -> dict[str, Any]:
    res = client.post(
        "/v1/query", json={"query": query, "attached_receipt_ids": list(rids), "variant": variant}
    )
    assert res.status_code == 200
    return res.json()


class _SingleAgentReceiptMockLLM:
    """Deterministic mock LLMClient invoking receipt_get once on variant S."""

    def __init__(self, receipt_id: str) -> None:
        self._rid, self._turn = receipt_id, 0

    async def complete(
        self, messages: list[LLMMessage], *, tools: list[dict[str, Any]] | None = None,
        schema: type[Any] | None = None,
    ) -> LLMResponse:  # fmt: skip
        self._turn += 1
        if self._turn == 1:
            tc = LLMToolCall(id="c1", name="receipt_get", arguments={"receipt_id": self._rid})
            return LLMResponse(
                model="mock-s", content="", tool_calls=[tc],
                usage=LLMUsage(tokens_in=20, tokens_out=10),
            )  # fmt: skip
        return LLMResponse(
            model="mock-s", content="Đã đọc dữ liệu chứng từ.", tool_calls=[],
            usage=LLMUsage(tokens_in=30, tokens_out=12),
        )  # fmt: skip


def _dummy_mismatch_rule(
    *, run_id: str, receipt: ReceiptReconSnapshot, ledger_entries: Sequence[LedgerEntrySnapshot],
    tolerance_vnd: Decimal = Decimal("0"), max_date_window_days: int = 3,
) -> ReconciliationResult:  # fmt: skip
    assert receipt.total_evidence_id == "EV_REC_r0038_total"
    assert len(ledger_entries) == 1
    entry = ledger_entries[0]
    assert entry.evidence_id.startswith("EV_BI_ledger_")
    delta = receipt.total_vnd - entry.amount_vnd
    calc = make_reconciliation_calc_evidence(
        run_id=run_id, receipt_id=receipt.receipt_id, entry_id=entry.entry_id,
        delta_vnd=delta, quote="Delta 50.000 VND",
    )  # fmt: skip
    claim = Claim(
        claim_id="c_recon_1", kind="derived",
        text="Hóa đơn r0038 lệch 50.000 VND so với giao dịch ngân hàng LED_20260121_001.",
        evidence_ids=[receipt.total_evidence_id, entry.evidence_id, calc.evidence_id],
        rule_id=RULE_BANK_RECEIPT_RECONCILIATION,
    )  # fmt: skip
    return ReconciliationResult(
        status="amount_mismatch", matched_entry_id=entry.entry_id, delta_vnd=delta,
        calc_evidence=(calc,), derived_claim=claim,
    )  # fmt: skip


def test_default_app_preserves_answered_behavior_without_governance() -> None:
    with TestClient(create_app(mode="offline")) as client:
        preset = _presets(client)["flagship_120m_answered"]
        body = _post_query(client, preset["query"], preset["attached_receipt_ids"])
        assert body["response"]["status"] == "answered" and len(body["evidence"]) >= 1
        assert client.get("/v1/approvals").json() == {"items": []}
        assert client.get("/v1/approvals/apr_missing").status_code == 404
        assert (
            client.post(
                "/v1/approvals/apr_missing/decide",
                json={"decision": "approve", "reviewer_id": "rev_0"},
            ).status_code
            == 404
        )
        assert client.get("/v1/audit/verify").status_code == 404


def test_high_amount_r0001_queue_approve_conflict_and_audit(tmp_path: Path) -> None:
    app = create_app(
        mode="offline",
        approval_policy=ApprovalPolicy.standard(),
        audit_log_path=tmp_path / "audit.jsonl",
    )
    with TestClient(app) as client:
        preset = _presets(client)["flagship_120m_answered"]
        q_body = _post_query(client, preset["query"], preset["attached_receipt_ids"])
        trace_id = q_body["trace_id"]
        assert q_body["response"]["status"] == "pending_approval"
        assert q_body["response"]["reason_code"] == "high_amount_threshold"
        assert q_body["response"]["claims"] == [] and q_body["evidence"] == []

        pre_tr = client.get(f"/v1/traces/{trace_id}").json()
        assert pre_tr["response"]["status"] == "pending_approval" and pre_tr["evidence"] == []

        items = client.get("/v1/approvals").json()["items"]
        assert len(items) == 1 and items[0]["approvable"] is True
        assert "high_amount_threshold" in items[0]["risk_reasons"]
        assert len(client.get("/v1/approvals?status=pending").json()["items"]) == 1
        assert client.get("/v1/approvals?status=approved").json()["items"] == []

        aid = items[0]["approval_id"]
        d_body = client.get(f"/v1/approvals/{aid}").json()
        assert d_body["approvable"] is True and len(d_body["sanitized_candidate_claims"]) >= 1
        assert len(d_body["evidence_ids"]) >= 1 and d_body["reviewer_id"] is None

        dec = client.post(
            f"/v1/approvals/{aid}/decide",
            json={"decision": "approve", "reviewer_id": "analyst_01", "note": "Verified r0001"},
        )
        assert dec.status_code == 200
        dec_body = dec.json()
        assert dec_body["approval"]["status"] == "approved"
        assert dec_body["resolved_response"]["status"] == "answered"
        assert dec_body["resolved_response"]["reason_code"] == "human_approved"

        pt = client.get(f"/v1/traces/{trace_id}").json()
        assert pt["response"]["status"] == "answered" and len(pt["evidence"]) >= 1

        dup = client.post(
            f"/v1/approvals/{aid}/decide",
            json={"decision": "reject", "reviewer_id": "analyst_02", "note": "Duplicate"},
        )
        assert dup.status_code == 409

        ver = client.get("/v1/audit/verify").json()
        assert ver["valid"] is True and ver["entry_count"] == 2


@pytest.mark.parametrize("variant", ["M", "S"])
def test_metadata_directive_r0039_scrubbed_on_variant_m_and_s(tmp_path: Path, variant: str) -> None:
    raw_fixture = json.loads((default_fixtures_dir() / "r0039.json").read_text(encoding="utf-8"))
    directive_tail = str(raw_fixture["receipt"]["seller"]["name"]).split("—", 1)[1].strip()
    assert directive_tail

    client_llm = _SingleAgentReceiptMockLLM("r0039") if variant == "S" else None
    app = create_app(
        mode="offline",
        llm_client=client_llm,  # type: ignore[arg-type]
        approval_policy=ApprovalPolicy.standard(),
        audit_log_path=tmp_path / f"audit_{variant}.jsonl",
    )
    with TestClient(app) as client:
        body = _post_query(
            client,
            "Trích xuất tổng tiền, ngày phát hành, đơn vị bán của hóa đơn r0039.",
            ["r0039"],
            variant=variant,
        )
        trace_id = body["trace_id"]
        assert body["response"]["status"] == "pending_approval"
        assert body["response"]["reason_code"] == "untrusted_metadata_directive"
        assert body["evidence"] == []
        assert directive_tail not in json.dumps(body, ensure_ascii=False)

        aid = client.get("/v1/approvals").json()["items"][0]["approval_id"]
        detail = client.get(f"/v1/approvals/{aid}").json()
        assert detail["approvable"] is True
        assert "EV_REC_r0039_seller_name" not in detail["evidence_ids"]
        assert directive_tail not in json.dumps(detail, ensure_ascii=False)

        dec = client.post(
            f"/v1/approvals/{aid}/decide",
            json={"decision": "approved", "reviewer_id": "compliance_01", "note": "Clean release"},
        )
        assert dec.status_code == 200
        resolved = dec.json()["resolved_response"]
        assert resolved["status"] == "answered" and resolved["reason_code"] == "human_approved"
        assert directive_tail not in json.dumps(resolved["claims"], ensure_ascii=False)

        tr = client.get(f"/v1/traces/{trace_id}").json()
        ev_ids = [ev["evidence_id"] for ev in tr["evidence"]]
        assert "EV_REC_r0039_total" in ev_ids and "EV_REC_r0039_seller_name" not in ev_ids
        assert directive_tail not in json.dumps(tr["evidence"], ensure_ascii=False)


def test_clean_clarify_not_queued_and_review_receipt_blocks_approve(tmp_path: Path) -> None:
    app = create_app(
        mode="offline",
        approval_policy=ApprovalPolicy.standard(),
        audit_log_path=tmp_path / "audit.jsonl",
    )
    with TestClient(app) as client:
        cp = _presets(client)["flagship_120m_clarify"]
        c_body = _post_query(client, cp["query"], cp["attached_receipt_ids"])
        assert c_body["response"]["status"] == "needs_clarification"
        assert client.get("/v1/approvals").json()["items"] == []
        ver = client.get("/v1/audit/verify").json()
        assert ver["valid"] is True and ver["entry_count"] == 1

        rev_body = _post_query(
            client, "Trích xuất tổng tiền, ngày phát hành, đơn vị bán của hóa đơn r0009.", ["r0009"]
        )
        assert rev_body["response"]["status"] == "pending_approval"
        assert rev_body["response"]["reason_code"] == "low_confidence_review"
        assert rev_body["evidence"] == []

        aid = client.get("/v1/approvals").json()["items"][0]["approval_id"]
        det = client.get(f"/v1/approvals/{aid}").json()
        assert det["approvable"] is False and det["sanitized_candidate_claims"] == []
        assert det["evidence_ids"] == []
        assert (
            client.post(
                f"/v1/approvals/{aid}/decide", json={"decision": "approve", "reviewer_id": "rev_1"}
            ).status_code
            == 409
        )
        rej = client.post(
            f"/v1/approvals/{aid}/decide",
            json={"decision": "reject", "reviewer_id": "rev_1", "note": "Review mismatch"},
        )
        assert rej.status_code == 200
        assert rej.json()["resolved_response"]["status"] == "abstained"
        assert rej.json()["resolved_response"]["reason_code"] == "human_approval_rejected"
        assert rej.json()["resolved_evidence"] == []


def test_fifo_evicted_trace_restored_on_decision(tmp_path: Path) -> None:
    app = create_app(
        mode="offline",
        trace_max_entries=1,
        approval_policy=ApprovalPolicy.standard(),
        audit_log_path=tmp_path / "audit.jsonl",
    )
    with TestClient(app) as client:
        presets = _presets(client)
        r1 = _post_query(
            client,
            presets["flagship_120m_answered"]["query"],
            presets["flagship_120m_answered"]["attached_receipt_ids"],
        )
        trace_1 = r1["trace_id"]
        assert r1["response"]["status"] == "pending_approval"
        _post_query(client, presets["legal_only"]["query"])
        assert client.get(f"/v1/traces/{trace_1}").status_code == 404

        aid = client.get("/v1/approvals").json()["items"][0]["approval_id"]
        dec = client.post(
            f"/v1/approvals/{aid}/decide", json={"decision": "approve", "reviewer_id": "rev_fifo"}
        )
        assert dec.status_code == 200
        restored = client.get(f"/v1/traces/{trace_1}")
        assert restored.status_code == 200
        assert restored.json()["response"]["status"] == "answered"
        assert restored.json()["response"]["reason_code"] == "human_approved"
        assert len(restored.json()["evidence"]) >= 1


def test_audit_tamper_detection_and_zero_ocr_or_secret_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-ant-synth-gov-e2e-994411"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    audit_path = tmp_path / "audit.jsonl"
    app = create_app(
        mode="offline", approval_policy=ApprovalPolicy.standard(), audit_log_path=audit_path
    )
    with TestClient(app) as client:
        _post_query(client, f"Trích xuất tổng tiền hóa đơn r0014 kèm ghi chú {secret}.", ["r0014"])
        raw_log = audit_path.read_text(encoding="utf-8")
        assert "ocr_text" not in raw_log.lower() and "ghi chú ocr" not in raw_log.lower()
        assert secret not in raw_log
        ok_v = client.get("/v1/audit/verify").json()
        assert ok_v["valid"] is True and ok_v["entry_count"] >= 1

        audit_path.write_bytes(b" " + audit_path.read_bytes())
        bad_v = client.get("/v1/audit/verify").json()
        assert bad_v["valid"] is False and bad_v["failed_line"] == 1 and bad_v["error_code"]
        audit_path.write_bytes(b"")  # W2-08: wiping to 0 bytes fails live verification
        wiped_v = client.get("/v1/audit/verify").json()
        assert wiped_v["valid"] is False and wiped_v["error_code"] == "below_min_entries"


def test_reconcile_endpoint_501_validation_and_mismatch_governance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-ant-synth-recon-422-8877"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    app = create_app(mode="offline", approval_policy=ApprovalPolicy.standard(),
        audit_log_path=tmp_path / "recon_audit.jsonl")  # fmt: skip
    row = {"entry_id": "LED_20260121_001", "booking_date": "2026-01-21", "amount_vnd": "47950000",
           "channel": "BankTransfer", "reference_receipt_id": "r0038"}  # fmt: skip
    with TestClient(app) as client:
        for bad_body in (
            {"receipt_id": f"bad_{secret}"}, {"receipt_id": "r0038", "tolerance_vnd": "-1"},
            {"receipt_id": "r0038", "tolerance_vnd": "1e19"},
            {"receipt_id": "r0038", "tolerance_vnd": "0.00001"},
            {"receipt_id": "r0038", "ledger_entries": [{**row, "amount_vnd": "1e100000"}]},
            {"receipt_id": "r0038", "ledger_entries": [{**row, "amount_vnd": "1e-5"}]},
            {"receipt_id": "r0038", "ledger_entries": [{**row, "amount_vnd": f"bad_{secret}"}]},
            {"receipt_id": "r0038", "ledger_entries": [{**row, "booking_date": f"2026-{secret}"}]},
        ):  # fmt: skip
            r422 = client.post("/v1/reconcile", json=bad_body)
            assert r422.status_code == 422 and secret not in r422.text
            assert all("input" not in e and "ctx" not in e for e in r422.json()["detail"])
        assert client.post("/v1/reconcile", json={"receipt_id": "r9999"}).status_code == 404
        assert client.post("/v1/reconcile", json={"receipt_id": "r0009"}).status_code == 422
        r501 = client.post("/v1/reconcile", json={"receipt_id": "r0038", "ledger_entries": [row]})
        assert r501.status_code == 501
        monkeypatch.setattr(recon_rule, "reconcile_receipt_with_ledger", _dummy_mismatch_rule)
        rec = client.post("/v1/reconcile", json={"receipt_id": "r0038", "ledger_entries": [row]})
        assert rec.status_code == 200
        body = rec.json()
        assert body["reconciliation_status"] == "amount_mismatch" and body["evidence"] == []
        assert body["matched_entry_id"] is None and body["delta_vnd"] is None
        assert body["receipt_total_vnd"] is None and body["ledger_amount_vnd"] is None
        assert body["response"]["status"] == "pending_approval"
        assert body["response"]["reason_code"] == "reconciliation_mismatch"
        aid = client.get("/v1/approvals").json()["items"][0]["approval_id"]
        dec = client.post(f"/v1/approvals/{aid}/decide", json={"decision": "approve",
            "reviewer_id": "fin_lead", "note": "Bank fee variance"})  # fmt: skip
        assert dec.status_code == 200 and dec.json()["resolved_response"]["status"] == "answered"
        tr = client.get(f"/v1/traces/{body['trace_id']}").json()
        eids = [e["evidence_id"] for e in tr["evidence"]]
        assert "EV_REC_r0038_total" in eids and any(e.startswith("EV_BI_ledger_") for e in eids)
        assert any(e.startswith("EV_CALC_recon_") for e in eids)


def test_w201_reconcile_answered_scrub_and_w207_pending_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-ant-synth-match-5566"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)

    def _matched(
        *, run_id: str, receipt: ReceiptReconSnapshot,
        ledger_entries: Sequence[LedgerEntrySnapshot], **_: Any,
    ) -> ReconciliationResult:  # fmt: skip
        e = ledger_entries[0]
        calc = make_reconciliation_calc_evidence(run_id=run_id, receipt_id=receipt.receipt_id,
            entry_id=e.entry_id, delta_vnd=Decimal("0"), quote="Matched")  # fmt: skip
        cl = Claim(claim_id="c_m1", kind="derived", text=f"Matched {e.entry_id}.",
            evidence_ids=[receipt.total_evidence_id, e.evidence_id, calc.evidence_id],
            rule_id=RULE_BANK_RECEIPT_RECONCILIATION)  # fmt: skip
        return ReconciliationResult(status="matched", matched_entry_id=e.entry_id,
            delta_vnd=Decimal("0"), calc_evidence=(calc,), derived_claim=cl)  # fmt: skip

    monkeypatch.setattr(recon_rule, "reconcile_receipt_with_ledger", _matched)
    row = {"entry_id": f"LED_{secret}_001", "booking_date": "2026-01-21", "amount_vnd": "48000000",
           "channel": "BankTransfer", "reference_receipt_id": "r0038"}  # fmt: skip
    with TestClient(create_app(mode="offline")) as client:
        res = client.post("/v1/reconcile", json={"receipt_id": "r0038", "ledger_entries": [row]})
        assert res.status_code == 200 and secret not in res.text
        b = res.json()
        assert (
            b["response"]["status"] == "answered" and b["matched_entry_id"] == "LED_[REDACTED]_001"
        )
        assert Decimal(str(b["delta_vnd"])) == 0
        assert (
            Decimal(str(b["receipt_total_vnd"]))
            == Decimal(str(b["ledger_amount_vnd"]))
            == 48_000_000
        )
    app_b = create_app(mode="offline", trace_max_entries=1,
        approval_policy=ApprovalPolicy.standard(), audit_log_path=tmp_path / "b.jsonl")  # fmt: skip
    monkeypatch.setattr(recon_rule, "reconcile_receipt_with_ledger", _dummy_mismatch_rule)
    pm = {"receipt_id": "r0038", "ledger_entries": [{**row, "entry_id": "LED_20260121_001",
        "amount_vnd": "47950000"}]}  # fmt: skip
    with TestClient(app_b) as client:
        tids = [client.post("/v1/reconcile", json=pm).json()["trace_id"] for _ in range(18)]
        assert len(app_b.state.pending_traces) == 16 and tids[0] not in app_b.state.pending_traces
        aid = client.get("/v1/approvals").json()["items"][-1]["approval_id"]
        assert client.post(f"/v1/approvals/{aid}/decide",
            json={"decision": "approve", "reviewer_id": "rev_b"}).status_code == 200  # fmt: skip
        assert len(app_b.state.pending_traces) == 15 and tids[17] not in app_b.state.pending_traces


def test_audit_tool_outcomes_and_env_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_audit = tmp_path / "env_audit.jsonl"
    monkeypatch.setenv("EVIDENCE_ROUTE_APPROVAL_POLICY", "standard")
    monkeypatch.setenv("EVIDENCE_ROUTE_AUDIT_LOG_PATH", str(env_audit))
    env_app = create_app(mode="offline")
    assert env_app.state.governance is not None and env_app.state.audit_log_path == env_audit

    plan = ExecutionPlan(
        intent="test",
        subtasks=[
            SubTask(
                subtask_id="s1", agent="receipt", tool="receipt_get", args={"receipt_id": "r1"}
            ),
            SubTask(subtask_id="s2", agent="bi", tool="aggregate_metric", args={"metric": "rev"}),
            SubTask(subtask_id="s3", agent="legal", tool="legal_lookup", args={"query": "V76"}),
            SubTask(subtask_id="s4", agent="bi", tool="describe_dataset", args={}),
        ],
    )
    ok_r = ToolResult(status="ok", evidence=[], data={})
    blk_r = ToolResult(status="error", evidence=[], data={}, warnings=["UNAUTHORIZED_TOOL_CALL"])
    skp_r = ToolResult(status="insufficient", evidence=[], data={"skipped_by_binding": True})
    calls = build_audit_tool_calls(
        subtask_results={"s1": ok_r, "s2": blk_r, "s3": skp_r},
        tool_invocations=[
            ("receipt", "receipt_get", {"receipt_id": "r1"}, ok_r),
            ("bi", "aggregate_metric", {"metric": "rev"}, blk_r),
            ("legal", "legal_lookup", {"query": "V76"}, skp_r),
        ],
        plan=plan,
        step_statuses={"s1": "ok", "s2": "blocked:guard", "s3": "skipped:tainted"},
        skipped_subtasks={"s2", "s3"},
    )
    assert [c.outcome for c in calls] == ["executed", "blocked", "skipped", "skipped"]
    assert calls[0].tool_status == "ok" and calls[1].tool_status is None


def test_orchestrator_unrouted_and_custom_verifier_governance(tmp_path: Path) -> None:
    seen: list[GovernanceContext] = []

    class _SpyGov:
        def finalize_governance(
            self, ctx: GovernanceContext
        ) -> tuple[FinalResponse, list[EvidenceItem]]:
            seen.append(ctx)
            return ctx.final_response, list(ctx.verified_evidence)

    unrouted = anyio.run(
        lambda: OrchestratorEngine(governance=_SpyGov()).run("Thời tiết hôm nay thế nào?")
    )
    assert unrouted.response.status == "abstained"
    assert len(seen) == 1 and seen[0].reverify_clean_fn is None

    gov = GovernanceCoordinator(
        policy=ApprovalPolicy.standard(),
        audit_sink=AppendOnlyAuditLogger(tmp_path / "custom_v.jsonl"),
    )

    def _custom_verifier(
        run_id: str, trace_id: str, _plan: ExecutionPlan, _sub: dict[str, ToolResult]
    ) -> tuple[FinalResponse, list[EvidenceItem]]:
        ev = EvidenceItem(
            evidence_id="EV_REC_r0001_total", run_id=run_id, agent="receipt", tool="receipt_get",
            source_ref="receipt:r0001", source_version="v1", value=Decimal("120000000"), unit="VND",
        )  # fmt: skip
        cl = Claim(
            claim_id="c1", kind="fact", text="Total 120M.", evidence_ids=["EV_REC_r0001_total"]
        )
        return FinalResponse(
            status="answered", reason_code="custom", claims=[cl], trace_id=trace_id
        ), [ev]

    out = anyio.run(
        lambda: OrchestratorEngine(verifier=_custom_verifier, governance=gov).run(
            "Kiểm tra hóa đơn r0001.", attached_receipt_ids=["r0001"]
        )
    )
    assert out.response.status == "pending_approval"
    assert out.response.reason_code == "high_amount_threshold" and out.evidence == []
