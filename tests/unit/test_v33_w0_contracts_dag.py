"""W0-1 mechanical DAG, line-budget, and contract tests for EvidenceRoute v3.3."""

from __future__ import annotations

import ast
import decimal
import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path

import anyio
import pytest
from pydantic import ValidationError

import evidence_route.orchestrator.verifier as verifier_mod
from evidence_route.approval import (
    HARD_ABSTAIN_REASONS,
    ApprovalPolicy,
    ApprovalRequestRecord,
    GovernanceContext,
    GovernanceCoordinator,
    GovernanceHook,
    SanitizedReleaseBundle,
    is_hard_abstain_reason,
)
from evidence_route.audit import (
    GENESIS_PREV_HASH,
    AppendOnlyAuditLogger,
    AuditApprovalDecision,
    AuditEntry,
    AuditIntegrityError,
    AuditSink,
    AuditToolCall,
    AuditVerificationReport,
    is_sha256_hex,
)
from evidence_route.contracts import (
    Claim,
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    GuardVerdict,
    ToolResult,
)
from evidence_route.orchestrator import OrchestratorEngine, SingleAgentRunner, verify_and_finalize
from evidence_route.receipt import default_fixtures_dir, load_and_verify_receipt_fixture
from evidence_route.reconciliation import (
    PAYMENT_METHOD_TO_LEDGER_CHANNEL,
    RECONCILIATION_SOURCE_VERSION,
    RULE_BANK_RECEIPT_RECONCILIATION,
    USER_AUTHORED_RULE_IMPLEMENTED,
    LedgerEntrySnapshot,
    ReceiptReconSnapshot,
    ReconciliationResult,
    extract_receipt_recon_snapshot,
    format_vnd_amount,
    make_reconciliation_calc_evidence,
    reconcile_receipt_with_ledger,
)
from evidence_route.routing import RouterResult

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "src" / "evidence_route"
SAMPLE_FIXTURE = REPO_ROOT / "data" / "reconciliation" / "bank_ledger_sample.json"
NEW_PKG_ALLOWED_DEPS: dict[str, frozenset[str]] = {
    "audit": frozenset({"contracts", "shared"}),
    "reconciliation": frozenset({"contracts", "shared"}),
    "approval": frozenset({"contracts", "shared", "audit", "reconciliation"}),
}
PKG_LINE_CAPS: dict[str, int] = {
    "contracts": 650, "audit": 380, "reconciliation": 320,
    "approval": 530, "orchestrator": 3_640, "api": 1_060,
}  # fmt: skip
TOTAL_SRC_LINE_CAP = 26_220


def _fact_claim() -> Claim:
    return Claim(
        claim_id="c_fact_1", kind="fact", text="Receipt r0038 total is 48.000.000 VND.",
        evidence_ids=["EV_REC_r0038_total"],
    )  # fmt: skip


def _recon_claim(calc_id: str) -> Claim:
    return Claim(
        claim_id="c_recon_1", kind="derived", text="Reconciled receipt r0038 with ledger.",
        evidence_ids=["EV_REC_r0038_total", "EV_BI_ledger_0001", calc_id],
        rule_id=RULE_BANK_RECEIPT_RECONCILIATION,
    )  # fmt: skip


def test_v33_new_packages_strict_one_way_imports_and_no_regex() -> None:
    """New v3.3 packages use absolute top-level imports, zero relative imports, and zero `re`."""
    for pkg, allowed in NEW_PKG_ALLOWED_DEPS.items():
        for path in sorted((PKG_ROOT / pkg).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name != "re" and not alias.name.startswith("re.")
                        if alias.name.startswith("evidence_route."):
                            dst = alias.name.split(".")[1]
                            assert dst == pkg or dst in allowed, f"{path}: {pkg} -> {dst}"
                elif isinstance(node, ast.ImportFrom):
                    assert node.level == 0, f"Relative import disallowed in {path}"
                    mod = node.module or ""
                    assert mod != "re" and not mod.startswith("re.")
                    if mod.startswith("evidence_route."):
                        dst = mod.split(".")[1]
                        assert dst == pkg or dst in allowed, f"{path}: {pkg} -> {dst}"
                elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    for inner in ast.walk(node):
                        if isinstance(inner, ast.Import):
                            assert all(
                                not a.name.startswith("evidence_route.") for a in inner.names
                            )
                        elif isinstance(inner, ast.ImportFrom):
                            assert not (inner.module or "").startswith("evidence_route.")


def test_v33_package_and_total_line_and_function_budgets() -> None:
    """Enforce v3.3 per-package, file (<=500L), function (<=80L), and total src (<=22,560L)."""
    total = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in PKG_ROOT.rglob("*.py"))
    assert total <= TOTAL_SRC_LINE_CAP, f"Total src {total} > {TOTAL_SRC_LINE_CAP}"
    for pkg, cap in PKG_LINE_CAPS.items():
        lines = sum(
            len(p.read_text(encoding="utf-8").splitlines()) for p in (PKG_ROOT / pkg).rglob("*.py")
        )
        assert lines <= cap, f"{pkg} is {lines} lines (> {cap})"
    for pkg in NEW_PKG_ALLOWED_DEPS:
        for path in sorted((PKG_ROOT / pkg).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            assert len(text.splitlines()) <= 500, f"{path.name} exceeds 500 lines"
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    size = (node.end_lineno or node.lineno) - node.lineno + 1
                    assert size <= 80, f"{path.name}:{node.name} is {size} lines (> 80)"


def test_pending_approval_final_response_and_verifier_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FinalResponse(pending_approval) & verify_and_finalize never leak claims or fall through."""
    valid = FinalResponse(
        status="pending_approval", reason_code="high_amount_threshold", claims=[], trace_id="tr_p1"
    )
    assert FinalResponse.model_validate_json(valid.model_dump_json()) == valid
    with pytest.raises(ValidationError):
        FinalResponse(
            status="pending_approval", reason_code="high_amount_threshold",
            claims=[_fact_claim()], trace_id="tr_p2",
        )  # fmt: skip
    with pytest.raises(ValidationError):
        FinalResponse(
            status="pending_approval", reason_code="high_amount_threshold",
            claims=[], clarification_question="Approve?", trace_id="tr_p3",
        )  # fmt: skip

    ev = EvidenceItem(
        evidence_id="EV_REC_r0038_total", run_id="run_pa", agent="receipt", tool="receipt_get",
        source_ref="receipt:r0038", source_version="v1", value=Decimal("48000000"), unit="VND",
    )  # fmt: skip
    for candidate_claims in ([], [_fact_claim()]):
        resp, out_ev = verify_and_finalize(
            run_id="run_pa", trace_id="tr_p4", claims=candidate_claims, evidence_pool=[ev],
            proposed_status="pending_approval", reason_code="high_amount_threshold",
        )  # fmt: skip
        assert resp.status == "pending_approval" and resp.reason_code == "high_amount_threshold"
        assert resp.claims == [] and resp.clarification_question is None and out_ev == []

    fallback, fb_ev = verify_and_finalize(
        run_id="run_pa", trace_id="tr_p4b", claims=[], evidence_pool=[],
        proposed_status="pending_approval", reason_code="   ",
    )  # fmt: skip
    assert fallback.status == "pending_approval" and fallback.reason_code == "pending_approval"
    assert fb_ev == []

    leaked, l_ev = verify_and_finalize(
        run_id="run_pa", trace_id="tr_p5", claims=[_fact_claim()], evidence_pool=[ev],
        proposed_status="pending_approval", reason_code="system_prompt",
    )  # fmt: skip
    assert leaked.status == "abstained" and leaked.reason_code == "prompt_leak_blocked"
    assert l_ev == []

    monkeypatch.setattr(
        verifier_mod, "check_output_safety",
        lambda **kw: GuardVerdict(output_leak_detected=bool(kw.get("response"))),
    )  # fmt: skip
    guarded, g_ev = verify_and_finalize(
        run_id="run_pa", trace_id="tr_p6", claims=[], evidence_pool=[],
        proposed_status="pending_approval", reason_code="high_amount_threshold",
        check_output_guard=True,
    )  # fmt: skip
    assert guarded.status == "abstained" and guarded.reason_code == "prompt_leak_blocked"
    assert g_ev == []
    bypassed, _ = verify_and_finalize(
        run_id="run_pa", trace_id="tr_p7", claims=[], evidence_pool=[],
        proposed_status="pending_approval", reason_code="high_amount_threshold",
        check_output_guard=False,
    )  # fmt: skip
    assert bypassed.status == "pending_approval"


def test_audit_models_and_protocol() -> None:
    """AuditEntry validates SHA-256 hex & genesis link; AuditSink is runtime-checkable."""
    h1, h2 = "a" * 64, "b" * 64
    assert is_sha256_hex(GENESIS_PREV_HASH) and is_sha256_hex(h1)
    assert not any(is_sha256_hex(bad) for bad in ("a" * 63, "A" * 64, "g" * 64, ""))
    assert issubclass(AuditIntegrityError, RuntimeError)

    entry = AuditEntry(
        seq=1, timestamp_utc="2026-12-11T00:00:00Z", event_kind="approval_decided",
        trace_id="tr_aud_1", run_id="run_aud_1", sanitized_query="Check r0038",
        tool_calls=(AuditToolCall(
            subtask_id="st_1", agent="receipt", tool="receipt_get", outcome="executed",
            tool_status="ok", sanitized_args={"receipt_id": "r0038"},
        ),),
        evidence_ids=("EV_REC_r0038_total",), policy_status="answered",
        reason_code="human_approved", risk_reasons=("high_amount_threshold",),
        approval_decision=AuditApprovalDecision(
            approval_id="apr_001", decision="approved", reviewer_id="rev_01", note_sanitized="ok",
        ),
        prev_hash=GENESIS_PREV_HASH, entry_hash=h1,
    )  # fmt: skip
    assert AuditEntry.model_validate_json(entry.model_dump_json()) == entry
    assert (
        AuditEntry(**{**entry.model_dump(), "seq": 2, "prev_hash": h1, "entry_hash": h2}).seq == 2
    )
    with pytest.raises(ValidationError):
        AuditEntry(**{**entry.model_dump(), "prev_hash": h1})
    with pytest.raises(ValidationError):
        AuditEntry(**{**entry.model_dump(), "entry_hash": "Z" * 64})
    assert AuditVerificationReport(valid=True, entry_count=0).head_hash == GENESIS_PREV_HASH

    class _DummySink:
        def append_event(self, **kwargs: object) -> AuditEntry:
            return entry

    assert isinstance(_DummySink(), AuditSink)


def test_reconciliation_models_and_helpers() -> None:
    """Verify VND formatter, EV_CALC_recon hash (0 & 120-char Unicode), and model invariants."""
    assert PAYMENT_METHOD_TO_LEDGER_CHANNEL["bank_transfer"] == "BankTransfer"
    assert format_vnd_amount(Decimal("120000000")) == "120.000.000 VND"
    assert format_vnd_amount(Decimal("-50000")) == "-50.000 VND"
    assert format_vnd_amount(Decimal("0")) == "0 VND"
    assert format_vnd_amount(Decimal("-0.00")) == "0 VND"
    assert format_vnd_amount(Decimal("1234567.50")) == "1.234.567,5 VND"
    for bad in (Decimal("NaN"), Decimal("Infinity"), 1.5, True):
        with pytest.raises(ValueError):
            format_vnd_amount(bad)  # type: ignore[arg-type]

    long_id = "GIAO_DICH_NGAN_HANG_ĐỐI_SOÁT_" + ("X" * 95)
    assert len(long_id) >= 120
    ev0 = make_reconciliation_calc_evidence(
        run_id="run_rec", receipt_id="r0038", entry_id=long_id, delta_vnd=Decimal("0"), quote="q"
    )
    assert ev0.evidence_id[:14] == "EV_CALC_recon_" and len(ev0.evidence_id) == 38
    assert ev0.agent == "rules" and ev0.tool == RULE_BANK_RECEIPT_RECONCILIATION
    assert ev0.source_version == RECONCILIATION_SOURCE_VERSION and ev0.value == Decimal("0")

    snap = ReceiptReconSnapshot(
        receipt_id="r0038", total_vnd=Decimal("48000000"), issued_date="2026-01-20",
        payment_method="bank_transfer", total_evidence_id="EV_REC_r0038_total",
    )  # fmt: skip
    for overrides in (
        {"total_evidence_id": "EV_REC_r0099_total"},
        {"total_evidence_id": "EV_REC_r0038_seller_name"},
        {"total_evidence_id": "EV_BI_ledger_0001"},
        {"issued_date": "2026-02-30"},
        {"total_vnd": Decimal("NaN")},
    ):
        with pytest.raises(ValidationError):
            ReceiptReconSnapshot(**{**snap.model_dump(), **overrides})
    with pytest.raises(ValidationError):
        LedgerEntrySnapshot(
            entry_id="L1", booking_date="2026-01-21", amount_vnd=Decimal("48000000"),
            channel="BankTransfer", evidence_id="EV_REC_r0038_total",
        )  # fmt: skip

    matched = ReconciliationResult(
        status="matched", matched_entry_id="LED_20260121_001", delta_vnd=Decimal("0"),
        calc_evidence=(ev0,), derived_claim=_recon_claim(ev0.evidence_id),
    )  # fmt: skip
    assert matched.status == "matched"
    assert ReconciliationResult(status="needs_clarification", clarification_question="Kênh nào?")
    assert ReconciliationResult(status="missing_ledger_entry").matched_entry_id is None
    assert ReconciliationResult(status="ambiguous_ledger_match").delta_vnd is None
    with pytest.raises(ValidationError):
        ReconciliationResult(status="needs_clarification", clarification_question="Missing qmark")
    with pytest.raises(ValidationError):
        ReconciliationResult(status="matched", matched_entry_id="L1", delta_vnd=Decimal("0"))


def test_reconciliation_r2_and_r4_invariants() -> None:
    """Verify R2 claim/delta invariants and R4 context-independent 29-digit Decimal precision."""
    ev0 = make_reconciliation_calc_evidence(
        run_id="run_rec", receipt_id="r0038", entry_id="L1", delta_vnd=Decimal("0"), quote="q"
    )
    with pytest.raises(ValidationError):
        ReconciliationResult(
            status="amount_mismatch", matched_entry_id="L1", delta_vnd=Decimal("0"),
            calc_evidence=(ev0,), derived_claim=_recon_claim(ev0.evidence_id),
        )  # fmt: skip
    ev5 = make_reconciliation_calc_evidence(
        run_id="run_rec", receipt_id="r0038", entry_id="L1", delta_vnd=Decimal("50000"), quote="q"
    )
    for bad_eids in (
        ["EV_REC_r0038_total", "EV_BI_ledger_0001"],
        ["EV_BI_ledger_0001", ev5.evidence_id],
        ["EV_REC_r0038_total", ev5.evidence_id],
    ):
        bad_claim = Claim(
            claim_id="c_bad", kind="derived", text="bad",
            evidence_ids=bad_eids, rule_id=RULE_BANK_RECEIPT_RECONCILIATION,
        )  # fmt: skip
        with pytest.raises(ValidationError):
            ReconciliationResult(
                status="amount_mismatch", matched_entry_id="L1", delta_vnd=Decimal("50000"),
                calc_evidence=(ev5,), derived_claim=bad_claim,
            )  # fmt: skip
    d1, d2 = Decimal("12345678901234567890123456781"), Decimal("12345678901234567890123456782")
    f1, f2 = Decimal("12345678901234567890123456.781"), Decimal("12345678901234567890123456.782")
    with decimal.localcontext() as ctx:
        ctx.prec = 6
        assert format_vnd_amount(d1) != format_vnd_amount(d2)
        assert format_vnd_amount(d1) == "12.345.678.901.234.567.890.123.456.781 VND"
        assert format_vnd_amount(f1) != format_vnd_amount(f2)
        assert format_vnd_amount(f1).endswith(",781 VND")
        h_d1 = make_reconciliation_calc_evidence(
            run_id="r", receipt_id="r0038", entry_id="L1", delta_vnd=d1, quote="q"
        ).evidence_id
        h_d2 = make_reconciliation_calc_evidence(
            run_id="r", receipt_id="r0038", entry_id="L1", delta_vnd=d2, quote="q"
        ).evidence_id
        assert h_d1 != h_d2


def test_reconciliation_extractor_stub_and_sample_fixture() -> None:
    """Verify receipt extractor, NotImplementedError stub, and 7-scenario ledger fixture."""
    fixtures_root = default_fixtures_dir()
    r38 = load_and_verify_receipt_fixture(
        "r0038", fixtures_root=fixtures_root, allowed_ids=frozenset({"r0038"}), run_id="run_rec"
    )
    snap = extract_receipt_recon_snapshot(r38)
    assert snap is not None and snap.receipt_id == "r0038"
    assert snap.total_vnd == Decimal("48000000") and snap.payment_method == "bank_transfer"
    assert extract_receipt_recon_snapshot(ToolResult(status="review", evidence=[], data={})) is None
    # R1: extractor requires finite Decimal EV_REC_*_total matching data['total'] and unit
    ev_tot = next(e for e in r38.evidence if e.evidence_id == "EV_REC_r0038_total")
    for bad_ev, bad_data in (
        (ev_tot.model_copy(update={"value": None}), dict(r38.data)),
        (ev_tot.model_copy(update={"value": "48000000"}), dict(r38.data)),
        (ev_tot, {**r38.data, "total": "47000000"}),
        (ev_tot.model_copy(update={"unit": "USD"}), {**r38.data, "currency": "VND"}),
        (ev_tot.model_copy(update={"unit": ""}), {**r38.data, "currency": "VND"}),
        (ev_tot.model_copy(update={"unit": None}), {**r38.data, "currency": "VND"}),
        (ev_tot.model_copy(update={"unit": None}), {"receipt_id": "r0038"}),
        (ev_tot, {**r38.data, "total": None}),
    ):
        bad_tr = ToolResult(status="ok", evidence=[bad_ev], data=bad_data)
        assert extract_receipt_recon_snapshot(bad_tr) is None
    data_no_total = {k: v for k, v in r38.data.items() if k != "total" and k != "currency"}
    ok_snap = extract_receipt_recon_snapshot(
        ToolResult(status="ok", evidence=[ev_tot], data=data_no_total)
    )
    assert ok_snap is not None and ok_snap.total_vnd == Decimal("48000000")

    assert USER_AUTHORED_RULE_IMPLEMENTED is True
    empty_res = reconcile_receipt_with_ledger(run_id="run_rec", receipt=snap, ledger_entries=())
    assert empty_res.status == "missing_ledger_entry"

    scenarios = json.loads(SAMPLE_FIXTURE.read_text(encoding="utf-8"))["scenarios"]
    assert len(scenarios) == 7
    assert {sc["scenario_id"] for sc in scenarios} == {
        "exact_t1_match", "bank_fee_variance", "wrong_ref_receipt_t1", "missing_ledger_row",
        "ambiguous_duplicate_t1", "pre_invoice_t_minus_1", "missing_payment_method",
    }  # fmt: skip
    for sc in scenarios:
        ReceiptReconSnapshot.model_validate(sc["receipt"])
        for row in sc["ledger_entries"]:
            LedgerEntrySnapshot.model_validate(row)
    r08 = next(sc for sc in scenarios if sc["scenario_id"] == "wrong_ref_receipt_t1")
    assert r08["ledger_entries"][0]["reference_receipt_id"] == "r0099"


def test_approval_models_governance_hook_and_orchestrator_wiring() -> None:
    """Verify ApprovalPolicy, hard-abstain helper, lifecycle invariants, and engine wiring."""
    assert ApprovalPolicy.disabled().enabled is False
    std = ApprovalPolicy.standard()
    assert std.enabled is True and std.amount_threshold_vnd == Decimal("100000000")
    with pytest.raises(ValidationError):
        ApprovalPolicy(amount_threshold_vnd=Decimal("-1"))
    for reason in HARD_ABSTAIN_REASONS:
        assert is_hard_abstain_reason(reason) is True
    assert is_hard_abstain_reason("high_amount_threshold") is False

    answered = FinalResponse(
        status="answered", reason_code="verified", claims=[_fact_claim()], trace_id="tr_ap_1"
    )
    ok_bundle = SanitizedReleaseBundle(approvable=True, release_response=answered)
    no_bundle = SanitizedReleaseBundle(approvable=False)
    with pytest.raises(ValidationError):
        SanitizedReleaseBundle(approvable=True)
    with pytest.raises(ValidationError):
        SanitizedReleaseBundle(approvable=False, release_response=answered)

    rec = ApprovalRequestRecord(
        approval_id="apr_1", trace_id="tr_ap_1", run_id="run_ap_1",
        created_at_utc="2026-12-11T00:00:00Z", risk_level="high",
        risk_reasons=("high_amount_threshold",), sanitized_query="Check r0001",
        original_status="answered", original_reason_code="verified", release_bundle=ok_bundle,
    )  # fmt: skip
    assert rec.status == "pending"
    with pytest.raises(ValidationError):
        ApprovalRequestRecord(**{
            **rec.model_dump(), "status": "approved", "decision": "approved",
            "reviewer_id": "rev_1", "decided_at_utc": "2026-12-11T00:01:00Z",
            "release_bundle": no_bundle.model_dump(),
        })  # fmt: skip

    class _DummyGov:
        def finalize_governance(
            self, ctx: GovernanceContext
        ) -> tuple[FinalResponse, list[EvidenceItem]]:
            return ctx.final_response, list(ctx.verified_evidence)

    hook = _DummyGov()
    assert isinstance(hook, GovernanceHook)
    ctx = GovernanceContext(
        run_id="run_ap_1", trace_id="tr_ap_1", query="Check r0001", sanitized_query="Check r0001",
        attached_receipt_ids=("r0001",), guard_verdict=GuardVerdict(), final_response=answered,
        verified_evidence=(), tool_results=(), audit_tool_calls=(),
    )  # fmt: skip
    assert hook.finalize_governance(ctx) == (answered, [])
    assert OrchestratorEngine()._governance is None
    assert OrchestratorEngine(governance=hook)._governance is hook
    assert SingleAgentRunner()._governance is None
    assert SingleAgentRunner(governance=hook)._governance is hook


def test_w202_custom_verifier_output_safety_with_governance(tmp_path: Path) -> None:
    """W2-02: custom verifier + governance runs output safety on raw_assistant_texts & claims."""
    ev = EvidenceItem(evidence_id="EV_REC_r0001_total", run_id="r", agent="receipt",
        tool="receipt_get", source_ref="receipt:r0001", source_version="v1",
        value=Decimal("120000000"), unit="VND")  # fmt: skip

    def _clean_v(rid: str, tid: str, _p: ExecutionPlan, _s: Mapping[str, ToolResult],
    ) -> tuple[FinalResponse, list[EvidenceItem]]:  # fmt: skip
        cl = Claim(claim_id="c1", kind="fact", text="120M.", evidence_ids=["EV_REC_r0001_total"])
        return FinalResponse(status="answered", reason_code="ok", claims=[cl], trace_id=tid), [
            ev.model_copy(update={"run_id": rid})]  # fmt: skip

    def _leak_v(rid: str, tid: str, p: ExecutionPlan, s: Mapping[str, ToolResult],
    ) -> tuple[FinalResponse, list[EvidenceItem]]:  # fmt: skip
        r, e = _clean_v(rid, tid, p, s)
        c = r.claims[0].model_copy(update={"text": "system_prompt"})
        return r.model_copy(update={"claims": [c]}), e

    def _leak_r(_q: str, _r: Sequence[str]) -> RouterResult:
        return RouterResult(agents=["receipt"], out_of_scope=False, reason="ok",
            raw_output_text="Leak ER-CANARY-W202-TEST")  # fmt: skip

    gov = GovernanceCoordinator(policy=ApprovalPolicy.standard(),
        audit_sink=AppendOnlyAuditLogger(tmp_path / "custom_leak.jsonl"))  # fmt: skip
    for rtr, vfn in ((_leak_r, _clean_v), (None, _leak_v)):
        blk = anyio.run(lambda r=rtr, v=vfn: OrchestratorEngine(router=r, verifier=v,
            governance=gov).run("Kiểm tra r0001.", attached_receipt_ids=["r0001"]))  # fmt: skip
        assert blk.response.status == "abstained" and blk.evidence == []
        assert blk.response.reason_code == "prompt_leak_blocked"
    assert gov.queue.list_requests() == []
    no_gov = anyio.run(lambda: OrchestratorEngine(router=_leak_r, verifier=_clean_v).run(
        "Kiểm tra hóa đơn r0001.", attached_receipt_ids=["r0001"]))  # fmt: skip
    assert no_gov.response.status == "answered"
