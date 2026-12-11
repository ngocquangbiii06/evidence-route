import decimal
import json
from datetime import date, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from evidence_route.contracts import Claim, EvidenceItem, ToolResult
from evidence_route.reconciliation import (
    RULE_BANK_RECEIPT_RECONCILIATION,
    USER_AUTHORED_RULE_IMPLEMENTED,
    LedgerEntrySnapshot,
    ReceiptReconSnapshot,
    ReconciliationResult,
    ReconciliationStatus,
    extract_receipt_recon_snapshot,
    format_vnd_amount,
    make_reconciliation_calc_evidence,
    reconcile_receipt_with_ledger,
)

RUN_ID = "reconciliation-test"
ISSUED_DATE = date(2026, 1, 20)
RECEIPT = ReceiptReconSnapshot(
    receipt_id="r0038",
    total_vnd=Decimal("48000000"),
    issued_date=ISSUED_DATE.isoformat(),
    payment_method="bank_transfer",
    total_evidence_id="EV_REC_r0038_total",
)
QUESTION = "What payment details are missing?"


def _entry(number: int = 1, days: int = 1, reference: str | None = None) -> LedgerEntrySnapshot:
    return LedgerEntrySnapshot(
        entry_id=f"ledger-{number}",
        booking_date=(ISSUED_DATE + timedelta(days=days)).isoformat(),
        amount_vnd=RECEIPT.total_vnd,
        channel="BankTransfer",
        reference_receipt_id=reference,
        evidence_id=f"EV_BI_ledger_{number:04d}",
    )


ENTRY = _entry()
_reconcile = partial(reconcile_receipt_with_ledger, run_id=RUN_ID, receipt=RECEIPT)


@pytest.mark.parametrize(
    ("snapshot", "field", "value"),
    [
        (RECEIPT, "total_vnd", Decimal("NaN")),
        (RECEIPT, "issued_date", "2026-02-30"),
        (RECEIPT, "total_evidence_id", "EV_BI_r0038_total"),
        (RECEIPT, "total_evidence_id", "EV_REC_r0039_total"),
        (ENTRY, "booking_date", "2026-02-30"),
        (ENTRY, "amount_vnd", Decimal("-Infinity")),
        (ENTRY, "evidence_id", "EV_REC_ledger_0001"),
    ],
)
def test_snapshot_rejects_invalid_fields(
    snapshot: ReceiptReconSnapshot | LedgerEntrySnapshot, field: str, value: object
) -> None:
    with pytest.raises(ValidationError, match=field):
        type(snapshot).model_validate({**snapshot.model_dump(), field: value})


def _calc_evidence(delta: Decimal, entry_id: str = ENTRY.entry_id) -> EvidenceItem:
    receipt_id = RECEIPT.receipt_id
    return make_reconciliation_calc_evidence(
        run_id=RUN_ID, receipt_id=receipt_id, entry_id=entry_id, delta_vnd=delta, quote="Delta"
    )


def _derived_claim(evidence: EvidenceItem) -> Claim:
    return Claim(
        claim_id="reconciliation-claim",
        kind="derived",
        text="The receipt and ledger totals were compared.",
        rule_id=RULE_BANK_RECEIPT_RECONCILIATION,
        evidence_ids=[RECEIPT.total_evidence_id, ENTRY.evidence_id, evidence.evidence_id],
    )


@pytest.mark.parametrize(
    ("status", "delta"), [("matched", Decimal("0")), ("amount_mismatch", Decimal("5"))]
)
def test_matched_result_invariants(status: ReconciliationStatus, delta: Decimal) -> None:
    evidence = _calc_evidence(delta)
    claim = _derived_claim(evidence)
    match = {"matched_entry_id": ENTRY.entry_id, "delta_vnd": delta}
    fields = dict(status=status, calc_evidence=(evidence,), derived_claim=claim, **match)
    assert ReconciliationResult.model_validate(fields).delta_vnd == delta
    for field, invalid in [
        ("matched_entry_id", None),
        ("delta_vnd", None),
        ("calc_evidence", ()),
        ("calc_evidence", (evidence, evidence)),
        ("calc_evidence", (evidence.model_copy(update={"agent": "bi"}),)),
        ("calc_evidence", (_calc_evidence(delta + 1),)),
        ("derived_claim", None),
        ("derived_claim", claim.model_copy(update={"rule_id": "other_rule"})),
        ("derived_claim", claim.model_copy(update={"kind": "fact", "rule_id": None})),
        ("clarification_question", QUESTION),
    ]:
        with pytest.raises(ValidationError):
            ReconciliationResult.model_validate({**fields, field: invalid})


@pytest.mark.parametrize(
    "status", ["missing_ledger_entry", "ambiguous_ledger_match", "needs_clarification"]
)
def test_unmatched_result_invariants(status: ReconciliationStatus) -> None:
    question = QUESTION if status == "needs_clarification" else None
    fields = {"status": status, "clarification_question": question}
    assert ReconciliationResult.model_validate(fields).status == status
    evidence = _calc_evidence(Decimal("0"))
    for field, value in [
        ("matched_entry_id", ENTRY.entry_id),
        ("delta_vnd", Decimal("0")),
        ("calc_evidence", (evidence,)),
        ("derived_claim", _derived_claim(evidence)),
    ]:
        with pytest.raises(ValidationError):
            ReconciliationResult.model_validate({**fields, field: value})
    invalid_questions = (None, "", "Missing payment details.") if question else (QUESTION,)
    for invalid in invalid_questions:
        with pytest.raises(ValidationError):
            ReconciliationResult(status=status, clarification_question=invalid)


@pytest.mark.parametrize(
    ("amount", "expected"),
    [("0", "0 VND"), ("1000", "1.000 VND"), ("-50000", "-50.000 VND"), ("1.25", "1,25 VND")],
)
def test_format_vnd_amount(amount: str, expected: str) -> None:
    assert format_vnd_amount(Decimal(amount)) == expected


@pytest.mark.parametrize("amount", ["NaN", "Infinity", "-Infinity"])
def test_format_vnd_amount_rejects_non_finite(amount: str) -> None:
    with pytest.raises(ValueError):
        format_vnd_amount(Decimal(amount))


@pytest.mark.parametrize("delta", [Decimal("0"), Decimal("-50000.25")])
def test_calc_evidence_with_long_unicode_entry_id(delta: Decimal) -> None:
    evidence = _calc_evidence(delta, entry_id="đ" * 120)
    prefix, separator, digest = evidence.evidence_id.rpartition("_")
    assert prefix + separator == "EV_CALC_recon_"
    assert len(digest) == 24 and set(digest) <= set("0123456789abcdef")
    assert len(evidence.evidence_id.removeprefix("EV_CALC_")) <= 64
    assert (evidence.agent, evidence.unit, evidence.value) == ("rules", "VND", delta)


@pytest.mark.parametrize("status", ["ok", "review", "error"])
def test_extract_receipt_recon_snapshot(status: Literal["ok", "review", "error"]) -> None:
    evidence = EvidenceItem(
        evidence_id=RECEIPT.total_evidence_id,
        run_id=RUN_ID,
        agent="receipt",
        tool="receipt_get",
        source_ref=RECEIPT.receipt_id,
        source_version="test",
        value=RECEIPT.total_vnd,
        unit="VND",
    )
    data = RECEIPT.model_dump(exclude={"total_vnd", "total_evidence_id"})
    data["total"] = str(RECEIPT.total_vnd)
    result = ToolResult(status=status, evidence=[evidence], data=data)
    assert extract_receipt_recon_snapshot(result) == (RECEIPT if status == "ok" else None)
    assert (
        extract_receipt_recon_snapshot(
            ToolResult(status=status, evidence=[evidence], data={**data, "total": "1"})
        )
        is None
    )


def test_bank_ledger_sample_covers_all_scenarios() -> None:
    path = Path(__file__).resolve().parents[2] / "data/reconciliation/bank_ledger_sample.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    scenarios = fixture["scenarios"]
    assert len(scenarios) == 7
    assert {row["scenario_id"]: row["expected_status"] for row in scenarios} == {
        "exact_t1_match": "matched",
        "bank_fee_variance": "amount_mismatch",
        "wrong_ref_receipt_t1": "missing_ledger_entry",
        "missing_ledger_row": "missing_ledger_entry",
        "ambiguous_duplicate_t1": "ambiguous_ledger_match",
        "pre_invoice_t_minus_1": "missing_ledger_entry",
        "missing_payment_method": "needs_clarification",
    }
    for row in scenarios:
        ReceiptReconSnapshot.model_validate(row["receipt"])
        assert row["ledger_entries"]
        for entry in row["ledger_entries"]:
            LedgerEntrySnapshot.model_validate(entry)


@pytest.mark.skipif(USER_AUTHORED_RULE_IMPLEMENTED, reason="W-User rule is implemented")
def test_unimplemented_rule_raises() -> None:
    with pytest.raises(NotImplementedError):
        _reconcile(ledger_entries=[ENTRY])


@pytest.mark.skipif(
    not USER_AUTHORED_RULE_IMPLEMENTED, reason="Awaiting user-authored W-User rule.py"
)
class TestUserAuthoredRule:
    @pytest.mark.parametrize("days", [0, 1, 2, 3])
    def test_exact_match_in_date_window(self, days: int) -> None:
        entry = _entry(days=days)
        result = _reconcile(ledger_entries=[entry])
        assert result.status == "matched"
        assert result.matched_entry_id == entry.entry_id
        assert result.delta_vnd == Decimal("0")
        calc = result.calc_evidence[0]
        assert calc.value == Decimal("0")
        assert result.derived_claim is not None
        expected_ids = {RECEIPT.total_evidence_id, entry.evidence_id, calc.evidence_id}
        assert expected_ids <= set(result.derived_claim.evidence_ids)

    @pytest.mark.parametrize(
        ("delta", "tolerance", "status"),
        [
            ("50.25", "50", "amount_mismatch"),
            (-50, "49.99", "amount_mismatch"),
            ("0.25", 1, "matched"),
            ("-0.25", 1, "matched"),
        ],
    )
    def test_amount_variance(
        self, delta: str | int, tolerance: str | int, status: ReconciliationStatus
    ) -> None:
        entry = ENTRY.model_copy(update={"amount_vnd": RECEIPT.total_vnd - Decimal(delta)})
        result = _reconcile(ledger_entries=[entry], tolerance_vnd=Decimal(tolerance))
        assert result.status == status
        assert result.delta_vnd == Decimal(delta)

    @pytest.mark.parametrize("has_unreferenced_entry", [False, True])
    def test_foreign_reference_is_excluded(self, has_unreferenced_entry: bool) -> None:
        foreign = _entry(2, reference="r0099")
        entries = [foreign, ENTRY] if has_unreferenced_entry else [foreign]
        result = _reconcile(ledger_entries=entries)
        assert result.status == ("matched" if has_unreferenced_entry else "missing_ledger_entry")
        assert result.matched_entry_id == (ENTRY.entry_id if has_unreferenced_entry else None)

    @pytest.mark.parametrize("reference", [RECEIPT.receipt_id, None], ids=["tier-1", "tier-2"])
    def test_reference_precedence_and_ambiguity(self, reference: str | None) -> None:
        second = _entry(2, reference=reference)
        result = _reconcile(ledger_entries=[ENTRY, second])
        assert result.status == ("matched" if reference else "ambiguous_ledger_match")
        assert result.matched_entry_id == (second.entry_id if reference else None)

    @pytest.mark.parametrize("days", [-1, 4])
    @pytest.mark.parametrize("reference", [RECEIPT.receipt_id, None], ids=["tier-1", "tier-2"])
    def test_outside_date_window(self, days: int, reference: str | None) -> None:
        entry = _entry(days=days, reference=reference)
        assert _reconcile(ledger_entries=[entry]).status == "missing_ledger_entry"

    @pytest.mark.parametrize(("tolerance", "window"), [(Decimal("-0.01"), 3), (Decimal("0"), -1)])
    def test_negative_options(self, tolerance: Decimal, window: int) -> None:
        with pytest.raises(ValueError):
            _reconcile(ledger_entries=[ENTRY], tolerance_vnd=tolerance, max_date_window_days=window)

    @pytest.mark.parametrize(
        ("total_vnd", "ledger_vnd", "expected_delta"),
        [
            (Decimal("105"), Decimal("0"), Decimal("105")),
            (Decimal("0"), Decimal("105"), Decimal("-105")),
        ],
    )
    def test_context_precision_independent_delta_and_calc_id(
        self, total_vnd: Decimal, ledger_vnd: Decimal, expected_delta: Decimal
    ) -> None:
        receipt = RECEIPT.model_copy(update={"total_vnd": total_vnd})
        entry = ENTRY.model_copy(update={"amount_vnd": ledger_vnd})
        with decimal.localcontext() as ctx:
            ctx.prec = 28
            r28 = reconcile_receipt_with_ledger(
                run_id=RUN_ID, receipt=receipt, ledger_entries=[entry], tolerance_vnd=Decimal("100")
            )
        with decimal.localcontext() as ctx:
            ctx.prec = 2
            r2 = reconcile_receipt_with_ledger(
                run_id=RUN_ID, receipt=receipt, ledger_entries=[entry], tolerance_vnd=Decimal("100")
            )
        assert r2.status == r28.status == "amount_mismatch"
        assert r2.delta_vnd == r28.delta_vnd == expected_delta
        assert r2.calc_evidence[0].value == r28.calc_evidence[0].value == expected_delta
        assert r2.calc_evidence[0].evidence_id == r28.calc_evidence[0].evidence_id

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("issued_date", None),
            ("payment_method", None),
            ("payment_method", "cash"),
            ("currency", "USD"),
        ],
    )
    def test_missing_or_unsupported_receipt_data(self, field: str, value: str | None) -> None:
        receipt = ReceiptReconSnapshot.model_validate({**RECEIPT.model_dump(), field: value})
        result = _reconcile(ledger_entries=[ENTRY], receipt=receipt)
        assert result.status == "needs_clarification"
        question = result.clarification_question
        assert question is not None and question.endswith("?")
