"""Deterministic bank-receipt reconciliation rule (v3.3)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from decimal import Decimal

from evidence_route.contracts import Claim
from evidence_route.reconciliation import contracts as _rc

USER_AUTHORED_RULE_IMPLEMENTED: bool = True


def _validate_bounds(tol: Decimal, max_days: int) -> None:
    if isinstance(tol, bool) or not isinstance(tol, Decimal) or not tol.is_finite() or tol < 0:
        raise ValueError("tolerance_vnd must be a non-negative finite Decimal.")
    if isinstance(max_days, bool) or not isinstance(max_days, int) or max_days < 0:
        raise ValueError("max_date_window_days must be a non-negative integer.")


def _exact_sub(a: Decimal, b: Decimal) -> Decimal:
    (sa, da, ea), (sb, db, eb) = a.as_tuple(), b.as_tuple()
    if not isinstance(ea, int) or not isinstance(eb, int):
        raise ValueError("Operands must be finite Decimals.")
    sc = max(-ea, -eb, 0)
    ia = (-1 if sa else 1) * int("".join(map(str, da))) * (10 ** (ea + sc))
    ib = (-1 if sb else 1) * int("".join(map(str, db))) * (10 ** (eb + sc))
    if not (diff := ia - ib):
        return Decimal(0)
    return Decimal((1 if diff < 0 else 0, tuple(int(c) for c in str(abs(diff))), -sc))


def _resolve_premises(rec: _rc.ReceiptReconSnapshot) -> tuple[date | None, str | None, str | None]:
    rid = rec.receipt_id
    if rec.currency != "VND":
        return None, None, f"Hóa đơn {rid} dùng {rec.currency}; cần giá trị VND để đối soát?"
    if rec.issued_date is None:
        return None, None, f"Hóa đơn {rid} chưa có ngày lập; bạn có thể bổ sung ngày YYYY-MM-DD?"
    if not (pm := (rec.payment_method or "").strip()):
        return None, None, f"Hóa đơn {rid} chưa rõ kênh chi trả; giao dịch dùng kênh nào?"
    if (channel := _rc.PAYMENT_METHOD_TO_LEDGER_CHANNEL.get(pm)) is None:
        return None, None, f"Kênh '{pm}' của {rid} không thuộc sao kê hỗ trợ; đổi sang kênh nào?"
    return date.fromisoformat(rec.issued_date), channel, None


def _select_candidates(
    rid: str, issued: date, ch: str, entries: Sequence[_rc.LedgerEntrySnapshot], max_days: int
) -> list[_rc.LedgerEntrySnapshot]:
    elig = [e for e in entries if e.channel == ch
        and 0 <= (date.fromisoformat(e.booking_date) - issued).days <= max_days]  # fmt: skip
    t1 = [e for e in elig if e.reference_receipt_id == rid]
    return t1 or [e for e in elig if e.reference_receipt_id is None]


def reconcile_receipt_with_ledger(
    *, run_id: str, receipt: _rc.ReceiptReconSnapshot,
    ledger_entries: Sequence[_rc.LedgerEntrySnapshot],
    tolerance_vnd: Decimal = Decimal("0"), max_date_window_days: int = 3,
) -> _rc.ReconciliationResult:  # fmt: skip
    """Reconcile a verified receipt snapshot against bank/BI ledger entries."""
    _validate_bounds(tolerance_vnd, max_date_window_days)
    issued, channel, q = _resolve_premises(receipt)
    if issued is None or channel is None:
        return _rc.ReconciliationResult(status="needs_clarification", clarification_question=q)
    rid = receipt.receipt_id
    cands = _select_candidates(rid, issued, channel, ledger_entries, max_date_window_days)
    if len(cands) != 1:
        st: _rc.ReconciliationStatus = "ambiguous_ledger_match" if cands else "missing_ledger_entry"
        return _rc.ReconciliationResult(status=st)
    entry = cands[0]
    eid, delta = entry.entry_id, _exact_sub(receipt.total_vnd, entry.amount_vnd)
    r_s, l_s, d_s = map(_rc.format_vnd_amount, (receipt.total_vnd, entry.amount_vnd, delta))
    calc_ev = _rc.make_reconciliation_calc_evidence(
        run_id=run_id, receipt_id=rid, entry_id=eid, delta_vnd=delta,
        quote=f"{rid} ({r_s}) - {eid} ({l_s}) = {d_s}",
    )  # fmt: skip
    ok_m = delta.copy_abs() <= tolerance_vnd
    st_m: _rc.ReconciliationStatus = "matched" if ok_m else "amount_mismatch"
    verb = "khớp với" if ok_m else "lệch số tiền với"
    claim = Claim(
        claim_id=f"C_recon_{calc_ev.evidence_id[14:]}", kind="derived",
        rule_id=_rc.RULE_BANK_RECEIPT_RECONCILIATION,
        text=f"Hóa đơn {rid} ({r_s}) {verb} sao kê {eid} ({l_s}); chênh lệch {d_s}.",
        evidence_ids=[receipt.total_evidence_id, entry.evidence_id, calc_ev.evidence_id],
    )  # fmt: skip
    return _rc.ReconciliationResult(
        status=st_m, matched_entry_id=eid, delta_vnd=delta,
        calc_evidence=(calc_ev,), derived_claim=claim,
    )  # fmt: skip
