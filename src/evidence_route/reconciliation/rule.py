"""Deterministic bank-receipt reconciliation rule stub (human-authored in W-User)."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from evidence_route.reconciliation import contracts as _rc

USER_AUTHORED_RULE_IMPLEMENTED: bool = False


def reconcile_receipt_with_ledger(
    *, run_id: str, receipt: _rc.ReceiptReconSnapshot,
    ledger_entries: Sequence[_rc.LedgerEntrySnapshot],
    tolerance_vnd: Decimal = Decimal("0"), max_date_window_days: int = 3,
) -> _rc.ReconciliationResult:  # fmt: skip
    raise NotImplementedError("User-authored reconciliation rule pending in W-User.")
