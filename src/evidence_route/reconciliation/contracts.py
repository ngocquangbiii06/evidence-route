"""Frozen contracts and deterministic helpers for bank-receipt reconciliation (v3.3)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BeforeValidator, ValidationError, model_validator

from evidence_route import contracts as _c

RULE_BANK_RECEIPT_RECONCILIATION: str = "bank_receipt_reconciliation"
RECONCILIATION_SOURCE_VERSION: str = "v3.3-reconcile-1"
ReconciliationStatus = Literal[
    "matched", "amount_mismatch", "missing_ledger_entry",
    "ambiguous_ledger_match", "needs_clarification",
]  # fmt: skip
PAYMENT_METHOD_TO_LEDGER_CHANNEL: dict[str, str] = {
    "bank_transfer": "BankTransfer", "e_wallet": "EWallet", "card": "Card"}  # fmt: skip


def _parse_finite_decimal(raw: Any, *, strict: bool = False) -> Decimal:
    allowed: type | tuple[type, ...] = Decimal if strict else (Decimal, int, str)
    if isinstance(raw, bool) or not isinstance(raw, allowed):
        raise ValueError("Value must be a finite Decimal.")
    try:
        val = raw if isinstance(raw, Decimal) else Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid Decimal value: {raw!r}.") from exc
    if not val.is_finite():
        raise ValueError("Decimal value must be finite.")
    return val


def _validate_iso_date(raw: str) -> str:
    if len(raw) != 10 or raw[4] != "-" or raw[7] != "-":
        raise ValueError(f"Date must use YYYY-MM-DD, got {raw!r}.")
    return date.fromisoformat(raw).isoformat()


def _validate_bi_id(val: str) -> str:
    if val[:6] != "EV_BI_":
        raise ValueError(f"Ledger evidence_id must start with EV_BI_, got {val!r}.")
    return val


def _opt_str(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


FiniteDecimal = Annotated[Decimal, BeforeValidator(_parse_finite_decimal)]
IsoDateStr = Annotated[str, AfterValidator(_validate_iso_date)]


class ReceiptReconSnapshot(_c.ContractModel):
    receipt_id: _c.NonEmptyStr
    total_vnd: FiniteDecimal
    currency: _c.NonEmptyStr = "VND"
    issued_date: IsoDateStr | None = None
    payment_method: str | None = None
    total_evidence_id: _c.EvidenceId

    @model_validator(mode="after")
    def _check_evidence_binding(self) -> ReceiptReconSnapshot:
        expected = f"EV_REC_{self.receipt_id}_total"
        if self.total_evidence_id != expected:
            raise ValueError(f"total_evidence_id must equal {expected!r}.")
        return self


class LedgerEntrySnapshot(_c.ContractModel):
    entry_id: _c.NonEmptyStr
    booking_date: IsoDateStr
    amount_vnd: FiniteDecimal
    channel: _c.NonEmptyStr
    reference_receipt_id: str | None = None
    evidence_id: Annotated[_c.EvidenceId, AfterValidator(_validate_bi_id)]


class ReconciliationResult(_c.ContractModel):
    status: ReconciliationStatus
    matched_entry_id: str | None = None
    delta_vnd: FiniteDecimal | None = None
    calc_evidence: tuple[_c.EvidenceItem, ...] = ()
    derived_claim: _c.Claim | None = None
    clarification_question: str | None = None

    def _validate_matched(self) -> None:
        claim, rule = self.derived_claim, RULE_BANK_RECEIPT_RECONCILIATION
        if not _opt_str(self.matched_entry_id) or self.delta_vnd is None:
            raise ValueError(f"status={self.status!r} requires matched_entry_id and delta_vnd.")
        if self.status == "amount_mismatch" and self.delta_vnd == Decimal("0"):
            raise ValueError("status='amount_mismatch' requires non-zero delta_vnd.")
        if len(self.calc_evidence) != 1 or self.calc_evidence[0].agent != "rules":
            raise ValueError(f"status={self.status!r} requires 1 rules calc_evidence item.")
        calc = self.calc_evidence[0]
        if calc.value != self.delta_vnd or self.clarification_question is not None:
            raise ValueError("calc_evidence.value must match delta_vnd without clarification.")
        if claim is None or claim.kind != "derived" or claim.rule_id != rule:
            raise ValueError("matched/amount_mismatch requires a derived reconciliation claim.")
        eids = claim.evidence_ids
        has_rec = any(eid[:7] == "EV_REC_" for eid in eids)
        has_bi = any(eid[:6] == "EV_BI_" for eid in eids)
        if not any(eid == calc.evidence_id for eid in eids) or not has_rec or not has_bi:
            raise ValueError("derived_claim must cite calc_evidence[0], EV_REC_*, and EV_BI_*.")

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> ReconciliationResult:
        if self.status == "matched" or self.status == "amount_mismatch":
            self._validate_matched()
            return self
        extras = (self.matched_entry_id, self.delta_vnd, self.derived_claim)
        if any(x is not None for x in extras) or self.calc_evidence:
            raise ValueError(f"status={self.status!r} forbids match, delta, evidence, claim.")
        if self.status == "needs_clarification":
            if (_opt_str(self.clarification_question) or "")[-1:] != "?":
                raise ValueError("needs_clarification requires a question ending with '?'.")
        elif self.clarification_question is not None:
            raise ValueError(f"status={self.status!r} forbids clarification_question.")
        return self


def _exact_decimal_str(val: Decimal) -> str:
    """Exact canonical decimal string via as_tuple(), independent of context precision."""
    sign, digits, exp = val.as_tuple()
    raw = "".join(str(d) for d in digits).lstrip("0")
    if not raw or not isinstance(exp, int):
        return "0"
    if exp >= 0:
        mag = raw + ("0" * exp)
    else:
        split = len(raw) + exp
        int_p = raw[:split] if split > 0 else "0"
        frac = (raw[split:] if split > 0 else ("0" * -split) + raw).rstrip("0")
        mag = f"{int_p}.{frac}" if frac else int_p
    return f"-{mag}" if sign else mag


def format_vnd_amount(amount: Decimal) -> str:
    """Format finite Decimal as Vietnamese VND ('.' thousands, ',' fraction)."""
    exact = _exact_decimal_str(_parse_finite_decimal(amount, strict=True))
    if exact == "0":
        return "0 VND"
    neg = exact[0] == "-"
    int_p, dot, frac = (exact[1:] if neg else exact).partition(".")
    rem = len(int_p) % 3
    groups = ([int_p[:rem]] if rem else []) + [int_p[i : i + 3] for i in range(rem, len(int_p), 3)]
    grouped = ("-" if neg else "") + ".".join(groups)
    return f"{grouped},{frac} VND" if dot and frac else f"{grouped} VND"


def make_reconciliation_calc_evidence(
    *, run_id: str, receipt_id: str, entry_id: str, delta_vnd: Decimal, quote: str,
) -> _c.EvidenceItem:  # fmt: skip
    """Construct deterministic ``EV_CALC_recon_<sha256_24>`` evidence for reconciliation."""
    if not _opt_str(receipt_id) or not _opt_str(entry_id):
        raise ValueError("receipt_id and entry_id must be non-empty strings.")
    delta = _parse_finite_decimal(delta_vnd, strict=True)
    d_str = _exact_decimal_str(delta)
    raw = json.dumps([run_id, receipt_id, entry_id, d_str], ensure_ascii=False).encode("utf-8")
    return _c.EvidenceItem(
        evidence_id=f"EV_CALC_recon_{hashlib.sha256(raw).hexdigest()[:24]}", run_id=run_id,
        agent="rules", tool=RULE_BANK_RECEIPT_RECONCILIATION,
        source_ref=f"reconcile:{receipt_id}:{entry_id}",
        source_version=RECONCILIATION_SOURCE_VERSION, value=delta, unit="VND", quote=quote,
    )  # fmt: skip


def _total_ev_matches(ev: _c.EvidenceItem, data: Mapping[str, Any], currency: str) -> bool:
    if not isinstance(ev.value, Decimal) or not ev.value.is_finite():
        return False
    if _opt_str(ev.unit) != currency:
        return False
    if "currency" in data and data.get("currency") is not None:
        if _opt_str(data.get("currency")) != currency:
            return False
    if (data_total := data.get("total")) is None:
        return "total" not in data
    try:
        return ev.value == _parse_finite_decimal(data_total)
    except ValueError:
        return False


def extract_receipt_recon_snapshot(result: _c.ToolResult) -> ReceiptReconSnapshot | None:
    """Extract a ``ReceiptReconSnapshot`` from an ``ok`` receipt ``ToolResult``."""
    if result.status != "ok" or not isinstance(result.data, Mapping):
        return None
    rid = _opt_str(result.data.get("receipt_id"))
    expected = f"EV_REC_{rid}_total" if rid is not None else ""
    total_ev = next((ev for ev in result.evidence if ev.evidence_id == expected), None)
    if rid is None or total_ev is None or (currency := _opt_str(total_ev.unit)) is None:
        return None
    if not _total_ev_matches(total_ev, result.data, currency) or not isinstance(
        total_ev.value, Decimal
    ):
        return None
    try:
        return ReceiptReconSnapshot(
            receipt_id=rid, total_vnd=total_ev.value, currency=currency,
            issued_date=_opt_str(result.data.get("issued_date")),
            payment_method=_opt_str(result.data.get("payment_method")),
            total_evidence_id=total_ev.evidence_id,
        )  # fmt: skip
    except (ValidationError, ValueError):
        return None
