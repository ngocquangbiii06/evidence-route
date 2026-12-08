"""Deterministic receipt-to-BI-segment revenue percentage ratio rule."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.rules.common import (
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RuleOutcome,
    _abstain_outcome,
    _extract_bi_period_bounds,
    _extract_bi_revenue,
    _extract_bi_scope,
    _format_bi_scope_desc,
    _format_decimal_plain,
    _format_ratio_decimal,
    _format_vnd,
    _make_calc_evidence,
    _make_derived_claim,
    _normalize_payment_method,
    _parse_iso_ymd,
    _validate_run_id,
)
from evidence_route.rules.receipt_helpers import _extract_receipt_fields

_PM_TO_BI_CHANNEL: dict[str, str] = {
    "e_wallet": "EWallet",
    "bank_transfer": "BankTransfer",
    "card": "Card",
}


@dataclass(frozen=True)
class _RatioInputs:
    receipt_id: str | None
    receipt_total: Decimal
    segment_revenue: Decimal
    bi_evs: list[EvidenceItem]


def _receipt_currency(receipt_result: ToolResult) -> str | None:
    for ev in receipt_result.evidence:
        parts = ev.evidence_id.split("_")
        if parts[-1] == "currency" and isinstance(ev.value, str) and ev.value.strip():
            return ev.value.strip().upper()
    for ev in receipt_result.evidence:
        parts = ev.evidence_id.split("_")
        if parts[-1] == "total" and isinstance(ev.unit, str) and ev.unit.strip():
            return ev.unit.strip().upper()
    raw = receipt_result.data.get("currency") if isinstance(receipt_result.data, Mapping) else None
    return raw.strip().upper() if isinstance(raw, str) and raw.strip() else None


def _bi_currency(bi_evs: Sequence[EvidenceItem], scope: Mapping[str, Any] | None) -> str | None:
    for ev in bi_evs:
        if isinstance(ev.unit, str) and ev.unit.strip():
            return ev.unit.strip().upper()
    raw = scope.get("unit") if isinstance(scope, Mapping) else None
    return raw.strip().upper() if isinstance(raw, str) and raw.strip() else None


def _channel_filter_values(scope: Mapping[str, Any] | None) -> set[str]:
    filters = scope.get("filters") if isinstance(scope, Mapping) else None
    if not isinstance(filters, Mapping):
        return set()
    raw_ch = filters.get("Channel")
    if isinstance(raw_ch, str):
        return {raw_ch.strip()} if raw_ch.strip() else set()
    if isinstance(raw_ch, Sequence) and not isinstance(raw_ch, bytes):
        return {str(x).strip() for x in raw_ch if x is not None and str(x).strip()}
    return set()


def _check_ratio_compatibility(
    receipt_result: ToolResult,
    bi_result: ToolResult,
    bi_evs: Sequence[EvidenceItem],
    *,
    issued_date: str | None,
    payment_method: str | None,
) -> RuleOutcome | None:
    rule_id = RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
    scope = _extract_bi_scope(bi_result)
    rec_cur, bi_cur = _receipt_currency(receipt_result), _bi_currency(bi_evs, scope)
    if (rec_cur is not None and rec_cur != "VND") or (bi_cur is not None and bi_cur != "VND"):
        return _abstain_outcome(rule_id, "currency_mismatch")

    bi_start, bi_end = _extract_bi_period_bounds(bi_result)
    if bi_start is not None or bi_end is not None:
        ds, de, dr = _parse_iso_ymd(bi_start), _parse_iso_ymd(bi_end), _parse_iso_ymd(issued_date)
        if ds is None or de is None or ds >= de or dr is None or not (ds <= dr < de):
            return _abstain_outcome(rule_id, "ratio_period_mismatch")

    channels = _channel_filter_values(scope)
    if channels and payment_method is not None:
        mapped = _PM_TO_BI_CHANNEL.get(payment_method)
        if mapped is None or mapped not in channels:
            return _abstain_outcome(rule_id, "ratio_channel_mismatch")
    return None


def _validate_ratio_inputs(
    receipt_result: ToolResult,
    bi_result: ToolResult,
    *,
    payment_method_override: str | None = None,
) -> tuple[_RatioInputs | None, RuleOutcome | None]:
    rule_id = RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
    raw_mm = (
        receipt_result.data.get("mismatch_fields")
        if isinstance(receipt_result.data, Mapping)
        else None
    )
    has_mm = bool(
        isinstance(raw_mm, Sequence)
        and not isinstance(raw_mm, str | bytes)
        and any(isinstance(x, str) and x.strip() for x in raw_mm)
    )
    if receipt_result.status == "review" or has_mm:
        return None, _abstain_outcome(rule_id, "receipt_requires_review")

    rec_fields = _extract_receipt_fields(receipt_result)
    if receipt_result.status != "ok" or rec_fields.total is None or rec_fields.total < 0:
        return None, _abstain_outcome(rule_id, "receipt_unavailable")
    if bi_result.status != "ok":
        return None, _abstain_outcome(rule_id, "bi_revenue_insufficient")

    segment_revenue, bi_evs = _extract_bi_revenue(bi_result)
    if segment_revenue is None or segment_revenue <= 0 or not bi_evs:
        return None, _abstain_outcome(rule_id, "bi_revenue_insufficient")

    eff_pm = _normalize_payment_method(payment_method_override) or rec_fields.payment_method
    compat_err = _check_ratio_compatibility(
        receipt_result,
        bi_result,
        bi_evs,
        issued_date=rec_fields.issued_date,
        payment_method=eff_pm,
    )
    if compat_err is not None:
        return None, compat_err
    return _RatioInputs(rec_fields.receipt_id, rec_fields.total, segment_revenue, bi_evs), None


def evaluate_receipt_to_segment_revenue_ratio(
    *,
    run_id: str,
    receipt_result: ToolResult,
    bi_result: ToolResult,
    payment_method_override: str | None = None,
) -> RuleOutcome:
    """Deterministically compute exact percentage ratio of a verified receipt to BI revenue."""
    _validate_run_id(run_id)
    inputs, early_outcome = _validate_ratio_inputs(
        receipt_result, bi_result, payment_method_override=payment_method_override
    )
    if early_outcome is not None or inputs is None:
        assert early_outcome is not None
        return early_outcome

    ratio_val = _format_ratio_decimal(
        (inputs.receipt_total * Decimal(100)) / inputs.segment_revenue
    )
    ratio_str = _format_decimal_plain(ratio_val)
    rid_text = inputs.receipt_id or "đính kèm"
    segment_desc, segment_tag = _format_bi_scope_desc(bi_result)
    digest_base = (
        f"{run_id}:{rid_text}:{inputs.receipt_total}:{inputs.segment_revenue}:{segment_tag}"
    )

    ratio_ev = _make_calc_evidence(
        run_id,
        "ratio",
        "pct",
        digest_base,
        "rules.receipt_to_segment_revenue_ratio",
        f"receipt:{rid_text}/bi:{segment_tag}",
        ratio_val,
        f"ratio_pct = ({inputs.receipt_total} * 100) / {inputs.segment_revenue} = {ratio_str}%",
        unit="percent",
    )
    rec_total_eids = [
        ev.evidence_id for ev in receipt_result.evidence if ev.evidence_id.endswith("_total")
    ] or [ev.evidence_id for ev in receipt_result.evidence]
    total_fmt, rev_fmt = _format_vnd(inputs.receipt_total), _format_vnd(inputs.segment_revenue)
    claim = _make_derived_claim(
        RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
        (
            f"Giá trị hóa đơn {rid_text} là {total_fmt}, chiếm {ratio_str}% "
            f"tổng doanh thu {segment_desc} ({rev_fmt})."
        ),
        [ratio_ev.evidence_id, *rec_total_eids, *(ev.evidence_id for ev in inputs.bi_evs)],
        scope_key=f"{rid_text}:{segment_tag}",
    )
    return RuleOutcome(
        status="ok",
        rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
        reason_code="ratio_computed",
        calc_evidence=[ratio_ev],
        derived_claims=[claim],
    )
