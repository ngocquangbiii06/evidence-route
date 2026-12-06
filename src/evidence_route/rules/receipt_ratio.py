"""Deterministic receipt-to-BI-segment revenue percentage ratio rule."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from evidence_route.contracts import Claim, EvidenceItem, ToolResult
from evidence_route.rules.common import (
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RULES_SOURCE_VERSION,
    RuleOutcome,
    _extract_bi_revenue,
    _format_bi_scope_desc,
    _format_decimal_plain,
    _format_ratio_decimal,
    _format_vnd,
    _make_calc_evidence_id,
    _validate_run_id,
)
from evidence_route.rules.receipt_helpers import _extract_receipt_fields


@dataclass(frozen=True)
class _RatioInputs:
    receipt_id: str | None
    receipt_total: Decimal
    segment_revenue: Decimal
    bi_evs: list[EvidenceItem]


def _validate_ratio_inputs(
    receipt_result: ToolResult,
    bi_result: ToolResult,
) -> tuple[_RatioInputs | None, RuleOutcome | None]:
    if receipt_result.status == "review":
        return None, RuleOutcome(
            status="abstained",
            rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
            reason_code="receipt_requires_review",
        )

    rec_fields = _extract_receipt_fields(receipt_result)
    receipt_total = rec_fields.total
    if receipt_result.status != "ok" or receipt_total is None or receipt_total < 0:
        return None, RuleOutcome(
            status="abstained",
            rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
            reason_code="receipt_unavailable",
        )

    if bi_result.status != "ok":
        return None, RuleOutcome(
            status="abstained",
            rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
            reason_code="bi_revenue_insufficient",
        )

    segment_revenue, bi_evs = _extract_bi_revenue(bi_result)
    if segment_revenue is None or segment_revenue <= 0 or not bi_evs:
        return None, RuleOutcome(
            status="abstained",
            rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
            reason_code="bi_revenue_insufficient",
        )

    return (
        _RatioInputs(
            receipt_id=rec_fields.receipt_id,
            receipt_total=receipt_total,
            segment_revenue=segment_revenue,
            bi_evs=bi_evs,
        ),
        None,
    )


def evaluate_receipt_to_segment_revenue_ratio(
    *,
    run_id: str,
    receipt_result: ToolResult,
    bi_result: ToolResult,
) -> RuleOutcome:
    """Deterministically compute exact percentage ratio of a verified receipt to BI revenue."""
    _validate_run_id(run_id)
    inputs, early_outcome = _validate_ratio_inputs(receipt_result, bi_result)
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

    ratio_ev = EvidenceItem(
        evidence_id=_make_calc_evidence_id("ratio", "pct", digest_base),
        run_id=run_id,
        agent="rules",
        tool="rules.receipt_to_segment_revenue_ratio",
        source_ref=f"receipt:{rid_text}/bi:{segment_tag}",
        source_version=RULES_SOURCE_VERSION,
        value=ratio_val,
        unit="percent",
        quote=(
            f"ratio_pct = ({inputs.receipt_total} * 100) / {inputs.segment_revenue} = {ratio_str}%"
        ),
    )

    rec_total_eids = [
        ev.evidence_id for ev in receipt_result.evidence if ev.evidence_id.endswith("_total")
    ] or [ev.evidence_id for ev in receipt_result.evidence]
    evidence_ids = [
        ratio_ev.evidence_id,
        *rec_total_eids,
        *(ev.evidence_id for ev in inputs.bi_evs),
    ]
    total_fmt = _format_vnd(inputs.receipt_total)
    rev_fmt = _format_vnd(inputs.segment_revenue)
    claim = Claim(
        claim_id=f"claim_{RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO}",
        kind="derived",
        text=(
            f"Giá trị hóa đơn {rid_text} là {total_fmt}, chiếm {ratio_str}% "
            f"tổng doanh thu {segment_desc} ({rev_fmt})."
        ),
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    )
    return RuleOutcome(
        status="ok",
        rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
        reason_code="ratio_computed",
        calc_evidence=[ratio_ev],
        derived_claims=[claim],
    )
