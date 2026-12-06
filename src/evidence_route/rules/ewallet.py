"""Deterministic personal e-wallet monthly limit rule (V76 Điều 26)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.rules.common import (
    RULE_EWALLET_MONTHLY_LIMIT,
    RULES_SOURCE_VERSION,
    RuleOutcome,
    _format_month_from_iso,
    _format_vnd,
    _make_calc_evidence_id,
    _parse_premises,
    _ParsedPremises,
    _validate_run_id,
)
from evidence_route.rules.receipt_helpers import (
    _extract_receipt_fields,
    _infer_essential_service_from_receipt,
    _select_receipt_premise_eids,
    build_receipt_review_outcome,
)

STANDARD_EWALLET_MONTHLY_CAP_VND = Decimal("100000000")
ESSENTIAL_EWALLET_MONTHLY_CAP_VND = Decimal("300000000")


@dataclass(frozen=True)
class _EwalletContext:
    run_id: str
    legal_result: ToolResult
    parsed: _ParsedPremises
    receipt_total: Decimal
    rid_text: str
    total_fmt: str
    month_suffix: str
    effective_method: str | None
    method_premise: tuple[str, str, str]
    rec_eids: list[str]
    resolved_essential: bool | None


def _make_ewallet_calc_evidence(
    *,
    run_id: str,
    metric_key: str,
    digest_input: str,
    clause_ref: str,
    value: Decimal | str | None,
    quote: str,
    unit: str | None = None,
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=_make_calc_evidence_id("ewallet", metric_key, digest_input),
        run_id=run_id,
        agent="rules",
        tool="rules.ewallet_monthly_limit",
        source_ref=clause_ref,
        source_version=RULES_SOURCE_VERSION,
        value=value,
        unit=unit,
        quote=quote,
    )


def _build_ewallet_premise_evidence(
    *,
    run_id: str,
    digest_input: str,
    clause_ref: str,
    premises: list[tuple[str, str, str]],
) -> EvidenceItem:
    """Record which premises a derived e-wallet verdict used and where each one came from."""
    quote = "; ".join(f"{name}={value} [{source}]" for name, value, source in premises)
    return _make_ewallet_calc_evidence(
        run_id=run_id,
        metric_key="premises",
        digest_input=digest_input,
        clause_ref=clause_ref,
        value=None,
        unit=None,
        quote=quote,
    )


def _validate_ewallet_inputs(
    *,
    run_id: str,
    receipt_result: ToolResult,
    legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None,
) -> tuple[_EwalletContext | None, RuleOutcome | None]:
    _validate_run_id(run_id)
    parsed = _parse_premises(premises)

    review_outcome = build_receipt_review_outcome(
        receipt_result,
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
    )
    if review_outcome is not None:
        return None, review_outcome

    rec_fields = _extract_receipt_fields(receipt_result)
    receipt_total = rec_fields.total
    if receipt_result.status != "ok" or receipt_total is None or receipt_total < 0:
        return None, RuleOutcome(
            status="abstained",
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
            reason_code="receipt_unavailable",
        )

    if legal_result is None or legal_result.status != "ok" or not legal_result.evidence:
        return None, RuleOutcome(
            status="abstained",
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
            reason_code="legal_evidence_missing",
        )

    month_str = _format_month_from_iso(rec_fields.issued_date)
    effective_method = parsed.payment_method_override or rec_fields.payment_method
    resolved_essential = (
        parsed.is_essential_service
        if parsed.is_essential_service is not None
        else _infer_essential_service_from_receipt(receipt_result)
    )
    ctx = _EwalletContext(
        run_id=run_id,
        legal_result=legal_result,
        parsed=parsed,
        receipt_total=receipt_total,
        rid_text=rec_fields.receipt_id or "đính kèm",
        total_fmt=_format_vnd(receipt_total),
        month_suffix=f" {month_str}" if month_str else "",
        effective_method=effective_method,
        method_premise=(
            "payment_method",
            str(effective_method),
            "user_stated" if parsed.payment_method_override else "receipt",
        ),
        rec_eids=_select_receipt_premise_eids(receipt_result),
        resolved_essential=resolved_essential,
    )
    return ctx, None


def _clarify_missing_payment_method(ctx: _EwalletContext) -> RuleOutcome:
    missing: list[str] = ["payment_method"]
    question_parts: list[str] = [
        f"(1) phương thức thanh toán dự kiến cho hóa đơn {ctx.rid_text} "
        "(ví điện tử, chuyển khoản, thẻ hay tiền mặt)"
    ]
    idx = 2
    if ctx.parsed.is_merchant_exempt is None:
        missing.append("is_merchant_exempt")
        question_parts.append(
            f"({idx}) khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận "
            "thanh toán (ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không"
        )
        idx += 1
    if ctx.parsed.monthly_prior_spend_vnd is None:
        missing.append("monthly_prior_spend_vnd")
        question_parts.append(
            f"({idx}) tổng giá trị giao dịch ví điện tử đã thực hiện trước đó trong "
            f"tháng{ctx.month_suffix} tại cùng tổ chức cung ứng ví điện tử"
        )
        idx += 1
    if ctx.resolved_essential is None:
        missing.append("is_essential_service")
        question_parts.append(
            f"({idx}) giao dịch này thuộc nhóm dịch vụ thiết yếu/đặc thù (viện phí, học phí, "
            "điện, nước, viễn thông, dịch vụ công...) áp dụng hạn mức bổ sung "
            "300.000.000 VND/tháng theo V76 Điều 26 khoản 3 hay hàng hóa, dịch vụ thông "
            "thường áp dụng hạn mức 100.000.000 VND/tháng theo V76 Điều 26 khoản 1"
        )
    return RuleOutcome(
        status="needs_clarification",
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        reason_code="missing_ewallet_premises",
        clarification_question=(
            f"Chưa thể kết luận hạn mức ví điện tử vì hóa đơn {ctx.rid_text} ({ctx.total_fmt}) "
            "không ghi phương thức thanh toán (payment_method = null). Vui lòng làm rõ: "
            + "; ".join(question_parts)
            + "."
        ),
        missing_premises=missing,
    )
