"""Deterministic personal e-wallet monthly limit rule (V76 Điều 26)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import Claim, EvidenceItem, ToolResult
from evidence_route.rules.common import (
    _PAYMENT_METHOD_LABELS,
    RULE_EWALLET_MONTHLY_LIMIT,
    RULES_SOURCE_VERSION,
    RuleOutcome,
    _format_month_from_iso,
    _format_vnd,
    _make_calc_evidence_id,
    _parse_premises,
    _ParsedPremises,
    _select_legal_evidence,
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


def _build_exempt_ewallet_outcome(
    ctx: _EwalletContext,
    *,
    digest_input: str,
    verdict_quote: str,
    premises: list[tuple[str, str, str]],
    claim_text: str,
    reason_code: str,
) -> RuleOutcome:
    clause_ref = "V76 Điều 26 khoản 1"
    legal_evs = _select_legal_evidence(
        ctx.legal_result, doc_prefix="V76", article="26", clauses=("1",)
    )
    verdict_ev = _make_ewallet_calc_evidence(
        run_id=ctx.run_id,
        metric_key="verdict",
        digest_input=digest_input,
        clause_ref=clause_ref,
        value="within_limit",
        unit=None,
        quote=verdict_quote,
    )
    premise_ev = _build_ewallet_premise_evidence(
        run_id=ctx.run_id,
        digest_input=digest_input,
        clause_ref=clause_ref,
        premises=premises,
    )
    claim = Claim(
        claim_id=f"claim_{RULE_EWALLET_MONTHLY_LIMIT}",
        kind="derived",
        text=claim_text,
        evidence_ids=[
            verdict_ev.evidence_id,
            premise_ev.evidence_id,
            *ctx.rec_eids,
            *(ev.evidence_id for ev in legal_evs),
        ],
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
    )
    return RuleOutcome(
        status="ok",
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        reason_code=reason_code,
        calc_evidence=[verdict_ev, premise_ev],
        derived_claims=[claim],
    )


def _build_non_ewallet_exempt_outcome(ctx: _EwalletContext) -> RuleOutcome:
    method = str(ctx.effective_method)
    clause_ref = "V76 Điều 26 khoản 1"
    method_label = _PAYMENT_METHOD_LABELS.get(method, method)
    return _build_exempt_ewallet_outcome(
        ctx,
        digest_input=f"{ctx.run_id}:{ctx.rid_text}:non_ewallet:{method}",
        verdict_quote=f"payment_method={method} exempt from personal e-wallet cap",
        premises=[ctx.method_premise],
        claim_text=(
            f"Hóa đơn {ctx.rid_text} trị giá {ctx.total_fmt} thanh toán bằng {method_label}, "
            "không qua ví điện tử cá nhân nên không thuộc phạm vi hạn mức giao dịch ví điện tử "
            f"hàng tháng theo {clause_ref} (within_limit)."
        ),
        reason_code="non_ewallet_payment_exempt",
    )


def _build_merchant_exempt_outcome(ctx: _EwalletContext) -> RuleOutcome:
    clause_ref = "V76 Điều 26 khoản 1"
    return _build_exempt_ewallet_outcome(
        ctx,
        digest_input=f"{ctx.run_id}:{ctx.rid_text}:merchant_exempt",
        verdict_quote="merchant_contract_exempt=True under V76 Điều 26 khoản 1",
        premises=[ctx.method_premise, ("merchant_contract_exempt", "true", "user_stated")],
        claim_text=(
            "Khách hàng là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán (ĐVCNTT) nên "
            f"được miễn trừ áp dụng hạn mức giao dịch ví điện tử hàng tháng theo {clause_ref}; "
            f"giao dịch hóa đơn {ctx.rid_text} ({ctx.total_fmt}) không bị giới hạn hạn mức "
            "(within_limit)."
        ),
        reason_code="merchant_contract_exempt",
    )


def _clarify_unknown_service_category(ctx: _EwalletContext, missing: list[str]) -> RuleOutcome:
    clarify_parts: list[str] = [
        "giao dịch này có thuộc nhóm dịch vụ thiết yếu/đặc thù (viện phí, học phí, "
        "điện, nước, viễn thông, dịch vụ công...) áp dụng hạn mức bổ sung "
        "300.000.000 VND/tháng theo V76 Điều 26 khoản 3 hay là hàng hóa, dịch vụ thông "
        "thường áp dụng hạn mức 100.000.000 VND/tháng theo V76 Điều 26 khoản 1"
    ]
    if "is_merchant_exempt" in missing:
        clarify_parts.append(
            "khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán "
            "(ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không"
        )
    if "monthly_prior_spend_vnd" in missing:
        clarify_parts.append(
            "tổng giá trị giao dịch ví điện tử đã thực hiện trước đó trong "
            f"tháng{ctx.month_suffix} tại cùng tổ chức cung ứng ví điện tử"
        )
    if len(clarify_parts) == 1:
        question = (
            f"Chưa thể kết luận hạn mức ví điện tử cho hóa đơn {ctx.rid_text} ({ctx.total_fmt}) "
            "vì chưa xác định được loại hàng hóa/dịch vụ. Vui lòng làm rõ "
            f"{clarify_parts[0]}."
        )
    else:
        numbered = "; ".join(f"({i}) {part}" for i, part in enumerate(clarify_parts, start=1))
        question = (
            f"Chưa thể kết luận hạn mức ví điện tử cho hóa đơn {ctx.rid_text} ({ctx.total_fmt}) "
            f"vì thiếu dữ kiện áp dụng hạn mức. Vui lòng làm rõ: {numbered}."
        )
    return RuleOutcome(
        status="needs_clarification",
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        reason_code="missing_ewallet_premises",
        clarification_question=question,
        missing_premises=missing,
    )


def _clarify_missing_ewallet_premises(ctx: _EwalletContext) -> RuleOutcome:
    missing: list[str] = []
    if ctx.parsed.monthly_prior_spend_vnd is None or ctx.parsed.monthly_prior_spend_invalid:
        missing.append("monthly_prior_spend_vnd")
    if ctx.parsed.is_merchant_exempt is None:
        missing.append("is_merchant_exempt")
    if ctx.resolved_essential is None:
        missing.append("is_essential_service")

    if ctx.resolved_essential is None:
        return _clarify_unknown_service_category(ctx, missing)

    is_essential = ctx.resolved_essential
    cap = ESSENTIAL_EWALLET_MONTHLY_CAP_VND if is_essential else STANDARD_EWALLET_MONTHLY_CAP_VND
    clause_ref = "V76 Điều 26 khoản 3" if is_essential else "V76 Điều 26 khoản 1"
    cap_fmt = _format_vnd(cap)
    merchant_tail = (
        ", đồng thời xác nhận khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận "
        "thanh toán (ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không"
        if ctx.parsed.is_merchant_exempt is None
        else ""
    )

    if "monthly_prior_spend_vnd" in missing:
        if ctx.receipt_total <= cap:
            question = (
                f"Giá trị hóa đơn {ctx.rid_text} là {ctx.total_fmt} (dưới hạn mức "
                f"{cap_fmt}/tháng theo {clause_ref}) nên chưa thể kết luận nếu thiếu tổng chi "
                "trước đó trong tháng. Vui lòng cung cấp tổng giá trị giao dịch ví điện tử đã "
                f"thực hiện trước đó trong tháng{ctx.month_suffix} tại cùng tổ chức cung ứng ví "
                f"điện tử{merchant_tail}."
            )
        else:
            question = (
                f"Hóa đơn {ctx.rid_text} có giá trị {ctx.total_fmt} (so với hạn mức "
                f"{cap_fmt}/tháng theo {clause_ref}), nhưng thiếu dữ kiện lũy kế tháng để kết "
                "luận chính xác. Vui lòng cung cấp tổng giá trị giao dịch ví điện tử đã thực hiện "
                f"trước đó trong tháng{ctx.month_suffix} tại cùng tổ chức cung ứng ví điện tử"
                f"{merchant_tail}."
            )
    else:
        question = (
            f"Hóa đơn {ctx.rid_text} ({ctx.total_fmt}) thanh toán qua ví điện tử; vui lòng xác "
            "nhận khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán "
            "(ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không trước khi "
            f"kết luận về hạn mức {cap_fmt}/tháng."
        )

    return RuleOutcome(
        status="needs_clarification",
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        reason_code="missing_ewallet_premises",
        clarification_question=question,
        missing_premises=missing,
    )
