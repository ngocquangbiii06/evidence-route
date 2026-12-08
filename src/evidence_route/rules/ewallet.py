"""Deterministic personal e-wallet monthly limit rule (V76 Điều 26)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import EvidenceItem, PremiseNeed, PremiseRequirementKind, ToolResult
from evidence_route.rules.common import (
    _PAYMENT_METHOD_LABELS,
    RULE_EWALLET_MONTHLY_LIMIT,
    RuleOutcome,
    _abstain_outcome,
    _clean_decimal,
    _format_decimal_plain,
    _format_month_from_iso,
    _format_vnd,
    _has_warning,
    _make_calc_evidence,
    _make_derived_claim,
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
_CAP_STD, _CAP_ESS = STANDARD_EWALLET_MONTHLY_CAP_VND, ESSENTIAL_EWALLET_MONTHLY_CAP_VND
_CAP_INFO: dict[bool | None, tuple[Decimal, str, tuple[str, ...]]] = {
    False: (_CAP_STD, "V76 Điều 26 khoản 1", ("1",)),
    True: (_CAP_ESS, "V76 Điều 26 khoản 3", ("3",)),
    None: (_CAP_ESS, "V76 Điều 26 khoản 1, khoản 3", ("1", "3")),
}

_MERCHANT_EXEMPT_PROMPT = (
    "khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán "
    "(ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không"
)
_ESSENTIAL_SERVICE_PROMPT = (
    "giao dịch này thuộc nhóm dịch vụ thiết yếu/đặc thù (viện phí, học phí, điện, nước, "
    "viễn thông, dịch vụ công...) áp dụng hạn mức bổ sung 300.000.000 VND/tháng theo "
    "V76 Điều 26 khoản 3 hay hàng hóa, dịch vụ thông thường áp dụng hạn mức "
    "100.000.000 VND/tháng theo V76 Điều 26 khoản 1"
)
_K_EXEMPT = frozenset({"is_merchant_exempt"})
_K_PRIOR = frozenset({"monthly_prior_spend_vnd"})
_K_ESS = frozenset({"is_essential_service"})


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


def _prior_spend_prompt(month_suffix: str) -> str:
    return (
        "tổng giá trị giao dịch ví điện tử đã thực hiện trước đó trong "
        f"tháng{month_suffix} tại cùng tổ chức cung ứng ví điện tử"
    )


def _missing_ewallet_outcome(question: str, missing: list[str]) -> RuleOutcome:
    return RuleOutcome(
        status="needs_clarification",
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        reason_code="missing_ewallet_premises",
        clarification_question=question,
        missing_premises=missing,
    )


_EWALLET_TOOL = "rules.ewallet_monthly_limit"


def _ewallet_ev(
    run_id: str, metric_key: str, digest_input: str, clause_ref: str,
    value: Decimal | str | None, quote: str, *, unit: str | None = None,
) -> EvidenceItem:  # fmt: skip
    return _make_calc_evidence(
        run_id, "ewallet", metric_key, digest_input, _EWALLET_TOOL, clause_ref, value, quote,
        unit=unit,
    )  # fmt: skip


def _ewallet_premise_ev(
    run_id: str, digest_input: str, clause_ref: str, premises: list[tuple[str, str, str]]
) -> EvidenceItem:
    quote = "; ".join(f"{name}={value} [{source}]" for name, value, source in premises)
    return _ewallet_ev(run_id, "premises", digest_input, clause_ref, None, quote)


def _validate_ewallet_inputs(
    *,
    run_id: str,
    receipt_result: ToolResult,
    legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None,
) -> tuple[_EwalletContext | None, RuleOutcome | None]:
    _validate_run_id(run_id)
    parsed = _parse_premises(premises)
    if (
        review := build_receipt_review_outcome(receipt_result, rule_id=RULE_EWALLET_MONTHLY_LIMIT)
    ) is not None:
        return None, review

    rec_fields = _extract_receipt_fields(receipt_result)
    receipt_total = rec_fields.total
    if receipt_result.status != "ok" or receipt_total is None or receipt_total < 0:
        return None, _abstain_outcome(RULE_EWALLET_MONTHLY_LIMIT, "receipt_unavailable")
    if legal_result is None or legal_result.status != "ok" or not legal_result.evidence:
        return None, _abstain_outcome(RULE_EWALLET_MONTHLY_LIMIT, "legal_evidence_missing")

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


def _missing_parts(ctx: _EwalletContext, mset: set[str], *, ess_first: bool = False) -> list[str]:
    parts = [_ESSENTIAL_SERVICE_PROMPT] if ess_first else []
    if mset & _K_EXEMPT:
        parts.append(_MERCHANT_EXEMPT_PROMPT)
    if mset & _K_PRIOR:
        parts.append(_prior_spend_prompt(ctx.month_suffix))
    if not ess_first and (mset & _K_ESS):
        parts.append(_ESSENTIAL_SERVICE_PROMPT)
    return parts


def _clarify_missing_payment_method(ctx: _EwalletContext, mandatory: list[str]) -> RuleOutcome:
    parts = [
        f"phương thức thanh toán dự kiến cho hóa đơn {ctx.rid_text} "
        "(ví điện tử, chuyển khoản, thẻ hay tiền mặt)",
        *_missing_parts(ctx, set(mandatory)),
    ]
    num = "; ".join(f"({i}) {p}" for i, p in enumerate(parts, start=1))
    q = (
        f"Chưa thể kết luận hạn mức ví điện tử vì hóa đơn {ctx.rid_text} ({ctx.total_fmt}) "
        f"không ghi phương thức thanh toán (payment_method = null). Vui lòng làm rõ: {num}."
    )
    return _missing_ewallet_outcome(q, mandatory)


def _build_exempt_ewallet_outcome(
    ctx: _EwalletContext,
    *,
    digest_input: str,
    verdict_quote: str,
    premises: list[tuple[str, str, str]],
    claim_text: str,
    reason_code: str,
    verdict: str = "within_limit",
    clause_ref: str = "V76 Điều 26 khoản 1",
    clauses: tuple[str, ...] = ("1",),
) -> RuleOutcome:
    legal_evs = _select_legal_evidence(
        ctx.legal_result, doc_prefix="V76", article="26", clauses=clauses
    )
    verdict_ev = _ewallet_ev(
        ctx.run_id, "verdict", digest_input, clause_ref, verdict, verdict_quote
    )
    premise_ev = _ewallet_premise_ev(ctx.run_id, digest_input, clause_ref, premises)
    eids = [verdict_ev.evidence_id, premise_ev.evidence_id, *ctx.rec_eids]
    eids.extend(ev.evidence_id for ev in legal_evs)
    claim = _make_derived_claim(RULE_EWALLET_MONTHLY_LIMIT, claim_text, eids, deduplicate=False)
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


def _clarify_missing_ewallet_premises(ctx: _EwalletContext, missing: list[str]) -> RuleOutcome:
    mset = set(missing)
    if mset & _K_ESS:
        parts = _missing_parts(ctx, mset, ess_first=True)
        head = f"Chưa thể kết luận hạn mức ví điện tử cho hóa đơn {ctx.rid_text} ({ctx.total_fmt})"
        if len(parts) == 1:
            q = f"{head} vì chưa xác định được loại hàng hóa/dịch vụ. Vui lòng làm rõ {parts[0]}."
        else:
            num = "; ".join(f"({i}) {p}" for i, p in enumerate(parts, start=1))
            q = f"{head} vì thiếu dữ kiện áp dụng hạn mức. Vui lòng làm rõ: {num}."
        return _missing_ewallet_outcome(q, missing)
    cap, ref, _ = _CAP_INFO[bool(ctx.resolved_essential)]
    cap_fmt = _format_vnd(cap)
    m_tail = f", đồng thời xác nhận {_MERCHANT_EXEMPT_PROMPT}" if (mset & _K_EXEMPT) else ""
    if mset & _K_PRIOR:
        req = f"Vui lòng cung cấp {_prior_spend_prompt(ctx.month_suffix)}{m_tail}."
        lead = (
            f"Giá trị hóa đơn {ctx.rid_text} là {ctx.total_fmt} (dưới hạn mức {cap_fmt}/tháng "
            f"theo {ref}) nên chưa thể kết luận nếu thiếu tổng chi trước đó trong tháng."
            if ctx.receipt_total <= cap
            else f"Hóa đơn {ctx.rid_text} có giá trị {ctx.total_fmt} (so với hạn mức "
            f"{cap_fmt}/tháng theo {ref}), nhưng thiếu dữ kiện lũy kế tháng để kết luận."
        )
        return _missing_ewallet_outcome(f"{lead} {req}", missing)
    return _missing_ewallet_outcome(
        f"Hóa đơn {ctx.rid_text} ({ctx.total_fmt}) thanh toán qua ví điện tử; vui lòng xác nhận "
        f"{_MERCHANT_EXEMPT_PROMPT} trước khi kết luận về hạn mức {cap_fmt}/tháng.",
        missing,
    )


def _ewallet_premises(
    ctx: _EwalletContext, is_essential: bool | None, prior_spend: Decimal | None = None
) -> list[tuple[str, str, str]]:
    prems: list[tuple[str, str, str]] = [ctx.method_premise]
    if ctx.parsed.is_merchant_exempt is False:
        prems.append(("merchant_contract_exempt", "false", "user_stated"))
    if prior_spend is not None:
        prems.append(("monthly_prior_spend_vnd", _format_decimal_plain(prior_spend), "user_stated"))
    if is_essential is not None:
        src = "user_stated" if ctx.parsed.is_essential_service is not None else "receipt_inferred"
        prems.append(("essential_service", "true" if is_essential else "false", src))
    return prems


def _compute_ewallet_limit_outcome(
    ctx: _EwalletContext, *, is_essential: bool | None, prior_spend_raw: Decimal
) -> RuleOutcome:
    prior_spend = _clean_decimal(prior_spend_raw)
    cumulative = _clean_decimal(ctx.receipt_total + prior_spend)
    within_std = is_essential is None and cumulative <= _CAP_STD
    cap, clause_ref, clauses = _CAP_INFO[False if within_std else is_essential]
    excess = (
        Decimal(0) if is_essential is None else _clean_decimal(max(Decimal(0), cumulative - cap))
    )
    is_ok = within_std or (is_essential is not None and cumulative <= cap)
    verdict = "within_limit" if is_ok else "exceeds_limit"

    legal_evs = _select_legal_evidence(
        ctx.legal_result, doc_prefix="V76", article="26", clauses=clauses
    )
    digest = f"{ctx.run_id}:{ctx.rid_text}:{ctx.receipt_total}:{prior_spend}:{cap}:{clause_ref}"
    cum_q = f"cumulative_month_spend_vnd = {ctx.receipt_total} + {prior_spend} = {cumulative} VND"
    calc_items = [_ewallet_ev(ctx.run_id, "cum", digest, clause_ref, cumulative, cum_q, unit="VND")]
    if excess > 0:
        ex_q = f"limit_excess_vnd = {cumulative} - {cap} = {excess} VND"
        calc_items.append(
            _ewallet_ev(ctx.run_id, "excess", digest, clause_ref, excess, ex_q, unit="VND")
        )
    vq = f"limit_verdict = {verdict} (cap={cap} VND)"
    calc_items.append(_ewallet_ev(ctx.run_id, "verdict", digest, clause_ref, verdict, vq))
    prems = _ewallet_premises(ctx, is_essential, prior_spend)
    calc_items.append(_ewallet_premise_ev(ctx.run_id, digest, clause_ref, prems))

    cap_fmt = _format_vnd(cap)
    prefix = (
        f"Theo {clause_ref}, tổng chi tiêu ví điện tử cá nhân lũy kế trong tháng{ctx.month_suffix} "
        f"là {_format_vnd(cumulative)} (hóa đơn {ctx.rid_text}: {ctx.total_fmt} cộng chi tiêu "
        f"trước đó {_format_vnd(prior_spend)}), "
    )
    if verdict == "exceeds_limit" and excess > 0:
        tail = f"vượt hạn mức tối đa {cap_fmt}/tháng là {_format_vnd(excess)} (exceeds_limit)."
    elif verdict == "exceeds_limit":
        tail = f"đã vượt trần tối đa {cap_fmt}/tháng (exceeds_limit)."
    else:
        tail = f"không vượt hạn mức tối đa {cap_fmt}/tháng (within_limit)."
    eids = [*(ev.evidence_id for ev in calc_items), *ctx.rec_eids]
    eids.extend(ev.evidence_id for ev in legal_evs)
    derived_claim = _make_derived_claim(RULE_EWALLET_MONTHLY_LIMIT, prefix + tail, eids)
    return RuleOutcome(
        status="ok",
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        reason_code=verdict,
        calc_evidence=calc_items,
        derived_claims=[derived_claim],
    )


def _need(key: str, opt: bool, sid: str | None = None) -> PremiseNeed:
    req: PremiseRequirementKind = "optional" if opt else "mandatory"
    return PremiseNeed(key=key, requirement=req, rule_id=RULE_EWALLET_MONTHLY_LIMIT, step_id=sid)


def _classify_ewallet_active(
    p: _ParsedPremises, ess: bool | None, amt: Decimal | None, exact: bool, sid: str | None
) -> tuple[PremiseNeed, ...]:
    prior = None if p.monthly_prior_spend_invalid else p.monthly_prior_spend_vnd
    cum = (amt + prior) if (amt is not None and prior is not None) else None
    under_100 = cum is not None and cum <= _CAP_STD
    over_300_tx = amt is not None and amt > _CAP_ESS
    over_100_reg = ess is False and amt is not None and amt > _CAP_STD
    no_ex = not exact and not p.monthly_prior_spend_invalid
    dom_300 = no_ex and (over_300_tx or (cum is not None and cum > _CAP_ESS))
    specs = (
        (p.is_merchant_exempt is None, "is_merchant_exempt", under_100),
        (prior is None, "monthly_prior_spend_vnd", no_ex and (over_300_tx or over_100_reg)),
        (ess is None, "is_essential_service", under_100 or dom_300),
    )
    return tuple(_need(k, opt, sid) for m, k, opt in specs if m)


def _classify_ewallet_core(
    method: str | None,
    p: _ParsedPremises,
    ess: bool | None,
    amt: Decimal | None,
    exact: bool,
    sid: str | None = None,
) -> tuple[PremiseNeed, ...]:
    tail: list[str] = []
    if p.monthly_prior_spend_vnd is None or p.monthly_prior_spend_invalid:
        tail.append("monthly_prior_spend_vnd")
    if ess is None:
        tail.append("is_essential_service")
    if method is not None and method != "e_wallet":
        keys = [*(["is_merchant_exempt"] if p.is_merchant_exempt is None else ()), *tail]
        return tuple(_need(k, True, sid) for k in keys)
    if method == "e_wallet":
        if p.is_merchant_exempt is True:
            return tuple(_need(k, True, sid) for k in tail)
        return _classify_ewallet_active(p, ess, amt, exact, sid)
    over_300 = (
        amt is not None and amt > _CAP_ESS and not exact and not p.monthly_prior_spend_invalid
    )
    t_opt = p.is_merchant_exempt is True or over_300
    head = [_need("payment_method", False, sid)]
    if p.is_merchant_exempt is None:
        head.append(_need("is_merchant_exempt", False, sid))
    return (*head, *(_need(k, t_opt, sid) for k in tail))


def classify_ewallet_premise_needs(
    *,
    receipt_result: ToolResult | None = None,
    premises: Mapping[str, Any] | BaseModel | None = None,
    amount_vnd: Decimal | None = None,
    needs_exact_excess: bool = False,
    step_id: str | None = None,
) -> tuple[PremiseNeed, ...]:
    """Classify mandatory vs optional PremiseNeed entries for V76 Điều 26 e-wallet cap."""
    p = _parse_premises(premises)
    eff_total, eff_method, ess = amount_vnd, p.payment_method_override, p.is_essential_service
    if receipt_result is not None:
        if receipt_result.status == "review":
            miss_tot = _has_warning(receipt_result, "total_missing")
            return (_need("receipt_total", False, step_id),) if miss_tot else ()
        rec = _extract_receipt_fields(receipt_result)
        eff_total = rec.total if amount_vnd is None else amount_vnd
        eff_method = p.payment_method_override or rec.payment_method
        ess = _infer_essential_service_from_receipt(receipt_result) if ess is None else ess
    return _classify_ewallet_core(eff_method, p, ess, eff_total, needs_exact_excess, step_id)


def _build_single_tx_exceeds_outcome(ctx: _EwalletContext) -> RuleOutcome:
    cap, ref, cl = _CAP_INFO[ctx.resolved_essential]
    text = (
        f"Riêng giao dịch hóa đơn {ctx.rid_text} ({ctx.total_fmt}) đã vượt mức trần "
        f"{_format_vnd(cap)}/tháng theo {ref}, nên vượt hạn mức không phụ thuộc lũy kế "
        "trước đó (exceeds_limit)."
    )
    return _build_exempt_ewallet_outcome(
        ctx,
        digest_input=f"{ctx.run_id}:{ctx.rid_text}:dom_single:{ctx.receipt_total}:{cap}",
        verdict_quote=f"receipt_total={ctx.receipt_total} > cap={cap} VND (exceeds_limit)",
        premises=_ewallet_premises(ctx, ctx.resolved_essential),
        claim_text=text,
        reason_code="exceeds_limit",
        verdict="exceeds_limit",
        clause_ref=ref,
        clauses=cl,
    )


def evaluate_ewallet_monthly_limit(
    *,
    run_id: str,
    receipt_result: ToolResult,
    legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None = None,
    needs_exact_excess: bool = False,
) -> RuleOutcome:
    """Deterministically evaluate personal e-wallet monthly limit compliance under V76 Điều 26."""
    ctx, early = _validate_ewallet_inputs(
        run_id=run_id, receipt_result=receipt_result, legal_result=legal_result, premises=premises
    )
    if early is not None or ctx is None:
        assert early is not None
        return early
    needs = _classify_ewallet_core(
        ctx.effective_method,
        ctx.parsed,
        ctx.resolved_essential,
        ctx.receipt_total,
        needs_exact_excess,
    )
    mandatory = [n.key for n in needs if n.requirement == "mandatory"]
    if ctx.effective_method is None:
        return _clarify_missing_payment_method(ctx, mandatory)
    if ctx.effective_method != "e_wallet" or ctx.parsed.is_merchant_exempt is True:
        return (
            _build_non_ewallet_exempt_outcome(ctx)
            if ctx.effective_method != "e_wallet"
            else _build_merchant_exempt_outcome(ctx)
        )
    if mandatory:
        return _clarify_missing_ewallet_premises(ctx, mandatory)
    prior = ctx.parsed.monthly_prior_spend_vnd
    if prior is not None:
        return _compute_ewallet_limit_outcome(
            ctx, is_essential=ctx.resolved_essential, prior_spend_raw=prior
        )
    return _build_single_tx_exceeds_outcome(ctx)
