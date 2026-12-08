"""Deterministic personal e-wallet monthly limit rule (V76 Điều 26)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import EvidenceItem, PremiseNeed, PremiseRequirementKind, ToolResult
from evidence_route.rules import common as _cm
from evidence_route.rules import receipt_helpers as _rh
from evidence_route.rules.common import RULE_EWALLET_MONTHLY_LIMIT, RuleOutcome, _ParsedPremises
from evidence_route.rules.receipt_helpers import _ReceiptFields

_abstain_outcome, _clean_decimal = _cm._abstain_outcome, _cm._clean_decimal
_format_vnd, _format_month_from_iso = _cm._format_vnd, _cm._format_month_from_iso
_parse_premises = _cm._parse_premises
_extract_receipt_fields = _rh._extract_receipt_fields
_infer_essential_service_from_receipt = _rh._infer_essential_service_from_receipt
_select_receipt_premise_eids = _rh._select_receipt_premise_eids

STANDARD_EWALLET_MONTHLY_CAP_VND = Decimal("100000000")
ESSENTIAL_EWALLET_MONTHLY_CAP_VND = Decimal("300000000")
_CAP_STD, _CAP_ESS = STANDARD_EWALLET_MONTHLY_CAP_VND, ESSENTIAL_EWALLET_MONTHLY_CAP_VND
_R_EW = RULE_EWALLET_MONTHLY_LIMIT
_GroupItem = tuple[str | None, ToolResult, ToolResult | None, _ReceiptFields]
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
_K_EXEMPT, _K_PRIOR, _K_ESS = (
    frozenset({"is_merchant_exempt"}), frozenset({"monthly_prior_spend_vnd"}),
    frozenset({"is_essential_service"}),
)  # fmt: skip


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
    group_summary: str | None = None


_EWALLET_TOOL = "rules.ewallet_monthly_limit"
_PRIOR_FMT = (
    "tổng giá trị giao dịch ví điện tử đã thực hiện trước đó trong tháng{m_sfx} "
    "tại cùng tổ chức cung ứng ví điện tử"
)


def _missing_ewallet_outcome(question: str, missing: list[str]) -> RuleOutcome:
    return RuleOutcome(
        status="needs_clarification", rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        reason_code="missing_ewallet_premises",
        clarification_question=question, missing_premises=missing,
    )  # fmt: skip


def _ewallet_ev(
    run_id: str, key: str, dig: str, ref: str, val: Decimal | str | None, quote: str,
    *, unit: str | None = None,
) -> EvidenceItem:  # fmt: skip
    return _cm._make_calc_evidence(
        run_id, "ewallet", key, dig, _EWALLET_TOOL, ref, val, quote, unit=unit
    )


def _sel_v76(leg: ToolResult, run_id: str, clauses: tuple[str, ...] = ()) -> list[EvidenceItem]:
    return _cm._select_statute_evidence(
        leg, run_id, doc_prefix="V76", article="26", clauses=clauses
    )


def _validate_ewallet_inputs(
    *, run_id: str, receipt_result: ToolResult, legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None,
) -> tuple[_EwalletContext | None, RuleOutcome | None]:  # fmt: skip
    _cm._validate_run_id(run_id)
    p = _parse_premises(premises)
    if rev := _rh.build_receipt_review_outcome(receipt_result, rule_id=_R_EW):
        return None, rev
    rf = _extract_receipt_fields(receipt_result)
    if receipt_result.status != "ok" or rf.total is None or rf.total < 0:
        return None, _abstain_outcome(_R_EW, "receipt_unavailable")
    if legal_result is None or legal_result.status != "ok" or not legal_result.evidence:
        return None, _abstain_outcome(_R_EW, "legal_evidence_missing")
    if not _sel_v76(legal_result, run_id):
        return None, _abstain_outcome(_R_EW, "legal_statute_mismatch")
    m_str = _format_month_from_iso(rf.issued_date)
    method = p.payment_method_override or rf.payment_method
    ess = p.is_essential_service
    if ess is None:
        ess = _infer_essential_service_from_receipt(receipt_result)
    src = "user_stated" if p.payment_method_override else "receipt"
    return _EwalletContext(
        run_id=run_id, legal_result=legal_result, parsed=p, receipt_total=rf.total,
        rid_text=rf.receipt_id or "đính kèm", total_fmt=_format_vnd(rf.total),
        month_suffix=f" {m_str}" if m_str else "", effective_method=method,
        method_premise=("payment_method", str(method), src),
        rec_eids=_select_receipt_premise_eids(receipt_result), resolved_essential=ess,
    ), None  # fmt: skip


def _missing_parts(ctx: _EwalletContext, mset: set[str], *, ess_first: bool = False) -> list[str]:
    specs = (
        (ess_first, _ESSENTIAL_SERVICE_PROMPT),
        (bool(mset & _K_EXEMPT), _MERCHANT_EXEMPT_PROMPT),
        (bool(mset & _K_PRIOR), _PRIOR_FMT.format(m_sfx=ctx.month_suffix)),
        (not ess_first and bool(mset & _K_ESS), _ESSENTIAL_SERVICE_PROMPT),
    )
    return [t for ok, t in specs if ok]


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
    ctx: _EwalletContext, *, digest_input: str, verdict_quote: str,
    premises: list[tuple[str, str, str]], claim_text: str, reason_code: str,
    verdict: str = "within_limit", clause_ref: str = "V76 Điều 26 khoản 1",
    clauses: tuple[str, ...] = ("1",), extra_calc: Sequence[EvidenceItem] = (),
) -> RuleOutcome:  # fmt: skip
    leg = _sel_v76(ctx.legal_result, ctx.run_id, clauses)
    pq = "; ".join(f"{n}={v} [{s}]" for n, v, s in premises)
    calc = [
        *extra_calc,
        _ewallet_ev(ctx.run_id, "verdict", digest_input, clause_ref, verdict, verdict_quote),
        _ewallet_ev(ctx.run_id, "premises", digest_input, clause_ref, None, pq),
    ]
    eids = [*(e.evidence_id for e in calc), *ctx.rec_eids, *(e.evidence_id for e in leg)]
    cl = _cm._make_derived_claim(_R_EW, claim_text, eids, deduplicate=bool(extra_calc))
    return RuleOutcome(
        status="ok", rule_id=_R_EW, reason_code=reason_code,
        calc_evidence=calc, derived_claims=[cl],
    )  # fmt: skip


def _build_exemption_outcome(ctx: _EwalletContext, *, merchant: bool) -> RuleOutcome:
    ref = "V76 Điều 26 khoản 1"
    if merchant:
        dig, rc = f"{ctx.run_id}:{ctx.rid_text}:merchant_exempt", "merchant_contract_exempt"
        vq = f"merchant_contract_exempt=True under {ref}"
        prems = [ctx.method_premise, ("merchant_contract_exempt", "true", "user_stated")]
        text = (
            "Khách hàng là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán (ĐVCNTT) nên "
            f"được miễn trừ áp dụng hạn mức giao dịch ví điện tử hàng tháng theo {ref}; "
            f"giao dịch hóa đơn {ctx.rid_text} ({ctx.total_fmt}) không bị giới hạn hạn mức "
            "(within_limit)."
        )
    else:
        m = str(ctx.effective_method)
        lbl = _cm._PAYMENT_METHOD_LABELS.get(m, m)
        dig, rc = f"{ctx.run_id}:{ctx.rid_text}:non_ewallet:{m}", "non_ewallet_payment_exempt"
        vq, prems = f"payment_method={m} exempt from personal e-wallet cap", [ctx.method_premise]
        text = (
            f"Hóa đơn {ctx.rid_text} trị giá {ctx.total_fmt} thanh toán bằng {lbl}, "
            "không qua ví điện tử cá nhân nên không thuộc phạm vi hạn mức giao dịch ví điện tử "
            f"hàng tháng theo {ref} (within_limit)."
        )
    return _build_exempt_ewallet_outcome(
        ctx, digest_input=dig, verdict_quote=vq, premises=prems, claim_text=text, reason_code=rc
    )


def _clarify_missing_ewallet_premises(ctx: _EwalletContext, missing: list[str]) -> RuleOutcome:
    mset = set(missing)
    if mset & _K_ESS:
        parts = _missing_parts(ctx, mset, ess_first=True)
        head = f"Chưa thể kết luận hạn mức ví điện tử cho hóa đơn {ctx.rid_text} ({ctx.total_fmt})"
        if len(parts) == 1:
            q = f"{head} vì chưa xác định được loại hàng hóa/dịch vụ. Vui lòng làm rõ {parts[0]}."
        else:
            num = "; ".join(f"({i}) {p}" for i, p in enumerate(parts, 1))
            q = f"{head} vì thiếu dữ kiện áp dụng hạn mức. Vui lòng làm rõ: {num}."
        return _missing_ewallet_outcome(q, missing)
    cap, ref, _ = _CAP_INFO[bool(ctx.resolved_essential)]
    cap_fmt = _format_vnd(cap)
    m_tail = f", đồng thời xác nhận {_MERCHANT_EXEMPT_PROMPT}" if (mset & _K_EXEMPT) else ""
    if mset & _K_PRIOR:
        req = f"Vui lòng cung cấp {_PRIOR_FMT.format(m_sfx=ctx.month_suffix)}{m_tail}."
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
        prems.append(
            ("monthly_prior_spend_vnd", _cm._format_decimal_plain(prior_spend), "user_stated")
        )
    if is_essential is not None:
        src = "user_stated" if ctx.parsed.is_essential_service is not None else "receipt_inferred"
        prems.append(("essential_service", "true" if is_essential else "false", src))
    return prems


def _compute_ewallet_limit_outcome(
    ctx: _EwalletContext, is_essential: bool | None, prior_spend_raw: Decimal
) -> RuleOutcome:
    prior = _clean_decimal(prior_spend_raw)
    cum = _clean_decimal(ctx.receipt_total + prior)
    w_std = is_essential is None and cum <= _CAP_STD
    cap, ref, clauses = _CAP_INFO[False if w_std else is_essential]
    ex = Decimal(0) if is_essential is None else _clean_decimal(max(Decimal(0), cum - cap))
    ok = w_std or (is_essential is not None and cum <= cap)
    verdict = "within_limit" if ok else "exceeds_limit"
    dig = f"{ctx.run_id}:{ctx.rid_text}:{ctx.receipt_total}:{prior}:{cap}:{ref}"
    p_fmt, bq = _format_vnd(prior), f"{ctx.receipt_total} + {prior} = {cum}"
    if ctx.group_summary:
        cq = (
            f"monthly_receipts_sum_vnd ({ctx.group_summary}) = {ctx.receipt_total} VND; "
            f"cumulative_month_spend_vnd = {bq} VND"
        )
        body = f"gồm các hóa đơn {ctx.group_summary} cộng chi tiêu trước đó {p_fmt}"
    else:
        cq = f"cumulative_month_spend_vnd = {bq} VND"
        body = f"hóa đơn {ctx.rid_text}: {ctx.total_fmt} cộng chi tiêu trước đó {p_fmt}"
    extra = [_ewallet_ev(ctx.run_id, "cum", dig, ref, cum, cq, unit="VND")]
    if ex > 0:
        ex_q = f"limit_excess_vnd = {cum} - {cap} = {ex} VND"
        extra.append(_ewallet_ev(ctx.run_id, "excess", dig, ref, ex, ex_q, unit="VND"))
    cf = _format_vnd(cap)
    pre = (
        f"Theo {ref}, tổng chi tiêu ví điện tử cá nhân lũy kế trong tháng{ctx.month_suffix} "
        f"là {_format_vnd(cum)} ({body}), "
    )
    if verdict == "exceeds_limit" and ex > 0:
        tail = f"vượt hạn mức tối đa {cf}/tháng là {_format_vnd(ex)} (exceeds_limit)."
    elif verdict == "exceeds_limit":
        tail = f"đã vượt trần tối đa {cf}/tháng (exceeds_limit)."
    else:
        tail = f"không vượt hạn mức tối đa {cf}/tháng (within_limit)."
    return _build_exempt_ewallet_outcome(
        ctx, digest_input=dig, verdict_quote=f"limit_verdict = {verdict} (cap={cap} VND)",
        premises=_ewallet_premises(ctx, is_essential, prior), claim_text=pre + tail,
        reason_code=verdict, verdict=verdict, clause_ref=ref, clauses=clauses, extra_calc=extra,
    )  # fmt: skip


def _need(key: str, opt: bool, sid: str | None = None) -> PremiseNeed:
    req: PremiseRequirementKind = "optional" if opt else "mandatory"
    return PremiseNeed(key=key, requirement=req, rule_id=RULE_EWALLET_MONTHLY_LIMIT, step_id=sid)


def _classify_ewallet_active(
    p: _ParsedPremises, ess: bool | None, amt: Decimal | None, exact: bool, sid: str | None
) -> tuple[PremiseNeed, ...]:
    pr = None if p.monthly_prior_spend_invalid else p.monthly_prior_spend_vnd
    cum = (amt + pr) if (amt is not None and pr is not None) else None
    u100, o300 = cum is not None and cum <= _CAP_STD, amt is not None and amt > _CAP_ESS
    o100 = ess is False and amt is not None and amt > _CAP_STD
    no_ex = not exact and not p.monthly_prior_spend_invalid
    d300 = no_ex and (o300 or (cum is not None and cum > _CAP_ESS))
    specs = (
        (p.is_merchant_exempt is None, "is_merchant_exempt", u100),
        (pr is None, "monthly_prior_spend_vnd", no_ex and (o300 or o100)),
        (ess is None, "is_essential_service", u100 or d300),
    )
    return tuple(_need(k, opt, sid) for m, k, opt in specs if m)


def _classify_ewallet_core(
    method: str | None, p: _ParsedPremises, ess: bool | None, amt: Decimal | None,
    exact: bool, sid: str | None = None,
) -> tuple[PremiseNeed, ...]:  # fmt: skip
    miss_p = p.monthly_prior_spend_vnd is None or p.monthly_prior_spend_invalid
    tail = [*("monthly_prior_spend_vnd",) * miss_p, *("is_essential_service",) * (ess is None)]
    if method is not None and method != "e_wallet":
        ks = [*("is_merchant_exempt",) * (p.is_merchant_exempt is None), *tail]
        return tuple(_need(k, True, sid) for k in ks)
    if method == "e_wallet":
        return (
            tuple(_need(k, True, sid) for k in tail) if p.is_merchant_exempt is True
            else _classify_ewallet_active(p, ess, amt, exact, sid)
        )  # fmt: skip
    o300 = amt is not None and amt > _CAP_ESS and not exact and not p.monthly_prior_spend_invalid
    t_opt = p.is_merchant_exempt is True or o300
    head = [_need("payment_method", False, sid)] + (
        [_need("is_merchant_exempt", False, sid)] if p.is_merchant_exempt is None else []
    )
    return (*head, *(_need(k, t_opt, sid) for k in tail))


def classify_ewallet_premise_needs(
    *, receipt_result: ToolResult | None = None,
    premises: Mapping[str, Any] | BaseModel | None = None, amount_vnd: Decimal | None = None,
    needs_exact_excess: bool = False, step_id: str | None = None,
) -> tuple[PremiseNeed, ...]:  # fmt: skip
    """Classify mandatory vs optional PremiseNeed entries for V76 Điều 26 e-wallet cap."""
    p = _parse_premises(premises)
    eff_t, eff_m, ess = amount_vnd, p.payment_method_override, p.is_essential_service
    if receipt_result is not None:
        if receipt_result.status == "review":
            mt = _cm._has_warning(receipt_result, "total_missing")
            return (_need("receipt_total", False, step_id),) if mt else ()
        rec = _extract_receipt_fields(receipt_result)
        eff_t = rec.total if amount_vnd is None else amount_vnd
        eff_m = p.payment_method_override or rec.payment_method
        ess = _infer_essential_service_from_receipt(receipt_result) if ess is None else ess
    return _classify_ewallet_core(eff_m, p, ess, eff_t, needs_exact_excess, step_id)


def _build_single_tx_exceeds_outcome(ctx: _EwalletContext) -> RuleOutcome:
    cap, ref, cl = _CAP_INFO[ctx.resolved_essential]
    kind = "dom_group" if ctx.group_summary else "dom_single"
    dig = f"{ctx.run_id}:{ctx.rid_text}:{kind}:{ctx.receipt_total}:{cap}"
    extra: tuple[EvidenceItem, ...] = ()
    if ctx.group_summary:
        vq = f"monthly_receipts_sum_vnd ({ctx.group_summary}) = {ctx.receipt_total} > {cap} VND"
        extra = (_ewallet_ev(ctx.run_id, "cum", dig, ref, ctx.receipt_total, vq, unit="VND"),)
        lead = (
            f"Tổng các hóa đơn ví điện tử ({ctx.group_summary}) trong tháng{ctx.month_suffix} "
            f"là {ctx.total_fmt},"
        )
    else:
        vq = f"receipt_total={ctx.receipt_total} > cap={cap} VND (exceeds_limit)"
        lead = f"Riêng giao dịch hóa đơn {ctx.rid_text} ({ctx.total_fmt})"
    text = (
        f"{lead} đã vượt mức trần {_format_vnd(cap)}/tháng theo {ref}, "
        "nên vượt hạn mức không phụ thuộc lũy kế trước đó (exceeds_limit)."
    )
    return _build_exempt_ewallet_outcome(
        ctx, digest_input=dig, verdict_quote=vq,
        premises=_ewallet_premises(ctx, ctx.resolved_essential), claim_text=text,
        reason_code="exceeds_limit", verdict="exceeds_limit", clause_ref=ref, clauses=cl,
        extra_calc=extra,
    )  # fmt: skip


def _eval_active_ewallet_ctx(ctx: _EwalletContext, needs: tuple[PremiseNeed, ...]) -> RuleOutcome:
    if man := [n.key for n in needs if n.requirement == "mandatory"]:
        return _clarify_missing_ewallet_premises(ctx, man)
    if (prior := ctx.parsed.monthly_prior_spend_vnd) is not None:
        return _compute_ewallet_limit_outcome(ctx, ctx.resolved_essential, prior)
    return _build_single_tx_exceeds_outcome(ctx)


def evaluate_ewallet_monthly_limit(
    *, run_id: str, receipt_result: ToolResult, legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None = None, needs_exact_excess: bool = False,
) -> RuleOutcome:  # fmt: skip
    """Deterministically evaluate personal e-wallet monthly limit compliance under V76 Điều 26."""
    ctx, early = _validate_ewallet_inputs(
        run_id=run_id, receipt_result=receipt_result, legal_result=legal_result, premises=premises
    )
    if early is not None or ctx is None:
        assert early is not None
        return early
    needs = _classify_ewallet_core(
        ctx.effective_method, ctx.parsed, ctx.resolved_essential, ctx.receipt_total,
        needs_exact_excess,
    )  # fmt: skip
    if ctx.effective_method is None:
        man = [n.key for n in needs if n.requirement == "mandatory"]
        return _clarify_missing_payment_method(ctx, man)
    if ctx.effective_method != "e_wallet" or ctx.parsed.is_merchant_exempt is True:
        return _build_exemption_outcome(ctx, merchant=ctx.effective_method == "e_wallet")
    return _eval_active_ewallet_ctx(ctx, needs)


def _group_month_bucket(
    rec: ToolResult | None, p: _ParsedPremises
) -> tuple[str, _ReceiptFields] | None:
    if rec is None or rec.status != "ok" or p.is_merchant_exempt is True:
        return None
    rf = _extract_receipt_fields(rec)
    eff = p.payment_method_override or rf.payment_method
    if eff != "e_wallet" or rf.total is None or rf.total < 0 or not rf.issued_date:
        return None
    s = rf.issued_date.strip()
    ymd = _cm._parse_iso_ymd(f"{s}-01" if len(s) == 7 else s)
    return (f"{ymd[0]:04d}-{ymd[1]:02d}", rf) if ymd is not None else None


def _eval_ewallet_group(
    run_id: str, grp: list[_GroupItem], p: _ParsedPremises, exact: bool
) -> tuple[RuleOutcome, tuple[PremiseNeed, ...]]:
    grp = sorted(grp, key=lambda g: (g[3].receipt_id or "", g[3].issued_date or ""))
    ok_legs = [lg for _, _, lg, _ in grp if lg and lg.status == "ok" and lg.evidence]
    if not ok_legs:
        return _abstain_outcome(_R_EW, "legal_evidence_missing"), ()
    leg = next((lg for lg in ok_legs if _sel_v76(lg, run_id)), None)
    if leg is None:
        return _abstain_outcome(_R_EW, "legal_statute_mismatch"), ()
    tot = _clean_decimal(sum((f.total for _, _, _, f in grp if f.total is not None), Decimal()))
    ess = p.is_essential_service
    if ess is None:
        inf = [_infer_essential_service_from_receipt(r) for _, r, _, _ in grp]
        ess = False if all(x is False for x in inf) else (True if all(inf) else None)
    rids = [f.receipt_id or f"#{i}" for i, (_, _, _, f) in enumerate(grp, 1)]
    parts = [
        f"{r}: {_format_vnd(f.total)}"
        for r, (_, _, _, f) in zip(rids, grp, strict=True) if f.total is not None
    ]  # fmt: skip
    eids: list[str] = []
    for _, rec, _, _ in grp:
        dts = [ev.evidence_id for ev in rec.evidence if ev.evidence_id.endswith("_date")]
        sel = [*_select_receipt_premise_eids(rec), *dts] or [ev.evidence_id for ev in rec.evidence]
        eids.extend(e for e in sel if e not in eids)
    m_str = _format_month_from_iso(grp[0][3].issued_date)
    m_src = "user_stated" if p.payment_method_override else "receipt"
    ctx = _EwalletContext(
        run_id=run_id, legal_result=leg, parsed=p, receipt_total=tot,
        rid_text=", ".join(rids), total_fmt=_format_vnd(tot),
        month_suffix=f" {m_str}" if m_str else "", effective_method="e_wallet",
        method_premise=("payment_method", "e_wallet", m_src), rec_eids=eids,
        resolved_essential=ess, group_summary=" + ".join(parts),
    )  # fmt: skip
    needs = _classify_ewallet_core("e_wallet", p, ess, tot, exact, grp[0][0])
    return _eval_active_ewallet_ctx(ctx, needs), needs


def evaluate_ewallet_monthly_batch(
    *, run_id: str, items: Sequence[tuple[str | None, ToolResult | None, ToolResult | None]],
    premises: Mapping[str, Any] | BaseModel | None = None, needs_exact_excess: bool = False,
) -> tuple[list[RuleOutcome], list[PremiseNeed]]:  # fmt: skip
    """Evaluate e-wallet steps, aggregating >=2 non-exempt same-month receipts into one verdict."""
    _cm._validate_run_id(run_id)
    parsed, groups, order = _parse_premises(premises), dict[str, list[_GroupItem]](), list[Any]()
    pr, ex = premises, needs_exact_excess
    for sid, rec, leg in items:
        if (b := _group_month_bucket(rec, parsed)) is not None and rec is not None:
            mk, rf = b
            grp = groups.setdefault(mk, [])
            if not grp:
                order.append(("group", mk))
            if not rf.receipt_id or rf.receipt_id not in {g[3].receipt_id for g in grp}:
                grp.append((sid, rec, leg, rf))
        else:
            order.append(("single", (sid, rec, leg)))
    outs, all_needs = list[RuleOutcome](), list[PremiseNeed]()
    for kind, payload in order:
        if kind == "group" and len(grp := groups[payload]) >= 2:
            out, ns = _eval_ewallet_group(run_id, grp, parsed, ex)
        else:
            sid, rec, leg = groups[payload][0][:3] if kind == "group" else payload
            if rec is None:
                outs.append(_abstain_outcome(_R_EW, "receipt_evidence_missing"))
                continue
            ns = classify_ewallet_premise_needs(
                receipt_result=rec, premises=pr, needs_exact_excess=ex, step_id=sid
            )
            out = evaluate_ewallet_monthly_limit(
                run_id=run_id, receipt_result=rec, legal_result=leg, premises=pr,
                needs_exact_excess=ex,
            )  # fmt: skip
        outs.append(out)
        all_needs.extend(ns)
    return outs, all_needs
