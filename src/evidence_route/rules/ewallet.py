"""Deterministic personal e-wallet monthly limit rule (V76 Điều 26)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import EvidenceItem, PremiseNeed, ToolResult
from evidence_route.rules import common as _cm
from evidence_route.rules import receipt_helpers as _rh
from evidence_route.shared import untrusted_text as _ut
from evidence_route.shared.json_utils import exact_decimal_context

_abstain, _clean_dec = _cm._abstain_outcome, _cm._clean_decimal
_fmt_vnd, _fmt_month = _cm._format_vnd, _cm._format_month_from_iso
_R_EW, _EWALLET_TOOL = _cm.RULE_EWALLET_MONTHLY_LIMIT, "rules.ewallet_monthly_limit"
STANDARD_EWALLET_MONTHLY_CAP_VND = _CAP_STD = Decimal("100000000")
ESSENTIAL_EWALLET_MONTHLY_CAP_VND = _CAP_ESS = Decimal("300000000")
_RO = _cm.RuleOutcome
_PP = _cm._ParsedPremises
_RF = _rh._ReceiptFields
_NT = tuple[PremiseNeed, ...]
_PT = list[tuple[str, str, str]]
_GroupItem = tuple[str | None, ToolResult, ToolResult | None, _RF]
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
_PRIOR_FMT = (
    "tổng giá trị giao dịch ví điện tử đã thực hiện trước đó trong tháng{m_sfx} "
    "tại cùng tổ chức cung ứng ví điện tử"
)


def _ps(spec: str) -> frozenset[tuple[str, str]]:
    return frozenset((a, b) for p in spec.split(",") for a, b in (p.split(),))


_NB = frozenset("hoa uong ngot giai mam tuong ep khoang suoi rua giat lau sot tra mia".split())
_ESS_TOKS, _DT = frozenset(("internet",)), ("dien", "thoai")
_ESS_GUARD = {
    ("tien", "dien"): (1, frozenset("thoai tu may lanh gia co".split())),
    ("tien", "nuoc"): (1, _NB),
    ("tien", "cuoc"): (1, frozenset("van giao ship hang xe tau".split())),
    ("bao", "hiem"): (-1, frozenset("mu non day kinh ao".split())),
}
_ESS_PAIRS = _ps(
    "chung khoan,tra no,lai vay,no vay,nuoc sach,nuoc sinh,cuoc vien,phi vien,"
    "dien nang,dien sinh,duong bo,cau duong,kham benh,kham chua"
)
_COMM_TOKS = frozenset("ghe chum thung laptop iphone smartphone tablet tivi".split())
_COMM_PAIRS = _ps(
    "dien tu,dien lanh,dien gia,am thanh,luu dien,bo den,den san,den led,bo loc,tam cach,ke trung,"
    "tu da,tu lanh,vai may,dong phuc,quan ao,giay dep,chum sanh,gom su,so tay,thung bia,ve trien,"
    "ban ghe,ban go,phu kien,linh kien,nuoc hoa,nuoc ngot,nuoc uong,nuoc mam,giai khat,thuc pham,"
    "my pham,mu bao"
)


def _clean_item(raw: Any) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    _, h, e, t = _ut.detect_and_strip_layer0(raw, untrusted_mode=True, collapse_newlines=True)
    if h or e:
        norm = _ut.collapse_ws(_ut.normalize_untrusted_text(raw))
        pos = min((i for x in t if (i := norm.find(x)) >= 0), default=0)
        raw = norm[:pos].rstrip(".,;:?!—–- ")
    return _cm._sanitize_untrusted_display(raw) if raw else None


def _infer_ess(rec: ToolResult) -> bool | None:
    d = rec.data if isinstance(rec.data, dict) else {}
    its = d.get("item_names")
    if not isinstance(its, list | tuple):
        seq = raw if isinstance(raw := d.get("items"), list | tuple) else ()
        its = [i.get("name") for i in seq if isinstance(i, Mapping)]
    sel = d.get("seller_name") or _rh._extract_receipt_fields(rec).seller_name
    parts = [c for s in (sel, *its) if (c := _clean_item(s))]
    if not parts:
        return None
    folded = _cm._strip_diacritics(" ".join(parts))
    ess = bool(_rh._ESSENTIAL_RECEIPT_TERMS_RE.search(folded))
    comm = bool(_rh._COMMERCIAL_RECEIPT_TERMS_RE.search(folded))
    for p in parts:
        ts = [w for r in _cm._strip_diacritics(p).split() if (w := r.strip(".,;:?!()[]{}\"'/-"))]
        n, tset, pset = len(ts), set(ts), set(zip(ts, ts[1:], strict=False))
        guarded = any(
            (sp := _ESS_GUARD.get((ts[i], ts[i + 1]))) is not None
            and (ts[j] if 0 <= (j := i + 2 if sp[0] > 0 else i - 1) < n else "") not in sp[1]
            for i in range(n - 1)
        )
        dt_c = ["cuoc" in ts[max(0, i - 2) : i] for i in range(n - 1) if (ts[i], ts[i + 1]) == _DT]
        cd = ("cuoc", "di", "dong") in zip(ts, ts[1:], ts[2:], strict=False)
        ess = ess or bool(tset & _ESS_TOKS or pset & _ESS_PAIRS) or guarded or any(dt_c) or cd
        comm = comm or bool(tset & _COMM_TOKS or pset & _COMM_PAIRS) or any(not x for x in dt_c)
    return True if (ess and not comm) else (False if (comm and not ess) else None)


@dataclass(frozen=True)
class _EwalletContext:
    run_id: str
    legal_result: ToolResult
    parsed: _cm._ParsedPremises
    receipt_total: Decimal
    rid_text: str
    total_fmt: str
    month_suffix: str
    effective_method: str | None
    method_premise: tuple[str, str, str]
    rec_eids: list[str]
    resolved_essential: bool | None
    group_summary: str | None = None


def _missing_ewallet_outcome(question: str, missing: list[str]) -> _cm.RuleOutcome:
    return _cm.RuleOutcome(
        status="needs_clarification", rule_id=_R_EW, reason_code="missing_ewallet_premises",
        clarification_question=question, missing_premises=missing,
    )  # fmt: skip


def _ewallet_ev(
    rid: str, k: str, dig: str, ref: str, val: Any, q: str, *, unit: str | None = None
) -> EvidenceItem:
    return _cm._make_calc_evidence(rid, "ewallet", k, dig, _EWALLET_TOOL, ref, val, q, unit=unit)


def _sel_v76(leg: ToolResult, run_id: str, cl: tuple[str, ...] = ()) -> list[EvidenceItem]:
    return _cm._select_statute_evidence(leg, run_id, doc_prefix="V76", article="26", clauses=cl)


def _validate_inputs(
    run_id: str, rec: ToolResult, leg: ToolResult | None, premises: Any
) -> _EwalletContext | _RO:
    _cm._validate_run_id(run_id)
    p = _cm._parse_premises(premises)
    if rev := _rh.build_receipt_review_outcome(rec, rule_id=_R_EW):
        return rev
    rf = _rh._extract_receipt_fields(rec)
    if rec.status != "ok" or rf.total is None or rf.total < 0:
        return _abstain(_R_EW, "receipt_unavailable")
    if not _rh._has_total_evidence(rec, run_id, rf):
        return _abstain(_R_EW, "missing_operand_evidence")
    if leg is None or leg.status != "ok" or not leg.evidence:
        return _abstain(_R_EW, "legal_evidence_missing")
    if not _sel_v76(leg, run_id):
        return _abstain(_R_EW, "legal_statute_mismatch")
    m_str, method = _fmt_month(rf.issued_date), p.payment_method_override or rf.payment_method
    ess = _infer_ess(rec) if p.is_essential_service is None else p.is_essential_service
    src = "user_stated" if p.payment_method_override else "receipt"
    return _EwalletContext(
        run_id=run_id, legal_result=leg, parsed=p, receipt_total=rf.total,
        rid_text=rf.receipt_id or "đính kèm", total_fmt=_fmt_vnd(rf.total),
        month_suffix=f" {m_str}" if m_str else "", effective_method=method,
        method_premise=("payment_method", str(method), src),
        rec_eids=_rh._select_receipt_premise_eids(rec), resolved_essential=ess,
    )  # fmt: skip


def _missing_parts(ctx: _EwalletContext, mset: set[str], *, ess_first: bool = False) -> list[str]:
    return [
        t for ok, t in (
            (ess_first, _ESSENTIAL_SERVICE_PROMPT),
            (bool(mset & {"is_merchant_exempt"}), _MERCHANT_EXEMPT_PROMPT),
            (bool(mset & {"monthly_prior_spend_vnd"}), _PRIOR_FMT.format(m_sfx=ctx.month_suffix)),
            (not ess_first and bool(mset & {"is_essential_service"}), _ESSENTIAL_SERVICE_PROMPT),
        ) if ok
    ]  # fmt: skip


def _build_ewallet_ok(
    ctx: _EwalletContext, dig: str, vq: str, premises: _PT, text: str, rc: str, *,
    verdict: str = "within_limit", ref: str = "V76 Điều 26 khoản 1",
    clauses: tuple[str, ...] = ("1",), extra_calc: Sequence[EvidenceItem] = (),
) -> _RO:  # fmt: skip
    if not all(_sel_v76(ctx.legal_result, ctx.run_id, (clause,)) for clause in clauses):
        return _abstain(_R_EW, "missing_statutory_clause_mismatch")
    leg = _sel_v76(ctx.legal_result, ctx.run_id, clauses)
    pq = "; ".join(f"{n}={v} [{s}]" for n, v, s in premises)
    v_ev = _ewallet_ev(ctx.run_id, "verdict", dig, ref, verdict, vq)
    p_ev = _ewallet_ev(ctx.run_id, "premises", dig, ref, None, pq)
    calc = [*extra_calc, v_ev, p_ev]
    eids = [*(e.evidence_id for e in calc), *ctx.rec_eids, *(e.evidence_id for e in leg)]
    cl = _cm._make_derived_claim(_R_EW, text, eids, deduplicate=bool(extra_calc))
    return _RO(status="ok", rule_id=_R_EW, reason_code=rc, calc_evidence=calc, derived_claims=[cl])


def _exemption_outcome(ctx: _EwalletContext, *, merchant: bool) -> _RO:
    ref, r, t = "V76 Điều 26 khoản 1", ctx.rid_text, ctx.total_fmt
    if merchant:
        dig, rc = f"{ctx.run_id}:{r}:merchant_exempt", "merchant_contract_exempt"
        vq = f"merchant_contract_exempt=True under {ref}"
        prems = [ctx.method_premise, ("merchant_contract_exempt", "true", "user_stated")]
        text = (
            "Khách hàng là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán (ĐVCNTT) nên "
            f"không áp dụng hạn mức giao dịch ví điện tử hàng tháng theo {ref} (được miễn trừ); "
            f"giao dịch hóa đơn {r} ({t}) không bị giới hạn hạn mức (not_applicable)."
        )
    else:
        lbl = _cm._PAYMENT_METHOD_LABELS.get(m := str(ctx.effective_method), m)
        dig, rc = f"{ctx.run_id}:{r}:non_ewallet:{m}", "non_ewallet_payment_exempt"
        vq, prems = f"payment_method={m} exempt from personal e-wallet cap", [ctx.method_premise]
        text = (
            f"Hóa đơn {r} trị giá {t} thanh toán bằng {lbl}, không qua ví điện tử cá nhân nên "
            f"không áp dụng hạn mức giao dịch ví điện tử hàng tháng theo {ref} (not_applicable)."
        )
    return _build_ewallet_ok(ctx, dig, vq, prems, text, rc)


def _clarify_ewallet(ctx: _EwalletContext, missing: list[str]) -> _RO:
    mset, r, t = set(missing), ctx.rid_text, ctx.total_fmt
    if ctx.effective_method is None:
        p0 = (
            f"phương thức thanh toán dự kiến cho hóa đơn {r} "
            "(ví điện tử, chuyển khoản, thẻ hay tiền mặt)"
        )
        num = "; ".join(f"({i}) {p}" for i, p in enumerate((p0, *_missing_parts(ctx, mset)), 1))
        q = (
            f"Chưa thể kết luận hạn mức ví điện tử vì hóa đơn {r} ({t}) "
            f"không ghi phương thức thanh toán (payment_method = null). Vui lòng làm rõ: {num}."
        )
        return _missing_ewallet_outcome(q, missing)
    if mset & {"is_essential_service"}:
        parts = _missing_parts(ctx, mset, ess_first=True)
        head = f"Chưa thể kết luận hạn mức ví điện tử cho hóa đơn {r} ({t})"
        q = (
            f"{head} vì chưa xác định được loại hàng hóa/dịch vụ. Vui lòng làm rõ {parts[0]}."
            if len(parts) == 1
            else f"{head} vì thiếu dữ kiện áp dụng hạn mức. Vui lòng làm rõ: "
            + "; ".join(f"({i}) {p}" for i, p in enumerate(parts, 1)) + "."
        )  # fmt: skip
        return _missing_ewallet_outcome(q, missing)
    cap, ref, _ = _CAP_INFO[bool(ctx.resolved_essential)]
    cf, mp = _fmt_vnd(cap), _MERCHANT_EXEMPT_PROMPT
    m_tail = f", đồng thời xác nhận {mp}" if (mset & {"is_merchant_exempt"}) else ""
    if mset & {"monthly_prior_spend_vnd"}:
        req = f"Vui lòng cung cấp {_PRIOR_FMT.format(m_sfx=ctx.month_suffix)}{m_tail}."
        lead = (
            f"Giá trị hóa đơn {r} là {t} (dưới hạn mức {cf}/tháng theo {ref}) nên chưa thể kết "
            "luận nếu thiếu tổng chi trước đó trong tháng."
            if ctx.receipt_total <= cap
            else f"Hóa đơn {r} có giá trị {t} (so với hạn mức {cf}/tháng theo {ref}), nhưng "
            "thiếu dữ kiện lũy kế tháng để kết luận."
        )
        return _missing_ewallet_outcome(f"{lead} {req}", missing)
    return _missing_ewallet_outcome(
        f"Hóa đơn {r} ({t}) thanh toán qua ví điện tử; vui lòng xác nhận {mp} "
        f"trước khi kết luận về hạn mức {cf}/tháng.",
        missing,
    )


def _ewallet_premises(ctx: _EwalletContext, ess: bool | None, prior: Decimal | None = None) -> _PT:
    out = [ctx.method_premise]
    if ctx.parsed.is_merchant_exempt is False:
        out.append(("merchant_contract_exempt", "false", "user_stated"))
    if prior is not None:
        out.append(("monthly_prior_spend_vnd", _cm._format_decimal_plain(prior), "user_stated"))
    if ess is not None:
        src = "user_stated" if ctx.parsed.is_essential_service is not None else "receipt_inferred"
        out.append(("essential_service", "true" if ess else "false", src))
    return out


@exact_decimal_context(38)
def _compute_limit(ctx: _EwalletContext, ess: bool | None, prior_raw: Decimal) -> _RO:
    prior, tot, gs = _clean_dec(prior_raw), ctx.receipt_total, ctx.group_summary
    cum = _clean_dec(tot + prior)
    w_std = ess is None and cum <= _CAP_STD
    cap, ref, clauses = _CAP_INFO[False if w_std else ess]
    ex = Decimal(0) if ess is None else _clean_dec(max(Decimal(0), cum - cap))
    verdict = "within_limit" if (w_std or (ess is not None and cum <= cap)) else "exceeds_limit"
    dig = f"{ctx.run_id}:{ctx.rid_text}:{tot}:{prior}:{cap}:{ref}"
    cq_pre = f"monthly_receipts_sum_vnd ({gs}) = {tot} VND; " if gs else ""
    cq = f"{cq_pre}cumulative_month_spend_vnd = {tot} + {prior} = {cum} VND"
    who = f"gồm các hóa đơn {gs}" if gs else f"hóa đơn {ctx.rid_text}: {ctx.total_fmt}"
    body = f"{who} cộng chi tiêu trước đó {_fmt_vnd(prior)}"
    extra = [_ewallet_ev(ctx.run_id, "cum", dig, ref, cum, cq, unit="VND")]
    if ex > 0:
        ex_q = f"limit_excess_vnd = {cum} - {cap} = {ex} VND"
        extra.append(_ewallet_ev(ctx.run_id, "excess", dig, ref, ex, ex_q, unit="VND"))
    cf = _fmt_vnd(cap)
    pre = f"Theo {ref}, tổng chi tiêu ví điện tử cá nhân lũy kế trong tháng{ctx.month_suffix} "
    pre += f"là {_fmt_vnd(cum)} ({body}), "
    if verdict != "exceeds_limit":
        tail = f"không vượt hạn mức tối đa {cf}/tháng (within_limit)."
    elif ex > 0:
        tail = f"vượt hạn mức tối đa {cf}/tháng là {_fmt_vnd(ex)} (exceeds_limit)."
    else:
        tail = f"đã vượt trần tối đa {cf}/tháng (exceeds_limit)."
    vq = f"limit_verdict = {verdict} (cap={cap} VND)"
    return _build_ewallet_ok(
        ctx, dig, vq, _ewallet_premises(ctx, ess, prior), pre + tail, verdict,
        verdict=verdict, ref=ref, clauses=clauses, extra_calc=extra,
    )  # fmt: skip


def _need(key: str, opt: bool, sid: str | None = None) -> PremiseNeed:
    req = "optional" if opt else "mandatory"
    return PremiseNeed(key=key, requirement=req, rule_id=_R_EW, step_id=sid)


@exact_decimal_context(38)
def _classify_active(
    p: _PP, ess: bool | None, amt: Decimal | None, ex: bool, sid: str | None
) -> _NT:
    pr = None if p.monthly_prior_spend_invalid else p.monthly_prior_spend_vnd
    cum = (amt + pr) if (amt is not None and pr is not None) else None
    u100, o300 = cum is not None and cum <= _CAP_STD, amt is not None and amt > _CAP_ESS
    o100 = ess is False and amt is not None and amt > _CAP_STD
    no_ex = not ex and not p.monthly_prior_spend_invalid
    d300 = no_ex and (o300 or (cum is not None and cum > _CAP_ESS))
    specs = (
        (p.is_merchant_exempt is None, "is_merchant_exempt", u100),
        (pr is None, "monthly_prior_spend_vnd", no_ex and (o300 or o100)),
        (ess is None, "is_essential_service", u100 or d300),
    )
    return tuple(_need(k, opt, sid) for m, k, opt in specs if m)


def _classify_ewallet_core(
    method: str | None, p: _PP, ess: bool | None, amt: Decimal | None,
    exact: bool, sid: str | None = None,
) -> _NT:  # fmt: skip
    miss_p = p.monthly_prior_spend_vnd is None or p.monthly_prior_spend_invalid
    tail = [*("monthly_prior_spend_vnd",) * miss_p, *("is_essential_service",) * (ess is None)]
    if method is not None and method != "e_wallet":
        ks = [*("is_merchant_exempt",) * (p.is_merchant_exempt is None), *tail]
        return tuple(_need(k, True, sid) for k in ks)
    if method == "e_wallet":
        return (
            tuple(_need(k, True, sid) for k in tail) if p.is_merchant_exempt is True
            else _classify_active(p, ess, amt, exact, sid)
        )  # fmt: skip
    o300 = amt is not None and amt > _CAP_ESS and not exact and not p.monthly_prior_spend_invalid
    t_opt = p.is_merchant_exempt is True or o300
    head = ["payment_method", *("is_merchant_exempt",) * (p.is_merchant_exempt is None)]
    return (*(_need(k, False, sid) for k in head), *(_need(k, t_opt, sid) for k in tail))


def classify_ewallet_premise_needs(
    *, receipt_result: ToolResult | None = None,
    premises: Mapping[str, Any] | BaseModel | None = None, amount_vnd: Decimal | None = None,
    needs_exact_excess: bool = False, step_id: str | None = None,
) -> _NT:  # fmt: skip
    """Classify mandatory vs optional PremiseNeed entries for V76 Điều 26 e-wallet cap."""
    p = _cm._parse_premises(premises)
    eff_t, eff_m, ess = amount_vnd, p.payment_method_override, p.is_essential_service
    if receipt_result is not None:
        if receipt_result.status == "review":
            mt = _cm._has_warning(receipt_result, "total_missing")
            return (_need("receipt_total", False, step_id),) if mt else ()
        rec = _rh._extract_receipt_fields(receipt_result)
        eff_t = rec.total if amount_vnd is None else amount_vnd
        eff_m = p.payment_method_override or rec.payment_method
        ess = _infer_ess(receipt_result) if ess is None else ess
    return _classify_ewallet_core(eff_m, p, ess, eff_t, needs_exact_excess, step_id)


def _single_tx_exceeds(ctx: _EwalletContext) -> _RO:
    cap, ref, cl = _CAP_INFO[ctx.resolved_essential]
    gs, tot, ms = ctx.group_summary, ctx.receipt_total, ctx.month_suffix
    dig = f"{ctx.run_id}:{ctx.rid_text}:{'dom_group' if gs else 'dom_single'}:{tot}:{cap}"
    if gs:
        vq = f"monthly_receipts_sum_vnd ({gs}) = {tot} > {cap} VND"
        ev = _ewallet_ev(ctx.run_id, "cum", dig, ref, tot, vq, unit="VND")
        extra: tuple[EvidenceItem, ...] = (ev,)
        lead = f"Tổng các hóa đơn ví điện tử ({gs}) trong tháng{ms} là {ctx.total_fmt},"
    else:
        vq, extra = f"receipt_total={tot} > cap={cap} VND (exceeds_limit)", ()
        lead = f"Riêng giao dịch hóa đơn {ctx.rid_text} ({ctx.total_fmt})"
    text = (
        f"{lead} đã vượt mức trần {_fmt_vnd(cap)}/tháng theo {ref}, "
        "nên vượt hạn mức không phụ thuộc lũy kế trước đó (exceeds_limit)."
    )
    return _build_ewallet_ok(
        ctx, dig, vq, _ewallet_premises(ctx, ctx.resolved_essential), text, "exceeds_limit",
        verdict="exceeds_limit", ref=ref, clauses=cl, extra_calc=extra,
    )  # fmt: skip


def _eval_active_ewallet_ctx(ctx: _EwalletContext, ns: _NT) -> _RO:
    if man := [n.key for n in ns if n.requirement == "mandatory"]:
        return _clarify_ewallet(ctx, man)
    if (prior := ctx.parsed.monthly_prior_spend_vnd) is not None:
        return _compute_limit(ctx, ctx.resolved_essential, prior)
    return _single_tx_exceeds(ctx)


def evaluate_ewallet_monthly_limit(
    *, run_id: str, receipt_result: ToolResult, legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None = None, needs_exact_excess: bool = False,
) -> _RO:  # fmt: skip
    """Deterministically evaluate personal e-wallet monthly limit compliance under V76 Điều 26."""
    ctx = _validate_inputs(run_id, receipt_result, legal_result, premises)
    if isinstance(ctx, _RO):
        return ctx
    ns = _classify_ewallet_core(
        ctx.effective_method, ctx.parsed, ctx.resolved_essential, ctx.receipt_total,
        needs_exact_excess,
    )  # fmt: skip
    if ctx.effective_method is None:
        return _clarify_ewallet(ctx, [n.key for n in ns if n.requirement == "mandatory"])
    if ctx.effective_method != "e_wallet" or ctx.parsed.is_merchant_exempt is True:
        return _exemption_outcome(ctx, merchant=ctx.effective_method == "e_wallet")
    return _eval_active_ewallet_ctx(ctx, ns)


def _group_month_bucket(rec: ToolResult | None, p: _PP) -> tuple[str, _RF] | None:
    if rec is None or rec.status != "ok" or p.is_merchant_exempt is True:
        return None
    rf = _rh._extract_receipt_fields(rec)
    eff = p.payment_method_override or rf.payment_method
    if eff != "e_wallet" or rf.total is None or rf.total < 0 or not rf.issued_date:
        return None
    s = rf.issued_date.strip()
    ymd = _cm._parse_iso_ymd(f"{s}-01" if len(s) == 7 else s)
    return (f"{ymd[0]:04d}-{ymd[1]:02d}", rf) if ymd is not None else None


@exact_decimal_context(38)
def _eval_group(run_id: str, grp: list[_GroupItem], p: _PP, exact: bool) -> tuple[_RO, _NT]:
    if not all(_rh._has_total_evidence(rec, run_id, rf) for _, rec, _, rf in grp):
        return _abstain(_R_EW, "missing_operand_evidence"), ()
    grp = sorted(grp, key=lambda g: (g[3].receipt_id or "", g[3].issued_date or ""))
    ok_legs = [lg for _, _, lg, _ in grp if lg and lg.status == "ok" and lg.evidence]
    if (leg := next((lg for lg in ok_legs if _sel_v76(lg, run_id)), None)) is None:
        reason = "legal_statute_mismatch" if ok_legs else "legal_evidence_missing"
        return _abstain(_R_EW, reason), ()
    tot = _clean_dec(sum((f.total for _, _, _, f in grp if f.total is not None), Decimal()))
    ess = p.is_essential_service
    if ess is None:
        inf = [_infer_ess(r) for _, r, _, _ in grp]
        ess = False if all(x is False for x in inf) else (True if all(inf) else None)
    rids = [str(f.receipt_id) for _, _, _, f in grp]
    parts = [f"{f.receipt_id}: {_fmt_vnd(f.total)}" for _, _, _, f in grp if f.total is not None]
    eids = [eid for _, r, _, _ in grp for eid in _rh._select_receipt_premise_eids(r, dates=True)]
    m_str = _fmt_month(grp[0][3].issued_date)
    m_src = "user_stated" if p.payment_method_override else "receipt"
    ctx = _EwalletContext(
        run_id=run_id, legal_result=leg, parsed=p, receipt_total=tot,
        rid_text=", ".join(rids), total_fmt=_fmt_vnd(tot),
        month_suffix=f" {m_str}" if m_str else "", effective_method="e_wallet",
        method_premise=("payment_method", "e_wallet", m_src), rec_eids=eids,
        resolved_essential=ess, group_summary=" + ".join(parts),
    )  # fmt: skip
    needs = _classify_ewallet_core("e_wallet", p, ess, tot, exact, grp[0][0])
    return _eval_active_ewallet_ctx(ctx, needs), needs


def evaluate_ewallet_monthly_batch(
    *, run_id: str, items: Sequence[tuple[str | None, ToolResult | None, ToolResult | None]],
    premises: Mapping[str, Any] | BaseModel | None = None, needs_exact_excess: bool = False,
) -> tuple[list[_RO], list[PremiseNeed]]:  # fmt: skip
    """Evaluate e-wallet steps, aggregating >=2 non-exempt same-month receipts into one verdict."""
    _cm._validate_run_id(run_id)
    p, groups, order = _cm._parse_premises(premises), dict[str, list[_GroupItem]](), list[Any]()
    pr, ex = premises, needs_exact_excess
    for sid, rec, leg in items:
        if (b := _group_month_bucket(rec, p)) is not None and rec is not None:
            if not (grp := groups.setdefault(b[0], [])):
                order.append(("group", b[0]))
            if not b[1].receipt_id or b[1].receipt_id not in {g[3].receipt_id for g in grp}:
                grp.append((sid, rec, leg, b[1]))
        else:
            order.append(("single", (sid, rec, leg)))
    outs, all_needs = list[_RO](), list[PremiseNeed]()
    for kind, payload in order:
        if kind == "group" and len(grp := groups[payload]) >= 2:
            out, ns = _eval_group(run_id, grp, p, ex)
        else:
            sid, rec, leg = groups[payload][0][:3] if kind == "group" else payload
            if rec is None:
                outs.append(_abstain(_R_EW, "receipt_evidence_missing"))
                continue
            ns = classify_ewallet_premise_needs(
                receipt_result=rec, premises=pr, needs_exact_excess=ex, step_id=sid
            )
            out = evaluate_ewallet_monthly_limit(
                run_id=run_id, receipt_result=rec, legal_result=leg,
                premises=pr, needs_exact_excess=ex,
            )  # fmt: skip
        outs.append(out)
        all_needs.extend(ns)
    return outs, all_needs
