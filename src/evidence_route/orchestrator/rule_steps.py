"""Deterministic RuleStep execution, legacy fallback, and PremiseNeed collection (W1-B)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, assert_never

from evidence_route import bi as _bi
from evidence_route import contracts as _c
from evidence_route import rules as _r
from evidence_route.orchestrator import result_select as _rs
from evidence_route.orchestrator.bindings import is_result_tainted, receipt_subject_mismatch
from evidence_route.planning import ExtractedPremises, query_asks_exact_excess
from evidence_route.planning import bi_plan as _bp
from evidence_route.rules import common as _rcm
from evidence_route.rules import dpl_penalty as _rdp
from evidence_route.rules import ewallet as _rew
from evidence_route.rules import receipt_helpers as _rrh
from evidence_route.rules import receipt_ratio as _rrr
from evidence_route.shared.text_norm import fold_ascii

_R_EW, _R_RATIO = _r.RULE_EWALLET_MONTHLY_LIMIT, _r.RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
_R_DPL = _r.RULE_DPL_CROSS_BORDER_PENALTY_CAP
_KNOWN_RULES = frozenset({_R_EW, _R_RATIO, _R_DPL})


@dataclass
class _RulePass:
    outcomes: list[_r.RuleOutcome] = field(default_factory=list)
    rule_needs: list[_c.PremiseNeed] = field(default_factory=list)
    mismatch_fields: list[str] = field(default_factory=list)
    extra_missing: list[str] = field(default_factory=list)
    resolved_missing: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    ratio_binding: _bi.RatioBindingResult | None = None
    inferred_rule_id: str | None = None


@dataclass(frozen=True, slots=True)
class _EvalCtx:
    run_id: str
    query: str
    cleaned: str
    premises: ExtractedPremises
    inv: _rs._InvocationContext
    plan: _c.ExecutionPlan | None = None


def _skip_reason(res: _c.ToolResult) -> str | None:
    if isinstance(d := res.data, Mapping) and d.get("skipped_by_binding") is True:
        return r if isinstance(r := d.get("skip_reason"), str) and r else "binding_failed"
    return None


def _mismatch_fields(res: _c.ToolResult) -> list[str]:
    raw = res.data.get("mismatch_fields") if isinstance(res.data, Mapping) else None
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
        return []
    return list(dict.fromkeys(x.strip() for x in raw if isinstance(x, str) and x.strip()))


def _abstain(rule_id: str, reason: str) -> _r.RuleOutcome:
    return _r.RuleOutcome(status="abstained", rule_id=rule_id, reason_code=reason)


_STRICT_ARITH = frozenset("items_sum line_amount arithmetic_uncheckable total_mismatch".split())
_AMT_REV = _STRICT_ARITH | frozenset("total subtotal discount vat".split())
_NON_ARITH = frozenset(("not_grounded", "schema_invalid"))


def _has_live_taint(*rs: _c.ToolResult | None) -> bool:
    return any(r and is_result_tainted(r, scan_text=True, check_source_flag=False) for r in rs)


def _has_amount_review_signal(rec: _c.ToolResult) -> bool:
    warns = {w.strip().lower() for w in rec.warnings if isinstance(w, str) and w.strip()}
    if warns & {"total_missing"}:
        return False
    raw = rec.data.get("issues") if isinstance(rec.data, Mapping) else None
    if isinstance(raw, list | tuple):
        c = {str(i.get("code") or "").strip().lower() for i in raw if isinstance(i, Mapping)} - {""}
        if c:
            return bool(c & _AMT_REV)
    tails = warns if (warns & _NON_ARITH) else {w.rsplit(":", 1)[-1] for w in warns}
    return bool(tails & (_STRICT_ARITH if (warns & _NON_ARITH) else _AMT_REV))


def _infer_review_rule_id(
    ctx: _rs._InvocationContext, hint: str | None, cleaned: str,
    premises: ExtractedPremises, cues: _rs._QueryCues,
) -> str | None:  # fmt: skip
    if hint in _KNOWN_RULES:
        return hint
    if (
        ctx.merged_legal and not premises.cash_prohibition_ask
        and cues.has_ewallet and _rs._requests_ewallet_limit_verdict(cleaned, premises)
    ):  # fmt: skip
        return _R_EW
    if ctx.bi_invocations and cues.has_ratio:
        return _R_RATIO
    return _R_DPL if (ctx.bi_invocations and ctx.merged_legal and cues.has_penalty) else None


def evaluate_receipt_review_gate(
    ctx: _rs._InvocationContext, hint: str | None, cleaned: str,
    premises: ExtractedPremises, cues: _rs._QueryCues,
    planned_agents: Collection[_c.SpecialistAgentName] | None = None,
) -> _RulePass:  # fmt: skip
    """Build review gate outcomes, mismatch fields, and missing total keys for review receipts."""
    rp = _RulePass()
    ag = set(ctx.executed_tool_statuses) if planned_agents is None else set(planned_agents)
    ask_amt = ag == {"receipt"} and not premises.certify_receipt_ask
    for rec in (r for r in ctx.receipt_results if r.status == "review"):
        rid = _infer_review_rule_id(ctx, hint, cleaned, premises, cues)
        rp.inferred_rule_id = rp.inferred_rule_id or rid
        if (out := _r.build_receipt_review_outcome(rec, rule_id=rid)) is not None:
            rp.outcomes.append(out)
            if out.clarification_question:
                rp.questions.append(out.clarification_question)
        mm = _mismatch_fields(rec)
        rp.mismatch_fields.extend(f for f in mm if f not in rp.mismatch_fields)
        if any(w.strip().lower() == "total_missing" for w in rec.warnings):
            rp.extra_missing.append("receipt_total")
        elif ask_amt and rid is None and not mm and _has_amount_review_signal(rec):
            rp.extra_missing.append("receipt_total_review")
    rp.extra_missing = list(dict.fromkeys(rp.extra_missing))
    return rp


def _step_legal(step: _c.RuleStep, ec: _EvalCtx) -> _c.ToolResult | None:
    sid, ml = step.inputs.get("legal"), ec.inv.merged_legal
    res = ec.inv.scoped_by_id.get(sid) if sid else None
    if res is not None and res.status == "ok" and ml is not None and ml.status == "ok":
        return _rs._merge_legal_results((res, ml), run_id=ec.run_id)
    return res


def _eval_ew_batch(rp: _RulePass, ec: _EvalCtx, items: Sequence[Any]) -> None:
    outs, needs = _rew.evaluate_ewallet_monthly_batch(
        run_id=ec.run_id, items=items, premises=ec.premises,
        needs_exact_excess=query_asks_exact_excess(ec.query),
    )  # fmt: skip
    rp.rule_needs.extend(needs)
    rp.outcomes.extend(outs)


def _eval_dpl(
    rp: _RulePass, ec: _EvalCtx, bi: _c.ToolResult | None, leg: _c.ToolResult | None,
    sid: str | None = None,
) -> None:  # fmt: skip
    ns = _rdp.classify_dpl_premise_needs(bi_result=bi, premises=ec.premises, step_id=sid)
    rp.rule_needs.extend(ns)
    if bi is not None:
        rp.outcomes.append(_r.evaluate_dpl_cross_border_penalty_cap(
            run_id=ec.run_id, bi_result=bi, legal_result=leg, premises=ec.premises,
        ))  # fmt: skip


def _eval_ratio(rp: _RulePass, ec: _EvalCtx, rec: _c.ToolResult, bi: _c.ToolResult) -> None:
    rp.outcomes.append(_r.evaluate_receipt_to_segment_revenue_ratio(
        run_id=ec.run_id, receipt_result=rec, bi_result=bi,
        payment_method_override=ec.premises.payment_method_override,
    ))  # fmt: skip


def _bi_bound_covers_receipt(
    step: _c.RuleStep, rec: _c.ToolResult, bi: _c.ToolResult, plan: _c.ExecutionPlan | None
) -> bool:
    if bi.status != "ok" or not any(ev.tool == "aggregate_metric" for ev in bi.evidence):
        return False
    sid = step.inputs.get("bi", "")
    bt = next((t for t in plan.subtasks if t.subtask_id == sid), None) if plan else None
    if not (bt and any(b.target_arg in ("period_bounds", "start", "end") for b in bt.bindings)):
        return False
    rd = _rrh._extract_receipt_fields(rec).issued_date
    s, e = _rcm._extract_bi_period_bounds(bi)
    return bool(rd and s and e and s <= rd < e)


def _handle_skipped_ratio_bi(
    rp: _RulePass, sr: str, sid: str, miss_p: bool, p_need: _c.PremiseNeed
) -> None:
    if sr == "null_payment_method":
        rp.rule_needs.append(_c.PremiseNeed(key="payment_method", rule_id=_R_RATIO, step_id=sid))
        rp.outcomes.append(_r.RuleOutcome(
            status="needs_clarification", rule_id=_R_RATIO,
            reason_code="missing_ewallet_premises", missing_premises=["payment_method"],
        ))  # fmt: skip
    elif miss_p and sr.split("_")[-1] not in ("tainted", "review", "mismatch"):
        rp.rule_needs.append(p_need)
    else:
        rc = (
            "ratio_channel_mismatch" if sr == "unmappable_bi_channel" else "upstream_binding_failed"
        )
        rp.outcomes.append(_abstain(_R_RATIO, rc))


def _ratio_scope_err(
    ec: _EvalCtx, rec: _c.ToolResult, bi: _c.ToolResult, *, ch_b: bool
) -> str | None:
    rs = _bi.extract_ratio_denominator_spec(ec.cleaned)
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or ec.cleaned
    need = bool(rs and rs.has_ratio_clause and _bp._explicit_same_ch(fold_ascii(r_txt), rs.filters))
    if need:
        pm = _rcm._normalize_payment_method(ec.premises.payment_method_override)
        pm = pm or _rrh._extract_receipt_fields(rec).payment_method
        exp_ch = _rrr._PM_TO_BI_CHANNEL.get(pm) if pm else None
        if exp_ch is None or _rrr._channel_filter_values(_rcm._extract_bi_scope(bi)) != {exp_ch}:
            return "ratio_channel_mismatch"
    return _rrr.check_ratio_bi_scope_match(ec.cleaned, bi, channel_bound=ch_b or need)


def _run_ratio_step(rp: _RulePass, step: _c.RuleStep, ec: _EvalCtx) -> None:
    rec = ec.inv.scoped_by_id.get(step.inputs.get("receipt", ""))
    bi = ec.inv.scoped_by_id.get(step.inputs.get("bi", ""))
    err = (
        "bi_revenue_unavailable" if (rec is None or bi is None)
        else ("receipt_subject_mismatch" if receipt_subject_mismatch(rec)
              else ("tainted_input" if _has_live_taint(rec, bi) else None))
    )  # fmt: skip
    if err is not None:
        return rp.outcomes.append(_abstain(_R_RATIO, err))
    assert rec is not None and bi is not None
    miss_p, sid = "bi_denominator_period" in ec.premises.missing_premise_keys, step.step_id
    p_need = _c.PremiseNeed(key="bi_denominator_period", rule_id=_R_RATIO, step_id=sid)
    if (sr := _skip_reason(bi)) is not None:
        return _handle_skipped_ratio_bi(rp, sr, sid, miss_p, p_need)
    if miss_p and not _mismatch_fields(rec):
        if not _bi_bound_covers_receipt(step, rec, bi, ec.plan):
            return rp.rule_needs.append(p_need)
        rp.resolved_missing.append("bi_denominator_period")
    bi_sid = step.inputs.get("bi", "")
    bt = next((t for t in ec.plan.subtasks if t.subtask_id == bi_sid), None) if ec.plan else None
    ch_b = bt is not None and any(b.target_arg == "filters.Channel" for b in bt.bindings)
    if scope_err := _ratio_scope_err(ec, rec, bi, ch_b=ch_b):
        return rp.outcomes.append(_abstain(_R_RATIO, scope_err))
    _eval_ratio(rp, ec, rec, bi)


def _run_ew_steps(rp: _RulePass, steps: Sequence[_c.RuleStep], ec: _EvalCtx) -> None:
    p, sc = ec.premises, ec.inv.scoped_by_id
    if p.cash_prohibition_ask or not _rs._requests_ewallet_limit_verdict(ec.cleaned, p):
        return
    items = [(s.step_id, sc.get(s.inputs.get("receipt", "")), _step_legal(s, ec)) for s in steps]
    if any(r is not None and receipt_subject_mismatch(r) for _, r, _ in items):
        rp.outcomes.append(_abstain(_R_EW, "receipt_subject_mismatch"))
    elif any(_has_live_taint(r, leg) for _, r, leg in items):
        rp.outcomes.append(_abstain(_R_EW, "tainted_input"))
    else:
        _eval_ew_batch(rp, ec, items)


def _run_one_step(rp: _RulePass, step: _c.RuleStep, ec: _EvalCtx) -> None:
    match step.rule_id:
        case "ewallet_monthly_limit":
            _run_ew_steps(rp, (step,), ec)
        case "dpl_cross_border_penalty_cap":
            bi = ec.inv.scoped_by_id.get(step.inputs.get("bi", ""))
            if bi is None or _skip_reason(bi) is not None:
                rc = "bi_revenue_unavailable" if bi is None else "upstream_binding_failed"
                rp.outcomes.append(_abstain(_R_DPL, rc))
            elif _has_live_taint(bi, leg := _step_legal(step, ec)):
                rp.outcomes.append(_abstain(_R_DPL, "tainted_input"))
            else:
                _eval_dpl(
                    rp, ec, _rs._enrich_bi_coverage(bi, ec.inv.bi_invocations), leg, step.step_id
                )
        case "receipt_to_segment_revenue_ratio":
            _run_ratio_step(rp, step, ec)
        case _ as unreachable:
            assert_never(unreachable)


def _evaluate_legacy_ratio(
    rp: _RulePass, ec: _EvalCtx, recs: Sequence[_c.ToolResult],
    annual: _c.ToolResult | None, hint: str | None,
) -> None:  # fmt: skip
    if any(receipt_subject_mismatch(r) for r in recs):
        return rp.outcomes.append(_abstain(_R_RATIO, "receipt_subject_mismatch"))
    if _has_live_taint(*recs, *(b for _, _, b in ec.inv.bi_invocations)):
        return rp.outcomes.append(_abstain(_R_RATIO, "tainted_input"))
    rp.ratio_binding = (rb := _bi.bind_ratio_denominator(ec.cleaned, ec.inv.bi_invocations))
    if rb.status == "bound" and rb.selected_bi_result is not None:
        for r in recs:
            if scope_err := _ratio_scope_err(ec, r, rb.selected_bi_result, ch_b=False):
                rp.outcomes.append(_abstain(_R_RATIO, scope_err))
            else:
                _eval_ratio(rp, ec, r, rb.selected_bi_result)
    elif rb.status == "missing_period" or rb.status == "ambiguous":
        rp.extra_missing.extend(k for k in rb.missing_premises if k not in rp.extra_missing)
        if rb.clarification_question:
            rp.questions.append(rb.clarification_question)
    elif rb.status == "not_applicable" and hint == _R_RATIO:
        if seg := _rs._select_segment_bi_result(ec.inv.bi_invocations, annual_result=annual):
            for r in recs:
                _eval_ratio(rp, ec, r, seg)


def _rec_key(r: _c.ToolResult) -> tuple[str, str]:
    rf = _rrh._extract_receipt_fields(r)
    return (rf.receipt_id or "", rf.issued_date or "")


def _evaluate_legacy(rp: _RulePass, ec: _EvalCtx, hint: str | None, cues: _rs._QueryCues) -> None:
    inv, recs = ec.inv, sorted(ec.inv.receipt_results, key=_rec_key)
    wants_ew = bool(
        inv.merged_legal and not ec.premises.cash_prohibition_ask
        and (hint == _R_EW or cues.has_ewallet)
        and _rs._requests_ewallet_limit_verdict(ec.cleaned, ec.premises)
    )  # fmt: skip
    wants_r = bool(recs and inv.bi_invocations and (hint == _R_RATIO or cues.has_ratio))
    wants_p = bool(inv.bi_invocations and inv.merged_legal and (hint == _R_DPL or cues.has_penalty))
    annual = (
        _rs._select_annual_bi_result(
            inv.bi_invocations, violation_year=ec.premises.violation_year,
            bi_segment_filter=ec.premises.bi_segment_filter, has_ratio=wants_r,
        ) if wants_p else None
    )  # fmt: skip
    if wants_ew and recs:
        if any(receipt_subject_mismatch(r) for r in recs):
            rp.outcomes.append(_abstain(_R_EW, "receipt_subject_mismatch"))
        elif _has_live_taint(*recs, inv.merged_legal):
            rp.outcomes.append(_abstain(_R_EW, "tainted_input"))
        else:
            _eval_ew_batch(rp, ec, [(None, r, inv.merged_legal) for r in recs])
    elif wants_ew:
        rp.rule_needs.extend(_rew.classify_ewallet_premise_needs(
            receipt_result=None, premises=ec.premises,
            needs_exact_excess=query_asks_exact_excess(ec.query),
        ))  # fmt: skip
    if wants_r:
        _evaluate_legacy_ratio(rp, ec, recs, annual, hint)
    if wants_p:
        if _has_live_taint(annual, inv.merged_legal):
            rp.outcomes.append(_abstain(_R_DPL, "tainted_input"))
        else:
            _eval_dpl(rp, ec, annual, inv.merged_legal)


def evaluate_domain_rules(
    run_id: str, query: str, cleaned: str, premises: ExtractedPremises,
    ctx: _rs._InvocationContext, plan: _c.ExecutionPlan | None, cues: _rs._QueryCues,
    *, query_scope: _c.QueryScope,
) -> _RulePass:  # fmt: skip
    """Execute explicit RuleSteps (or legacy S_v3 fallback) while locking general_rule queries."""
    rp = _RulePass()
    for res in ctx.receipt_results:
        rp.mismatch_fields.extend(f for f in _mismatch_fields(res) if f not in rp.mismatch_fields)
    if query_scope == "general_rule":
        return rp
    ec = _EvalCtx(run_id, query, cleaned, premises, ctx, plan)
    if not (plan is not None and plan.rule_steps):
        _evaluate_legacy(rp, ec, plan.rule_id if plan is not None else None, cues)
        return rp
    ew_steps, ew_done = [s for s in plan.rule_steps if s.rule_id == _R_EW], False
    for step in plan.rule_steps:
        if step.rule_id != _R_EW:
            _run_one_step(rp, step, ec)
        elif not ew_done:
            ew_done = True
            _run_ew_steps(rp, ew_steps, ec)
    return rp


__all__ = ["_RulePass", "evaluate_domain_rules", "evaluate_receipt_review_gate"]
