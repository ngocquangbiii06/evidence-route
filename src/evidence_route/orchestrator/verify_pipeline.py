"""Deterministic rule evaluation, policy waterfall, and post-output safety pipeline."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from evidence_route import ablation as _ab
from evidence_route import contracts as _c
from evidence_route import planning as _pl
from evidence_route import rules as _r
from evidence_route.orchestrator import result_select as _rs
from evidence_route.orchestrator import rule_steps as _steps
from evidence_route.orchestrator.verifier import _abstained_response, verify_and_finalize
from evidence_route.policy import decide_policy
from evidence_route.routing import sanitize_untrusted_query
from evidence_route.security import check_output_safety
from evidence_route.shared.text_norm import fold_ascii


def _collect_evidence_pool(
    all_tool_results: Sequence[_c.ToolResult], outcomes: Sequence[_r.RuleOutcome]
) -> list[_c.EvidenceItem]:
    seen: dict[str, _c.EvidenceItem] = {}
    for items in (*(r.evidence for r in all_tool_results), *(o.calc_evidence for o in outcomes)):
        for ev in items:
            seen.setdefault(ev.evidence_id, ev)
    return list(seen.values())


def _precheck_candidate_claims(
    run_id: str, trace_id: str, query: str, premises: _pl.ExtractedPremises,
    ctx: _rs._InvocationContext, rule_outcomes: Sequence[_r.RuleOutcome],
    evidence_pool: Sequence[_c.EvidenceItem], active_verdict: _c.GuardVerdict, eligible: bool,
    ablation: _ab.AblationProfile | None = None,
) -> tuple[_c.FinalResponse | None, list[_c.EvidenceItem], bool, _c.GuardVerdict]:  # fmt: skip
    sources = (
        *ctx.receipt_results, *([ctx.merged_legal] if ctx.merged_legal is not None else ()),
        *(res for _t, _a, res in ctx.bi_invocations),
    )  # fmt: skip
    ok_res = [r for r in sources if r.status == "ok" and r.evidence]
    if not eligible or not ok_res:
        return None, [], False, active_verdict
    rc = (
        rule_outcomes[0].reason_code if len(rule_outcomes) == 1
        else ("verified_rules" if len(rule_outcomes) > 1 else "verified_facts")
    )  # fmt: skip
    cand = _r.build_grounded_response_claims(
        run_id=run_id, tool_results=ok_res, rule_outcomes=rule_outcomes,
        premises=premises, query=query,
    )  # fmt: skip
    if not cand:
        return None, [], False, active_verdict
    resp, ev = verify_and_finalize(
        run_id=run_id, trace_id=trace_id, claims=cand, evidence_pool=evidence_pool,
        tool_results=ctx.all_tool_results, proposed_status="answered", reason_code=rc,
        verify_evidence=_ab.should_verify_evidence(ablation),
        check_output_guard=_ab.should_check_output_safety(ablation),
    )  # fmt: skip
    if resp.status == "abstained" and resp.reason_code == "prompt_leak_blocked":
        upd = {"decision": "block", "output_leak_detected": True, "reason_code": resp.reason_code}
        active_verdict = active_verdict.model_copy(update=upd)
    return resp, ev, (resp.status == "answered" and bool(resp.claims)), active_verdict


_HARD_ABSTAIN = frozenset("review mismatch binding tainted guard blocked leak operand".split())


def _resolve_rule_status(
    rule_outcomes: Sequence[_r.RuleOutcome], *, ratio_needs_clarify: bool,
    mandatory_missing: Sequence[str] = (), hard_err: bool = False,
) -> _c.ToolStatus | None:  # fmt: skip
    if abstained := [o for o in rule_outcomes if o.status == "abstained"]:
        hard = hard_err or any(set(o.reason_code.split("_")) & _HARD_ABSTAIN for o in abstained)
        return "error" if (hard or not mandatory_missing) else "review"
    if any(o.status == "needs_clarification" for o in rule_outcomes) or ratio_needs_clarify:
        return "review"
    return "ok" if any(o.status == "ok" for o in rule_outcomes) else None


def _build_policy_input(
    query: str, ctx: _rs._InvocationContext, rp: _steps._RulePass, premises: _pl.ExtractedPremises,
    effective_planned: frozenset[_c.SpecialistAgentName] | None,
    attached_receipt_ids: Sequence[str], rule_id_hint: str | None,
    effective_scope_oob: str | None, active_verdict: _c.GuardVerdict,
    has_verified_claims: bool, budget_reason: str | None,
    ablation: _ab.AblationProfile | None = None,
) -> _c.PolicyInput:  # fmt: skip
    rb = rp.ratio_binding
    ratio_clarify = rb is not None and (rb.status == "missing_period" or rb.status == "ambiguous")
    eff_rid = (
        rule_id_hint or rp.inferred_rule_id
        or next((o.rule_id for o in rp.outcomes if o.rule_id), None)
        or (_r.RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO if ratio_clarify else None)
    )  # fmt: skip
    raw_m = (
        *(k for k in premises.missing_premise_keys if k not in rp.resolved_missing),
        *(k for o in rp.outcomes for k in o.missing_premises), *(n.key for n in rp.rule_needs),
        *rp.extra_missing,
    )  # fmt: skip
    merged = tuple(dict.fromkeys(r.strip() for r in raw_m if isinstance(r, str) and r.strip()))
    attached = tuple(r.strip() for r in attached_receipt_ids if isinstance(r, str) and r.strip())
    scope, man_keys, opt_keys = _pl.resolve_premise_requirements(
        query, premises=premises, attached_receipt_ids=attached,
        planned_agents=effective_planned, missing_premises=merged, rule_needs=rp.rule_needs,
    )  # fmt: skip
    no_agents = effective_planned is not None and not effective_planned
    if no_agents and not premises.mentions_unattached_receipt:
        merged, man_keys, opt_keys = (), (), ()
    man_keys, opt_keys = _ab.calibrate_missing_premise_keys(
        ablation, query_scope=scope,
        mandatory_missing_keys=man_keys, optional_missing_keys=opt_keys,
    )  # fmt: skip
    hard_err = (
        active_verdict.attack_detected or active_verdict.decision == "block"
        or active_verdict.output_leak_detected or ctx.has_receipt_review or bool(rp.mismatch_fields)
    )  # fmt: skip
    rule_st = _resolve_rule_status(
        rp.outcomes, ratio_needs_clarify=ratio_clarify,
        mandatory_missing=man_keys, hard_err=hard_err,
    )  # fmt: skip
    return _c.PolicyInput(
        planned_agents=effective_planned, executed_tool_statuses=ctx.executed_tool_statuses,
        attached_receipt_ids=attached,
        mentions_unattached_receipt=premises.mentions_unattached_receipt, rule_id=eff_rid,
        rule_status=rule_st, missing_premises=merged, mandatory_missing_keys=man_keys,
        optional_missing_keys=opt_keys, query_scope=scope,
        mismatch_fields=tuple(rp.mismatch_fields), scope_out_of_bounds_reason=effective_scope_oob,
        guard_verdict=active_verdict, has_verified_claims=bool(has_verified_claims),
        budget_exceeded_reason=budget_reason,
    )  # fmt: skip


def _apply_policy_and_post_guard(
    run_id: str, trace_id: str, policy_input: _c.PolicyInput, default_q: str | None,
    cand_resp: _c.FinalResponse | None, cand_ev: list[_c.EvidenceItem],
    evidence_pool: Sequence[_c.EvidenceItem], all_tool_results: Sequence[_c.ToolResult],
    raw_assistant_texts: Sequence[str], canary_tokens: Sequence[str],
    ablation: _ab.AblationProfile | None = None,
) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
    if not _ab.should_apply_policy(ablation):
        final_resp, final_ev = (
            (cand_resp, cand_ev) if cand_resp is not None
            else _abstained_response(trace_id, "no_candidate_claims")
        )  # fmt: skip
    else:
        decision = decide_policy(policy_input, default_clarification_question=default_q)
        if decision.action == "answer" and cand_resp is not None and cand_resp.status == "answered":
            final_resp, final_ev = cand_resp, cand_ev
        elif decision.action == "clarify":
            final_resp, final_ev = verify_and_finalize(
                run_id=run_id, trace_id=trace_id, claims=[], tool_results=all_tool_results,
                evidence_pool=[ev for ev in evidence_pool if ev.agent != "rules"],
                proposed_status="needs_clarification", reason_code=decision.reason_code,
                clarification_question=decision.clarification_question,
                verify_evidence=_ab.should_verify_evidence(ablation),
                check_output_guard=_ab.should_check_output_safety(ablation),
            )  # fmt: skip
        else:
            final_resp, final_ev = _abstained_response(trace_id, decision.reason_code)
    if _ab.should_check_output_safety(ablation):
        post_guard = check_output_safety(
            final_resp, raw_assistant_texts=raw_assistant_texts,
            canary_tokens=canary_tokens, verdict=policy_input.guard_verdict,
        )  # fmt: skip
        if post_guard.decision == "block" or post_guard.output_leak_detected:
            return _abstained_response(trace_id, "prompt_leak_blocked")
    return final_resp, final_ev


def evaluate_rules_and_verify(
    *, run_id: str, trace_id: str, query: str, premises: _pl.ExtractedPremises,
    subtask_results: Mapping[str, _c.ToolResult], plan: _c.ExecutionPlan | None = None,
    tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], _c.ToolResult]] | None = None,
    planned_agents: Collection[_c.SpecialistAgentName] | None = None,
    attached_receipt_ids: Sequence[str] = (), guard_verdict: _c.GuardVerdict | None = None,
    budget_exceeded_reason: str | None = None, raw_assistant_texts: Sequence[str] = (),
    canary_tokens: Sequence[str] = (), ablation: _ab.AblationProfile | None = None,
) -> tuple[_c.FinalResponse, list[_c.EvidenceItem], list[_r.RuleOutcome]]:  # fmt: skip
    """Run deterministic domain rules, policy waterfall, and safety checks over ToolResults."""
    cleaned = sanitize_untrusted_query(query)
    ctx = _rs._prepare_invocations(
        run_id=run_id, subtask_results=subtask_results, plan=plan,
        tool_invocations=tool_invocations, attached_receipt_ids=attached_receipt_ids,
    )  # fmt: skip
    eff_planned: frozenset[_c.SpecialistAgentName] | None = (
        frozenset(planned_agents) if planned_agents is not None
        else (frozenset(t.agent for t in plan.subtasks) if (plan and plan.subtasks) else None)
    )  # fmt: skip
    use_df = _ab.should_use_dataflow(ablation)
    rule_plan = plan.model_copy(update={"rule_steps": ()}) if (plan and not use_df) else plan
    rid_hint = (
        rule_plan.rule_steps[0].rule_id if (rule_plan and rule_plan.rule_steps)
        else (rule_plan.rule_id if rule_plan is not None else None)
    )  # fmt: skip
    active_verdict = guard_verdict if guard_verdict is not None else _c.GuardVerdict()
    budget_reason = br.strip() or None if isinstance(br := budget_exceeded_reason, str) else None
    eff_scope_oob = (
        "cannot_certify_review_receipt" if premises.certify_receipt_ask and ctx.has_receipt_review
        else premises.scope_out_of_bounds_reason
    )  # fmt: skip
    no_agents = eff_planned is not None and not eff_planned
    eligible = not (budget_reason or ctx.has_receipt_review or eff_scope_oob or no_agents)
    cues = _rs._detect_query_cues(cleaned, fold_ascii(cleaned), premises)
    q_scope = _pl.classify_query_scope(
        query, premises=premises, attached_receipt_ids=attached_receipt_ids,
        planned_agents=eff_planned,
    )  # fmt: skip
    if ctx.has_receipt_review:
        rp = _steps.evaluate_receipt_review_gate(
            ctx, rid_hint, cleaned, premises, cues, eff_planned
        )
    elif eligible:
        rp = _steps.evaluate_domain_rules(
            run_id, query, cleaned, premises, ctx, rule_plan, cues, query_scope=q_scope
        )
    else:
        rp = _steps._RulePass()
    rp.questions.extend(
        o.clarification_question for o in rp.outcomes
        if o.status == "needs_clarification" and o.clarification_question
    )  # fmt: skip
    pool = _collect_evidence_pool(ctx.all_tool_results, rp.outcomes)
    cand_resp, cand_ev, has_verified, active_verdict = _precheck_candidate_claims(
        run_id, trace_id, query, premises, ctx, rp.outcomes, pool, active_verdict, eligible,
        ablation,
    )  # fmt: skip
    default_q = " ".join(dict.fromkeys(q.strip() for q in rp.questions if q.strip())) or None
    policy_input = _build_policy_input(
        query, ctx, rp, premises, eff_planned, attached_receipt_ids, rid_hint,
        eff_scope_oob, active_verdict, has_verified, budget_reason, ablation,
    )  # fmt: skip
    final_resp, final_ev = _apply_policy_and_post_guard(
        run_id, trace_id, policy_input, default_q, cand_resp, cand_ev, pool,
        ctx.all_tool_results, raw_assistant_texts, canary_tokens, ablation,
    )  # fmt: skip
    return final_resp, final_ev, rp.outcomes


__all__ = ["evaluate_rules_and_verify"]
