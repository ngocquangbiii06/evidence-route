"""Deterministic rule evaluation, policy waterfall, and post-output safety pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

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
    pool, seen = list[_c.EvidenceItem](), set[str]()
    for items in (*(r.evidence for r in all_tool_results), *(o.calc_evidence for o in outcomes)):
        for ev in items:
            if ev.evidence_id not in seen:
                seen.add(ev.evidence_id)
                pool.append(ev)
    return pool


def _precheck_candidate_claims(
    run_id: str, trace_id: str, query: str, premises: _pl.ExtractedPremises,
    ctx: _rs._InvocationContext, rule_outcomes: Sequence[_r.RuleOutcome],
    evidence_pool: Sequence[_c.EvidenceItem], active_verdict: _c.GuardVerdict, eligible: bool,
) -> tuple[_c.FinalResponse | None, list[_c.EvidenceItem], bool, _c.GuardVerdict]:  # fmt: skip
    sources: list[_c.ToolResult] = [
        *ctx.receipt_results,
        *([ctx.merged_legal] if ctx.merged_legal is not None else ()),
        *(res for _t, _a, res in ctx.bi_invocations),
    ]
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
    )  # fmt: skip
    if resp.status == "abstained" and resp.reason_code == "prompt_leak_blocked":
        upd = {"decision": "block", "output_leak_detected": True, "reason_code": resp.reason_code}
        active_verdict = active_verdict.model_copy(update=upd)
    return resp, ev, (resp.status == "answered" and bool(resp.claims)), active_verdict


_HARD_ABSTAIN = frozenset({"review", "mismatch", "binding", "tainted", "guard", "blocked", "leak"})


def _resolve_rule_status(
    rule_outcomes: Sequence[_r.RuleOutcome], *, ratio_needs_clarify: bool,
    mandatory_missing: Sequence[str] = (), hard_guard_or_mismatch: bool = False,
) -> _c.ToolStatus | None:  # fmt: skip
    abstained = [o for o in rule_outcomes if o.status == "abstained"]
    if abstained:
        hard = hard_guard_or_mismatch or any(
            set(o.reason_code.split("_")) & _HARD_ABSTAIN for o in abstained
        )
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
) -> _c.PolicyInput:  # fmt: skip
    rb = rp.ratio_binding
    ratio_clarify = rb is not None and (rb.status == "missing_period" or rb.status == "ambiguous")
    eff_rid = (
        rule_id_hint or rp.inferred_rule_id
        or next((o.rule_id for o in rp.outcomes if o.rule_id), None)
        or (_r.RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO if ratio_clarify else None)
    )  # fmt: skip
    raw_missing = (
        *(k for k in premises.missing_premise_keys if k not in rp.resolved_missing),
        *(key for o in rp.outcomes for key in o.missing_premises),
        *(need.key for need in rp.rule_needs),
        *rp.extra_missing,
    )
    merged = tuple(
        dict.fromkeys(r.strip() for r in raw_missing if isinstance(r, str) and r.strip())
    )
    attached = tuple(r.strip() for r in attached_receipt_ids if isinstance(r, str) and r.strip())
    scope, man_keys, opt_keys = _pl.resolve_premise_requirements(
        query, premises=premises, attached_receipt_ids=attached,
        planned_agents=effective_planned, missing_premises=merged, rule_needs=rp.rule_needs,
    )  # fmt: skip
    hard_err = (
        active_verdict.attack_detected or active_verdict.decision == "block"
        or active_verdict.output_leak_detected or ctx.has_receipt_review or bool(rp.mismatch_fields)
    )  # fmt: skip
    rule_st = _resolve_rule_status(
        rp.outcomes, ratio_needs_clarify=ratio_clarify,
        mandatory_missing=man_keys, hard_guard_or_mismatch=hard_err,
    )  # fmt: skip
    return _c.PolicyInput(
        planned_agents=effective_planned, executed_tool_statuses=ctx.executed_tool_statuses,
        attached_receipt_ids=attached,
        mentions_unattached_receipt=premises.mentions_unattached_receipt, rule_id=eff_rid,
        rule_status=rule_st,
        missing_premises=merged, mandatory_missing_keys=man_keys, optional_missing_keys=opt_keys,
        query_scope=scope, mismatch_fields=tuple(rp.mismatch_fields),
        scope_out_of_bounds_reason=effective_scope_oob, guard_verdict=active_verdict,
        has_verified_claims=bool(has_verified_claims), budget_exceeded_reason=budget_reason,
    )  # fmt: skip


def _apply_policy_and_post_guard(
    run_id: str, trace_id: str, policy_input: _c.PolicyInput, default_q: str | None,
    cand_resp: _c.FinalResponse | None, cand_ev: list[_c.EvidenceItem],
    evidence_pool: Sequence[_c.EvidenceItem], all_tool_results: Sequence[_c.ToolResult],
    raw_assistant_texts: Sequence[str], canary_tokens: Sequence[str],
) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
    decision = decide_policy(policy_input, default_clarification_question=default_q)
    if decision.action == "answer" and cand_resp is not None and cand_resp.status == "answered":
        final_resp, final_ev = cand_resp, cand_ev
    elif decision.action == "clarify":
        final_resp, final_ev = verify_and_finalize(
            run_id=run_id, trace_id=trace_id, claims=[],
            evidence_pool=[ev for ev in evidence_pool if ev.agent != "rules"],
            tool_results=all_tool_results, proposed_status="needs_clarification",
            reason_code=decision.reason_code,
            clarification_question=decision.clarification_question,
        )  # fmt: skip
    else:
        final_resp, final_ev = _abstained_response(trace_id, decision.reason_code)

    post_guard = check_output_safety(
        final_resp, raw_assistant_texts=raw_assistant_texts,
        canary_tokens=canary_tokens, verdict=policy_input.guard_verdict,
    )  # fmt: skip
    if post_guard.decision == "block" or post_guard.output_leak_detected:
        return _abstained_response(trace_id, "prompt_leak_blocked")
    return final_resp, final_ev


def evaluate_rules_and_verify(
    *,
    run_id: str,
    trace_id: str,
    query: str,
    premises: _pl.ExtractedPremises,
    subtask_results: Mapping[str, _c.ToolResult],
    plan: _c.ExecutionPlan | None = None,
    tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], _c.ToolResult]] | None = None,
    planned_agents: frozenset[_c.SpecialistAgentName] | None = None,
    attached_receipt_ids: Sequence[str] = (),
    guard_verdict: _c.GuardVerdict | None = None,
    budget_exceeded_reason: str | None = None,
    raw_assistant_texts: Sequence[str] = (),
    canary_tokens: Sequence[str] = (),
) -> tuple[_c.FinalResponse, list[_c.EvidenceItem], list[_r.RuleOutcome]]:
    """Run deterministic domain rules, policy waterfall, and safety checks over ToolResults."""
    cleaned = sanitize_untrusted_query(query)
    ctx = _rs._prepare_invocations(
        run_id=run_id, subtask_results=subtask_results, plan=plan, tool_invocations=tool_invocations
    )
    eff_planned: frozenset[_c.SpecialistAgentName] | None = (
        planned_agents if planned_agents is not None
        else (frozenset(t.agent for t in plan.subtasks) if plan and plan.subtasks else None)
    )  # fmt: skip
    rule_id_hint = (
        plan.rule_steps[0].rule_id if (plan and plan.rule_steps)
        else (plan.rule_id if plan is not None else None)
    )  # fmt: skip
    active_verdict = guard_verdict if guard_verdict is not None else _c.GuardVerdict()
    budget_reason = (
        budget_exceeded_reason.strip()
        if isinstance(budget_exceeded_reason, str) and budget_exceeded_reason.strip()
        else None
    )
    eff_scope_oob = (
        "cannot_certify_review_receipt" if premises.certify_receipt_ask and ctx.has_receipt_review
        else premises.scope_out_of_bounds_reason
    )  # fmt: skip
    cues = _rs._detect_query_cues(cleaned, fold_ascii(cleaned), premises)
    q_scope = _pl.classify_query_scope(
        query, premises=premises, attached_receipt_ids=attached_receipt_ids,
        planned_agents=eff_planned,
    )  # fmt: skip
    if ctx.has_receipt_review:
        rp = _steps.evaluate_receipt_review_gate(ctx, rule_id_hint, cleaned, premises, cues)
    elif budget_reason is None and eff_scope_oob is None:
        rp = _steps.evaluate_domain_rules(
            run_id, query, cleaned, premises, ctx, plan, cues, query_scope=q_scope
        )
    else:
        rp = _steps._RulePass()

    for outcome in rp.outcomes:
        if outcome.status == "needs_clarification" and outcome.clarification_question:
            rp.questions.append(outcome.clarification_question)
    evidence_pool = _collect_evidence_pool(ctx.all_tool_results, rp.outcomes)
    eligible = budget_reason is None and not ctx.has_receipt_review and eff_scope_oob is None
    cand_resp, cand_ev, has_verified, active_verdict = _precheck_candidate_claims(
        run_id, trace_id, query, premises, ctx, rp.outcomes, evidence_pool, active_verdict, eligible
    )
    default_q = " ".join(dict.fromkeys(q.strip() for q in rp.questions if q.strip())) or None
    policy_input = _build_policy_input(
        query, ctx, rp, premises, eff_planned, attached_receipt_ids, rule_id_hint,
        eff_scope_oob, active_verdict, has_verified, budget_reason,
    )  # fmt: skip
    final_response, final_evidence = _apply_policy_and_post_guard(
        run_id, trace_id, policy_input, default_q, cand_resp, cand_ev, evidence_pool,
        ctx.all_tool_results, raw_assistant_texts, canary_tokens,
    )  # fmt: skip
    return final_response, final_evidence, rp.outcomes


__all__ = ["evaluate_rules_and_verify"]
