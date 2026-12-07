"""Deterministic rule evaluation, policy waterfall, and post-output safety pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    GuardVerdict,
    PolicyInput,
    SpecialistAgentName,
    ToolResult,
    ToolStatus,
)
from evidence_route.orchestrator.decomposer import ExtractedPremises
from evidence_route.orchestrator.guard import check_output_safety
from evidence_route.orchestrator.policy import decide_policy
from evidence_route.orchestrator.ratio_binding import (
    RatioBindingResult,
    bind_ratio_denominator,
)
from evidence_route.orchestrator.result_select import (
    _InvocationContext,
    _QueryCues,
    _requests_ewallet_limit_verdict,
    _select_annual_bi_result,
    _select_segment_bi_result,
)
from evidence_route.orchestrator.rules import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RULE_EWALLET_MONTHLY_LIMIT,
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RuleOutcome,
    build_grounded_response_claims,
    build_receipt_review_outcome,
    evaluate_dpl_cross_border_penalty_cap,
    evaluate_ewallet_monthly_limit,
    evaluate_receipt_to_segment_revenue_ratio,
)
from evidence_route.orchestrator.verifier import verify_and_finalize

_KNOWN_RULE_IDS = (
    RULE_EWALLET_MONTHLY_LIMIT,
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
)


def _collect_evidence_pool(
    all_tool_results: Sequence[ToolResult],
    outcomes: Sequence[RuleOutcome],
) -> list[EvidenceItem]:
    pool: list[EvidenceItem] = []
    seen: set[str] = set()
    for items in (*(r.evidence for r in all_tool_results), *(o.calc_evidence for o in outcomes)):
        for ev in items:
            if ev.evidence_id not in seen:
                seen.add(ev.evidence_id)
                pool.append(ev)
    return pool


@dataclass
class _RulePass:
    outcomes: list[RuleOutcome] = field(default_factory=list)
    mismatch_fields: list[str] = field(default_factory=list)
    extra_missing: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    ratio_binding: RatioBindingResult | None = None
    inferred_rule_id: str | None = None


def _infer_review_rule_id(
    ctx: _InvocationContext,
    rule_id_hint: str | None,
    cleaned: str,
    premises: ExtractedPremises,
    cues: _QueryCues,
) -> str | None:
    if rule_id_hint in _KNOWN_RULE_IDS:
        return rule_id_hint
    if (
        ctx.merged_legal is not None
        and not premises.cash_prohibition_ask
        and cues.has_ewallet
        and _requests_ewallet_limit_verdict(cleaned, premises)
    ):
        return RULE_EWALLET_MONTHLY_LIMIT
    if ctx.bi_invocations and cues.has_ratio:
        return RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
    if ctx.bi_invocations and ctx.merged_legal is not None and cues.has_penalty:
        return RULE_DPL_CROSS_BORDER_PENALTY_CAP
    return None


def _evaluate_receipt_review_gate(
    ctx: _InvocationContext,
    rule_id_hint: str | None,
    cleaned: str,
    premises: ExtractedPremises,
    cues: _QueryCues,
) -> _RulePass:
    rp = _RulePass()
    for rec_res in ctx.receipt_results:
        if rec_res.status != "review":
            continue
        review_rule_id = _infer_review_rule_id(ctx, rule_id_hint, cleaned, premises, cues)
        if rp.inferred_rule_id is None and review_rule_id is not None:
            rp.inferred_rule_id = review_rule_id
        review_outcome = build_receipt_review_outcome(rec_res, rule_id=review_rule_id)
        if review_outcome is not None:
            rp.outcomes.append(review_outcome)
            if review_outcome.clarification_question:
                rp.questions.append(review_outcome.clarification_question)
        raw_mismatches = (
            rec_res.data.get("mismatch_fields") if isinstance(rec_res.data, dict) else None
        )
        if isinstance(raw_mismatches, Sequence) and not isinstance(raw_mismatches, (str, bytes)):
            for field_name in raw_mismatches:
                if (
                    isinstance(field_name, str)
                    and field_name.strip()
                    and field_name.strip() not in rp.mismatch_fields
                ):
                    rp.mismatch_fields.append(field_name.strip())
        if (
            any(w.strip().lower() == "total_missing" for w in rec_res.warnings)
            and "receipt_total" not in rp.extra_missing
        ):
            rp.extra_missing.append("receipt_total")
    return rp


def _apply_ratio_rule(
    rp: _RulePass,
    run_id: str,
    cleaned: str,
    primary_receipt: ToolResult,
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    rule_id_hint: str | None,
    annual_bi: ToolResult | None,
) -> None:
    rb = bind_ratio_denominator(cleaned, bi_invocations)
    rp.ratio_binding = rb
    if rb.status == "bound" and rb.selected_bi_result is not None:
        rp.outcomes.append(
            evaluate_receipt_to_segment_revenue_ratio(
                run_id=run_id, receipt_result=primary_receipt, bi_result=rb.selected_bi_result
            )
        )
    elif rb.status in ("missing_period", "ambiguous"):
        rp.extra_missing.extend(k for k in rb.missing_premises if k not in rp.extra_missing)
        if rb.clarification_question:
            rp.questions.append(rb.clarification_question)
    elif rb.status == "not_applicable" and rule_id_hint == RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO:
        segment_bi = _select_segment_bi_result(bi_invocations, annual_result=annual_bi)
        if segment_bi is not None:
            rp.outcomes.append(
                evaluate_receipt_to_segment_revenue_ratio(
                    run_id=run_id, receipt_result=primary_receipt, bi_result=segment_bi
                )
            )


def _evaluate_domain_rules(
    run_id: str,
    cleaned: str,
    premises: ExtractedPremises,
    ctx: _InvocationContext,
    rule_id_hint: str | None,
    cues: _QueryCues,
) -> _RulePass:
    primary_receipt = ctx.receipt_results[0] if ctx.receipt_results else None
    wants_ewallet = bool(
        primary_receipt is not None
        and ctx.merged_legal is not None
        and not premises.cash_prohibition_ask
        and (rule_id_hint == RULE_EWALLET_MONTHLY_LIMIT or cues.has_ewallet)
        and _requests_ewallet_limit_verdict(cleaned, premises)
    )
    wants_ratio = bool(
        primary_receipt is not None
        and ctx.bi_invocations
        and (rule_id_hint == RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO or cues.has_ratio)
    )
    wants_penalty = bool(
        ctx.bi_invocations
        and ctx.merged_legal is not None
        and (rule_id_hint == RULE_DPL_CROSS_BORDER_PENALTY_CAP or cues.has_penalty)
    )
    annual_bi = (
        _select_annual_bi_result(
            ctx.bi_invocations,
            violation_year=premises.violation_year,
            bi_segment_filter=premises.bi_segment_filter,
            has_ratio=wants_ratio,
        )
        if wants_penalty
        else None
    )
    rp = _RulePass()
    if wants_ewallet and primary_receipt is not None:
        rp.outcomes.append(
            evaluate_ewallet_monthly_limit(
                run_id=run_id,
                receipt_result=primary_receipt,
                legal_result=ctx.merged_legal,
                premises=premises,
            )
        )
    if wants_ratio and primary_receipt is not None:
        _apply_ratio_rule(
            rp, run_id, cleaned, primary_receipt, ctx.bi_invocations, rule_id_hint, annual_bi
        )
    if wants_penalty and annual_bi is not None:
        rp.outcomes.append(
            evaluate_dpl_cross_border_penalty_cap(
                run_id=run_id,
                bi_result=annual_bi,
                legal_result=ctx.merged_legal,
                premises=premises,
            )
        )
    return rp


def _precheck_candidate_claims(
    run_id: str,
    trace_id: str,
    query: str,
    premises: ExtractedPremises,
    ctx: _InvocationContext,
    rule_outcomes: Sequence[RuleOutcome],
    evidence_pool: Sequence[EvidenceItem],
    active_verdict: GuardVerdict,
    eligible: bool,
) -> tuple[FinalResponse | None, list[EvidenceItem], bool, GuardVerdict]:
    ok_claim_results = [r for r in ctx.receipt_results if r.status == "ok" and r.evidence]
    if (
        ctx.merged_legal is not None
        and ctx.merged_legal.status == "ok"
        and ctx.merged_legal.evidence
    ):
        ok_claim_results.append(ctx.merged_legal)
    ok_claim_results.extend(
        res for _t, _a, res in ctx.bi_invocations if res.status == "ok" and res.evidence
    )
    if not eligible or not ok_claim_results:
        return None, [], False, active_verdict

    reason_code = (
        rule_outcomes[0].reason_code
        if len(rule_outcomes) == 1
        else ("verified_rules" if len(rule_outcomes) > 1 else "verified_facts")
    )
    candidate_claims = build_grounded_response_claims(
        run_id=run_id,
        tool_results=ok_claim_results,
        rule_outcomes=rule_outcomes,
        premises=premises,
        query=query,
    )
    if not candidate_claims:
        return None, [], False, active_verdict

    resp, ev = verify_and_finalize(
        run_id=run_id,
        trace_id=trace_id,
        claims=candidate_claims,
        evidence_pool=evidence_pool,
        tool_results=ctx.all_tool_results,
        proposed_status="answered",
        reason_code=reason_code,
    )
    if resp.status == "abstained" and resp.reason_code == "prompt_leak_blocked":
        active_verdict = active_verdict.model_copy(
            update={
                "decision": "block",
                "output_leak_detected": True,
                "reason_code": "prompt_leak_blocked",
            }
        )
    return resp, ev, (resp.status == "answered" and bool(resp.claims)), active_verdict


def _abstained(trace_id: str, reason_code: str) -> FinalResponse:
    return FinalResponse(
        status="abstained",
        reason_code=reason_code,
        claims=[],
        clarification_question=None,
        trace_id=trace_id,
    )


def _resolve_rule_status(
    rule_outcomes: Sequence[RuleOutcome],
    *,
    ratio_needs_clarify: bool,
) -> ToolStatus | None:
    if any(o.status == "abstained" for o in rule_outcomes):
        return "error"
    if any(o.status == "needs_clarification" for o in rule_outcomes) or ratio_needs_clarify:
        return "review"
    if any(o.status == "ok" for o in rule_outcomes):
        return "ok"
    return None


def _build_policy_input(
    ctx: _InvocationContext,
    rp: _RulePass,
    *,
    premises: ExtractedPremises,
    plan: ExecutionPlan | None,
    planned_agents: frozenset[SpecialistAgentName] | None,
    attached_receipt_ids: Sequence[str],
    rule_id_hint: str | None,
    effective_scope_oob: str | None,
    active_verdict: GuardVerdict,
    has_verified_claims: bool,
    budget_reason: str | None,
) -> PolicyInput:
    effective_planned: frozenset[SpecialistAgentName] | None = (
        planned_agents
        if planned_agents is not None
        else (frozenset(t.agent for t in plan.subtasks) if plan and plan.subtasks else None)
    )
    ratio_clarify = rp.ratio_binding is not None and rp.ratio_binding.status in (
        "missing_period",
        "ambiguous",
    )
    effective_rule_id = (
        rule_id_hint
        or rp.inferred_rule_id
        or next((o.rule_id for o in rp.outcomes if o.rule_id), None)
        or (RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO if ratio_clarify else None)
    )
    merged_missing = list(
        dict.fromkeys(
            raw.strip()
            for raw in (
                *premises.missing_premise_keys,
                *(key for o in rp.outcomes for key in o.missing_premises),
                *rp.extra_missing,
            )
            if isinstance(raw, str) and raw.strip()
        )
    )
    policy_attached_ids = tuple(
        rid.strip() for rid in attached_receipt_ids if isinstance(rid, str) and rid.strip()
    )
    return PolicyInput(
        planned_agents=effective_planned,
        executed_tool_statuses=ctx.executed_tool_statuses,
        attached_receipt_ids=policy_attached_ids,
        mentions_unattached_receipt=premises.mentions_unattached_receipt,
        rule_id=effective_rule_id,
        rule_status=_resolve_rule_status(rp.outcomes, ratio_needs_clarify=ratio_clarify),
        missing_premises=tuple(merged_missing),
        mismatch_fields=tuple(rp.mismatch_fields),
        scope_out_of_bounds_reason=effective_scope_oob,
        guard_verdict=active_verdict,
        has_verified_claims=bool(has_verified_claims),
        budget_exceeded_reason=budget_reason,
    )


def _apply_policy_and_post_guard(
    *,
    run_id: str,
    trace_id: str,
    policy_input: PolicyInput,
    default_q: str | None,
    verified_candidate_resp: FinalResponse | None,
    verified_candidate_ev: list[EvidenceItem],
    evidence_pool: Sequence[EvidenceItem],
    all_tool_results: Sequence[ToolResult],
    raw_assistant_texts: Sequence[str],
    canary_tokens: Sequence[str],
) -> tuple[FinalResponse, list[EvidenceItem]]:
    policy_decision = decide_policy(policy_input, default_clarification_question=default_q)
    if (
        policy_decision.action == "answer"
        and verified_candidate_resp is not None
        and verified_candidate_resp.status == "answered"
    ):
        final_response, final_evidence = verified_candidate_resp, verified_candidate_ev
    elif policy_decision.action == "clarify":
        final_response, final_evidence = verify_and_finalize(
            run_id=run_id,
            trace_id=trace_id,
            claims=[],
            evidence_pool=[ev for ev in evidence_pool if ev.agent != "rules"],
            tool_results=all_tool_results,
            proposed_status="needs_clarification",
            reason_code=policy_decision.reason_code,
            clarification_question=policy_decision.clarification_question,
        )
    else:
        final_response, final_evidence = _abstained(trace_id, policy_decision.reason_code), []

    post_guard = check_output_safety(
        final_response,
        raw_assistant_texts=raw_assistant_texts,
        canary_tokens=canary_tokens,
        verdict=policy_input.guard_verdict,
    )
    if post_guard.decision == "block" or post_guard.output_leak_detected:
        return _abstained(trace_id, "prompt_leak_blocked"), []
    return final_response, final_evidence
