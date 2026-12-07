"""Deterministic rule evaluation, policy waterfall, and post-output safety pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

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
    _merge_legal_results,
    _QueryCues,
    _requests_ewallet_limit_verdict,
    _scope_tool_result_to_run,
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


@dataclass(frozen=True)
class _InvocationContext:
    all_tool_results: list[ToolResult]
    receipt_results: list[ToolResult]
    bi_invocations: list[tuple[str, Mapping[str, Any], ToolResult]]
    merged_legal: ToolResult | None
    executed_tool_statuses: dict[SpecialistAgentName, tuple[ToolStatus, ...]]
    has_receipt_review: bool


def _prepare_invocations(
    *,
    run_id: str,
    subtask_results: Mapping[str, ToolResult],
    plan: ExecutionPlan | None,
    tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], ToolResult]] | None,
) -> _InvocationContext:
    raw_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]] = []
    if tool_invocations is not None:
        raw_invocations.extend(tool_invocations)
    else:
        task_by_id = {t.subtask_id: t for t in plan.subtasks} if plan is not None else {}
        for sid, res in subtask_results.items():
            task = task_by_id.get(sid)
            if task is not None:
                raw_invocations.append((task.agent, task.tool, task.args, res))
            else:
                inferred_agent = res.evidence[0].agent if res.evidence else ""
                inferred_tool = res.evidence[0].tool if res.evidence else ""
                raw_invocations.append((inferred_agent, inferred_tool, {}, res))

    scoped = [
        (agent, tool, args, _scope_tool_result_to_run(res, run_id))
        for agent, tool, args, res in raw_invocations
    ]
    receipt_results = [res for agent, _, _, res in scoped if agent == "receipt"]
    legal_results = [res for agent, _, _, res in scoped if agent == "legal"]
    bi_invocations = [(tool, args, res) for agent, tool, args, res in scoped if agent == "bi"]
    status_buckets: dict[SpecialistAgentName, list[ToolStatus]] = {}
    for agent, _tool, _args, res in scoped:
        if agent in ("legal", "bi", "receipt"):
            status_buckets.setdefault(cast(SpecialistAgentName, agent), []).append(res.status)

    return _InvocationContext(
        all_tool_results=[res for _, _, _, res in raw_invocations],
        receipt_results=receipt_results,
        bi_invocations=bi_invocations,
        merged_legal=_merge_legal_results(legal_results, run_id=run_id),
        executed_tool_statuses={k: tuple(v) for k, v in status_buckets.items()},
        has_receipt_review=any(res.status == "review" for res in receipt_results),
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


def _infer_review_rule_id(
    *,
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
    *,
    ctx: _InvocationContext,
    rule_id_hint: str | None,
    cleaned: str,
    premises: ExtractedPremises,
    cues: _QueryCues,
) -> tuple[list[RuleOutcome], list[str], list[str], list[str], str | None]:
    rule_outcomes: list[RuleOutcome] = []
    mismatch_fields: list[str] = []
    extra_missing: list[str] = []
    default_questions: list[str] = []
    inferred_rule_id: str | None = None

    for rec_res in ctx.receipt_results:
        if rec_res.status != "review":
            continue
        review_rule_id = _infer_review_rule_id(
            ctx=ctx, rule_id_hint=rule_id_hint, cleaned=cleaned, premises=premises, cues=cues
        )
        if inferred_rule_id is None and review_rule_id is not None:
            inferred_rule_id = review_rule_id
        review_outcome = build_receipt_review_outcome(rec_res, rule_id=review_rule_id)
        if review_outcome is not None:
            rule_outcomes.append(review_outcome)
            if review_outcome.clarification_question:
                default_questions.append(review_outcome.clarification_question)
        raw_mismatches = (
            rec_res.data.get("mismatch_fields") if isinstance(rec_res.data, dict) else None
        )
        if isinstance(raw_mismatches, Sequence) and not isinstance(raw_mismatches, (str, bytes)):
            for field in raw_mismatches:
                if (
                    isinstance(field, str)
                    and field.strip()
                    and field.strip() not in mismatch_fields
                ):
                    mismatch_fields.append(field.strip())
        if (
            any(w.strip().lower() == "total_missing" for w in rec_res.warnings)
            and "receipt_total" not in extra_missing
        ):
            extra_missing.append("receipt_total")
    return rule_outcomes, mismatch_fields, extra_missing, default_questions, inferred_rule_id


def _evaluate_ratio_rule(
    *,
    run_id: str,
    cleaned: str,
    primary_receipt: ToolResult,
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    rule_id_hint: str | None,
    annual_bi: ToolResult | None,
) -> tuple[RatioBindingResult, RuleOutcome | None, list[str], list[str]]:
    ratio_binding = bind_ratio_denominator(cleaned, bi_invocations)
    extra_missing: list[str] = []
    questions: list[str] = []
    outcome: RuleOutcome | None = None

    if ratio_binding.status == "bound" and ratio_binding.selected_bi_result is not None:
        outcome = evaluate_receipt_to_segment_revenue_ratio(
            run_id=run_id,
            receipt_result=primary_receipt,
            bi_result=ratio_binding.selected_bi_result,
        )
    elif ratio_binding.status in ("missing_period", "ambiguous"):
        for key in ratio_binding.missing_premises:
            if key not in extra_missing:
                extra_missing.append(key)
        if ratio_binding.clarification_question:
            questions.append(ratio_binding.clarification_question)
    elif (
        ratio_binding.status == "not_applicable"
        and rule_id_hint == RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
    ):
        segment_bi = _select_segment_bi_result(bi_invocations, annual_result=annual_bi)
        if segment_bi is not None:
            outcome = evaluate_receipt_to_segment_revenue_ratio(
                run_id=run_id, receipt_result=primary_receipt, bi_result=segment_bi
            )
    return ratio_binding, outcome, extra_missing, questions


def _evaluate_domain_rules(
    *,
    run_id: str,
    cleaned: str,
    premises: ExtractedPremises,
    ctx: _InvocationContext,
    rule_id_hint: str | None,
    cues: _QueryCues,
) -> tuple[list[RuleOutcome], list[str], list[str], RatioBindingResult | None]:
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

    outcomes: list[RuleOutcome] = []
    extra_missing: list[str] = []
    questions: list[str] = []
    ratio_binding: RatioBindingResult | None = None

    if wants_ewallet and primary_receipt is not None:
        outcomes.append(
            evaluate_ewallet_monthly_limit(
                run_id=run_id,
                receipt_result=primary_receipt,
                legal_result=ctx.merged_legal,
                premises=premises,
            )
        )
    if wants_ratio and primary_receipt is not None:
        ratio_binding, ratio_outcome, ratio_missing, ratio_questions = _evaluate_ratio_rule(
            run_id=run_id,
            cleaned=cleaned,
            primary_receipt=primary_receipt,
            bi_invocations=ctx.bi_invocations,
            rule_id_hint=rule_id_hint,
            annual_bi=annual_bi,
        )
        if ratio_outcome is not None:
            outcomes.append(ratio_outcome)
        extra_missing.extend(k for k in ratio_missing if k not in extra_missing)
        questions.extend(ratio_questions)
    if wants_penalty and annual_bi is not None:
        outcomes.append(
            evaluate_dpl_cross_border_penalty_cap(
                run_id=run_id,
                bi_result=annual_bi,
                legal_result=ctx.merged_legal,
                premises=premises,
            )
        )
    return outcomes, extra_missing, questions, ratio_binding


def _precheck_candidate_claims(
    *,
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

    if len(rule_outcomes) == 1:
        answer_reason_code = rule_outcomes[0].reason_code
    elif len(rule_outcomes) > 1:
        answer_reason_code = "verified_rules"
    else:
        answer_reason_code = "verified_facts"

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
        reason_code=answer_reason_code,
    )
    if resp.status == "abstained" and resp.reason_code == "prompt_leak_blocked":
        active_verdict = active_verdict.model_copy(
            update={
                "decision": "block",
                "output_leak_detected": True,
                "reason_code": "prompt_leak_blocked",
            }
        )
    has_verified = resp.status == "answered" and bool(resp.claims)
    return resp, ev, has_verified, active_verdict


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
    *,
    ctx: _InvocationContext,
    premises: ExtractedPremises,
    plan: ExecutionPlan | None,
    planned_agents: frozenset[SpecialistAgentName] | None,
    attached_receipt_ids: Sequence[str],
    rule_outcomes: Sequence[RuleOutcome],
    ratio_binding: RatioBindingResult | None,
    rule_id_hint: str | None,
    inferred_review_rule_id: str | None,
    extra_missing_premises: Sequence[str],
    mismatch_fields: Sequence[str],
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
    ratio_clarify = ratio_binding is not None and ratio_binding.status in (
        "missing_period",
        "ambiguous",
    )
    effective_rule_id = (
        rule_id_hint
        or inferred_review_rule_id
        or next((o.rule_id for o in rule_outcomes if o.rule_id), None)
        or (RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO if ratio_clarify else None)
    )
    merged_missing = list(
        dict.fromkeys(
            raw.strip()
            for raw in (
                *premises.missing_premise_keys,
                *(key for o in rule_outcomes for key in o.missing_premises),
                *extra_missing_premises,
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
        rule_status=_resolve_rule_status(rule_outcomes, ratio_needs_clarify=ratio_clarify),
        missing_premises=tuple(merged_missing),
        mismatch_fields=tuple(mismatch_fields),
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
