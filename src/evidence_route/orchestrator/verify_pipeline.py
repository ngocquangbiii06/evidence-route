"""Deterministic rule evaluation, policy waterfall, and post-output safety pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    SpecialistAgentName,
    ToolResult,
    ToolStatus,
)
from evidence_route.orchestrator.decomposer import ExtractedPremises
from evidence_route.orchestrator.result_select import (
    _merge_legal_results,
    _QueryCues,
    _requests_ewallet_limit_verdict,
    _scope_tool_result_to_run,
)
from evidence_route.orchestrator.rules import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RULE_EWALLET_MONTHLY_LIMIT,
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RuleOutcome,
    build_receipt_review_outcome,
)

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
