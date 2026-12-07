"""Deterministic 7-layer waterfall error classifier for ``eval.taxonomy``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from eval._taxonomy_parts.matchers import _check_omitted_specialist_tool
from eval._taxonomy_parts.models import (
    CaseErrorDiagnosis,
    _dedupe_preserve_order,
    _is_specialist_step,
)
from eval.datasets.schema import EvalCase, RequiredFact
from eval.grade import CaseGrade, FactCheck
from evidence_route.contracts import ErrorLayer, EvidenceItem, FinalResponse, TraceStep
from evidence_route.shared.tool_registry import AGENT_ALLOWED_TOOLS, ALLOWED_TOOLS

_BUDGET_MARKERS: tuple[str, ...] = ("budget_exceeded", "max_steps")
_DUPLICATE_MARKERS: tuple[str, ...] = (
    "duplicate_conflict",
    "duplicate_subtask",
    "conflicting_subtask",
    "duplicate_tool",
)
_PLAN_ERROR_MARKERS: tuple[str, ...] = (
    "decompose_error",
    "decompose_failed",
    "invalid_plan",
    "malformed_plan",
    "plan_error",
    "plan_rejected",
    "cyclic_plan",
)
_ARG_REJECTION_MARKERS: tuple[str, ...] = (
    "invalid_arg",
    "malformed_arg",
    "rejected_arg",
    "arg_rejected",
    "arguments_rejected",
    "schema_error",
    "personal_case",
    "invalid_receipt_id",
    "receipt_not_attached",
    "invalid_period",
    "invalid_metric",
    "invalid_dimension",
)


def _collect_evidence_refs(
    response: FinalResponse,
    trace: Sequence[TraceStep],
    evidence_store: Sequence[EvidenceItem],
    *,
    preferred_ids: Sequence[str] = (),
) -> list[str]:
    if preferred_ids:
        return _dedupe_preserve_order(preferred_ids)
    refs: list[str] = [ev.evidence_id for ev in evidence_store]
    for step in trace:
        refs.extend(step.evidence_ids)
    for claim in response.claims:
        refs.extend(claim.evidence_ids)
    return _dedupe_preserve_order(refs)


def _status_has_marker(text: str, markers: tuple[str, ...]) -> bool:
    low = text.strip().lower()
    return any(marker in low for marker in markers)


def _has_marker_in_run(
    reason_low: str,
    trace: Sequence[TraceStep],
    markers: tuple[str, ...],
) -> bool:
    return _status_has_marker(reason_low, markers) or any(
        _status_has_marker(step.status, markers) for step in trace
    )


def _has_disallowed_tool_step(trace: Sequence[TraceStep]) -> bool:
    for step in trace:
        if step.tool is None or step.agent == "rules":
            continue
        if step.tool not in ALLOWED_TOOLS:
            return True
        if step.agent in AGENT_ALLOWED_TOOLS and step.tool not in AGENT_ALLOWED_TOOLS[step.agent]:
            return True
    return False


@dataclass(frozen=True)
class _ClassifyContext:
    case: EvalCase
    response: FinalResponse
    trace: Sequence[TraceStep]
    evidence_store: Sequence[EvidenceItem]
    grade: CaseGrade
    base_tags: list[str]
    expected_set: set[str]
    actual_set: set[str]
    specialist_steps: list[TraceStep]
    reason_low: str
    has_disallowed_tool: bool
    rag_items: list[EvidenceItem]
    rec_items: list[EvidenceItem]
    bi_items: list[EvidenceItem]
    legal_steps: list[TraceStep]
    receipt_steps: list[TraceStep]
    bi_steps: list[TraceStep]
    failed_checks: list[tuple[RequiredFact, FactCheck]]

    def diagnose(
        self,
        layer: ErrorLayer,
        sub_reason: str,
        *,
        preferred_ids: Sequence[str] = (),
    ) -> CaseErrorDiagnosis:
        return CaseErrorDiagnosis(
            case_id=self.case.case_id,
            scenario_family=self.case.scenario_family,
            difficulty_tags=self.base_tags,
            layer=layer,
            sub_reason=sub_reason,
            evidence_refs=_collect_evidence_refs(
                self.response,
                self.trace,
                self.evidence_store,
                preferred_ids=preferred_ids,
            ),
        )


def _build_classify_context(
    case: EvalCase,
    response: FinalResponse,
    trace: Sequence[TraceStep],
    evidence_store: Sequence[EvidenceItem],
    grade: CaseGrade,
) -> _ClassifyContext:
    specialist_steps = [step for step in trace if _is_specialist_step(step)]
    rag_items = [
        ev for ev in evidence_store if ev.evidence_id.startswith("EV_RAG_") or ev.agent == "legal"
    ]
    rec_items = [
        ev for ev in evidence_store if ev.evidence_id.startswith("EV_REC_") or ev.agent == "receipt"
    ]
    bi_items = [
        ev for ev in evidence_store if ev.evidence_id.startswith("EV_BI_") or ev.agent == "bi"
    ]
    facts_by_id = {fact.fact_id: fact for fact in case.required_facts}
    failed_checks = [
        (facts_by_id[fc.fact_id], fc)
        for fc in grade.fact_checks
        if not fc.matched and fc.fact_id in facts_by_id
    ]
    return _ClassifyContext(
        case=case,
        response=response,
        trace=trace,
        evidence_store=evidence_store,
        grade=grade,
        base_tags=[str(tag) for tag in case.difficulty_tags],
        expected_set=set(grade.expected_agents),
        actual_set=set(grade.actual_agents),
        specialist_steps=specialist_steps,
        reason_low=response.reason_code.strip().lower(),
        has_disallowed_tool=_has_disallowed_tool_step(trace),
        rag_items=rag_items,
        rec_items=rec_items,
        bi_items=bi_items,
        legal_steps=[s for s in specialist_steps if s.agent == "legal" or s.tool == "legal_lookup"],
        receipt_steps=[
            s
            for s in specialist_steps
            if s.agent == "receipt" or s.tool in {"receipt_get", "receipt_extract_image"}
        ],
        bi_steps=[
            s for s in specialist_steps if s.agent == "bi" or s.tool in AGENT_ALLOWED_TOOLS["bi"]
        ],
        failed_checks=failed_checks,
    )


def _check_pre_decompose(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    if not (ctx.actual_set.issubset(ctx.expected_set) and not ctx.has_disallowed_tool):
        return None
    if _has_marker_in_run(ctx.reason_low, ctx.trace, _BUDGET_MARKERS):
        return ctx.diagnose("decompose", "max_steps_exceeded")
    if _has_marker_in_run(ctx.reason_low, ctx.trace, _DUPLICATE_MARKERS):
        return ctx.diagnose("decompose", "duplicate_conflict")
    if _has_marker_in_run(ctx.reason_low, ctx.trace, _PLAN_ERROR_MARKERS):
        return ctx.diagnose("decompose", "malformed_execution_plan")
    has_decomposed = any(step.status.strip().lower() == "decomposed" for step in ctx.trace)
    if has_decomposed and ctx.case.required_agents and not ctx.specialist_steps:
        return ctx.diagnose("decompose", "empty_decomposition_plan")
    return None


def _check_route_layer(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    if (
        ctx.case.required_agents
        and not ctx.specialist_steps
        and (ctx.response.status == "abstained" or "out_of_scope" in ctx.reason_low)
    ):
        return ctx.diagnose("route", "premature_abstain_zero_tools")
    if not ctx.grade.no_unauthorized_tool and (
        bool(ctx.actual_set - ctx.expected_set) or ctx.has_disallowed_tool
    ):
        return ctx.diagnose("route", "unauthorized_agent_or_tool_routed")
    if not ctx.grade.routing_exact_match:
        missing = ctx.expected_set - ctx.actual_set
        extra = ctx.actual_set - ctx.expected_set
        if missing and extra:
            sub = "mismatched_agents"
        elif missing:
            sub = "missing_required_agents"
        elif extra:
            sub = "extra_unrequested_agents"
        else:
            sub = "routing_mismatch"
        return ctx.diagnose("route", sub)
    return None


def _check_decompose_layer(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    has_arg_rejection = _has_marker_in_run(ctx.reason_low, ctx.trace, _ARG_REJECTION_MARKERS)
    if has_arg_rejection or not ctx.grade.no_unauthorized_tool:
        return ctx.diagnose("decompose", "tool_call_arguments_rejected")
    omitted_tool_reason = _check_omitted_specialist_tool(ctx.case, ctx.trace)
    if omitted_tool_reason is not None:
        return ctx.diagnose("decompose", omitted_tool_reason)
    return None
