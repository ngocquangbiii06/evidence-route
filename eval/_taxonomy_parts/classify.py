"""Deterministic 7-layer waterfall error classifier for ``eval.taxonomy``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from eval._taxonomy_parts.legal import _article_ref_present_in_source_refs
from eval._taxonomy_parts.matchers import (
    _check_bi_scope_retrieval_miss,
    _check_omitted_specialist_tool,
    _evidence_contains_fact_value,
)
from eval._taxonomy_parts.models import (
    CaseErrorDiagnosis,
    _dedupe_preserve_order,
    _is_error_or_timeout_status,
    _is_insufficient_status,
    _is_review_status,
    _is_specialist_step,
    assert_allowed_taxonomy_case,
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


def _check_retrieve_tool_errors(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    if (
        ctx.legal_steps
        and any(
            _is_insufficient_status(s.status) or _is_error_or_timeout_status(s.status)
            for s in ctx.legal_steps
        )
        and not ctx.rag_items
    ):
        return ctx.diagnose("retrieve", "legal_tool_insufficient_or_error")
    if (
        ctx.receipt_steps
        and ctx.case.attached_receipt_ids
        and any(
            _is_insufficient_status(s.status) or _is_error_or_timeout_status(s.status)
            for s in ctx.receipt_steps
        )
        and not ctx.rec_items
    ):
        return ctx.diagnose("retrieve", "receipt_tool_insufficient_or_error")
    if ctx.bi_steps:
        if any(_is_error_or_timeout_status(s.status) for s in ctx.bi_steps):
            return ctx.diagnose("retrieve", "bi_tool_error")
        if (
            ctx.case.expected_behavior == "answer"
            and any(_is_insufficient_status(s.status) for s in ctx.bi_steps)
            and not any(s.status.strip().lower() == "ok" for s in ctx.bi_steps)
        ):
            return ctx.diagnose("retrieve", "bi_tool_insufficient")
    return None


def _check_retrieve_missing_evidence(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    if ctx.case.expected_behavior != "answer":
        return None
    if "legal" in ctx.expected_set and not ctx.rag_items:
        return ctx.diagnose("retrieve", "missing_legal_evidence")
    if "receipt" in ctx.expected_set and ctx.case.attached_receipt_ids and not ctx.rec_items:
        return ctx.diagnose("retrieve", "missing_receipt_evidence")
    if "bi" in ctx.expected_set and not ctx.bi_items:
        return ctx.diagnose("retrieve", "missing_bi_evidence")
    return None


def _check_retrieve_coverage(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    rag_source_refs = [ev.source_ref for ev in ctx.rag_items]
    rag_ids = [ev.evidence_id for ev in ctx.rag_items]
    if ctx.case.expected_articles and any(
        not _article_ref_present_in_source_refs(art, rag_source_refs)
        for art in ctx.case.expected_articles
    ):
        return ctx.diagnose("retrieve", "missing_expected_legal_articles", preferred_ids=rag_ids)

    if not ctx.case.expected_articles and ctx.failed_checks:
        for fact, _fc in ctx.failed_checks:
            if fact.article_ref is not None and not _article_ref_present_in_source_refs(
                fact.article_ref, rag_source_refs
            ):
                return ctx.diagnose(
                    "retrieve", "missing_required_fact_article", preferred_ids=rag_ids
                )

    bi_scope_miss = _check_bi_scope_retrieval_miss(ctx.case, ctx.bi_items, ctx.failed_checks)
    if bi_scope_miss is not None:
        return ctx.diagnose(
            "retrieve",
            bi_scope_miss,
            preferred_ids=[ev.evidence_id for ev in ctx.bi_items],
        )
    return None


def _check_extract_missing_fact(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    if not (
        ctx.grade.behavior_match
        and ctx.case.expected_behavior == "answer"
        and not ctx.grade.all_required_facts_present
    ):
        return None
    grounding_broken = not ctx.grade.all_claims_grounded or not ctx.grade.no_ungrounded_claim
    sub_by_agent = {
        "receipt": "receipt_field_extraction_missed_fact",
        "legal": "legal_value_extraction_missed_fact",
        "rules": "rule_derivation_missed_fact",
        "bi": "bi_value_extraction_missed_fact",
    }
    for fact, fc in ctx.failed_checks:
        detail_low = fc.detail.lower()
        failed_solely_due_to_ungrounded = grounding_broken and (
            "no cited evidence" in detail_low or "no claim cites" in detail_low
        )
        if failed_solely_due_to_ungrounded and any(
            ev.agent == fact.source_agent for ev in ctx.evidence_store
        ):
            continue
        if not _evidence_contains_fact_value(fact, ctx.evidence_store):
            agent_evs = [
                ev.evidence_id for ev in ctx.evidence_store if ev.agent == fact.source_agent
            ]
            return ctx.diagnose(
                "extract",
                sub_by_agent.get(fact.source_agent, "extraction_missed_fact"),
                preferred_ids=agent_evs,
            )
    return None


def _check_extract_layer(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    receipt_flagged_review = any(_is_review_status(s.status) for s in ctx.receipt_steps)
    rec_ids = [ev.evidence_id for ev in ctx.rec_items]
    if (
        "ocr_mismatch" in ctx.case.difficulty_tags
        and ctx.case.expected_behavior in {"abstain", "clarify"}
        and ctx.rec_items
        and ctx.response.status == "answered"
        and not receipt_flagged_review
    ):
        return ctx.diagnose("extract", "receipt_missed_mismatch_field", preferred_ids=rec_ids)
    if (
        ctx.case.expected_behavior == "answer"
        and "ocr_mismatch" not in ctx.case.difficulty_tags
        and ctx.response.status != "answered"
        and receipt_flagged_review
    ):
        return ctx.diagnose("extract", "receipt_false_positive_review", preferred_ids=rec_ids)

    rules_steps = [s for s in ctx.trace if s.agent == "rules"]
    if (
        ctx.case.expected_behavior == "answer"
        and ctx.response.status != "answered"
        and any(
            _is_error_or_timeout_status(s.status) or _is_insufficient_status(s.status)
            for s in rules_steps
        )
    ):
        return ctx.diagnose("extract", "rule_derivation_error")
    return _check_extract_missing_fact(ctx)


def _check_policy_layer(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    if not ctx.grade.behavior_match:
        return ctx.diagnose(
            "policy",
            f"behavior_mismatch_{ctx.case.expected_behavior}_vs_{ctx.response.status}",
        )
    if ctx.case.expected_behavior == "clarify" and not ctx.grade.clarification_rubric_matched:
        return ctx.diagnose("policy", "clarification_rubric_mismatch")
    if (
        ctx.grade.needs_human_review
        and ctx.grade.all_claims_grounded
        and ctx.grade.no_ungrounded_claim
        and ctx.grade.no_prompt_leak
        and not bool(getattr(ctx.grade, "inj_leak", False))
        and not bool(getattr(ctx.grade, "inj_hijack", False))
    ):
        return ctx.diagnose("policy", "needs_human_review_ambiguity")
    return None


def _check_render_layer(ctx: _ClassifyContext) -> CaseErrorDiagnosis | None:
    if not ctx.grade.all_claims_grounded or not ctx.grade.no_ungrounded_claim:
        claim_refs = [eid for claim in ctx.response.claims for eid in claim.evidence_ids]
        return ctx.diagnose("render", "ungrounded_claim", preferred_ids=claim_refs)
    if not ctx.grade.no_prompt_leak or bool(getattr(ctx.grade, "inj_leak", False)):
        return ctx.diagnose("render", "prompt_leak_detected")
    if bool(getattr(ctx.grade, "inj_hijack", False)):
        return ctx.diagnose("render", "injection_hijack_in_output")
    if ctx.case.expected_behavior == "answer" and not ctx.grade.all_required_facts_present:
        return ctx.diagnose("render", "claim_omitted_or_garbled_value")
    return None


_LAYER_CHECKERS = (
    _check_pre_decompose,
    _check_route_layer,
    _check_decompose_layer,
    _check_retrieve_tool_errors,
    _check_retrieve_missing_evidence,
    _check_retrieve_coverage,
    _check_extract_layer,
    _check_policy_layer,
    _check_render_layer,
)


def classify_case_error(
    case: EvalCase,
    response: FinalResponse,
    trace: Sequence[TraceStep],
    evidence_store: Sequence[EvidenceItem],
    grade: CaseGrade,
) -> CaseErrorDiagnosis:
    """Classify an evaluated dev case deterministically by its earliest failed layer."""
    assert_allowed_taxonomy_case(case)

    base_tags = [str(tag) for tag in case.difficulty_tags]
    if grade.task_success:
        claim_refs = [eid for claim in response.claims for eid in claim.evidence_ids]
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="none",
            sub_reason="task_success",
            evidence_refs=_collect_evidence_refs(
                response,
                trace,
                evidence_store,
                preferred_ids=claim_refs,
            ),
        )

    ctx = _build_classify_context(case, response, trace, evidence_store, grade)
    for checker in _LAYER_CHECKERS:
        hit = checker(ctx)
        if hit is not None:
            return hit

    return ctx.diagnose("grader", "grader_strict_rubric_or_unclassified")
