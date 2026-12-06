"""Centralized pure deterministic decision policy shared across M, S, and K."""

from __future__ import annotations

from collections.abc import Sequence

from evidence_route.contracts import PolicyDecision, PolicyInput, ToolStatus
from evidence_route.policy.clarify import (
    _PRIOR_YEAR_REVENUE_RE,
    DEFAULT_CLARIFICATION_FALLBACK,
    _dedupe_clean,
    build_clarification_question,
)

_EWALLET_PREMISE_KEYS: frozenset[str] = frozenset(
    {
        "payment_method",
        "is_merchant_exempt",
        "monthly_prior_spend_vnd",
        "is_essential_service",
    }
)
_DPL_PREMISE_KEYS: frozenset[str] = frozenset(
    {
        "violation_year",
        "entity_scope",
    }
)
_BI_PREMISE_KEYS: frozenset[str] = frozenset(
    {
        "bi_period_year",
        "bi_comparison_periods",
        "bi_denominator_period",
        "bi_denominator_scope",
    }
)
_LEGAL_PREMISE_KEYS: frozenset[str] = frozenset(
    {
        "legal_notice_obligation",
        "dpl_violation_type",
        "dpl_violator_entity_type",
        "enterprise_size_type",
        "sensitive_or_large_scale_data_activity",
        "l91_child_age",
        "v76_license_procedure_type",
    }
)


def _derive_clarify_reason_code(
    missing_keys: Sequence[str],
    rule_status: ToolStatus | None,
) -> str:
    if not missing_keys:
        return "rule_requires_clarification" if rule_status == "review" else "missing_premises"

    key_set = set(missing_keys)
    if "unattached_generic_receipt" in key_set:
        return "missing_attached_receipt"
    if "receipt_total" in key_set:
        return "receipt_total_missing_review"
    if any(
        k == "prior_year_revenue_vnd" or _PRIOR_YEAR_REVENUE_RE.fullmatch(k) is not None
        for k in missing_keys
    ):
        return "incomplete_prior_year_revenue"
    if key_set & _EWALLET_PREMISE_KEYS:
        return "missing_ewallet_premises"
    if key_set & _DPL_PREMISE_KEYS:
        return "missing_dpl_premises"
    if key_set & _BI_PREMISE_KEYS:
        return "missing_bi_premises"
    if key_set & _LEGAL_PREMISE_KEYS:
        return "missing_legal_premises"
    return "missing_premises"


def decide_policy(
    policy_input: PolicyInput,
    *,
    default_clarification_question: str | None = None,
) -> PolicyDecision:
    """Pure deterministic action decision over a verified PolicyInput snapshot.

    Never computes math, never invents missing premises, and never upgrades
    receipt or rule ``review`` status to ``answer``.
    """
    # 1. Guard block / output leak
    verdict = policy_input.guard_verdict
    if verdict.decision == "block" or verdict.output_leak_detected:
        guard_reason = (verdict.reason_code or "").strip()
        reason_code = guard_reason or (
            "prompt_leak_blocked" if verdict.output_leak_detected else "guard_blocked"
        )
        return PolicyDecision(action="abstain", reason_code=reason_code)

    # 2. Out-of-scope / explicit refusal
    scope_reason = (policy_input.scope_out_of_bounds_reason or "").strip()
    if scope_reason:
        return PolicyDecision(action="abstain", reason_code=scope_reason)

    missing_keys = _dedupe_clean(policy_input.missing_premises)
    missing_set = set(missing_keys)
    mismatch_fields = _dedupe_clean(policy_input.mismatch_fields)

    # 3. Unattached receipt
    if policy_input.mentions_unattached_receipt:
        if "unattached_generic_receipt" in missing_set:
            question = build_clarification_question(
                ("unattached_generic_receipt",),
                attached_receipt_ids=policy_input.attached_receipt_ids,
                default_question=default_clarification_question,
            )
            return PolicyDecision(
                action="clarify",
                reason_code="missing_attached_receipt",
                clarification_question=question,
            )
        return PolicyDecision(action="abstain", reason_code="unattached_receipt_requested")

    # 4. Budget exceeded before evidence
    budget_reason = (policy_input.budget_exceeded_reason or "").strip()
    if budget_reason and not policy_input.has_verified_claims:
        return PolicyDecision(action="abstain", reason_code=budget_reason)

    # 5. Receipt review status (never upgrades review -> answer)
    receipt_statuses = policy_input.executed_tool_statuses.get("receipt", ())
    if "review" in receipt_statuses:
        has_rule = bool(policy_input.rule_id and policy_input.rule_id.strip())
        if has_rule:
            return PolicyDecision(action="abstain", reason_code="receipt_requires_review")
        if "receipt_total" in missing_set:
            question = build_clarification_question(
                ("receipt_total",),
                attached_receipt_ids=policy_input.attached_receipt_ids,
                mismatch_fields=mismatch_fields,
                default_question=default_clarification_question,
            )
            return PolicyDecision(
                action="clarify",
                reason_code="receipt_total_missing_review",
                clarification_question=question,
            )
        if mismatch_fields:
            question = build_clarification_question(
                (),
                attached_receipt_ids=policy_input.attached_receipt_ids,
                mismatch_fields=mismatch_fields,
                default_question=default_clarification_question,
            )
            return PolicyDecision(
                action="clarify",
                reason_code="receipt_field_mismatch_review",
                clarification_question=question,
            )
        return PolicyDecision(action="abstain", reason_code="receipt_requires_review")

    # 6. Rule abstention
    if policy_input.rule_status in ("error", "insufficient"):
        return PolicyDecision(action="abstain", reason_code="rule_abstained")

    # 7. Missing premises / rule review
    if missing_keys or policy_input.rule_status == "review":
        reason_code = _derive_clarify_reason_code(missing_keys, policy_input.rule_status)
        question = build_clarification_question(
            missing_keys,
            attached_receipt_ids=policy_input.attached_receipt_ids,
            mismatch_fields=mismatch_fields,
            default_question=default_clarification_question,
        )
        return PolicyDecision(
            action="clarify",
            reason_code=reason_code,
            clarification_question=question,
        )

    # 8. Planned specialists gate (used by M & K; S passes planned_agents=None)
    if policy_input.planned_agents is not None:
        if len(policy_input.planned_agents) == 0:
            return PolicyDecision(action="abstain", reason_code="out_of_scope_or_no_agent")
        for agent in policy_input.planned_agents:
            statuses = policy_input.executed_tool_statuses.get(agent, ())
            if "ok" not in statuses:
                return PolicyDecision(
                    action="abstain",
                    reason_code="planned_specialist_missing_or_failed",
                )

    # 9. Verified claims check
    if policy_input.has_verified_claims:
        return PolicyDecision(action="answer", reason_code="verified")
    return PolicyDecision(action="abstain", reason_code="insufficient_evidence")


__all__ = [
    "DEFAULT_CLARIFICATION_FALLBACK",
    "build_clarification_question",
    "decide_policy",
]
