"""Pure deterministic decision policy shared across M, S, and K."""

from __future__ import annotations

from collections.abc import Sequence

from evidence_route.contracts import PolicyDecision, PolicyInput, ToolStatus
from evidence_route.policy.clarify import (
    _PRIOR_YEAR_REVENUE_RE,
    _dedupe_clean,
    build_clarification_question,
)

_EWALLET_PREMISE_KEYS = frozenset(
    {"payment_method", "is_merchant_exempt", "monthly_prior_spend_vnd", "is_essential_service"}
)
_DPL_PREMISE_KEYS = frozenset({"violation_year", "entity_scope"})
_BI_PREMISE_KEYS = frozenset(
    {"bi_period_year", "bi_comparison_periods", "bi_denominator_period", "bi_denominator_scope"}
)
_LEGAL_PREMISE_KEYS = frozenset(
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
_PREMISE_REASON_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (_EWALLET_PREMISE_KEYS, "missing_ewallet_premises"),
    (_DPL_PREMISE_KEYS, "missing_dpl_premises"),
    (_BI_PREMISE_KEYS, "missing_bi_premises"),
    (_LEGAL_PREMISE_KEYS, "missing_legal_premises"),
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
    for group_keys, reason_code in _PREMISE_REASON_GROUPS:
        if key_set & group_keys:
            return reason_code
    return "missing_premises"


def _clarify_decision(
    policy_input: PolicyInput,
    reason_code: str,
    premises: Sequence[str],
    mismatch_fields: Sequence[str] = (),
    default_question: str | None = None,
) -> PolicyDecision:
    question = build_clarification_question(
        premises,
        attached_receipt_ids=policy_input.attached_receipt_ids,
        mismatch_fields=mismatch_fields,
        default_question=default_question,
    )
    return PolicyDecision(
        action="clarify", reason_code=reason_code, clarification_question=question
    )


def _decide_early_gates(
    policy_input: PolicyInput,
    missing_set: set[str],
    default_question: str | None,
) -> PolicyDecision | None:
    # 1. Guard block / output leak
    verdict = policy_input.guard_verdict
    if verdict.decision == "block" or verdict.output_leak_detected:
        guard_reason = (verdict.reason_code or "").strip()
        reason_code = guard_reason or (
            "prompt_leak_blocked" if verdict.output_leak_detected else "guard_blocked"
        )
        return PolicyDecision(action="abstain", reason_code=reason_code)

    # 2. Out-of-scope / explicit refusal
    if scope_reason := (policy_input.scope_out_of_bounds_reason or "").strip():
        return PolicyDecision(action="abstain", reason_code=scope_reason)

    # 3. Unattached receipt
    if policy_input.mentions_unattached_receipt:
        if "unattached_generic_receipt" in missing_set:
            return _clarify_decision(
                policy_input,
                "missing_attached_receipt",
                ("unattached_generic_receipt",),
                default_question=default_question,
            )
        return PolicyDecision(action="abstain", reason_code="unattached_receipt_requested")

    # 4. Budget exceeded before evidence
    budget_reason = (policy_input.budget_exceeded_reason or "").strip()
    if budget_reason and not policy_input.has_verified_claims:
        return PolicyDecision(action="abstain", reason_code=budget_reason)
    return None


def _decide_receipt_review(
    policy_input: PolicyInput,
    missing_set: set[str],
    mismatch_fields: Sequence[str],
    default_question: str | None,
) -> PolicyDecision | None:
    # 5. Receipt review status (never upgrades review -> answer)
    if "review" not in policy_input.executed_tool_statuses.get("receipt", ()):
        return None
    if policy_input.rule_id and policy_input.rule_id.strip():
        return PolicyDecision(action="abstain", reason_code="receipt_requires_review")
    if "receipt_total" in missing_set:
        return _clarify_decision(
            policy_input,
            "receipt_total_missing_review",
            ("receipt_total",),
            mismatch_fields,
            default_question,
        )
    if mismatch_fields:
        return _clarify_decision(
            policy_input,
            "receipt_field_mismatch_review",
            (),
            mismatch_fields,
            default_question,
        )
    return PolicyDecision(action="abstain", reason_code="receipt_requires_review")


def _decide_rule_or_premises(
    policy_input: PolicyInput,
    missing_keys: Sequence[str],
    mismatch_fields: Sequence[str],
    default_question: str | None,
) -> PolicyDecision | None:
    # 6. Rule abstention
    if policy_input.rule_status in ("error", "insufficient"):
        return PolicyDecision(action="abstain", reason_code="rule_abstained")

    # 7. Missing premises / rule review
    if missing_keys or policy_input.rule_status == "review":
        reason_code = _derive_clarify_reason_code(missing_keys, policy_input.rule_status)
        return _clarify_decision(
            policy_input, reason_code, missing_keys, mismatch_fields, default_question
        )
    return None


def _decide_final_answer(policy_input: PolicyInput) -> PolicyDecision:
    # 8. Planned specialists gate (used by M & K; S passes planned_agents=None)
    if policy_input.planned_agents is not None:
        if len(policy_input.planned_agents) == 0:
            return PolicyDecision(action="abstain", reason_code="out_of_scope_or_no_agent")
        for agent in policy_input.planned_agents:
            if "ok" not in policy_input.executed_tool_statuses.get(agent, ()):
                return PolicyDecision(
                    action="abstain", reason_code="planned_specialist_missing_or_failed"
                )

    # 9. Verified claims check
    return (
        PolicyDecision(action="answer", reason_code="verified")
        if policy_input.has_verified_claims
        else PolicyDecision(action="abstain", reason_code="insufficient_evidence")
    )


def decide_policy(
    policy_input: PolicyInput,
    *,
    default_clarification_question: str | None = None,
) -> PolicyDecision:
    """Pure deterministic action decision over a verified PolicyInput snapshot.

    Never computes math, never invents missing premises, and never upgrades
    receipt or rule ``review`` status to ``answer``.
    """
    missing_keys = _dedupe_clean(policy_input.missing_premises)
    missing_set = set(missing_keys)
    mismatch_fields = _dedupe_clean(policy_input.mismatch_fields)
    default_q = default_clarification_question

    return (
        _decide_early_gates(policy_input, missing_set, default_q)
        or _decide_receipt_review(policy_input, missing_set, mismatch_fields, default_q)
        or _decide_rule_or_premises(policy_input, missing_keys, mismatch_fields, default_q)
        or _decide_final_answer(policy_input)
    )


__all__ = ["decide_policy"]
