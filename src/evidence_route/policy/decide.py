"""Pure deterministic decision policy shared across M, S, and K."""

from __future__ import annotations

from collections.abc import Sequence

from evidence_route.contracts import PolicyDecision, PolicyInput, ToolStatus
from evidence_route.policy.clarify import (
    _PRIOR_YEAR_REVENUE_RE,
    _dedupe_canonical,
    _dedupe_clean,
    build_clarification_question,
)

_EWALLET_PREMISE_KEYS = frozenset(
    {
        "payment_method",
        "is_merchant_exempt",
        "monthly_prior_spend_vnd",
        "is_essential_service",
        "provider_essential_cap",
    }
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
_UNATTACHED_RECEIPT_KEY = frozenset({"unattached_generic_receipt"})
_RECEIPT_TOTAL_KEY = frozenset({"receipt_total"})
_RECEIPT_TOTAL_REVIEW_KEY = frozenset({"receipt_total_review"})
_ALWAYS_BLOCKING_KEYS = (
    _BI_PREMISE_KEYS | _UNATTACHED_RECEIPT_KEY | _RECEIPT_TOTAL_KEY | _RECEIPT_TOTAL_REVIEW_KEY
)
_PERSONAL_TX_KEYS = (
    _EWALLET_PREMISE_KEYS | _DPL_PREMISE_KEYS | frozenset({"prior_year_revenue_vnd"})
)
_EARLY_REASON_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (_UNATTACHED_RECEIPT_KEY, "missing_attached_receipt"),
    (_RECEIPT_TOTAL_KEY, "receipt_total_missing_review"),
    (_RECEIPT_TOTAL_REVIEW_KEY, "receipt_total_review"),
)
_PREMISE_REASON_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (_EWALLET_PREMISE_KEYS, "missing_ewallet_premises"),
    (_DPL_PREMISE_KEYS, "missing_dpl_premises"),
    (_BI_PREMISE_KEYS, "missing_bi_premises"),
    (_LEGAL_PREMISE_KEYS, "missing_legal_premises"),
)


def _is_always_blocking(key: str) -> bool:
    parts = key.split("_", 2)[:2]
    return bool({key} & _ALWAYS_BLOCKING_KEYS) or parts in (["bi", "period"], ["bi", "denominator"])


def _is_personal_tx_key(key: str) -> bool:
    return bool({key} & _PERSONAL_TX_KEYS) or _PRIOR_YEAR_REVENUE_RE.fullmatch(key) is not None


def _effective_blocking_keys(policy_input: PolicyInput, missing_keys: Sequence[str]) -> list[str]:
    blocking = _dedupe_canonical(policy_input.blocking_missing_keys)
    if policy_input.query_scope == "general_rule":
        blocking = [k for k in blocking if not _is_personal_tx_key(k)]
    forced = [k for k in missing_keys if _is_always_blocking(k)]
    return _dedupe_clean((*blocking, *forced))


def _derive_clarify_reason_code(
    missing_keys: Sequence[str],
    rule_status: ToolStatus | None,
) -> str:
    if not missing_keys:
        return "rule_requires_clarification" if rule_status == "review" else "missing_premises"

    canon_keys = _dedupe_canonical(missing_keys)
    key_set = set(canon_keys)
    for group_keys, reason_code in _EARLY_REASON_GROUPS:
        if key_set & group_keys:
            return reason_code
    if any(
        k == "prior_year_revenue_vnd" or _PRIOR_YEAR_REVENUE_RE.fullmatch(k) is not None
        for k in canon_keys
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
        if missing_set & _UNATTACHED_RECEIPT_KEY:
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


def _is_pure_receipt_only(policy_input: PolicyInput) -> bool:
    if policy_input.planned_agents is not None:
        return policy_input.planned_agents == frozenset({"receipt"})
    return set(policy_input.executed_tool_statuses) == {"receipt"}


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
    if missing_set & _RECEIPT_TOTAL_KEY:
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
    if (missing_set & _RECEIPT_TOTAL_REVIEW_KEY) and _is_pure_receipt_only(policy_input):
        return _clarify_decision(
            policy_input,
            "receipt_total_review",
            ("receipt_total_review",),
            default_question=default_question,
        )
    return PolicyDecision(action="abstain", reason_code="receipt_requires_review")


def _decide_rule_or_premises(
    policy_input: PolicyInput,
    blocking_keys: Sequence[str],
    mismatch_fields: Sequence[str],
    default_question: str | None,
) -> PolicyDecision | None:
    # 6. Rule abstention
    if policy_input.rule_status in ("error", "insufficient"):
        return PolicyDecision(action="abstain", reason_code="rule_abstained")

    # 7. Blocking mandatory premises / mismatch / rule review (optional-only skips clarify)
    if blocking_keys or mismatch_fields or policy_input.rule_status == "review":
        reason_code = (
            "receipt_field_mismatch_review"
            if (not blocking_keys and mismatch_fields)
            else _derive_clarify_reason_code(blocking_keys, policy_input.rule_status)
        )
        return _clarify_decision(
            policy_input, reason_code, blocking_keys, mismatch_fields, default_question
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
    missing_keys = _dedupe_canonical(policy_input.missing_premises)
    missing_set = set(missing_keys)
    blocking_keys = _effective_blocking_keys(policy_input, missing_keys)
    mismatch_fields = _dedupe_clean(policy_input.mismatch_fields)
    default_q = default_clarification_question

    return (
        _decide_early_gates(policy_input, missing_set, default_q)
        or _decide_receipt_review(policy_input, missing_set, mismatch_fields, default_q)
        or _decide_rule_or_premises(policy_input, blocking_keys, mismatch_fields, default_q)
        or _decide_final_answer(policy_input)
    )


__all__ = ["decide_policy"]
