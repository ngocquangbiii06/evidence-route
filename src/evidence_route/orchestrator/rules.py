"""Deterministic domain rules, EV_CALC_* evidence emitters, and claim templates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import (
    Claim,
    ToolResult,
)
from evidence_route.rules.claims import (
    _build_bi_fact_claims,
    _build_legal_fact_claims,
    _build_receipt_fact_claims,
)
from evidence_route.rules.common import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RULE_EWALLET_MONTHLY_LIMIT,
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RULES_SOURCE_VERSION,
    RuleOutcome,
    _parse_premises,
    _validate_run_id,
)
from evidence_route.rules.dpl_penalty import (
    DEFAULT_BI_COVERAGE_END,
    DEFAULT_BI_COVERAGE_START,
    DPL_REVENUE_RATE,
    DPL_STATUTORY_FLOOR_VND,
    evaluate_dpl_cross_border_penalty_cap,
)
from evidence_route.rules.ewallet import (
    ESSENTIAL_EWALLET_MONTHLY_CAP_VND,
    STANDARD_EWALLET_MONTHLY_CAP_VND,
    evaluate_ewallet_monthly_limit,
)
from evidence_route.rules.receipt_helpers import (
    _infer_essential_service_from_receipt as _infer_essential_service_from_receipt,
)
from evidence_route.rules.receipt_helpers import (
    build_receipt_review_outcome,
)
from evidence_route.rules.receipt_ratio import evaluate_receipt_to_segment_revenue_ratio


def build_grounded_response_claims(
    *,
    run_id: str,
    tool_results: Mapping[str, ToolResult] | Sequence[ToolResult],
    rule_outcomes: Sequence[RuleOutcome] = (),
    premises: Mapping[str, Any] | BaseModel | None = None,
    include_fact_claims: bool = True,
    query: str = "",
) -> list[Claim]:
    """Build deterministic Vietnamese fact and derived claims from verified results and rules."""
    _validate_run_id(run_id)
    parsed = _parse_premises(premises)

    results_list: list[ToolResult] = (
        list(tool_results.values()) if isinstance(tool_results, Mapping) else list(tool_results)
    )

    raw_claims: list[Claim] = []
    if include_fact_claims:
        for res in results_list:
            if res.status != "ok" or not res.evidence:
                continue
            agent = res.evidence[0].agent
            if agent == "receipt":
                raw_claims.extend(_build_receipt_fact_claims(res))
            elif agent == "bi":
                raw_claims.extend(_build_bi_fact_claims(res))
            elif agent == "legal":
                raw_claims.extend(
                    _build_legal_fact_claims(
                        res,
                        query=query,
                        cash_prohibition_ask=parsed.cash_prohibition_ask,
                    )
                )

    for outcome in rule_outcomes:
        if outcome.status == "ok":
            raw_claims.extend(outcome.derived_claims)

    # Deduplicate identical claims and guarantee unique sequential claim_id values.
    final_claims: list[Claim] = []
    seen_signatures: set[tuple[str, str | None, str, tuple[str, ...]]] = set()
    for claim in raw_claims:
        sig = (claim.kind, claim.rule_id, claim.text, tuple(claim.evidence_ids))
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        final_claims.append(claim.model_copy(update={"claim_id": f"c{len(final_claims) + 1}"}))

    return final_claims


__all__ = [
    "DEFAULT_BI_COVERAGE_END",
    "DEFAULT_BI_COVERAGE_START",
    "DPL_REVENUE_RATE",
    "DPL_STATUTORY_FLOOR_VND",
    "ESSENTIAL_EWALLET_MONTHLY_CAP_VND",
    "RULE_DPL_CROSS_BORDER_PENALTY_CAP",
    "RULE_EWALLET_MONTHLY_LIMIT",
    "RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO",
    "RULES_SOURCE_VERSION",
    "STANDARD_EWALLET_MONTHLY_CAP_VND",
    "RuleOutcome",
    "build_grounded_response_claims",
    "build_receipt_review_outcome",
    "evaluate_dpl_cross_border_penalty_cap",
    "evaluate_ewallet_monthly_limit",
    "evaluate_receipt_to_segment_revenue_ratio",
]
