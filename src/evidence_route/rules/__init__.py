"""Deterministic domain rules mid-tier package for EvidenceRoute."""

from __future__ import annotations

from evidence_route.rules.claims import build_grounded_response_claims
from evidence_route.rules.common import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RULE_EWALLET_MONTHLY_LIMIT,
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RULES_SOURCE_VERSION,
    RuleOutcome,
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
from evidence_route.rules.receipt_helpers import build_receipt_review_outcome
from evidence_route.rules.receipt_ratio import evaluate_receipt_to_segment_revenue_ratio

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
