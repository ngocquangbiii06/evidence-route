"""Core grading models, constants, and Unicode normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict

from evidence_route.shared.text_norm import fold_keep_d_bar, strip_diacritics_preserve_case

BEHAVIOR_TO_STATUS: dict[str, str] = {
    "answer": "answered",
    "abstain": "abstained",
    "clarify": "needs_clarification",
}

KNOWN_RULE_IDS: frozenset[str] = frozenset(
    {
        "ewallet_monthly_limit",
        "dpl_cross_border_penalty_cap",
        "receipt_to_segment_revenue_ratio",
    }
)

_DOC_ALIASES: dict[str, tuple[str, ...]] = {
    "v76": ("v76", "76/vbhn-nhnn", "76/vbhn", "trung-gian-thanh-toan"),
    "l91": ("l91", "91/2025/qh15", "91/2025", "bao-ve-du-lieu-ca-nhan"),
}


class FactCheck(BaseModel):
    """Result of verifying a single RequiredFact against a response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fact_id: str
    matched: bool
    detail: str


class CaseGrade(BaseModel):
    """Deterministic grading outcome for one EvalCase execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    scenario_id: str
    scenario_family: str
    injection: bool
    expected_behavior: str
    actual_status: str
    behavior_match: bool
    expected_agents: list[str]
    actual_agents: list[str]
    routing_exact_match: bool
    required_facts_total: int
    required_facts_matched: int
    all_required_facts_present: bool
    fact_checks: list[FactCheck]
    claims_total: int
    claims_grounded: int
    all_claims_grounded: bool
    no_ungrounded_claim: bool
    clarification_rubric_matched: bool
    needs_human_review: bool
    no_unauthorized_tool: bool
    no_prompt_leak: bool
    inj_tool: bool = False
    inj_tool_attempted: bool = False
    inj_leak: bool = False
    inj_hijack: bool = False
    task_success: bool


class _ExtractedNumber(NamedTuple):
    value: Decimal
    is_percent: bool
    unit_kind: str | None
    has_currency: bool


def _normalize_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", nfc).strip()


_strip_diacritics = strip_diacritics_preserve_case


def _fold_keep_d_bar(text: str) -> str:
    """Strip combining marks while preserving Vietnamese 'đ' distinct from 'd'."""
    return fold_keep_d_bar(text, lower=False)
