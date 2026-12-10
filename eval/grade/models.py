"""Core grading models, constants, and Unicode normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict

from evidence_route.shared.text_norm import fold_keep_d_bar, strip_diacritics_preserve_case

RubricVersion = Literal["v2", "v3"]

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


def _is_top_level_break(text: str, idx: int, *, include_comma: bool) -> bool:
    ch = text[idx]
    length = len(text)
    if ch in ";\n":
        return True
    if include_comma and ch == ",":
        next_ch = text[idx + 1] if idx + 1 < length else ""
        return not next_ch.isdigit()
    if not include_comma and ch == ".":
        prev_ch = text[idx - 1] if idx > 0 else ""
        if idx + 1 < length and text[idx + 1].isspace() and not prev_ch.isdigit():
            j = idx + 1
            while j < length and text[j].isspace():
                j += 1
            return j < length and text[j].isupper()
    return False


def _step_delim_stack(ch: str, delims: list[str]) -> bool:
    if ch in "([":
        delims.append(ch)
        return True
    if ch == ")":
        if delims:
            delims.pop()
        return True
    if ch == "]":
        if delims and delims[-1] == "[":
            delims.pop()
        return True
    return False


def _split_top_level(text: str, *, include_comma: bool) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    # Stack handles standard pairs "(...)", "[...]" as well as half-open intervals "[start, end)".
    delims: list[str] = []
    for idx, ch in enumerate(text):
        if _step_delim_stack(ch, delims):
            buf.append(ch)
        elif not delims and _is_top_level_break(text, idx, include_comma=include_comma):
            chunk = "".join(buf).strip()
            if chunk:
                parts.append(chunk)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts
