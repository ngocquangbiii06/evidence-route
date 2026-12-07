"""BI scope coverage, omitted-tool checks, and fact-evidence matchers for ``eval.taxonomy``."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from eval._taxonomy_parts.models import _BI_ANALYTICS_TOOLS, _normalize_text
from eval.common.bi_time import (
    FACT_MONTH_NAME_RE,
    ISO_YM_RE,
    MONTH_NAME_MAP,
    MONTH_SLASH_RE,
    full_year_from_iso_bounds,
    month_from_iso_bounds,
)
from eval.datasets.schema import EvalCase, RequiredFact
from eval.grade import FactCheck
from evidence_route.contracts import EvidenceItem, TraceStep
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.tool_registry import AGENT_ALLOWED_TOOLS

_MONTH_VN_RE = re.compile(r"\bthang\s+0?([1-9]|1[0-2])\s+nam\s+(20\d{2})\b")
_YEAR_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_BI_GROUP_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "central": (
        re.compile(r"(?<![a-z0-9])central(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])mien\s+trung(?![a-z0-9])"),
    ),
    "north": (
        re.compile(r"(?<![a-z0-9])north(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])mien\s+bac(?![a-z0-9])"),
    ),
    "south": (
        re.compile(r"(?<![a-z0-9])south(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])mien\s+nam(?![a-z0-9])"),
    ),
    "ewallet": (
        re.compile(r"(?<![a-z0-9])e[-_\s]?wallet(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])vi\s+dien\s+tu(?![a-z0-9])"),
    ),
    "banktransfer": (
        re.compile(r"(?<![a-z0-9])bank[-_\s]?transfer(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])chuyen\s+khoan(?![a-z0-9])"),
    ),
    "card": (
        re.compile(r"(?<![a-z0-9])card(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])kenh\s+(?:thanh\s+toan\s+)?the(?![a-z0-9])"),
    ),
    "enterprise": (re.compile(r"(?<![a-z0-9])enterprise(?![a-z0-9])"),),
    "subscription": (re.compile(r"(?<![a-z0-9])subscription(?![a-z0-9])"),),
    "pos": (re.compile(r"(?<![a-z0-9])pos(?![a-z0-9])"),),
}


def _extract_bi_groups(text: str) -> set[str]:
    folded = fold_ascii(_normalize_text(text))
    groups: set[str] = set()
    for group_key, patterns in _BI_GROUP_PATTERNS.items():
        if any(pat.search(folded) for pat in patterns):
            groups.add(group_key)
    return groups


def _extract_fact_months(fact: RequiredFact) -> set[tuple[int, int]]:
    months: set[tuple[int, int]] = set()
    folded = fold_ascii(_normalize_text(fact.description))
    for match in MONTH_SLASH_RE.finditer(folded):
        months.add((int(match.group(2)), int(match.group(1))))
    for match in _MONTH_VN_RE.finditer(folded):
        months.add((int(match.group(2)), int(match.group(1))))
    for match in ISO_YM_RE.finditer(folded):
        months.add((int(match.group(1)), int(match.group(2))))
    for mon_abbr, year_str in FACT_MONTH_NAME_RE.findall(fact.fact_id):
        months.add((int(year_str), MONTH_NAME_MAP[mon_abbr.lower()]))
    return months


def _extract_fact_full_year(fact: RequiredFact) -> int | None:
    if fact.unit == "date" or _extract_fact_months(fact):
        return None
    combined = f"{fact.fact_id} {fact.description}"
    years = {int(y) for y in _YEAR_RE.findall(combined)}
    if len(years) == 1:
        return next(iter(years))
    return None


def _update_scope_periods(
    scope_obj: Mapping[str, Any],
    covered_months: set[tuple[int, int]],
    covered_years: set[int],
) -> None:
    for period_key in ("period", "previous", "current"):
        period = scope_obj.get(period_key)
        if not isinstance(period, Mapping):
            continue
        start = period.get("start")
        end = period.get("end")
        if not (isinstance(start, str) and isinstance(end, str)):
            continue
        mon = month_from_iso_bounds(start, end)
        if mon is not None:
            covered_months.add(mon)
        yr = full_year_from_iso_bounds(start, end)
        if yr is not None:
            covered_years.add(yr)
            covered_months.update((yr, month_idx) for month_idx in range(1, 13))


def _update_scope_filters(scope_obj: Mapping[str, Any], covered_groups: set[str]) -> None:
    filters = scope_obj.get("filters")
    if not isinstance(filters, Mapping):
        return
    for vals in filters.values():
        if isinstance(vals, Sequence) and not isinstance(vals, str):
            for val in vals:
                covered_groups.update(_extract_bi_groups(str(val)))
        elif isinstance(vals, str):
            covered_groups.update(_extract_bi_groups(vals))


def _parse_bi_scope_coverage(
    bi_items: Sequence[EvidenceItem],
) -> tuple[bool, set[tuple[int, int]], set[int], set[str]]:
    """Return (has_structured_scope, covered_months, covered_full_years, covered_groups)."""
    has_scope = False
    covered_months: set[tuple[int, int]] = set()
    covered_years: set[int] = set()
    covered_groups: set[str] = set()

    for ev in bi_items:
        prefix, _, frag = ev.source_ref.partition("#")
        try:
            scope_obj = json.loads(prefix)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(scope_obj, Mapping):
            continue
        has_scope = True
        _update_scope_periods(scope_obj, covered_months, covered_years)
        _update_scope_filters(scope_obj, covered_groups)
        if frag.startswith("group:"):
            covered_groups.update(_extract_bi_groups(frag))

    return has_scope, covered_months, covered_years, covered_groups


def _check_bi_scope_fact_miss(
    fact: RequiredFact,
    covered_months: set[tuple[int, int]],
    covered_years: set[int],
    covered_groups: set[str],
) -> str | None:
    if fact.unit == "date" or (
        isinstance(fact.expected_value, str) and fact.expected_value.strip().lower() == "known_zero"
    ):
        return None
    req_months = _extract_fact_months(fact)
    if req_months and not req_months.issubset(covered_months):
        return "bi_scope_missed_period"
    req_year = _extract_fact_full_year(fact)
    if req_year is not None and req_year not in covered_years:
        return "bi_scope_missed_period"
    req_groups = _extract_bi_groups(f"{fact.fact_id} {fact.description}")
    if req_groups and not req_groups.issubset(covered_groups):
        return "bi_scope_missed_filter"
    return None


def _check_bi_scope_retrieval_miss(
    case: EvalCase,
    bi_items: Sequence[EvidenceItem],
    failed_checks: Sequence[tuple[RequiredFact, FactCheck]],
) -> str | None:
    del case
    bi_failed = [(fact, fc) for fact, fc in failed_checks if fact.source_agent == "bi"]
    if not bi_failed:
        return None

    for _fact, fc in bi_failed:
        detail_low = fc.detail.lower()
        if "does not cover target period" in detail_low:
            return "bi_scope_missed_period"
        if "missing target group" in detail_low:
            return "bi_scope_missed_filter"

    has_scope, covered_months, covered_years, covered_groups = _parse_bi_scope_coverage(bi_items)
    if not has_scope:
        return None

    for fact, _fc in bi_failed:
        miss = _check_bi_scope_fact_miss(fact, covered_months, covered_years, covered_groups)
        if miss is not None:
            return miss
    return None


def _check_omitted_bi_tool(case: EvalCase, bi_called: set[str]) -> str | None:
    if not bi_called:
        return "omitted_required_specialist_tool"

    bi_facts = [fact for fact in case.required_facts if fact.source_agent == "bi"]
    if not bi_facts:
        return None

    needs_breakdown = any(
        any(
            tok in fold_ascii(f"{f.fact_id} {f.description}")
            for tok in ("contrib", "dong gop", "breakdown", "phan ra")
        )
        for f in bi_facts
    )
    if needs_breakdown and "breakdown_change" not in bi_called:
        return "omitted_breakdown_change_tool"

    needs_compare = any(
        any(
            tok in fold_ascii(f"{f.fact_id} {f.description}")
            for tok in ("delta", "growth", "tang truong", "chenh lech", " vs ", "_vs_")
        )
        for f in bi_facts
    )
    if needs_compare and not ({"compare_periods", "breakdown_change"} & bi_called):
        return "omitted_compare_periods_tool"

    needs_numeric_analytics = any(
        isinstance(f.expected_value, (int, Decimal))
        and not isinstance(f.expected_value, bool)
        and f.unit != "rows"
        for f in bi_facts
    )
    if needs_numeric_analytics and not (_BI_ANALYTICS_TOOLS & bi_called):
        return "omitted_required_bi_analytics_tool"
    return None


def _check_omitted_specialist_tool(
    case: EvalCase,
    trace: Sequence[TraceStep],
) -> str | None:
    called_tools = {step.tool for step in trace if step.tool is not None}
    required_agents = set(case.required_agents)

    if "legal" in required_agents and "legal_lookup" not in called_tools:
        return "omitted_required_specialist_tool"
    if (
        "receipt" in required_agents
        and case.attached_receipt_ids
        and not ({"receipt_get", "receipt_extract_image"} & called_tools)
    ):
        return "omitted_required_specialist_tool"

    if "bi" in required_agents:
        return _check_omitted_bi_tool(case, called_tools & AGENT_ALLOWED_TOOLS["bi"])
    return None
