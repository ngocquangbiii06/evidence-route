"""BI scope coverage, omitted-tool checks, and fact-evidence matchers for ``eval.taxonomy``."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from eval._taxonomy_parts.legal import _article_ref_present_in_source_refs
from eval._taxonomy_parts.models import (
    _BI_ANALYTICS_TOOLS,
    _normalize_date_str,
    _normalize_text,
    _to_decimal_safe,
)
from eval.common.bi_time import (
    FACT_MONTH_NAME_RE,
    ISO_DATE_RE,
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
_UNIT_ALIASES: dict[str, str] = {
    "vnd": "vnd",
    "vnđ": "vnd",
    "đồng": "vnd",
    "dong": "vnd",
    "đ": "vnd",
    "%": "percent",
    "percent": "percent",
    "pct": "percent",
    "phần trăm": "percent",
    "phan tram": "percent",
    "hour": "hours",
    "hours": "hours",
    "hr": "hours",
    "hrs": "hours",
    "h": "hours",
    "giờ": "hours",
    "gio": "hours",
    "day": "days",
    "days": "days",
    "ngày": "days",
    "ngay": "days",
    "business_day": "business_days",
    "business_days": "business_days",
    "working_day": "business_days",
    "working_days": "business_days",
    "ngày làm việc": "business_days",
    "ngay lam viec": "business_days",
    "month": "months",
    "months": "months",
    "tháng": "months",
    "thang": "months",
    "year": "years",
    "years": "years",
    "năm": "years",
    "nam": "years",
    "day_of_month": "day_of_month",
    "date": "date",
    "rows": "rows",
}
_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "known_zero": ("known_zero", "bằng 0", "0 vnd", "0 vnđ", "0 đồng"),
    "exceeds_limit": ("exceeds_limit", "vượt hạn mức", "vượt quá hạn mức"),
    "within_limit": ("within_limit", "không vượt", "trong hạn mức"),
    "bank_transfer": ("bank_transfer", "bank transfer", "chuyển khoản"),
    "cash": ("cash", "tiền mặt"),
    "e_wallet": ("e_wallet", "e-wallet", "ewallet", "ví điện tử"),
    "card": ("card", "thanh toán thẻ", "thẻ ngân hàng"),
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


def _normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    low = _normalize_text(unit)
    if not low:
        return None
    if low in _UNIT_ALIASES:
        return _UNIT_ALIASES[low]
    folded = fold_ascii(low)
    return _UNIT_ALIASES.get(folded, folded)


def _units_compatible(expected_unit: str | None, actual_unit: str | None) -> bool:
    exp = _normalize_unit(expected_unit)
    act = _normalize_unit(actual_unit)
    if exp is None or act is None:
        return True
    return exp == act


def _match_bool_evidence(expected: bool, ev: EvidenceItem) -> bool:
    if not isinstance(ev.value, str):
        return False
    low = _normalize_text(ev.value)
    if expected is True:
        return low in {"true", "allowed", "permitted", "yes"}
    return low in {"false", "not_allowed", "prohibited", "no"}


def _match_date_evidence(exp_str: str, ev: EvidenceItem) -> bool:
    exp_date = _normalize_date_str(exp_str)
    if exp_date is None:
        return False
    if isinstance(ev.value, str) and _normalize_date_str(ev.value) == exp_date:
        return True
    return bool(
        ev.agent == "bi" and ev.tool == "describe_dataset" and ev.quote and exp_date in ev.quote
    )


def _match_string_evidence(exp_str: str, ev: EvidenceItem) -> bool:
    exp_key = exp_str.lower()
    candidates: list[str] = []
    if ev.value is not None:
        candidates.append(_normalize_text(str(ev.value)))
    if ev.agent == "bi" and exp_key == "known_zero" and ev.quote:
        candidates.append(_normalize_text(ev.quote))

    if exp_key in _TOKEN_SYNONYMS:
        synonyms = _TOKEN_SYNONYMS[exp_key]
        return any(any(syn in cand for syn in synonyms) for cand in candidates)

    norm_exp = _normalize_text(exp_str)
    folded_exp = fold_ascii(norm_exp)
    for cand in candidates:
        if norm_exp == cand or norm_exp in cand:
            return True
        if len(folded_exp) >= 6 and folded_exp in fold_ascii(cand):
            return True
    return False


def _evidence_item_matches_fact(fact: RequiredFact, ev: EvidenceItem) -> bool:
    if ev.agent != fact.source_agent:
        return False
    if (
        fact.source_agent == "legal"
        and fact.article_ref is not None
        and not _article_ref_present_in_source_refs(fact.article_ref, [ev.source_ref])
    ):
        return False

    expected = fact.expected_value
    if isinstance(expected, bool):
        return _match_bool_evidence(expected, ev)
    if isinstance(expected, (int, Decimal)):
        actual_dec = _to_decimal_safe(ev.value)
        return (
            actual_dec is not None
            and actual_dec == Decimal(expected)
            and _units_compatible(fact.unit, ev.unit)
        )

    exp_str = str(expected).strip()
    if fact.unit == "date" or ISO_DATE_RE.fullmatch(exp_str) is not None:
        return _match_date_evidence(exp_str, ev)
    return _match_string_evidence(exp_str, ev)


def _evidence_contains_fact_value(
    fact: RequiredFact,
    evidence_store: Sequence[EvidenceItem],
) -> bool:
    return any(_evidence_item_matches_fact(fact, ev) for ev in evidence_store)
