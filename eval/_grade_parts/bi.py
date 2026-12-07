"""BI period/group metadata extraction, clause splitting, and claim scoping."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from eval._grade_parts.models import _normalize_text, _split_top_level, _strip_diacritics
from eval._grade_parts.values import _extract_numbers
from eval.common.bi_time import (
    FACT_MONTH_NAME_RE as _FACT_MONTH_NAME_RE,
)
from eval.common.bi_time import (
    MONTH_NAME_MAP as _MONTH_NAME_MAP,
)
from eval.common.bi_time import (
    extract_months_from_normalized,
)
from eval.common.bi_time import (
    month_from_iso_bounds as _month_from_iso_bounds,
)
from eval.datasets.schema import RequiredFact
from evidence_route.contracts import EvidenceItem

_COMPARISON_METRIC_RE = re.compile(
    r"(?<![a-z0-9])(?:delta|vs|growth|contrib|ratio|chenh\s+lech|tang\s+truong|"
    r"dong\s+gop|bien\s+dong|so\s+voi|ty\s+le)(?![a-z0-9])",
    re.IGNORECASE,
)
_PREV_ROLE_RE = re.compile(r"(?<![a-z0-9])(?:ky\s+truoc|previous)(?![a-z0-9])", re.IGNORECASE)
_CURR_ROLE_RE = re.compile(r"(?<![a-z0-9])(?:ky\s+hien\s+tai|current)(?![a-z0-9])", re.IGNORECASE)
_VN_CARD_CHANNEL_RE = re.compile(
    r"(?<![a-zà-ỹ0-9])kênh\s+(?:thanh\s+toán\s+)?thẻ(?![a-zà-ỹ0-9])",
    re.IGNORECASE,
)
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
    "card": (re.compile(r"(?<![a-z0-9])card(?![a-z0-9])"),),
    "enterprise": (re.compile(r"(?<![a-z0-9])enterprise(?![a-z0-9])"),),
    "subscription": (re.compile(r"(?<![a-z0-9])subscription(?![a-z0-9])"),),
    "pos": (re.compile(r"(?<![a-z0-9])pos(?![a-z0-9])"),),
}
_VA_SPLIT_RE = re.compile(r"\s+và\s+", re.IGNORECASE)


def _is_comparison_metric(fact: RequiredFact) -> bool:
    combined = f"{fact.fact_id.replace('_', ' ')} {fact.description}"
    folded = _strip_diacritics(_normalize_text(combined))
    return bool(_COMPARISON_METRIC_RE.search(folded))


def _extract_months(text: str) -> set[tuple[int, int]]:
    return extract_months_from_normalized(_normalize_text(text))


def _extract_fact_target_month(fact: RequiredFact) -> tuple[int, int] | None:
    if _is_comparison_metric(fact):
        return None
    desc_months = _extract_months(fact.description)
    if len(desc_months) == 1:
        return next(iter(desc_months))
    if len(desc_months) > 1:
        return None
    id_matches = _FACT_MONTH_NAME_RE.findall(fact.fact_id)
    if len(id_matches) == 1:
        mon_abbr, year_str = id_matches[0]
        return int(year_str), _MONTH_NAME_MAP[mon_abbr.lower()]
    return None


def _extract_bi_groups(text: str) -> set[str]:
    norm = _normalize_text(text)
    folded = _strip_diacritics(norm)
    groups: set[str] = set()
    for group_key, patterns in _BI_GROUP_PATTERNS.items():
        if any(pat.search(folded) for pat in patterns):
            groups.add(group_key)
    if _VN_CARD_CHANNEL_RE.search(norm):
        groups.add("card")
    return groups


def _extract_compare_ev_role_and_month(
    ev: EvidenceItem,
) -> tuple[str | None, tuple[int, int] | None]:
    if ev.source_ref.endswith("#previous"):
        role = "previous"
    elif ev.source_ref.endswith("#current"):
        role = "current"
    else:
        return None, None

    prefix = ev.source_ref.split("#", 1)[0]
    try:
        scope_obj = json.loads(prefix)
    except (json.JSONDecodeError, TypeError):
        return role, None
    if not isinstance(scope_obj, Mapping):
        return role, None
    period = scope_obj.get(role)
    if not isinstance(period, Mapping):
        return role, None
    start = period.get("start")
    end = period.get("end")
    if isinstance(start, str) and isinstance(end, str):
        return role, _month_from_iso_bounds(start, end)
    return role, None


def _extract_group_ev_meta(ev: EvidenceItem) -> tuple[str, str] | None:
    if "#group:" not in ev.source_ref:
        return None
    frag = ev.source_ref.split("#group:", 1)[1]
    if frag.endswith(".delta"):
        slot = "delta"
        raw_label = frag[: -len(".delta")]
    elif frag.endswith(".net_contribution_pct"):
        slot = "contrib"
        raw_label = frag[: -len(".net_contribution_pct")]
    else:
        return None
    label = raw_label.split("=", 1)[1].strip() if "=" in raw_label else raw_label.strip()
    if not label:
        return None
    canonical = _extract_bi_groups(label)
    if len(canonical) == 1:
        return next(iter(canonical)), slot
    return label.lower(), slot


def _split_va_subclauses(clause: str) -> list[str]:
    """Split a clause on ' và ' only when left has a number and right introduces a month/group."""
    pieces = _VA_SPLIT_RE.split(clause)
    if len(pieces) <= 1:
        return [clause]
    merged: list[str] = [pieces[0]]
    for piece in pieces[1:]:
        left = merged[-1]
        if _extract_numbers(left) and (_extract_months(piece) or _extract_bi_groups(piece)):
            merged.append(piece)
        else:
            merged[-1] = f"{left} và {piece}"
    return merged


def _split_bi_clauses(text: str) -> list[tuple[str, set[str], set[tuple[int, int]]]]:
    """Split BI claim text into (clause, active_groups, active_months) tuples."""
    results: list[tuple[str, set[str], set[tuple[int, int]]]] = []
    for segment in _split_top_level(text, include_comma=False):
        raw_subclauses: list[str] = []
        for comma_part in _split_top_level(segment, include_comma=True):
            raw_subclauses.extend(_split_va_subclauses(comma_part))

        active_groups: set[str] = set()
        pending_months: set[tuple[int, int]] = set()
        for sub in raw_subclauses:
            explicit_groups = _extract_bi_groups(sub)
            if explicit_groups:
                active_groups = explicit_groups
            clause_groups = set(active_groups)

            explicit_months = _extract_months(sub)
            if explicit_months:
                clause_months = explicit_months
                pending_months = explicit_months if not _extract_numbers(sub) else set()
            elif pending_months and not _COMPARISON_METRIC_RE.search(
                _strip_diacritics(_normalize_text(sub))
            ):
                clause_months = set(pending_months)
                pending_months = set()
            else:
                clause_months = set()
                pending_months = set()

            results.append((sub, clause_groups, clause_months))
    return results
