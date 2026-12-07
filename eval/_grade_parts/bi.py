"""BI period/group metadata extraction, clause splitting, and claim scoping."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal

from eval._grade_parts.models import (
    FactCheck,
    _normalize_text,
    _split_top_level,
    _strip_diacritics,
)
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
from evidence_route.contracts import Claim, EvidenceItem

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


def _scope_bi_compare_claims(
    fact: RequiredFact,
    target_month: tuple[int, int] | None,
    expected_dec: Decimal,
    has_agg_ev: bool,
    source_items: Sequence[EvidenceItem],
    candidate_claims: Sequence[Claim],
) -> tuple[list[Claim], str | None, FactCheck | None]:
    compare_period_evs = [
        (ev, role, mon)
        for ev in source_items
        for role, mon in [_extract_compare_ev_role_and_month(ev)]
        if role is not None
    ]
    dated_cmp = [(ev, role, mon) for ev, role, mon in compare_period_evs if mon is not None]
    if target_month is None or not dated_cmp:
        return list(candidate_claims), None, None

    matched_cmp = [(ev, role) for ev, role, mon in dated_cmp if mon == target_month]
    if not matched_cmp:
        if has_agg_ev:
            return list(candidate_claims), None, None
        return (
            [],
            None,
            FactCheck(
                fact_id=fact.fact_id,
                matched=False,
                detail=(
                    f"Granular compare_periods evidence does not cover target "
                    f"period {target_month[0]:04d}-{target_month[1]:02d}."
                ),
            ),
        )

    matched_cmp_evs = [ev for ev, _role in matched_cmp]
    if not any(
        isinstance(ev.value, Decimal) and ev.value == expected_dec for ev in matched_cmp_evs
    ):
        return (
            [],
            None,
            FactCheck(
                fact_id=fact.fact_id,
                matched=False,
                detail=(
                    f"Granular compare_periods evidence for "
                    f"{target_month[0]:04d}-{target_month[1]:02d} does not match "
                    f"expected value {fact.expected_value!r}."
                ),
            ),
        )
    matched_eids = {ev.evidence_id for ev in matched_cmp_evs}
    narrowed = [
        claim
        for claim in candidate_claims
        if any(eid in matched_eids for eid in claim.evidence_ids)
    ]
    return narrowed, matched_cmp[0][1], None


def _scope_bi_group_claims(
    fact: RequiredFact,
    fact_groups: set[str],
    expected_dec: Decimal,
    unit_norm: str | None,
    has_agg_ev: bool,
    source_items: Sequence[EvidenceItem],
    candidate_claims: Sequence[Claim],
) -> tuple[list[Claim], FactCheck | None]:
    group_evs = [
        (ev, meta[0], meta[1])
        for ev in source_items
        for meta in [_extract_group_ev_meta(ev)]
        if meta is not None
    ]
    if not fact_groups or not group_evs:
        return list(candidate_claims), None

    target_slot = "delta" if unit_norm == "vnd" else ("contrib" if unit_norm == "percent" else None)
    matched_grp_evs = [
        ev
        for ev, grp, slot in group_evs
        if grp in fact_groups and (target_slot is None or slot == target_slot)
    ]
    if not matched_grp_evs:
        if has_agg_ev:
            return list(candidate_claims), None
        return (
            [],
            FactCheck(
                fact_id=fact.fact_id,
                matched=False,
                detail=(
                    f"Granular breakdown_change evidence missing target group "
                    f"{sorted(fact_groups)}."
                ),
            ),
        )

    if not any(
        isinstance(ev.value, Decimal) and ev.value == expected_dec for ev in matched_grp_evs
    ):
        return (
            [],
            FactCheck(
                fact_id=fact.fact_id,
                matched=False,
                detail=(
                    f"Granular breakdown_change evidence for {sorted(fact_groups)} "
                    f"does not match expected value {fact.expected_value!r}."
                ),
            ),
        )
    matched_grp_eids = {ev.evidence_id for ev in matched_grp_evs}
    narrowed = [
        claim
        for claim in candidate_claims
        if any(eid in matched_grp_eids for eid in claim.evidence_ids)
    ]
    return narrowed, None


def _filter_bi_clauses(
    candidate_claims: Sequence[Claim],
    target_month: tuple[int, int] | None,
    target_compare_role: str | None,
    fact_groups: set[str],
) -> str:
    filtered_clauses = [
        clause for claim in candidate_claims for clause in _split_bi_clauses(claim.text)
    ]
    if target_month is not None:
        if any(c_months for _, _, c_months in filtered_clauses):
            filtered_clauses = [clause for clause in filtered_clauses if target_month in clause[2]]
        elif target_compare_role is not None:
            role_re = _PREV_ROLE_RE if target_compare_role == "previous" else _CURR_ROLE_RE
            has_any_role = any(
                _PREV_ROLE_RE.search(_strip_diacritics(_normalize_text(clause[0])))
                or _CURR_ROLE_RE.search(_strip_diacritics(_normalize_text(clause[0])))
                for clause in filtered_clauses
            )
            if has_any_role:
                filtered_clauses = [
                    clause
                    for clause in filtered_clauses
                    if role_re.search(_strip_diacritics(_normalize_text(clause[0])))
                ]
    if fact_groups and any(c_groups for _, c_groups, _ in filtered_clauses):
        filtered_clauses = [
            clause for clause in filtered_clauses if fact_groups.issubset(clause[1])
        ]
    return "\n".join(clause[0] for clause in filtered_clauses)


def _resolve_bi_scoped_text(
    fact: RequiredFact,
    scoped_claims: Sequence[Claim],
    source_items: Sequence[EvidenceItem],
) -> tuple[str | None, FactCheck | None]:
    target_month = _extract_fact_target_month(fact)
    fact_groups = _extract_bi_groups(f"{fact.fact_id} {fact.description}")
    target_compare_role: str | None = None
    candidate_claims = list(scoped_claims)

    expected = fact.expected_value
    if isinstance(expected, (int, Decimal)) and not isinstance(expected, bool):
        expected_dec = Decimal(expected)
        unit_norm = fact.unit.lower() if fact.unit else None
        has_agg_ev = any(ev.tool == "aggregate_metric" for ev in source_items)

        candidate_claims, target_compare_role, failure = _scope_bi_compare_claims(
            fact, target_month, expected_dec, has_agg_ev, source_items, candidate_claims
        )
        if failure is not None:
            return None, failure

        candidate_claims, failure = _scope_bi_group_claims(
            fact, fact_groups, expected_dec, unit_norm, has_agg_ev, source_items, candidate_claims
        )
        if failure is not None:
            return None, failure

    if not candidate_claims:
        return None, FactCheck(
            fact_id=fact.fact_id,
            matched=False,
            detail=f"No claim cites granular BI evidence bound to {fact.fact_id!r}.",
        )

    return _filter_bi_clauses(
        candidate_claims, target_month, target_compare_role, fact_groups
    ), None
