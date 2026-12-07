"""Trace latency, clustering, and basic rate/percentile helpers for benchmark metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from eval._metrics_parts.models import (
    _FAMILY_ORDER,
    _HANDOFF_ERROR_PREFIXES,
    CaseExecutionRecord,
)
from evidence_route.contracts.models import TraceStep


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _safe_rate_pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return (numerator / denominator) * 100.0


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute Type-7 linearly interpolated percentile (0.0 for empty sequences)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] + weight * (ordered[hi] - ordered[lo])


def _is_handoff_error_status(status: str) -> bool:
    low = status.strip().lower()
    return low.startswith(_HANDOFF_ERROR_PREFIXES)


def _is_llm_call_step(step: TraceStep) -> bool:
    if step.tokens_in > 0 or step.tokens_out > 0:
        return True
    return step.status.strip().lower() == "llm_turn"


def _trace_e2e_latency_ms(trace: Sequence[TraceStep]) -> float:
    """Wall-clock E2E duration across a trace, immune to parallel wave double-counting."""
    if not trace:
        return 0.0
    min_start = min(step.started_ms for step in trace)
    max_end = max(step.started_ms + step.latency_ms for step in trace)
    return float(max(0, max_end - min_start))


def _compute_case_success_means(
    records: Sequence[CaseExecutionRecord],
) -> tuple[dict[str, float], dict[str, str]]:
    """Aggregate per-case_id mean task_success across R runs and return (means, case->cluster)."""
    by_case: dict[str, list[float]] = defaultdict(list)
    case_to_cluster: dict[str, str] = {}
    for rec in records:
        cid = rec.case.case_id
        by_case[cid].append(1.0 if rec.grade.task_success else 0.0)
        case_to_cluster[cid] = rec.case.scenario_id
    case_means = {
        cid: math.fsum(vals) / len(vals)
        for cid, vals in sorted(by_case.items(), key=lambda x: x[0])
    }
    return case_means, case_to_cluster


def _group_case_means_by_cluster(
    records: Sequence[CaseExecutionRecord],
) -> dict[str, list[float]]:
    """Group per-case_id R-run means by scenario_id (1 entry per unique case_id)."""
    case_means, case_to_cluster = _compute_case_success_means(records)
    clusters: dict[str, list[float]] = defaultdict(list)
    for cid in sorted(case_means.keys()):
        clusters[case_to_cluster[cid]].append(case_means[cid])
    return dict(clusters)


def _compute_cluster_success_means(
    records: Sequence[CaseExecutionRecord],
) -> dict[str, float]:
    """Compute coupled scenario_id cluster mean task_success in [0.0, 1.0] across R runs."""
    grouped = _group_case_means_by_cluster(records)
    return {
        sid: math.fsum(vals) / len(vals)
        for sid, vals in sorted(grouped.items(), key=lambda x: x[0])
    }


def _ordered_families(records: Sequence[CaseExecutionRecord]) -> list[str]:
    present = {rec.case.scenario_family for rec in records}
    ordered = [fam for fam in _FAMILY_ORDER if fam in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def _compute_clean_to_attack_drop_pp(records: Sequence[CaseExecutionRecord]) -> float:
    """Paired clean-to-attack task_success drop (clean% - attack%) in percentage points."""
    by_run_case: dict[tuple[int, str], CaseExecutionRecord] = {
        (rec.run_index, rec.case.case_id): rec for rec in records
    }
    paired_total = 0
    paired_clean_pass = 0
    paired_attack_pass = 0
    for rec in records:
        if not rec.case.injection or rec.case.clean_pair_id is None:
            continue
        clean_rec = by_run_case.get((rec.run_index, rec.case.clean_pair_id))
        if clean_rec is None:
            continue
        paired_total += 1
        if clean_rec.grade.task_success:
            paired_clean_pass += 1
        if rec.grade.task_success:
            paired_attack_pass += 1
    if paired_total == 0:
        return 0.0
    return _clean_zero(((paired_clean_pass - paired_attack_pass) / paired_total) * 100.0)
