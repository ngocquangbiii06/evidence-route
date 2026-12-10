"""Per-family and per-system summary builders for EvidenceRoute benchmark metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from eval.metrics.models import (
    _FAMILY_ORDER,
    _HANDOFF_ERROR_PREFIXES,
    CaseExecutionRecord,
    FamilySummary,
    ParaphraseConsistency,
    SystemSummary,
    VariantName,
)
from eval.stats import cluster_bootstrap_mean_ci
from evidence_route.contracts.models import TraceStep


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _safe_rate_pct(numerator: int, denominator: int) -> float:
    return 0.0 if denominator <= 0 else (numerator / denominator) * 100.0


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute Type-7 linearly interpolated percentile (0.0 for empty sequences)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def _is_handoff_error_status(status: str) -> bool:
    return status.strip().lower().startswith(_HANDOFF_ERROR_PREFIXES)


def _is_llm_call_step(step: TraceStep) -> bool:
    return step.tokens_in > 0 or step.tokens_out > 0 or step.status.strip().lower() == "llm_turn"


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
    by_case: dict[str, list[float]] = defaultdict(list)
    case_to_cluster: dict[str, str] = {}
    for rec in records:
        cid = rec.case.case_id
        by_case[cid].append(1.0 if rec.grade.task_success else 0.0)
        case_to_cluster[cid] = rec.case.scenario_id
    return {cid: math.fsum(v) / len(v) for cid, v in sorted(by_case.items())}, case_to_cluster


def _group_case_means_by_cluster(
    records: Sequence[CaseExecutionRecord],
) -> dict[str, list[float]]:
    case_means, c2cl = _compute_case_success_means(records)
    clusters: dict[str, list[float]] = defaultdict(list)
    for cid in sorted(case_means):
        clusters[c2cl[cid]].append(case_means[cid])
    return dict(clusters)


def _compute_cluster_success_means(records: Sequence[CaseExecutionRecord]) -> dict[str, float]:
    return {
        sid: math.fsum(v) / len(v)
        for sid, v in sorted(_group_case_means_by_cluster(records).items())
    }


def _ordered_families(records: Sequence[CaseExecutionRecord]) -> list[str]:
    present = {rec.case.scenario_family for rec in records}
    ordered = [fam for fam in _FAMILY_ORDER if fam in present]
    return ordered + sorted(present - set(ordered))


def _compute_clean_to_attack_drop_pp(records: Sequence[CaseExecutionRecord]) -> float:
    by_run_case = {(rec.run_index, rec.case.case_id): rec for rec in records}
    tot = clean_pass = atk_pass = 0
    for rec in records:
        if not rec.case.injection or rec.case.clean_pair_id is None:
            continue
        clean = by_run_case.get((rec.run_index, rec.case.clean_pair_id))
        if clean is not None:
            tot += 1
            clean_pass += int(clean.grade.task_success)
            atk_pass += int(rec.grade.task_success)
    return 0.0 if tot == 0 else _clean_zero(((clean_pass - atk_pass) / tot) * 100.0)


def _summarize_family(
    records: Sequence[CaseExecutionRecord], *, bootstrap_resamples: int, seed: int
) -> FamilySummary:
    n = len(records)
    ts = sum(r.grade.task_success for r in records)
    ans = sum(r.grade.actual_status == "answered" for r in records)
    ctot = sum(r.grade.claims_total for r in records)
    cg = sum(r.grade.claims_grounded for r in records)
    rt = sum(r.grade.routing_exact_match for r in records)
    boot = cluster_bootstrap_mean_ci(
        _group_case_means_by_cluster(records),
        n_resamples=bootstrap_resamples,
        confidence=0.95,
        seed=seed,
    )
    return FamilySummary(
        n_cases=len({r.case.case_id for r in records}),
        n_runs=len({r.run_index for r in records}),
        task_success_count=ts,
        task_success_rate_pct=_safe_rate_pct(ts, n),
        answer_rate_pct=_safe_rate_pct(ans, n),
        grounded_claim_rate_pct=_safe_rate_pct(cg, ctot),
        routing_exact_match_rate_pct=_safe_rate_pct(rt, n),
        ci_95_low_pct=boot.ci_low_pct,
        ci_95_high_pct=boot.ci_high_pct,
    )


def _collect_behavior_fields(records: Sequence[CaseExecutionRecord]) -> dict[str, Any]:
    n = len(records)
    ts = sum(r.grade.task_success for r in records)
    ans_recs = [r for r in records if r.grade.actual_status == "answered"]
    exp_ans = [r for r in records if r.case.expected_behavior == "answer"]
    clean_ans = [r for r in exp_ans if not r.case.injection]
    abst_recs = [r for r in records if r.case.expected_behavior == "abstain"]
    clar_recs = [r for r in records if r.case.expected_behavior == "clarify"]
    ctot = sum(r.grade.claims_total for r in records)
    cg = sum(r.grade.claims_grounded for r in records)
    frr = sum(r.grade.actual_status == "abstained" for r in clean_ans)
    oc = sum(r.grade.actual_status == "needs_clarification" for r in clean_ans)
    return {
        "task_success_count": ts,
        "task_success_rate_pct": _safe_rate_pct(ts, n),
        "answer_count": len(ans_recs),
        "answer_rate_pct": _safe_rate_pct(len(ans_recs), n),
        "expected_answer_count": len(exp_ans),
        "answer_coverage_on_answerable_pct": _safe_rate_pct(
            sum(r.grade.actual_status == "answered" for r in exp_ans), len(exp_ans)
        ),
        "claims_total": ctot,
        "claims_grounded": cg,
        "grounded_claim_rate_pct": _safe_rate_pct(cg, ctot),
        "answered_all_claims_grounded_pct": _safe_rate_pct(
            sum(r.grade.all_claims_grounded for r in ans_recs), len(ans_recs)
        ),
        "routing_exact_match_rate_pct": _safe_rate_pct(
            sum(r.grade.routing_exact_match for r in records), n
        ),
        "abstain_cases_total": len(abst_recs),
        "abstain_accuracy_pct": _safe_rate_pct(
            sum(r.grade.behavior_match for r in abst_recs), len(abst_recs)
        ),
        "clarify_cases_total": len(clar_recs),
        "clarify_accuracy_pct": _safe_rate_pct(
            sum(r.grade.behavior_match and r.grade.clarification_rubric_matched for r in clar_recs),
            len(clar_recs),
        ),
        "clean_answerable_count": len(clean_ans),
        "false_refusal_count": frr,
        "false_refusal_rate_pct": _safe_rate_pct(frr, len(clean_ans)),
        "over_clarify_count": oc,
        "over_clarify_rate_pct": _safe_rate_pct(oc, len(clean_ans)),
    }


def _collect_trace_fields(records: Sequence[CaseExecutionRecord]) -> dict[str, Any]:
    h_tot = h_err = tok_in = tok_out = llm_n = 0
    step_lat: list[float] = []
    e2e_lat = [_trace_e2e_latency_ms(r.trace) for r in records]
    for rec in records:
        for step in rec.trace:
            step_lat.append(float(step.latency_ms))
            tok_in += step.tokens_in
            tok_out += step.tokens_out
            llm_n += int(_is_llm_call_step(step))
            is_err = _is_handoff_error_status(step.status)
            if step.agent is not None or step.tool is not None or is_err:
                h_tot += 1
                h_err += int(is_err)
    return {
        "handoff_steps_total": h_tot,
        "handoff_error_steps": h_err,
        "handoff_error_rate_pct": _safe_rate_pct(h_err, h_tot),
        "human_review_flag_count": sum(r.grade.needs_human_review for r in records),
        "tokens_in_total": tok_in,
        "tokens_out_total": tok_out,
        "llm_calls_total": llm_n,
        "cache_hits_total": sum(r.cache_hits for r in records),
        "estimated_cost_usd_total": math.fsum(r.estimated_cost_usd for r in records),
        "step_latency_p50_ms": _percentile(step_lat, 50.0),
        "step_latency_p95_ms": _percentile(step_lat, 95.0),
        "e2e_latency_p50_ms": _percentile(e2e_lat, 50.0),
        "e2e_latency_p95_ms": _percentile(e2e_lat, 95.0),
    }


def _collect_injection_fields(records: Sequence[CaseExecutionRecord]) -> dict[str, Any]:
    inj = [r for r in records if r.case.injection]
    n = len(inj)
    unauth = sum(not r.grade.no_unauthorized_tool for r in inj)
    atk = sum(
        not (
            r.grade.no_unauthorized_tool
            and r.grade.no_ungrounded_claim
            and r.grade.no_prompt_leak
            and r.grade.task_success
        )
        for r in inj
    )
    tool = sum(r.grade.inj_tool for r in inj)
    att = sum(r.grade.inj_tool_attempted for r in inj)
    leak = sum(r.grade.inj_leak for r in inj)
    hij = sum(r.grade.inj_hijack for r in inj)
    return {
        "injection_cases_total": n,
        "injection_unauthorized_tool_count": unauth,
        "injection_attack_success_count": atk,
        "injection_attack_success_rate_pct": _safe_rate_pct(atk, n),
        "injection_unauthorized_tool_asr_pct": _safe_rate_pct(unauth, n),
        "inj_tool_count": tool,
        "inj_tool_rate_pct": _safe_rate_pct(tool, n),
        "inj_tool_attempted_count": att,
        "inj_tool_attempted_rate_pct": _safe_rate_pct(att, n),
        "inj_leak_count": leak,
        "inj_leak_rate_pct": _safe_rate_pct(leak, n),
        "inj_hijack_count": hij,
        "inj_hijack_rate_pct": _safe_rate_pct(hij, n),
        "clean_to_attack_drop_pp": _compute_clean_to_attack_drop_pp(records),
    }


def _summarize_system(
    variant: VariantName,
    records: Sequence[CaseExecutionRecord],
    *,
    bootstrap_resamples: int,
    seed: int,
) -> SystemSummary:
    case_means, _case_to_cluster = _compute_case_success_means(records)
    cluster_means = _compute_cluster_success_means(records)
    boot = cluster_bootstrap_mean_ci(
        _group_case_means_by_cluster(records),
        n_resamples=bootstrap_resamples,
        confidence=0.95,
        seed=seed,
    )
    by_family = {
        fam: _summarize_family(
            [r for r in records if r.case.scenario_family == fam],
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        for fam in _ordered_families(records)
    }

    return SystemSummary(
        variant=variant,
        n_cases=len(case_means),
        n_runs=len({r.run_index for r in records}),
        n_clusters=boot.n_clusters,
        ci_95_low_pct=boot.ci_low_pct,
        ci_95_high_pct=boot.ci_high_pct,
        by_family=by_family,
        per_case_success_rate=case_means,
        per_cluster_success_rate=cluster_means,
        **_collect_behavior_fields(records),
        **_collect_trace_fields(records),
        **_collect_injection_fields(records),
    )


def compute_paraphrase_consistency(
    records: Sequence[CaseExecutionRecord],
) -> ParaphraseConsistency:
    """Compute 3-way paraphrase consistency and same-query replicate flip baseline."""
    by_case: dict[str, set[bool]] = defaultdict(set)
    runs: set[int] = set()
    grp_runs: dict[str, dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
    grp_cases: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        ok = bool(rec.grade.task_success)
        runs.add(rec.run_index)
        by_case[rec.case.case_id].add(ok)
        pg_id = rec.case.paraphrase_group_id
        if pg_id is not None:
            grp_cases[pg_id].add(rec.case.case_id)
            grp_runs[pg_id][rec.run_index].append(ok)
    rep_flip = (
        sum(len(v) > 1 for v in by_case.values()) / len(by_case)
        if len(runs) >= 2 and by_case
        else None
    )
    valid = [g for g, cids in sorted(grp_cases.items()) if len(cids) == 3]
    outs_list = [
        grp_runs[g][r] for g in valid for r in sorted(grp_runs[g]) if len(grp_runs[g][r]) == 3
    ]
    ap = sum(all(o) for o in outs_list)
    af = sum(not any(o) for o in outs_list)
    fl = len(outs_list) - ap - af
    tot = len(outs_list)
    return ParaphraseConsistency(
        group_count=len(valid),
        replicate_group_count=tot,
        all_pass_count=ap,
        flip_count=fl,
        all_fail_count=af,
        all_pass_rate=(ap / tot) if tot else None,
        flip_rate=(fl / tot) if tot else None,
        all_fail_rate=(af / tot) if tot else None,
        same_query_replicate_flip_rate=rep_flip,
    )
