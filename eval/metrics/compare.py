"""Paired and cluster-level statistical comparisons for EvidenceRoute benchmarks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from eval.metrics.models import (
    MULTI_SOURCE_FAMILIES,
    BenchmarkMetrics,
    CaseExecutionRecord,
    ClusterHypothesisComparison,
    PairedComparison,
    V3BenchmarkMetrics,
)
from eval.metrics.summarize import (
    _clean_zero,
    _compute_cluster_success_means,
    _group_case_means_by_cluster,
    _ordered_families,
    _safe_rate_pct,
    _summarize_system,
    compute_paraphrase_consistency,
)
from eval.metrics.validate import _index_and_validate_runs
from eval.stats import (
    ClusterPermutationResult,
    HolmAdjustment,
    cluster_bootstrap_diff_ci,
    holm_bonferroni,
    mcnemar_exact_test,
    paired_cluster_permutation_test,
)

summarize_system = _summarize_system


def _compare_paired(
    *,
    comparison_id: str,
    system_a: str,
    system_b: str,
    records_a: Sequence[CaseExecutionRecord],
    records_b: Sequence[CaseExecutionRecord],
    is_primary_confirmatory: bool,
    bootstrap_resamples: int,
    seed: int,
) -> PairedComparison:
    """Compare two aligned sequences of CaseExecutionRecord (matched by (run_index, case_id))."""
    n_execs = len(records_a)
    n_cases = len({r.case.case_id for r in records_a})
    pairs = [
        (a.grade.task_success, b.grade.task_success)
        for a, b in zip(records_a, records_b, strict=True)
    ]
    a_wins = sum(pa and not pb for pa, pb in pairs)
    b_wins = sum(not pa and pb for pa, pb in pairs)
    ties_both_pass = sum(pa and pb for pa, pb in pairs)
    ties_both_fail = n_execs - a_wins - b_wins - ties_both_pass

    clusters_a = _group_case_means_by_cluster(records_a)
    clusters_b = _group_case_means_by_cluster(records_b)
    boot = cluster_bootstrap_diff_ci(
        clusters_a,
        clusters_b,
        n_resamples=bootstrap_resamples,
        confidence=0.95,
        seed=seed,
    )
    mcnemar = mcnemar_exact_test(a_wins, b_wins)

    rate_a = _safe_rate_pct(a_wins + ties_both_pass, n_execs)
    rate_b = _safe_rate_pct(b_wins + ties_both_pass, n_execs)
    diff_pp = _clean_zero(((a_wins - b_wins) / n_execs) * 100.0)

    return PairedComparison(
        comparison_id=comparison_id,
        system_a=system_a,
        system_b=system_b,
        is_primary_confirmatory=is_primary_confirmatory,
        n_cases=n_cases,
        n_clusters=boot.n_clusters,
        rate_a_pct=rate_a,
        rate_b_pct=rate_b,
        diff_pct_points=diff_pp,
        a_wins=a_wins,
        b_wins=b_wins,
        ties_both_pass=ties_both_pass,
        ties_both_fail=ties_both_fail,
        ci_95_low_pct=boot.ci_low_pct,
        ci_95_high_pct=boot.ci_high_pct,
        mcnemar=mcnemar,
        holm_adjusted_p=None,
        holm_reject_null=None,
    )


_V2_SPECS: tuple[tuple[str, str, str, str, frozenset[str] | None], ...] = (
    ("H1", "H1:M_v2_vs_M_v1", "M_v2", "M_v1", None),
    ("H2", "H2:M_v2_vs_S_v2", "M_v2", "S_v2", None),
)
_V3_SPECS: tuple[tuple[str, str, str, str, frozenset[str] | None], ...] = (
    ("H1", "H1:M_v3_vs_M_v2", "M_v3", "M_v2", None),
    ("H2", "H2:M_v3_vs_M_v2:multi_source", "M_v3", "M_v2", frozenset(MULTI_SOURCE_FAMILIES)),
)


def _eval_cluster_slice(
    recs_a: Sequence[CaseExecutionRecord],
    recs_b: Sequence[CaseExecutionRecord],
    bootstrap_resamples: int,
    seed: int,
) -> tuple[int, float, float, ClusterPermutationResult, float, float]:
    ca, cb = _compute_cluster_success_means(recs_a), _compute_cluster_success_means(recs_b)
    n_cl = len(ca)
    rate_a = _clean_zero((math.fsum(ca.values()) / n_cl) * 100.0)
    rate_b = _clean_zero((math.fsum(cb.values()) / n_cl) * 100.0)
    perm = paired_cluster_permutation_test(ca, cb, seed=seed)
    boot = cluster_bootstrap_diff_ci(
        {k: [v] for k, v in ca.items()},
        {k: [v] for k, v in cb.items()},
        n_resamples=bootstrap_resamples,
        confidence=0.95,
        seed=seed,
    )
    return (
        len({r.case.case_id for r in recs_a}),
        rate_a,
        rate_b,
        perm,
        boot.ci_low_pct,
        boot.ci_high_pct,
    )


def _build_confirmatory_cluster_comparisons(
    aligned: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    suite_version: str,
    n_runs: int,
    bootstrap_resamples: int,
    seed: int,
) -> list[ClusterHypothesisComparison]:
    """Compute pre-registered v2/v3 cluster-level confirmatory comparisons (H1/H2, Holm m=2)."""
    specs = _V3_SPECS if suite_version == "v3" else _V2_SPECS
    rows: list[
        tuple[str, str, str, str, tuple[int, float, float, ClusterPermutationResult, float, float]]
    ] = []
    for hid, cid, sa, sb, fams in specs:
        if sa not in aligned or sb not in aligned:
            continue
        ra = [r for r in aligned[sa] if fams is None or r.case.scenario_family in fams]
        rb = [r for r in aligned[sb] if fams is None or r.case.scenario_family in fams]
        if ra:
            rows.append((hid, cid, sa, sb, _eval_cluster_slice(ra, rb, bootstrap_resamples, seed)))
    if not rows:
        return []
    complete = len(rows) == len(specs)
    p_map = {hid: vals[3].p_value for hid, _, _, _, vals in rows}
    holm = holm_bonferroni({hid: p_map.get(hid, 1.0) for hid, *_ in specs}, alpha=0.05)
    return [
        ClusterHypothesisComparison(
            hypothesis_id=hid,
            comparison_id=cid,
            system_a=sa,
            system_b=sb,
            is_confirmatory=complete,
            n_cases=n_c,
            n_runs=n_runs,
            n_clusters=perm.n_clusters,
            rate_a_pct=ra_pct,
            rate_b_pct=rb_pct,
            diff_pct_points=perm.observed_mean_diff_pct,
            ci_95_low_pct=lo,
            ci_95_high_pct=hi,
            permutation=perm,
            holm_adjusted_p=holm[hid].adjusted_p,
            holm_reject_null=bool(holm[hid].reject_null and complete),
            holm_family_size=len(specs),
        )
        for hid, cid, sa, sb, (n_c, ra_pct, rb_pct, perm, lo, hi) in rows
    ]


def _with_holm(comp: PairedComparison, adj: HolmAdjustment) -> PairedComparison:
    return comp.model_copy(
        update={"holm_adjusted_p": adj.adjusted_p, "holm_reject_null": adj.reject_null}
    )


def _collect_secondary_and_holm(
    aligned: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    system_m: str,
    system_s: str,
    system_k: str,
    extra_pairs: Sequence[tuple[str, str]] = (),
    bootstrap_resamples: int,
    seed: int,
) -> tuple[
    dict[str, HolmAdjustment],
    PairedComparison | None,
    dict[str, PairedComparison],
    dict[str, PairedComparison],
]:
    records_m = aligned[system_m]
    raw: dict[str, PairedComparison] = {}
    kw: dict[str, Any] = {
        "is_primary_confirmatory": False,
        "bootstrap_resamples": bootstrap_resamples,
        "seed": seed,
    }
    m_vs_k = None
    if system_k in aligned and system_k != system_m:
        m_vs_k = _compare_paired(
            comparison_id=f"{system_m}_vs_{system_k}",
            system_a=system_m,
            system_b=system_k,
            records_a=records_m,
            records_b=aligned[system_k],
            **kw,
        )
        raw[m_vs_k.comparison_id] = m_vs_k
    extra_raw: dict[str, PairedComparison] = {}
    for sa, sb in extra_pairs:
        if sa in aligned and sb in aligned:
            cid = f"{sa}_vs_{sb}"
            extra_raw[cid] = raw[cid] = raw.get(cid) or _compare_paired(
                comparison_id=cid,
                system_a=sa,
                system_b=sb,
                records_a=aligned[sa],
                records_b=aligned[sb],
                **kw,
            )
    fam_raw: dict[str, PairedComparison] = {}
    if system_s in aligned and system_s != system_m:
        records_s = aligned[system_s]
        for fam in _ordered_families(records_m):
            c = _compare_paired(
                comparison_id=f"family:{fam}:{system_m}_vs_{system_s}",
                system_a=system_m,
                system_b=system_s,
                records_a=[r for r in records_m if r.case.scenario_family == fam],
                records_b=[r for r in records_s if r.case.scenario_family == fam],
                **kw,
            )
            fam_raw[fam] = raw[c.comparison_id] = c
    holm = holm_bonferroni({k: c.mcnemar.p_value for k, c in raw.items()}, alpha=0.05)
    return (
        holm,
        _with_holm(m_vs_k, holm[m_vs_k.comparison_id]) if m_vs_k is not None else None,
        {f: _with_holm(c, holm[c.comparison_id]) for f, c in fam_raw.items()},
        {k: _with_holm(c, holm[k]) for k, c in extra_raw.items()},
    )


def _suite_roles(
    suite: str, aligned: Mapping[str, Sequence[CaseExecutionRecord]], ref: str
) -> tuple[str, str, str, str, tuple[tuple[str, str], ...]]:
    if suite == "v3":
        base = next((v for v in ("M_v2", "S_v3", "K_v3") if v in aligned and v != ref), ref)
        return ref, base, "K_v3", base, (("M_v3", "S_v3"), ("M_v3", "K_v3"))
    if suite == "v2":
        base = "S_v2" if "S_v2" in aligned else ("M_v1" if "M_v1" in aligned else "K_v2")
        return "M_v2", "S_v2", "K_v2", base, ()
    return "M", "S", "K", "S", ()


def compute_benchmark_metrics(
    runs_by_variant: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    dataset_name: str = "dev.jsonl",
    split: str = "dev",
    mode: str = "offline",
    bootstrap_resamples: int = 10_000,
    seed: int = 42,
) -> BenchmarkMetrics:
    """Compute full EvidenceRoute benchmark metrics across v1, v2, or v3 variants."""
    aligned, order, suite, ref, n_runs = _index_and_validate_runs(runs_by_variant)
    systems = {
        v: _summarize_system(v, aligned[v], bootstrap_resamples=bootstrap_resamples, seed=seed)
        for v in order
        if v in aligned
    }
    sys_m, sys_s, sys_k, p_base, exp_pairs = _suite_roles(suite, aligned, ref)
    confirmatory = (
        _build_confirmatory_cluster_comparisons(
            aligned,
            suite_version=suite,
            n_runs=n_runs,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        if suite in ("v2", "v3")
        else []
    )
    primary = _compare_paired(
        comparison_id=f"{sys_m}_vs_{p_base}",
        system_a=sys_m,
        system_b=p_base,
        records_a=aligned[sys_m],
        records_b=aligned[p_base],
        is_primary_confirmatory=suite == "v1",
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    holm_sec, desc_k, fam_ms, exploratory = _collect_secondary_and_holm(
        aligned,
        system_m=sys_m,
        system_s=sys_s,
        system_k=sys_k,
        extra_pairs=exp_pairs,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    recs_m = aligned[sys_m]
    c2cl = dict(sorted({r.case.case_id: r.case.scenario_id for r in recs_m}.items()))
    c2fm = dict(sorted({r.case.case_id: r.case.scenario_family for r in recs_m}.items()))
    use_v3 = suite == "v3" or any(r.case.paraphrase_group_id is not None for r in recs_m)
    kwargs: dict[str, Any] = dict(
        dataset_name=dataset_name,
        split=split,
        n_cases=systems[sys_m].n_cases,
        n_runs=n_runs,
        n_clusters=systems[sys_m].n_clusters,
        mode=mode,
        systems=systems,
        primary_m_vs_s=primary,
        descriptive_m_vs_k=desc_k,
        family_m_vs_s=fam_ms,
        holm_secondary=holm_sec,
        confirmatory_comparisons=confirmatory,
        case_to_cluster=c2cl,
        case_to_family=c2fm,
    )
    if use_v3:
        return V3BenchmarkMetrics(
            **kwargs,
            paraphrase_consistency={v: compute_paraphrase_consistency(aligned[v]) for v in systems},
            exploratory_comparisons=exploratory,
        )
    return BenchmarkMetrics(**kwargs)
