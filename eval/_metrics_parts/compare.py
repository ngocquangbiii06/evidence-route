"""Paired and cluster-level statistical comparisons for EvidenceRoute benchmarks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from eval._metrics_parts.models import (
    CaseExecutionRecord,
    ClusterHypothesisComparison,
    PairedComparison,
)
from eval._metrics_parts.trace_stats import (
    _clean_zero,
    _compute_cluster_success_means,
    _group_case_means_by_cluster,
    _safe_rate_pct,
)
from eval.stats import (
    ClusterPermutationResult,
    HolmAdjustment,
    cluster_bootstrap_diff_ci,
    holm_bonferroni,
    mcnemar_exact_test,
    paired_cluster_permutation_test,
)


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
    a_wins = 0
    b_wins = 0
    ties_both_pass = 0
    ties_both_fail = 0

    for rec_a, rec_b in zip(records_a, records_b, strict=True):
        pass_a = rec_a.grade.task_success
        pass_b = rec_b.grade.task_success
        if pass_a and not pass_b:
            a_wins += 1
        elif not pass_a and pass_b:
            b_wins += 1
        elif pass_a and pass_b:
            ties_both_pass += 1
        else:
            ties_both_fail += 1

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


def _build_confirmatory_cluster_comparisons(
    aligned: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    n_cases: int,
    n_runs: int,
    bootstrap_resamples: int,
    seed: int,
) -> list[ClusterHypothesisComparison]:
    """Compute pre-registered v2 cluster-level confirmatory comparisons (H1/H2, Holm m=2)."""
    specs: list[tuple[str, str, str]] = [
        ("H1", "M_v2", "M_v1"),
        ("H2", "M_v2", "S_v2"),
    ]
    active_specs = [
        (hid, sys_a, sys_b) for hid, sys_a, sys_b in specs if sys_a in aligned and sys_b in aligned
    ]
    if not active_specs:
        return []

    raw_items: list[tuple[str, str, str, float, float, ClusterPermutationResult, float, float]] = []
    raw_p_values: dict[str, float] = {}

    for hid, sys_a, sys_b in active_specs:
        cluster_a = _compute_cluster_success_means(aligned[sys_a])
        cluster_b = _compute_cluster_success_means(aligned[sys_b])
        n_clusters = len(cluster_a)
        rate_a_pct = _clean_zero((math.fsum(cluster_a.values()) / n_clusters) * 100.0)
        rate_b_pct = _clean_zero((math.fsum(cluster_b.values()) / n_clusters) * 100.0)

        perm = paired_cluster_permutation_test(cluster_a, cluster_b, seed=seed)
        boot = cluster_bootstrap_diff_ci(
            {cid: [val] for cid, val in cluster_a.items()},
            {cid: [val] for cid, val in cluster_b.items()},
            n_resamples=bootstrap_resamples,
            confidence=0.95,
            seed=seed,
        )
        raw_p_values[hid] = perm.p_value
        raw_items.append(
            (hid, sys_a, sys_b, rate_a_pct, rate_b_pct, perm, boot.ci_low_pct, boot.ci_high_pct)
        )

    is_complete_family = len(active_specs) == len(specs)
    holm_inputs = {hid: raw_p_values.get(hid, 1.0) for hid, _, _ in specs}
    holm_adj = holm_bonferroni(holm_inputs, alpha=0.05)
    family_size = len(specs)
    results: list[ClusterHypothesisComparison] = []
    for hid, sys_a, sys_b, rate_a_pct, rate_b_pct, perm, ci_low, ci_high in raw_items:
        adj = holm_adj[hid]
        results.append(
            ClusterHypothesisComparison(
                hypothesis_id=hid,
                comparison_id=f"{hid}:{sys_a}_vs_{sys_b}",
                system_a=sys_a,
                system_b=sys_b,
                is_confirmatory=is_complete_family,
                n_cases=n_cases,
                n_runs=n_runs,
                n_clusters=perm.n_clusters,
                rate_a_pct=rate_a_pct,
                rate_b_pct=rate_b_pct,
                diff_pct_points=perm.observed_mean_diff_pct,
                ci_95_low_pct=ci_low,
                ci_95_high_pct=ci_high,
                permutation=perm,
                holm_adjusted_p=adj.adjusted_p,
                holm_reject_null=bool(adj.reject_null and is_complete_family),
                holm_family_size=family_size,
            )
        )
    return results


def _apply_holm_to_secondary(
    raw_secondary_comps: Mapping[str, PairedComparison],
    m_vs_k_raw: PairedComparison | None,
    family_raw_comps: Mapping[str, PairedComparison],
) -> tuple[
    dict[str, HolmAdjustment],
    PairedComparison | None,
    dict[str, PairedComparison],
]:
    holm_secondary = holm_bonferroni(
        {comp_id: comp.mcnemar.p_value for comp_id, comp in raw_secondary_comps.items()},
        alpha=0.05,
    )
    descriptive_m_vs_k: PairedComparison | None = None
    if m_vs_k_raw is not None:
        adj = holm_secondary[m_vs_k_raw.comparison_id]
        descriptive_m_vs_k = m_vs_k_raw.model_copy(
            update={"holm_adjusted_p": adj.adjusted_p, "holm_reject_null": adj.reject_null}
        )
    family_m_vs_s: dict[str, PairedComparison] = {}
    for fam, comp in family_raw_comps.items():
        adj = holm_secondary[comp.comparison_id]
        family_m_vs_s[fam] = comp.model_copy(
            update={"holm_adjusted_p": adj.adjusted_p, "holm_reject_null": adj.reject_null}
        )
    return holm_secondary, descriptive_m_vs_k, family_m_vs_s


def _build_case_lookup_maps(
    records: Sequence[CaseExecutionRecord],
) -> tuple[dict[str, str], dict[str, str]]:
    case_to_cluster = {
        cid: sc for cid, sc in sorted({r.case.case_id: r.case.scenario_id for r in records}.items())
    }
    case_to_family = {
        cid: fam
        for cid, fam in sorted({r.case.case_id: r.case.scenario_family for r in records}.items())
    }
    return case_to_cluster, case_to_family
