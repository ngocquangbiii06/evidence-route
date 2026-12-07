"""Benchmark metric aggregation and paired comparisons for EvidenceRoute evaluations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from eval._metrics_parts.compare import (
    _build_confirmatory_cluster_comparisons,
    _compare_paired,
)
from eval._metrics_parts.models import (
    BenchmarkMetrics,
    CaseExecutionRecord,
    ClusterHypothesisComparison,
    FamilySummary,
    PairedComparison,
    SystemMetrics,
    SystemSummary,
    VariantName,
)
from eval._metrics_parts.summarize import _summarize_system
from eval._metrics_parts.trace_stats import _ordered_families
from eval._metrics_parts.validate import _index_and_validate_runs
from eval.stats import holm_bonferroni


def compute_benchmark_metrics(
    runs_by_variant: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    dataset_name: str = "dev.jsonl",
    split: str = "dev",
    mode: str = "offline",
    bootstrap_resamples: int = 10_000,
    seed: int = 42,
) -> BenchmarkMetrics:
    """Compute full EvidenceRoute benchmark metrics across v1 (M/S/K) or v2 variants.

    Enforces matched ``(run_index, case_id)`` sets across variants.
    - For v1 variants ``("M", "S", "K")``: keeps ``M vs S`` as the sole unadjusted
      primary confirmatory comparison and applies Holm-Bonferroni across secondary
      comparisons (``M vs K`` and per-family ``M vs S``).
    - For v2 variants ``("M_v2", "S_v2", "K_v2", "M_v1")``: aggregates per-case and
      per-cluster means across ``R`` runs, runs paired cluster sign-flip permutation
      tests + cluster-bootstrap CIs + Holm correction (``m = 2`` for ``H1: M_v2 vs M_v1``
      and ``H2: M_v2 vs S_v2``), and labels all other slices exploratory.
    """
    aligned, variant_order, is_v2, n_runs = _index_and_validate_runs(runs_by_variant)

    systems: dict[str, SystemSummary] = {}
    for variant in variant_order:
        if variant in aligned:
            systems[variant] = _summarize_system(
                variant,
                aligned[variant],
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )

    if not is_v2:
        records_m = aligned["M"]
        records_s = aligned["S"]

        primary_m_vs_s = _compare_paired(
            comparison_id="M_vs_S",
            system_a="M",
            system_b="S",
            records_a=records_m,
            records_b=records_s,
            is_primary_confirmatory=True,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )

        raw_secondary_comps: dict[str, PairedComparison] = {}
        m_vs_k_raw: PairedComparison | None = None
        if "K" in aligned:
            m_vs_k_raw = _compare_paired(
                comparison_id="M_vs_K",
                system_a="M",
                system_b="K",
                records_a=records_m,
                records_b=aligned["K"],
                is_primary_confirmatory=False,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
            raw_secondary_comps[m_vs_k_raw.comparison_id] = m_vs_k_raw

        families = _ordered_families(records_m)
        family_raw_comps: dict[str, PairedComparison] = {}
        for fam in families:
            fam_m = [r for r in records_m if r.case.scenario_family == fam]
            fam_s = [r for r in records_s if r.case.scenario_family == fam]
            comp = _compare_paired(
                comparison_id=f"family:{fam}:M_vs_S",
                system_a="M",
                system_b="S",
                records_a=fam_m,
                records_b=fam_s,
                is_primary_confirmatory=False,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
            family_raw_comps[fam] = comp
            raw_secondary_comps[comp.comparison_id] = comp

        holm_secondary = holm_bonferroni(
            {comp_id: comp.mcnemar.p_value for comp_id, comp in raw_secondary_comps.items()},
            alpha=0.05,
        )

        descriptive_m_vs_k: PairedComparison | None = None
        if m_vs_k_raw is not None:
            adj = holm_secondary[m_vs_k_raw.comparison_id]
            descriptive_m_vs_k = m_vs_k_raw.model_copy(
                update={
                    "holm_adjusted_p": adj.adjusted_p,
                    "holm_reject_null": adj.reject_null,
                }
            )

        family_m_vs_s: dict[str, PairedComparison] = {}
        for fam, comp in family_raw_comps.items():
            adj = holm_secondary[comp.comparison_id]
            family_m_vs_s[fam] = comp.model_copy(
                update={
                    "holm_adjusted_p": adj.adjusted_p,
                    "holm_reject_null": adj.reject_null,
                }
            )

        case_to_cluster = {
            cid: sc
            for cid, sc in sorted({r.case.case_id: r.case.scenario_id for r in records_m}.items())
        }
        case_to_family = {
            cid: fam
            for cid, fam in sorted(
                {r.case.case_id: r.case.scenario_family for r in records_m}.items()
            )
        }

        return BenchmarkMetrics(
            dataset_name=dataset_name,
            split=split,
            n_cases=primary_m_vs_s.n_cases,
            n_runs=n_runs,
            n_clusters=primary_m_vs_s.n_clusters,
            mode=mode,
            systems=systems,
            primary_m_vs_s=primary_m_vs_s,
            descriptive_m_vs_k=descriptive_m_vs_k,
            family_m_vs_s=family_m_vs_s,
            holm_secondary=holm_secondary,
            confirmatory_comparisons=[],
            case_to_cluster=case_to_cluster,
            case_to_family=case_to_family,
        )

    # v2 multi-variant evaluation mode
    records_m_v2 = aligned["M_v2"]
    n_cases = systems["M_v2"].n_cases
    n_clusters = systems["M_v2"].n_clusters

    confirmatory_comparisons = _build_confirmatory_cluster_comparisons(
        aligned,
        n_cases=n_cases,
        n_runs=n_runs,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )

    if "S_v2" in aligned:
        primary_base = "S_v2"
    elif "M_v1" in aligned:
        primary_base = "M_v1"
    else:
        primary_base = "K_v2"

    primary_m_vs_s = _compare_paired(
        comparison_id=f"M_v2_vs_{primary_base}",
        system_a="M_v2",
        system_b=primary_base,
        records_a=records_m_v2,
        records_b=aligned[primary_base],
        is_primary_confirmatory=False,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )

    raw_secondary_comps_v2: dict[str, PairedComparison] = {}
    m_vs_k_v2_raw: PairedComparison | None = None
    if "K_v2" in aligned:
        m_vs_k_v2_raw = _compare_paired(
            comparison_id="M_v2_vs_K_v2",
            system_a="M_v2",
            system_b="K_v2",
            records_a=records_m_v2,
            records_b=aligned["K_v2"],
            is_primary_confirmatory=False,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        raw_secondary_comps_v2[m_vs_k_v2_raw.comparison_id] = m_vs_k_v2_raw

    family_raw_v2: dict[str, PairedComparison] = {}
    if "S_v2" in aligned:
        records_s_v2 = aligned["S_v2"]
        for fam in _ordered_families(records_m_v2):
            fam_m = [r for r in records_m_v2 if r.case.scenario_family == fam]
            fam_s = [r for r in records_s_v2 if r.case.scenario_family == fam]
            comp = _compare_paired(
                comparison_id=f"family:{fam}:M_v2_vs_S_v2",
                system_a="M_v2",
                system_b="S_v2",
                records_a=fam_m,
                records_b=fam_s,
                is_primary_confirmatory=False,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
            family_raw_v2[fam] = comp
            raw_secondary_comps_v2[comp.comparison_id] = comp

    holm_secondary_v2 = holm_bonferroni(
        {comp_id: comp.mcnemar.p_value for comp_id, comp in raw_secondary_comps_v2.items()},
        alpha=0.05,
    )

    descriptive_m_vs_k_v2: PairedComparison | None = None
    if m_vs_k_v2_raw is not None:
        adj = holm_secondary_v2[m_vs_k_v2_raw.comparison_id]
        descriptive_m_vs_k_v2 = m_vs_k_v2_raw.model_copy(
            update={
                "holm_adjusted_p": adj.adjusted_p,
                "holm_reject_null": adj.reject_null,
            }
        )

    family_m_vs_s_v2: dict[str, PairedComparison] = {}
    for fam, comp in family_raw_v2.items():
        adj = holm_secondary_v2[comp.comparison_id]
        family_m_vs_s_v2[fam] = comp.model_copy(
            update={
                "holm_adjusted_p": adj.adjusted_p,
                "holm_reject_null": adj.reject_null,
            }
        )

    case_to_cluster_v2 = {
        cid: sc
        for cid, sc in sorted({r.case.case_id: r.case.scenario_id for r in records_m_v2}.items())
    }
    case_to_family_v2 = {
        cid: fam
        for cid, fam in sorted(
            {r.case.case_id: r.case.scenario_family for r in records_m_v2}.items()
        )
    }

    return BenchmarkMetrics(
        dataset_name=dataset_name,
        split=split,
        n_cases=n_cases,
        n_runs=n_runs,
        n_clusters=n_clusters,
        mode=mode,
        systems=systems,
        primary_m_vs_s=primary_m_vs_s,
        descriptive_m_vs_k=descriptive_m_vs_k_v2,
        family_m_vs_s=family_m_vs_s_v2,
        holm_secondary=holm_secondary_v2,
        confirmatory_comparisons=confirmatory_comparisons,
        case_to_cluster=case_to_cluster_v2,
        case_to_family=case_to_family_v2,
    )


__all__ = [
    "BenchmarkMetrics",
    "CaseExecutionRecord",
    "ClusterHypothesisComparison",
    "FamilySummary",
    "PairedComparison",
    "SystemMetrics",
    "SystemSummary",
    "VariantName",
    "compute_benchmark_metrics",
]
