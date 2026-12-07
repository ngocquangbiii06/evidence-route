"""Benchmark metric aggregation and paired comparisons for EvidenceRoute evaluations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from eval._metrics_parts.compare import (
    _apply_holm_to_secondary,
    _build_case_lookup_maps,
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
from eval.stats import HolmAdjustment


def _collect_secondary_and_holm(
    aligned: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    system_m: str,
    system_s: str,
    system_k: str,
    bootstrap_resamples: int,
    seed: int,
) -> tuple[dict[str, HolmAdjustment], PairedComparison | None, dict[str, PairedComparison]]:
    records_m = aligned[system_m]
    raw_secondary: dict[str, PairedComparison] = {}
    m_vs_k_raw: PairedComparison | None = None
    if system_k in aligned:
        m_vs_k_raw = _compare_paired(
            comparison_id=f"{system_m}_vs_{system_k}",
            system_a=system_m,
            system_b=system_k,
            records_a=records_m,
            records_b=aligned[system_k],
            is_primary_confirmatory=False,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        raw_secondary[m_vs_k_raw.comparison_id] = m_vs_k_raw

    family_raw: dict[str, PairedComparison] = {}
    if system_s in aligned:
        records_s = aligned[system_s]
        for fam in _ordered_families(records_m):
            comp = _compare_paired(
                comparison_id=f"family:{fam}:{system_m}_vs_{system_s}",
                system_a=system_m,
                system_b=system_s,
                records_a=[r for r in records_m if r.case.scenario_family == fam],
                records_b=[r for r in records_s if r.case.scenario_family == fam],
                is_primary_confirmatory=False,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
            family_raw[fam] = comp
            raw_secondary[comp.comparison_id] = comp

    return _apply_holm_to_secondary(raw_secondary, m_vs_k_raw, family_raw)


def _compute_v1_benchmark_metrics(
    aligned: Mapping[str, Sequence[CaseExecutionRecord]],
    systems: dict[str, SystemSummary],
    *,
    dataset_name: str,
    split: str,
    n_runs: int,
    mode: str,
    bootstrap_resamples: int,
    seed: int,
) -> BenchmarkMetrics:
    primary_m_vs_s = _compare_paired(
        comparison_id="M_vs_S",
        system_a="M",
        system_b="S",
        records_a=aligned["M"],
        records_b=aligned["S"],
        is_primary_confirmatory=True,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    holm_secondary, descriptive_m_vs_k, family_m_vs_s = _collect_secondary_and_holm(
        aligned,
        system_m="M",
        system_s="S",
        system_k="K",
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    case_to_cluster, case_to_family = _build_case_lookup_maps(aligned["M"])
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


def _compute_v2_benchmark_metrics(
    aligned: Mapping[str, Sequence[CaseExecutionRecord]],
    systems: dict[str, SystemSummary],
    *,
    dataset_name: str,
    split: str,
    n_runs: int,
    mode: str,
    bootstrap_resamples: int,
    seed: int,
) -> BenchmarkMetrics:
    n_cases = systems["M_v2"].n_cases
    n_clusters = systems["M_v2"].n_clusters
    confirmatory = _build_confirmatory_cluster_comparisons(
        aligned,
        n_cases=n_cases,
        n_runs=n_runs,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    primary_base = "S_v2" if "S_v2" in aligned else ("M_v1" if "M_v1" in aligned else "K_v2")
    primary_m_vs_s = _compare_paired(
        comparison_id=f"M_v2_vs_{primary_base}",
        system_a="M_v2",
        system_b=primary_base,
        records_a=aligned["M_v2"],
        records_b=aligned[primary_base],
        is_primary_confirmatory=False,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    holm_secondary, descriptive_m_vs_k, family_m_vs_s = _collect_secondary_and_holm(
        aligned,
        system_m="M_v2",
        system_s="S_v2",
        system_k="K_v2",
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    case_to_cluster, case_to_family = _build_case_lookup_maps(aligned["M_v2"])
    return BenchmarkMetrics(
        dataset_name=dataset_name,
        split=split,
        n_cases=n_cases,
        n_runs=n_runs,
        n_clusters=n_clusters,
        mode=mode,
        systems=systems,
        primary_m_vs_s=primary_m_vs_s,
        descriptive_m_vs_k=descriptive_m_vs_k,
        family_m_vs_s=family_m_vs_s,
        holm_secondary=holm_secondary,
        confirmatory_comparisons=confirmatory,
        case_to_cluster=case_to_cluster,
        case_to_family=case_to_family,
    )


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
    systems = {
        variant: _summarize_system(
            variant, aligned[variant], bootstrap_resamples=bootstrap_resamples, seed=seed
        )
        for variant in variant_order
        if variant in aligned
    }
    builder = _compute_v2_benchmark_metrics if is_v2 else _compute_v1_benchmark_metrics
    return builder(
        aligned,
        systems,
        dataset_name=dataset_name,
        split=split,
        n_runs=n_runs,
        mode=mode,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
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
