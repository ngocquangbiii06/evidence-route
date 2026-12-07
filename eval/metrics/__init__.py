"""Benchmark metric aggregation and paired comparisons for EvidenceRoute evaluations."""

from __future__ import annotations

from eval.metrics.compare import (
    compute_benchmark_metrics,
    compute_paraphrase_consistency,
    summarize_system,
)
from eval.metrics.models import (
    MULTI_SOURCE_FAMILIES,
    V3_VARIANT_ORDER,
    BenchmarkMetrics,
    CaseExecutionRecord,
    ClusterHypothesisComparison,
    FamilySummary,
    PairedComparison,
    ParaphraseConsistency,
    SystemMetrics,
    SystemSummary,
    V3BenchmarkMetrics,
    VariantName,
)

__all__ = [
    "MULTI_SOURCE_FAMILIES",
    "V3_VARIANT_ORDER",
    "BenchmarkMetrics",
    "CaseExecutionRecord",
    "ClusterHypothesisComparison",
    "FamilySummary",
    "PairedComparison",
    "ParaphraseConsistency",
    "SystemMetrics",
    "SystemSummary",
    "V3BenchmarkMetrics",
    "VariantName",
    "compute_benchmark_metrics",
    "compute_paraphrase_consistency",
    "summarize_system",
]
