"""Benchmark metric aggregation and paired comparisons for EvidenceRoute evaluations."""

from __future__ import annotations

from eval.metrics.benchmark import compute_benchmark_metrics
from eval.metrics.models import (
    BenchmarkMetrics,
    CaseExecutionRecord,
    ClusterHypothesisComparison,
    FamilySummary,
    PairedComparison,
    SystemMetrics,
    SystemSummary,
    VariantName,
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
