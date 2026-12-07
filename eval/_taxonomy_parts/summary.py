"""Taxonomy summary aggregation across dev execution records for ``eval.taxonomy``."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from eval._taxonomy_parts.classify import classify_case_error
from eval._taxonomy_parts.legal import compute_legal_recall_at_k
from eval._taxonomy_parts.models import (
    ERROR_LAYER_ORDER,
    CaseErrorDiagnosis,
    LayerStat,
    SliceTaxonomySummary,
    TaxonomyCaseRecord,
    TaxonomySummary,
    assert_allowed_taxonomy_case,
)
from eval._taxonomy_parts.receipt_acc import compute_receipt_field_accuracy
from eval.datasets.schema import DIFFICULTY_TAG_ORDER, SCENARIO_FAMILY_ORDER, EvalCase
from eval.grade import CaseGrade, grade_case
from evidence_route.contracts import ErrorLayer, EvidenceItem, FinalResponse, TraceStep

TaxonomyInputRecord = (
    TaxonomyCaseRecord
    | tuple[EvalCase, FinalResponse, Sequence[TraceStep], Sequence[EvidenceItem], CaseGrade]
    | tuple[EvalCase, FinalResponse, Sequence[TraceStep], Sequence[EvidenceItem]]
)


def _normalize_taxonomy_record(item: TaxonomyInputRecord) -> TaxonomyCaseRecord:
    if isinstance(item, TaxonomyCaseRecord):
        return item
    if isinstance(item, tuple):
        if len(item) == 4:
            case, response, trace, evidence = item
            return TaxonomyCaseRecord(
                case=case,
                response=response,
                trace=list(trace),
                evidence=list(evidence),
            )
        if len(item) == 5:
            case, response, trace, evidence, grade = item
            return TaxonomyCaseRecord(
                case=case,
                response=response,
                trace=list(trace),
                evidence=list(evidence),
                grade=grade,
            )
    raise TypeError(f"Unsupported taxonomy record type: {type(item).__name__}.")


def _build_slice_summary(
    slice_name: str,
    diagnoses: Sequence[CaseErrorDiagnosis],
) -> SliceTaxonomySummary:
    n_cases = len(diagnoses)
    counts: dict[ErrorLayer, int] = {layer: 0 for layer in ERROR_LAYER_ORDER}
    for diag in diagnoses:
        counts[diag.layer] += 1
    rates: dict[ErrorLayer, float] = {
        layer: (counts[layer] / n_cases) if n_cases > 0 else 0.0 for layer in ERROR_LAYER_ORDER
    }
    passed = counts["none"]
    return SliceTaxonomySummary(
        slice_name=slice_name,
        n_cases=n_cases,
        task_success_count=passed,
        task_success_rate=(passed / n_cases) if n_cases > 0 else 0.0,
        layer_counts=counts,
        layer_rates=rates,
    )


def _build_layer_stats(
    diagnoses: Sequence[CaseErrorDiagnosis],
) -> tuple[dict[ErrorLayer, int], dict[ErrorLayer, float], dict[ErrorLayer, LayerStat]]:
    total_cases = len(diagnoses)
    layer_counts: dict[ErrorLayer, int] = {layer: 0 for layer in ERROR_LAYER_ORDER}
    for diag in diagnoses:
        layer_counts[diag.layer] += 1
    failed_cases = total_cases - layer_counts["none"]
    layer_rates: dict[ErrorLayer, float] = {
        layer: (layer_counts[layer] / total_cases) if total_cases > 0 else 0.0
        for layer in ERROR_LAYER_ORDER
    }
    by_layer: dict[ErrorLayer, LayerStat] = {
        layer: LayerStat(
            layer=layer,
            count=layer_counts[layer],
            rate=layer_rates[layer],
            failure_share=(
                (layer_counts[layer] / failed_cases)
                if layer != "none" and failed_cases > 0
                else 0.0
            ),
        )
        for layer in ERROR_LAYER_ORDER
    }
    return layer_counts, layer_rates, by_layer


def _build_ordered_slices(
    by_key: dict[str, list[CaseErrorDiagnosis]],
    canonical_order: tuple[str, ...],
) -> dict[str, SliceTaxonomySummary]:
    canonical_set = set(canonical_order)
    ordered = [k for k in canonical_order if k in by_key] + sorted(
        k for k in by_key if k not in canonical_set
    )
    return {key: _build_slice_summary(key, by_key[key]) for key in ordered}


def build_taxonomy_summary(
    records: Sequence[TaxonomyInputRecord],
    *,
    receipts_dir: Path | None = None,
    k: int = 5,
) -> TaxonomySummary:
    """Aggregate 7-layer error diagnoses and domain sub-metrics over dev execution records."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    normalized = [_normalize_taxonomy_record(rec) for rec in records]
    for rec in normalized:
        assert_allowed_taxonomy_case(rec.case)

    diagnoses: list[CaseErrorDiagnosis] = []
    legal_recalls: list[float] = []
    by_family_diags: dict[str, list[CaseErrorDiagnosis]] = defaultdict(list)
    by_tag_diags: dict[str, list[CaseErrorDiagnosis]] = defaultdict(list)
    splits_seen: set[str] = set()

    for rec in normalized:
        splits_seen.add(rec.case.split)
        grade = (
            rec.grade
            if rec.grade is not None
            else grade_case(rec.case, rec.response, rec.trace, rec.evidence)
        )
        diag = classify_case_error(rec.case, rec.response, rec.trace, rec.evidence, grade)
        diagnoses.append(diag)
        by_family_diags[diag.scenario_family].append(diag)
        for tag in diag.difficulty_tags:
            by_tag_diags[tag].append(diag)
        recall = compute_legal_recall_at_k(rec.case, rec.evidence, k=k)
        if recall is not None:
            legal_recalls.append(recall)

    total_cases = len(diagnoses)
    layer_counts, layer_rates, by_layer = _build_layer_stats(diagnoses)
    passed_cases = layer_counts["none"]
    failed_cases = total_cases - passed_cases

    return TaxonomySummary(
        split="+".join(sorted(splits_seen)) if splits_seen else "unknown",
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        task_success_rate=(passed_cases / total_cases) if total_cases > 0 else 0.0,
        recall_k=k,
        layer_counts=layer_counts,
        layer_rates=layer_rates,
        by_layer=by_layer,
        by_family=_build_ordered_slices(by_family_diags, SCENARIO_FAMILY_ORDER),
        by_difficulty_tag=_build_ordered_slices(by_tag_diags, DIFFICULTY_TAG_ORDER),
        legal_recall_cases=len(legal_recalls),
        mean_legal_recall_at_k=(
            math.fsum(legal_recalls) / len(legal_recalls) if legal_recalls else None
        ),
        receipt_field_accuracy=(
            compute_receipt_field_accuracy(normalized, receipts_dir)
            if receipts_dir is not None
            else {}
        ),
        diagnoses=diagnoses,
    )
