"""7-layer error taxonomy classifier and dev domain sub-metrics for EvidenceRoute."""

from __future__ import annotations

from eval.taxonomy.classify import classify_case_error
from eval.taxonomy.cli import main
from eval.taxonomy.legal import compute_legal_recall_at_k, normalize_article_ref
from eval.taxonomy.loader import load_taxonomy_records
from eval.taxonomy.models import (
    ALLOWED_TAXONOMY_SPLITS,
    DEFAULT_RECEIPTS_DIR,
    ERROR_LAYER_ORDER,
    FAILURE_LAYER_ORDER,
    SEALED_SPLITS,
    CaseErrorDiagnosis,
    LayerStat,
    ReceiptFieldAccuracy,
    SliceTaxonomySummary,
    TaxonomyCaseRecord,
    TaxonomySummary,
    assert_allowed_taxonomy_case,
    assert_allowed_taxonomy_path,
    is_sealed_taxonomy_path,
)
from eval.taxonomy.receipt_acc import compute_receipt_field_accuracy
from eval.taxonomy.render import render_taxonomy_json, render_taxonomy_markdown
from eval.taxonomy.summary import build_taxonomy_summary

__all__ = [
    "ALLOWED_TAXONOMY_SPLITS",
    "CaseErrorDiagnosis",
    "DEFAULT_RECEIPTS_DIR",
    "ERROR_LAYER_ORDER",
    "FAILURE_LAYER_ORDER",
    "LayerStat",
    "ReceiptFieldAccuracy",
    "SEALED_SPLITS",
    "SliceTaxonomySummary",
    "TaxonomyCaseRecord",
    "TaxonomySummary",
    "assert_allowed_taxonomy_case",
    "assert_allowed_taxonomy_path",
    "build_taxonomy_summary",
    "classify_case_error",
    "compute_legal_recall_at_k",
    "compute_receipt_field_accuracy",
    "is_sealed_taxonomy_path",
    "load_taxonomy_records",
    "main",
    "normalize_article_ref",
    "render_taxonomy_json",
    "render_taxonomy_markdown",
]
