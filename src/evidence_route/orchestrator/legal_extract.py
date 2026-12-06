"""Temporary re-export stub for ``evidence_route.legal`` extract/polarity (removed in W2c-2)."""

from __future__ import annotations

from evidence_route.legal.extract import extract_legal_spans
from evidence_route.legal.polarity import (
    evaluate_legal_condition_polarity,
    normalize_polarity_query,
)

__all__ = [
    "evaluate_legal_condition_polarity",
    "extract_legal_spans",
    "normalize_polarity_query",
]
