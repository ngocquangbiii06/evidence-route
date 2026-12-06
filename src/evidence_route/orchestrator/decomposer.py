"""Temporary re-export stub for ``evidence_route.planning`` (removed in W2c-2)."""

from evidence_route.planning import (
    BIDimension,
    Decomposer,
    DecompositionResult,
    ExtractedPremises,
    PaymentMethod,
    extract_premises,
)
from evidence_route.planning import periods as _periods

_detect_breakdown_dimension = _periods._detect_breakdown_dimension
_extract_periods = _periods._extract_periods
_select_comparison_periods = _periods._select_comparison_periods

__all__ = [
    "BIDimension",
    "Decomposer",
    "DecompositionResult",
    "ExtractedPremises",
    "PaymentMethod",
    "extract_premises",
]
