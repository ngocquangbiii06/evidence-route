"""Legal domain leaf package for EvidenceRoute."""

from __future__ import annotations

from evidence_route.legal.validation import (
    LEGAL_SOURCE_VERSION,
    LOCKED_CORPUS,
    MAX_QUERY_LENGTH,
    MAX_TOP_K,
    MIN_QUERY_LENGTH,
    MIN_TOP_K,
    is_personal_case_query,
    make_legal_evidence_id,
)

__all__ = [
    "LEGAL_SOURCE_VERSION",
    "LOCKED_CORPUS",
    "MAX_QUERY_LENGTH",
    "MAX_TOP_K",
    "MIN_QUERY_LENGTH",
    "MIN_TOP_K",
    "is_personal_case_query",
    "make_legal_evidence_id",
]
