"""Legal domain leaf package for EvidenceRoute."""

from __future__ import annotations

from evidence_route.legal.query import build_legal_subqueries
from evidence_route.legal.retrieval import (
    DEFAULT_LEGAL_CHUNKS_PATH,
    HttpLegalBackend,
    InMemoryLegalBackend,
    LegalBackend,
)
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
    "DEFAULT_LEGAL_CHUNKS_PATH",
    "HttpLegalBackend",
    "InMemoryLegalBackend",
    "LEGAL_SOURCE_VERSION",
    "LOCKED_CORPUS",
    "LegalBackend",
    "MAX_QUERY_LENGTH",
    "MAX_TOP_K",
    "MIN_QUERY_LENGTH",
    "MIN_TOP_K",
    "build_legal_subqueries",
    "is_personal_case_query",
    "make_legal_evidence_id",
]
