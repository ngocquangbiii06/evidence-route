"""Legal domain leaf package for EvidenceRoute."""

from __future__ import annotations

from evidence_route.legal.extract import extract_legal_spans
from evidence_route.legal.polarity import (
    evaluate_legal_condition_polarity,
    normalize_polarity_query,
)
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
from evidence_route.legal.vector_contracts import (
    DEFAULT_LEGAL_VECTORS_META_PATH,
    DEFAULT_LEGAL_VECTORS_PATH,
    DEFAULT_PINNED_E5_MODEL,
    E5_DIMENSION,
    E5_MAX_LENGTH,
    E5_MODEL_ID,
    PASSAGE_EMBED_FORMAT_VERSION,
    VALID_LEGAL_RETRIEVAL_MODES,
    EmbedderFingerprint,
    HybridRetrievalConfig,
    LegalRetrievalMode,
    LegalVectorError,
    LegalVectorIntegrityError,
    LegalVectorMeta,
    LegalVectorUnavailableError,
    PinnedModelSpec,
    QueryEmbedder,
    QueryVectorFixtureMeta,
    format_passage_for_embedding,
    is_hex_digest,
    normalize_query_for_embedding,
    resolve_statutory_parent_context,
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
    "evaluate_legal_condition_polarity",
    "extract_legal_spans",
    "is_personal_case_query",
    "make_legal_evidence_id",
    "normalize_polarity_query",
    "DEFAULT_LEGAL_VECTORS_META_PATH", "DEFAULT_LEGAL_VECTORS_PATH", "DEFAULT_PINNED_E5_MODEL",
    "E5_DIMENSION", "E5_MAX_LENGTH", "E5_MODEL_ID", "EmbedderFingerprint",
    "HybridRetrievalConfig", "LegalRetrievalMode", "LegalVectorError",
    "LegalVectorIntegrityError", "LegalVectorMeta", "LegalVectorUnavailableError",
    "PASSAGE_EMBED_FORMAT_VERSION", "PinnedModelSpec", "QueryEmbedder",
    "QueryVectorFixtureMeta", "VALID_LEGAL_RETRIEVAL_MODES", "format_passage_for_embedding",
    "is_hex_digest", "normalize_query_for_embedding", "resolve_statutory_parent_context",
]  # fmt: skip
