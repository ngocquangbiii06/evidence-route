"""Legal domain leaf package for EvidenceRoute."""

from __future__ import annotations

from evidence_route.legal.embedder import (
    OnnxMultilingualE5Embedder,
    PrecomputedQueryEmbedder,
    hash_npy_array,
    hash_string_lines,
    resolve_default_embed_model_dir,
)
from evidence_route.legal.extract import extract_legal_spans
from evidence_route.legal.hybrid import (
    IntraArticleCompanionGraph,
    build_intra_article_companion_graph,
    execute_non_bm25_lookup,
    extract_explicit_citations,
    has_statutory_domain_anchor,
    is_unanchored_out_of_scope_domain,
    pin_intra_article_companions,
    rank_hybrid_rrf,
    rank_vector_only,
)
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
from evidence_route.legal.vector_index import (
    LegalVectorIndex,
    compute_embed_inputs_sha256,
    compute_ev_rag_ids_sha256,
    compute_passage_inputs_sha256,
    save_deterministic_npz,
)

__all__ = [
    "DEFAULT_LEGAL_CHUNKS_PATH", "HttpLegalBackend", "InMemoryLegalBackend",
    "LEGAL_SOURCE_VERSION", "LOCKED_CORPUS", "LegalBackend", "MAX_QUERY_LENGTH", "MAX_TOP_K",
    "MIN_QUERY_LENGTH", "MIN_TOP_K", "build_legal_subqueries", "evaluate_legal_condition_polarity",
    "extract_legal_spans", "is_personal_case_query", "make_legal_evidence_id",
    "normalize_polarity_query",
    "DEFAULT_LEGAL_VECTORS_META_PATH", "DEFAULT_LEGAL_VECTORS_PATH", "DEFAULT_PINNED_E5_MODEL",
    "E5_DIMENSION", "E5_MAX_LENGTH", "E5_MODEL_ID", "EmbedderFingerprint",
    "HybridRetrievalConfig", "LegalRetrievalMode", "LegalVectorError",
    "LegalVectorIntegrityError", "LegalVectorMeta", "LegalVectorUnavailableError",
    "PASSAGE_EMBED_FORMAT_VERSION", "PinnedModelSpec", "QueryEmbedder",
    "QueryVectorFixtureMeta", "VALID_LEGAL_RETRIEVAL_MODES", "format_passage_for_embedding",
    "is_hex_digest", "normalize_query_for_embedding", "resolve_statutory_parent_context",
    "IntraArticleCompanionGraph", "LegalVectorIndex", "OnnxMultilingualE5Embedder",
    "PrecomputedQueryEmbedder", "build_intra_article_companion_graph",
    "compute_embed_inputs_sha256", "compute_ev_rag_ids_sha256", "compute_passage_inputs_sha256",
    "execute_non_bm25_lookup", "extract_explicit_citations", "has_statutory_domain_anchor",
    "hash_npy_array", "hash_string_lines", "is_unanchored_out_of_scope_domain",
    "pin_intra_article_companions", "rank_hybrid_rrf", "rank_vector_only",
    "resolve_default_embed_model_dir", "save_deterministic_npz",
]  # fmt: skip
