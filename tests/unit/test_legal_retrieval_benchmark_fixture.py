"""CI-safe benchmark and model-free verification gates for v3.5 legal vector snapshots."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from evidence_route.legal import (
    DEFAULT_LEGAL_CHUNKS_PATH,
    DEFAULT_LEGAL_VECTORS_META_PATH,
    DEFAULT_LEGAL_VECTORS_PATH,
    InMemoryLegalBackend,
    LegalRetrievalMode,
    PrecomputedQueryEmbedder,
)
from scripts.build_legal_vectors import (
    DEFAULT_QUERY_VECTORS_META_PATH,
    DEFAULT_QUERY_VECTORS_PATH,
    DEFAULT_RETRIEVAL_FIXTURE_PATH,
    verify_committed,
)
from scripts.v35_retrieval_metrics import (
    LegalRetrievalCase,
    RetrievalCohort,
    RetrievalCohortSummary,
    aggregate_retrieval_metrics,
    load_legal_retrieval_cases,
    score_retrieval_case,
)


def _build_backends(
    embedder: PrecomputedQueryEmbedder,
) -> dict[LegalRetrievalMode, InMemoryLegalBackend]:
    return {
        "bm25": InMemoryLegalBackend.from_json_file(
            DEFAULT_LEGAL_CHUNKS_PATH,
            retrieval_mode="bm25",
        ),
        "vector": InMemoryLegalBackend.from_json_file(
            DEFAULT_LEGAL_CHUNKS_PATH,
            retrieval_mode="vector",
            vector_index_path=DEFAULT_LEGAL_VECTORS_PATH,
            vector_meta_path=DEFAULT_LEGAL_VECTORS_META_PATH,
            embedder=embedder,
        ),
        "hybrid": InMemoryLegalBackend.from_json_file(
            DEFAULT_LEGAL_CHUNKS_PATH,
            retrieval_mode="hybrid",
            vector_index_path=DEFAULT_LEGAL_VECTORS_PATH,
            vector_meta_path=DEFAULT_LEGAL_VECTORS_META_PATH,
            embedder=embedder,
        ),
    }


async def _evaluate_mode(
    backend: InMemoryLegalBackend,
    cases: list[LegalRetrievalCase],
    *,
    top_k: int,
) -> dict[RetrievalCohort, RetrievalCohortSummary]:
    scores = [
        score_retrieval_case(case, await backend.lookup(case.query, top_k=top_k), k=top_k)
        for case in cases
    ]
    return aggregate_retrieval_metrics(scores)


def test_committed_vector_snapshots_verify_without_local_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CI verification must pass with zero access to local ONNX model weights."""
    missing_model_dir = tmp_path / "nonexistent_models_dir"
    monkeypatch.setenv("EVIDENCE_ROUTE_EMBED_MODEL_DIR", str(missing_model_dir))
    verify_committed(
        chunks_path=DEFAULT_LEGAL_CHUNKS_PATH,
        npz_path=DEFAULT_LEGAL_VECTORS_PATH,
        meta_path=DEFAULT_LEGAL_VECTORS_META_PATH,
        query_npz_path=DEFAULT_QUERY_VECTORS_PATH,
        query_meta_path=DEFAULT_QUERY_VECTORS_META_PATH,
    )


def test_clean_room_72_case_legal_retrieval_benchmark(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Evaluate bm25 vs vector vs hybrid on all 72 frozen cases using precomputed query vectors."""
    monkeypatch.setenv("EVIDENCE_ROUTE_EMBED_MODEL_DIR", str(tmp_path / "missing_model"))
    cases = load_legal_retrieval_cases(DEFAULT_RETRIEVAL_FIXTURE_PATH)
    assert len(cases) == 72

    embedder = PrecomputedQueryEmbedder.from_files(
        DEFAULT_QUERY_VECTORS_PATH,
        DEFAULT_QUERY_VECTORS_META_PATH,
    )
    backends = _build_backends(embedder)

    metrics: dict[tuple[LegalRetrievalMode, int], dict[RetrievalCohort, RetrievalCohortSummary]] = {
        (mode, top_k): asyncio.run(_evaluate_mode(backend, cases, top_k=top_k))
        for mode, backend in backends.items()
        for top_k in (3, 5)
    }

    for (_mode, _k), cohort_map in metrics.items():
        for summary in cohort_map.values():
            assert summary.backend_error_count == 0

    bm25_p5 = metrics[("bm25", 5)]["paraphrase"]
    hybrid_p5 = metrics[("hybrid", 5)]["paraphrase"]
    assert bm25_p5.case_count == hybrid_p5.case_count == 40
    assert hybrid_p5.recall_at_k is not None and bm25_p5.recall_at_k is not None
    assert hybrid_p5.mrr_at_k is not None and bm25_p5.mrr_at_k is not None
    assert hybrid_p5.recall_at_k > bm25_p5.recall_at_k
    assert hybrid_p5.mrr_at_k >= bm25_p5.mrr_at_k

    bm25_d5 = metrics[("bm25", 5)]["direct_citation"]
    hybrid_d5 = metrics[("hybrid", 5)]["direct_citation"]
    hybrid_d3 = metrics[("hybrid", 3)]["direct_citation"]
    assert bm25_d5.case_count == hybrid_d5.case_count == hybrid_d3.case_count == 20
    assert hybrid_d5.recall_at_k is not None and bm25_d5.recall_at_k is not None
    assert hybrid_d5.recall_at_k >= bm25_d5.recall_at_k
    assert hybrid_d3.all_clauses_hit_at_k == 1.0

    for mode in ("vector", "hybrid"):
        for top_k in (3, 5):
            oos = metrics[(mode, top_k)]["out_of_scope"]
            assert oos.case_count == 12
            assert oos.false_hit_count == 0
            assert oos.false_hit_rate == 0.0
