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
    LegalVectorIntegrityError,
    OnnxMultilingualE5Embedder,
    PrecomputedQueryEmbedder,
    resolve_default_embed_model_dir,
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


def test_verify_committed_rejects_missing_query_hash_in_fixture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """W1-12: verify_committed detects benchmark query drift without loading local ONNX model."""
    monkeypatch.setenv("EVIDENCE_ROUTE_EMBED_MODEL_DIR", str(tmp_path / "no_model"))
    lines = DEFAULT_RETRIEVAL_FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
    mutated = tmp_path / "mutated_retrieval.jsonl"
    mutated.write_text(
        "\n".join([lines[0].replace("?", " (đã sửa)?"), *lines[1:]]) + "\n", encoding="utf-8"
    )
    with pytest.raises(LegalVectorIntegrityError, match="missing"):
        verify_committed(
            chunks_path=DEFAULT_LEGAL_CHUNKS_PATH,
            npz_path=DEFAULT_LEGAL_VECTORS_PATH,
            meta_path=DEFAULT_LEGAL_VECTORS_META_PATH,
            query_npz_path=DEFAULT_QUERY_VECTORS_PATH,
            query_meta_path=DEFAULT_QUERY_VECTORS_META_PATH,
            retrieval_fixture_path=mutated,
        )


@pytest.mark.skipif(
    not resolve_default_embed_model_dir().is_dir(),
    reason="Local pinned E5 model not present",
)
def test_real_e5_w1_01_to_05_regression_probes() -> None:
    """Verify W1-01..05 probes end-to-end on real pinned E5 vectors in vector and hybrid modes."""
    emb = OnnxMultilingualE5Embedder.from_local_dir()
    b_vec = InMemoryLegalBackend.from_json_file(retrieval_mode="vector", embedder=emb)
    b_hyb = InMemoryLegalBackend.from_json_file(retrieval_mode="hybrid", embedder=emb)

    async def run() -> None:
        for bk in (b_vec, b_hyb):
            assert [p.ref for p in await bk.lookup("Khoản 1 Điều 26 V76", 2)] == [
                "V76:Điều 26 khoản 1", "V76:Điều 26 khoản 3",
            ]  # fmt: skip
            assert [p.ref for p in await bk.lookup("Khoản 5 Điều 8 L91", 2)] == [
                "L91:Điều 8 khoản 5", "L91:Điều 8 khoản 4",
            ]  # fmt: skip
            q_d8_5 = "Luật Bảo vệ dữ liệu cá nhân Điều 8 khoản 5"
            l91_d8_5 = [p.ref for p in await bk.lookup(q_d8_5, 2)]
            assert l91_d8_5[0] == "L91:Điều 8 khoản 5"
            assert l91_d8_5[1] in ("L91:Điều 8 khoản 3", "L91:Điều 8 khoản 4")
            for tk in (2, 3):
                m_refs = {
                    p.ref for p in await bk.lookup("L91 Điều 8 khoản 4 và Điều 9 khoản 2", tk)
                }
                assert {"L91:Điều 8 khoản 4", "L91:Điều 9 khoản 2"}.issubset(m_refs)
            k45 = {p.ref for p in await bk.lookup("Điều 8 k4+k5 L91", 2)}
            assert k45 == {"L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"}
            vat_q = "Hóa đơn có ghi đặc điểm vật lý riêng biệt của một người được coi là gì?"
            assert (await bk.lookup(vat_q, 3))[0].ref == "L91:Điều 31 khoản 2"
            q_bank = "Ngân hàng trả bao nhiêu tiền lãi mỗi tháng khi gửi 100 triệu đồng?"
            assert await bk.lookup(q_bank, 3) == []
            assert (
                await bk.lookup("Điều 8 khoản 1 Thông tư số 40/2021/TT-BTC quy định gì?", 3) == []
            )

    asyncio.run(run())
