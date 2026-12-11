"""Unit tests for v3.5 hybrid RRF, OOS domain gate, directed companions, and lazy backend."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from evidence_route import legal
from evidence_route.contracts import LegalPassage
from evidence_route.legal import hybrid as hy

_F4, _FP = np.dtype("<f4"), legal.DEFAULT_PINNED_E5_MODEL.fingerprint


class _StubEmbedder:
    fingerprint = _FP

    def encode_passages(self, passages: Sequence[str]) -> NDArray[np.float32]:
        return np.repeat(np.eye(1, _FP.dimension, dtype=_F4), len(passages), axis=0)

    def encode_queries(self, queries: Sequence[str]) -> NDArray[np.float32]:
        return np.repeat(np.eye(1, _FP.dimension, dtype=_F4), len(queries), axis=0)


def test_hand_computed_hybrid_rrf_vector_conflicts_and_tiebreak() -> None:
    b = legal.InMemoryLegalBackend([
        LegalPassage(doc_id=doc, ref=f"{doc}:Điều {d} khoản {k}", dieu=d, khoan=k, quote=q)
        for doc, d, k, q in (
            ("L91", "20", "1", "Đánh giá tác động chuyển dữ liệu cá nhân xuyên biên giới."),
            ("L91", "20", "2", "Hồ sơ đánh giá tác động chuyển dữ liệu cá nhân."),
            ("L91", "21", "1", "Cơ quan quản lý kiểm tra hồ sơ theo Điều 20 Luật này."),
            ("L91", "21", "2", "Báo cáo định kỳ hoạt động bảo vệ dữ liệu."),
            ("V76", "20", "1", "Thông tin mở ví điện tử của khách hàng cá nhân."),
        )
    ])  # fmt: skip
    qf = b._build_query_features("L91 Điều 20 khoản 1 chuyển dữ liệu")
    assert qf is not None
    cfg = legal.HybridRetrievalConfig(candidate_pool_size=2)
    cos, bm = np.array([0.86, 0.88, 0.93, 0.88, 0.90], dtype=_F4), [0.90, 0.45, 0.00, 0.45, 0.10]
    ph, ah = legal.rank_hybrid_rrf(b._indexed, qf, cos, bm, cfg)
    assert [i for _, i in ph] == [1, 0, 2] and ah[3] < 0.35
    assert ah[1] == pytest.approx(0.70 * (61.0 / 62.0) + 0.1164, abs=1e-5)
    assert ah[0] == pytest.approx(0.70 * 0.5 + 0.1608 + 0.08, abs=1e-5)
    assert ah[2] == pytest.approx(0.70 * 0.5 + 0.0864, abs=1e-5)
    pv, av = legal.rank_vector_only(b._indexed, qf, cos, bm, cfg)
    assert [i for _, i in pv] == [2, 0, 1, 3] and av[4] < 0.35
    assert av[2] == pytest.approx(0.35 + 0.65 * ((0.93 - 0.805) / 0.195), abs=1e-5)
    assert av[1] == pytest.approx(0.35 + 0.65 * ((0.88 - 0.805) / 0.195), abs=1e-5)
    assert av[0] == pytest.approx(0.35 + 0.65 * ((0.86 - 0.805) / 0.195) + 0.08, abs=1e-5)
    qf_art = b._build_query_features("L91 Điều 20 chuyển dữ liệu")
    assert qf_art is not None
    _, av_art = legal.rank_vector_only(b._indexed, qf_art, cos, bm, cfg)
    assert av_art[1] == pytest.approx(0.35 + 0.65 * ((0.88 - 0.805) / 0.195) + 0.04, abs=1e-5)


def test_directed_companion_pinning_on_real_l91_d8_and_v76_d26() -> None:
    full = legal.InMemoryLegalBackend.from_json_file()
    es, g = full._indexed, legal.build_intra_article_companion_graph(full._indexed)
    by = {e.passage.ref: i for i, e in enumerate(es)}
    k2, k3, k4, k5, k6, k7 = (by[f"L91:Điều 8 khoản {n}"] for n in range(2, 8))
    v1, v2, v3 = (by[f"V76:Điều 26 khoản {n}"] for n in (1, 2, 3))
    pin, sc = legal.pin_intra_article_companions, [0.0] * len(es)
    sc[k4], sc[k6], sc[k2], sc[k5], sc[k3] = 0.95, 0.92, 0.90, 0.40, 0.38
    p_k4 = [(sc[i], i) for i in (k4, k6, k2, k5)]
    for tk in (2, 3):
        assert [p.ref for p in pin(p_k4, sc, es, g, top_k=tk)][:2] == [
            "L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5",
        ]  # fmt: skip
    sc[k5], sc[k4], sc[k3], sc[k7], sc[k2] = 0.96, 0.55, 0.45, 0.80, 0.20
    r5 = [p.ref for p in pin([(sc[i], i) for i in (k5, k6, k2, k4, k3)], sc, es, g, top_k=2)]
    assert r5 == ["L91:Điều 8 khoản 5", "L91:Điều 8 khoản 4"]
    assert [p.ref for p in pin([(0.80, k7)], sc, es, g, top_k=2)] == ["L91:Điều 8 khoản 7"]
    sc[v1], sc[v2], sc[v3] = 0.95, 0.91, 0.42
    for prim, exp in (
        ([(0.95, v1), (0.91, v2)], ["V76:Điều 26 khoản 1", "V76:Điều 26 khoản 3"]),
        ([(0.95, v3), (0.91, v2)], ["V76:Điều 26 khoản 3", "V76:Điều 26 khoản 1"]),
    ):
        for tk in (2, 3):
            assert [p.ref for p in pin(prim, sc, es, g, top_k=tk)][:2] == exp


def test_oos_gate_diacritics_parent_context_and_lazy_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for oos in (
        "Lãi suất tiền gửi tiết kiệm cá nhân", "Hóa đơn điện tử thuế GTGT đầu vào 20 triệu",
        "Lãi suất kỳ hạn 12 tháng của ngân hàng thương mại", "Thuế suất TNDN doanh nghiệp",
        "Ký quỹ chứng khoán margin", "Tuổi nghỉ hưu và môi giới bất động sản",
    ):  # fmt: skip
        assert legal.is_unanchored_out_of_scope_domain(oos) is True
    for ok_q in (
        "Dịch vụ quảng cáo có được thuê lại tổ chức khác không?",
        "Thuộc tính vật lý đặc điểm sinh học cá biệt ổn định của một người",
        "Trả lãi trên số dư ví điện tử tại ngân hàng",
        "Theo V76, ví điện tử có được trả lãi suất tiền gửi ngân hàng không?",
    ):  # fmt: skip
        assert legal.is_unanchored_out_of_scope_domain(ok_q) is False

    cls, stub = legal.InMemoryLegalBackend, _StubEmbedder()
    full = cls.from_json_file()
    by_r = {e.passage.ref: e.passage for e in full._indexed}
    sub = [by_r[r] for r in ("L91:Điều 28 khoản 6", "L91:Điều 31 khoản 2", "V76:Điều 25 khoản 5")]
    assert len(sub) == 3 and all(p.parent_context == "" for p in sub)
    b_hyb = cls(sub, retrieval_mode="hybrid", embedder=stub)
    b_vec, b_bm = cls(sub, retrieval_mode="vector", embedder=stub), cls(sub, retrieval_mode="bm25")

    async def run() -> None:
        assert await b_hyb.lookup("Lãi suất tiền gửi tiết kiệm cá nhân", 3) == []
        assert await b_vec.lookup("Hóa đơn điện tử thuế GTGT", 3) == []
        for q, want in (
            ("quảng cáo có được thuê lại tổ chức khác", "L91:Điều 28 khoản 6"),
            ("thuộc tính vật lý đặc điểm sinh học", "L91:Điều 31 khoản 2"),
            ("trả lãi trên số dư ví điện tử tại ngân hàng", "V76:Điều 25 khoản 5"),
        ):
            hits = await b_hyb.lookup(q, 3)
            assert any(p.ref == want for p in hits) and all(p.parent_context for p in hits)
        vh = await b_vec.lookup("trả lãi trên số dư ví điện tử tại ngân hàng", 2)
        bh = await b_bm.lookup("trả lãi trên số dư ví điện tử", 2)
        assert vh and all(p.parent_context for p in vh) and bh and bh[0].parent_context == ""
        assert all(p.parent_context == "" for p in sub)

    asyncio.run(run())
    assert full.cache_descriptor == "bm25:default" and b_hyb.retrieval_mode == "hybrid"
    assert b_hyb.cache_descriptor != b_vec.cache_descriptor != b_bm.cache_descriptor
    missing = cls(sub, retrieval_mode="hybrid", embedder=stub, vector_index_path=tmp_path / "x.npz")
    monkeypatch.setenv("EVIDENCE_ROUTE_EMBED_MODEL_DIR", str(tmp_path / "no_model"))
    no_mod = cls(sub, retrieval_mode="vector")
    assert missing.cache_descriptor[:7] == "hybrid:" and no_mod.cache_descriptor[:7] == "vector:"
    for bad_b in (missing, no_mod):
        with pytest.raises(legal.LegalVectorUnavailableError):
            asyncio.run(bad_b.lookup("hạn mức ví điện tử", 2))
    bad_idx = legal.LegalVectorIndex.build_from_passages(sub[:2], embedder=stub)
    b_mis = cls(sub, retrieval_mode="hybrid", vector_index=bad_idx, embedder=stub)
    with pytest.raises(legal.LegalVectorIntegrityError):
        asyncio.run(b_mis.lookup("hạn mức ví", 2))
    with pytest.raises(ValueError, match="retrieval_mode"):
        cls(sub, retrieval_mode="bad")  # type: ignore[arg-type]


def test_multi_clause_extraction_and_statute_title_inference() -> None:
    """Verify multi-clause extraction, statute-title doc inference, and multi-clause pinning."""
    for text, exp in (
        ("Theo Điều 38 khoản 1 và khoản 2 của Luật Bảo vệ dữ liệu cá nhân", frozenset({"1", "2"})),
        ("Theo Điều 8 khoản 4, khoản 5 Luật này", frozenset({"4", "5"})),
        ("Điều 8 khoản 4 và 5", frozenset({"4", "5"})),
        ("các khoản 1, 2, và 3 Điều 8", frozenset({"1", "2", "3"})),
        ("khoản 1 hoặc 2, Điều 9", frozenset({"1", "2"})),
        ("Điều 26 khoản 1, 100 triệu đồng", frozenset({"1"})),
        ("chuyển khoản 50 triệu đồng và tài khoản và 2 ví", frozenset()),
        ("khoản 1, 91/2025/QH15", frozenset({"1"})),
    ):
        assert hy.extract_mentioned_clauses(text) == exp

    passages = [
        LegalPassage(doc_id=doc, ref=f"{doc}:Điều 12 khoản {k}", dieu="12", khoan=k, quote=q)
        for doc, k, q in (
            ("L91", "1", "Quy định xử lý hồ sơ theo luật dữ liệu cá nhân."),
            ("L91", "2", "Thời hạn lưu trữ hồ sơ dữ liệu cá nhân."),
            ("L91", "3", "Trách nhiệm kiểm tra nội bộ về dữ liệu cá nhân."),
            ("L91", "4", "Chính phủ quy định chi tiết khoản 1 và khoản 2 Điều này."),
            ("V76", "1", "Quy định xử lý hồ sơ thanh toán theo Thông tư 40."),
            ("V76", "2", "Thời hạn lưu trữ chứng từ giao dịch thanh toán."),
            ("V76", "4", "Ngân hàng Nhà nước hướng dẫn khoản 1 và khoản 2 Điều này."),
        )
    ]
    b = legal.InMemoryLegalBackend(passages)
    g = legal.build_intra_article_companion_graph(b._indexed)
    cfg = legal.HybridRetrievalConfig()
    cos = np.array([0.88, 0.85, 0.87, 0.89, 0.91, 0.86, 0.90], dtype=_F4)
    bm = [0.70, 0.45, 0.50, 0.55, 0.65, 0.45, 0.55]

    q_l91 = "Theo Điều 12 khoản 1 và khoản 2 của Luật Bảo vệ dữ liệu cá nhân"
    qf_l91 = b._build_query_features(q_l91)
    assert qf_l91 is not None and not qf_l91.q_mentioned_docs
    ph_l91, ah_l91 = legal.rank_hybrid_rrf(b._indexed, qf_l91, cos, bm, cfg)
    pv_l91, av_l91 = legal.rank_vector_only(b._indexed, qf_l91, cos, bm, cfg)
    assert av_l91[0] > av_l91[4] and av_l91[1] > av_l91[2] and av_l91[0] > av_l91[3]
    cl_l91 = hy.extract_mentioned_clauses(qf_l91.q_norm)
    for prim, all_s in ((ph_l91, ah_l91), (pv_l91, av_l91)):
        for tk in (2, 3):
            refs = [
                p.ref
                for p in legal.pin_intra_article_companions(
                    prim, all_s, b._indexed, g, top_k=tk, mentioned_clauses=cl_l91
                )
            ]
            assert refs[:2] == ["L91:Điều 12 khoản 1", "L91:Điều 12 khoản 2"]

    q_v76 = "Theo Điều 12 khoản 1 và 2 của Thông tư 40"
    qf_v76 = b._build_query_features(q_v76)
    assert qf_v76 is not None and not qf_v76.q_mentioned_docs
    ph_v76, ah_v76 = legal.rank_hybrid_rrf(b._indexed, qf_v76, cos, bm, cfg)
    _, av_v76 = legal.rank_vector_only(b._indexed, qf_v76, cos, bm, cfg)
    assert av_v76[4] > av_v76[0] and av_v76[5] > av_v76[1]
    cl_v76 = hy.extract_mentioned_clauses(qf_v76.q_norm)
    for tk in (2, 3):
        refs = [
            p.ref
            for p in legal.pin_intra_article_companions(
                ph_v76, ah_v76, b._indexed, g, top_k=tk, mentioned_clauses=cl_v76
            )
        ]
        assert refs[:2] == ["V76:Điều 12 khoản 1", "V76:Điều 12 khoản 2"]

    q_nodoc = "Điều 12 khoản 1 và 2 quy định gì?"
    qf_nd = b._build_query_features(q_nodoc)
    assert qf_nd is not None and not qf_nd.q_mentioned_docs
    _, av_nd = legal.rank_vector_only(b._indexed, qf_nd, cos, bm, cfg)
    assert av_nd[0] == pytest.approx(0.35 + 0.65 * ((0.88 - 0.805) / 0.195) + 0.06, abs=1e-5)
    assert av_nd[2] == pytest.approx(0.35 + 0.65 * ((0.87 - 0.805) / 0.195), abs=1e-5)

    q_nodoc_art = "Điều 12 quy định gì?"
    qf_nda = b._build_query_features(q_nodoc_art)
    assert qf_nda is not None
    _, av_nda = legal.rank_vector_only(b._indexed, qf_nda, cos, bm, cfg)
    assert av_nda[2] == pytest.approx(0.35 + 0.65 * ((0.87 - 0.805) / 0.195) + 0.02, abs=1e-5)


def test_guarded_reverse_pinning_vs_unmentioned_clause_reverse_pinning() -> None:
    """Explicit single-clause queries avoid unrequested reverse pin; unmentioned clauses keep it."""
    full = legal.InMemoryLegalBackend.from_json_file()
    es, g = full._indexed, legal.build_intra_article_companion_graph(full._indexed)
    by = {e.passage.ref: i for i, e in enumerate(es)}
    k38_1, k38_2, k38_3, k38_4 = (by[f"L91:Điều 38 khoản {n}"] for n in (1, 2, 3, 4))
    sc = [0.0] * len(es)
    sc[k38_1], sc[k38_2], sc[k38_3], sc[k38_4] = 0.94, 0.82, 0.80, 0.78
    prim = [(sc[i], i) for i in (k38_1, k38_2, k38_3, k38_4)]

    # Single explicit clause without forward target: reverse referrer k4 must NOT evict rank 2.
    single_refs = [
        p.ref
        for p in legal.pin_intra_article_companions(
            prim, sc, es, g, top_k=2, mentioned_clauses=frozenset({"1"})
        )
    ]
    assert single_refs == ["L91:Điều 38 khoản 1", "L91:Điều 38 khoản 2"]

    # Multi-clause explicit mention: requested k2 pinned before higher-ranked unrequested k3/k4.
    sc_rev = list(sc)
    sc_rev[k38_3], sc_rev[k38_4], sc_rev[k38_2] = 0.90, 0.88, 0.45
    prim_rev = [(sc_rev[i], i) for i in (k38_1, k38_3, k38_4)]
    for tk in (2, 3):
        multi_refs = [
            p.ref
            for p in legal.pin_intra_article_companions(
                prim_rev, sc_rev, es, g, top_k=tk, mentioned_clauses=frozenset({"1", "2"})
            )
        ]
        assert multi_refs[:2] == ["L91:Điều 38 khoản 1", "L91:Điều 38 khoản 2"]

    # Unmentioned-clause queries keep specific_reverse pinning (L91 D8 k5->k4, V76 D26 k1->k3).
    k8_4, k8_5, k8_6 = (by[f"L91:Điều 8 khoản {n}"] for n in (4, 5, 6))
    v26_1, v26_2, v26_3 = (by[f"V76:Điều 26 khoản {n}"] for n in (1, 2, 3))
    sc_u = [0.0] * len(es)
    sc_u[k8_5], sc_u[k8_6], sc_u[k8_4] = 0.95, 0.90, 0.50
    sc_u[v26_1], sc_u[v26_2], sc_u[v26_3] = 0.95, 0.90, 0.45
    assert [
        p.ref
        for p in legal.pin_intra_article_companions(
            [(0.95, k8_5), (0.90, k8_6)], sc_u, es, g, top_k=2, mentioned_clauses=frozenset()
        )
    ] == ["L91:Điều 8 khoản 5", "L91:Điều 8 khoản 4"]
    assert [
        p.ref
        for p in legal.pin_intra_article_companions(
            [(0.95, v26_1), (0.90, v26_2)], sc_u, es, g, top_k=2, mentioned_clauses=frozenset()
        )
    ] == ["V76:Điều 26 khoản 1", "V76:Điều 26 khoản 3"]
    # Explicit single clause WITH forward target (L91 D8 k4 -> k5) still pins forward target.
    assert [
        p.ref
        for p in legal.pin_intra_article_companions(
            [(0.95, k8_4), (0.90, k8_6)], sc_u, es, g, top_k=2, mentioned_clauses=frozenset({"4"})
        )
    ] == ["L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"]
