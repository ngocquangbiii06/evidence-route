"""Unit tests for v3.5 hybrid RRF, OOS domain gate, directed companions, and lazy backend."""

from __future__ import annotations

import asyncio
import json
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


def _pin_refs(
    prim: list[tuple[float, int]], sc: list[float], es: Sequence[legal.scoring._IndexedPassage],
    g: legal.IntraArticleCompanionGraph, top_k: int,
    pairs: frozenset[tuple[str, str]] = frozenset(), docs: frozenset[str] = frozenset(),
) -> list[str]:  # fmt: skip
    return [
        p.ref for p in legal.pin_intra_article_companions(
            prim, sc, es, g, top_k=top_k, explicit_pairs=pairs, effective_docs=docs,
        )
    ]  # fmt: skip


def _multi_article_fixture() -> tuple[
    legal.InMemoryLegalBackend,
    legal.IntraArticleCompanionGraph,
    NDArray[np.float32],
    list[float],
]:
    passages = [
        LegalPassage(doc_id=doc, ref=f"{doc}:Điều {d} khoản {k}", dieu=d, khoan=k, quote=q)
        for doc, d, k, q in (
            ("L91", "12", "1", "Quy định xử lý hồ sơ theo luật dữ liệu cá nhân."),
            ("L91", "12", "2", "Thời hạn lưu trữ hồ sơ dữ liệu cá nhân."),
            ("L91", "12", "3", "Trách nhiệm kiểm tra nội bộ về dữ liệu cá nhân."),
            ("L91", "12", "4", "Chính phủ quy định chi tiết khoản 1 và khoản 2 Điều này."),
            ("V76", "12", "1", "Quy định xử lý hồ sơ thanh toán theo Thông tư 40."),
            ("V76", "12", "2", "Thời hạn lưu trữ chứng từ giao dịch thanh toán."),
            ("V76", "12", "4", "Ngân hàng Nhà nước hướng dẫn khoản 1 và khoản 2 Điều này."),
            ("L91", "9", "2", "Đồng ý của chủ thể dữ liệu cá nhân bằng phương thức rõ ràng."),
            ("L91", "9", "1", "Nguyên tắc đồng ý khi xử lý dữ liệu cá nhân."),
        )
    ]
    b = legal.InMemoryLegalBackend(passages)
    g = legal.build_intra_article_companion_graph(b._indexed)
    cos = np.array([0.88, 0.85, 0.87, 0.89, 0.91, 0.86, 0.90, 0.86, 0.88], dtype=_F4)
    bm = [0.70, 0.45, 0.50, 0.55, 0.65, 0.45, 0.55, 0.50, 0.55]
    return b, g, cos, bm


def test_explicit_citation_extraction_and_multi_article_scoring() -> None:
    """Verify W1-01 article-scoped citations and multi-article scoring without cross-bleed."""
    q38 = "Theo Điều 38 khoản 1 và khoản 2 của Luật Bảo vệ dữ liệu cá nhân"
    for text, exp_pairs, exp_arts in (
        (q38, {("38", "1"), ("38", "2")}, {"38"}),
        ("Theo Điều 8 khoản 4, khoản 5 Luật này", {("8", "4"), ("8", "5")}, {"8"}),
        ("Điều 8 khoản 4 và 5", {("8", "4"), ("8", "5")}, {"8"}),
        ("L91 Điều 8 khoản 4 và Điều 9 khoản 2", {("8", "4"), ("9", "2")}, {"8", "9"}),
        ("Khoản 1 Điều 26 V76", {("26", "1")}, {"26"}),
        ("Khoản 4 và khoản 5 Điều 8", {("8", "4"), ("8", "5")}, {"8"}),
        ("các khoản 1, 2, và 3 Điều 8", {("8", "1"), ("8", "2"), ("8", "3")}, {"8"}),
        ("khoản 1 hoặc 2, Điều 9", {("9", "1"), ("9", "2")}, {"9"}),
        ("Điều 8 k4+k5 L91", {("8", "4"), ("8", "5")}, {"8"}),
        ("Điều 8 k4, k5", {("8", "4"), ("8", "5")}, {"8"}),
        ("Điều 26 khoản 1, 100 triệu đồng", {("26", "1")}, {"26"}),
        ("chuyển khoản 50 triệu đồng và tài khoản và 2 ví", set(), set()),
        ("khoản 1, 91/2025/QH15", set(), set()),
        ("Điều 8 k4, 5 và khoản 1, 2 của Điều 9", {("8", "4"), ("9", "1"), ("9", "2")}, {"8", "9"}),
        ("Khoản 1, 2 Điều 9 và Điều 8 khoản 4", {("9", "1"), ("9", "2"), ("8", "4")}, {"8", "9"}),
        ("Điều 8 khoản 4 và tài khoản 2", {("8", "4")}, {"8"}),
    ):  # fmt: skip
        assert hy.extract_explicit_citations(text) == (frozenset(exp_pairs), frozenset(exp_arts))
    assert hy.extract_explicit_citations("Điều 8 khoản 4, 5 và khoản 1, 2 Điều 9") == (
        frozenset({("8", "4"), ("8", "5"), ("9", "1"), ("9", "2")}), frozenset({"8", "9"}),
    )  # fmt: skip

    b, g, cos, bm = _multi_article_fixture()
    cfg = legal.HybridRetrievalConfig()
    q_ma = "L91 Điều 12 khoản 1 và Điều 9 khoản 2"
    qf_ma = b._build_query_features(q_ma)
    assert qf_ma is not None
    pv_ma, av_ma = legal.rank_vector_only(b._indexed, qf_ma, cos, bm, cfg)
    assert av_ma[0] > av_ma[1] and av_ma[7] > av_ma[8]
    assert av_ma[1] == pytest.approx(0.35 + 0.65 * ((0.85 - 0.805) / 0.195), abs=1e-5)
    assert av_ma[8] == pytest.approx(0.35 + 0.65 * ((0.88 - 0.805) / 0.195), abs=1e-5)
    assert av_ma[7] == pytest.approx(0.35 + 0.65 * ((0.86 - 0.805) / 0.195) + 0.08, abs=1e-5)
    p_ma, _ = hy.extract_explicit_citations(qf_ma.q_norm)
    ma_refs = _pin_refs(pv_ma, av_ma, b._indexed, g, 2, p_ma, frozenset({"l91"}))
    assert set(ma_refs) == {"L91:Điều 12 khoản 1", "L91:Điều 9 khoản 2"}


def test_statute_title_inference_and_nodoc_citation_bonuses() -> None:
    """Verify statute-title doc inference, multi-clause pinning, and no-doc citation bonuses."""
    b, g, cos, bm = _multi_article_fixture()
    cfg = legal.HybridRetrievalConfig()

    q_l91 = "Theo Điều 12 khoản 1 và khoản 2 của Luật Bảo vệ dữ liệu cá nhân"
    qf_l91 = b._build_query_features(q_l91)
    assert qf_l91 is not None and not qf_l91.q_mentioned_docs
    ph_l91, ah_l91 = legal.rank_hybrid_rrf(b._indexed, qf_l91, cos, bm, cfg)
    pv_l91, av_l91 = legal.rank_vector_only(b._indexed, qf_l91, cos, bm, cfg)
    assert av_l91[0] > av_l91[4] and av_l91[1] > av_l91[2] and av_l91[0] > av_l91[3]
    p_l91, _ = hy.extract_explicit_citations(qf_l91.q_norm)
    for prim, all_s in ((ph_l91, ah_l91), (pv_l91, av_l91)):
        for tk in (2, 3):
            refs = _pin_refs(prim, all_s, b._indexed, g, tk, p_l91, frozenset({"l91"}))
            assert refs[:2] == ["L91:Điều 12 khoản 1", "L91:Điều 12 khoản 2"]

    q_v76 = "Theo Điều 12 khoản 1 và 2 của Thông tư 40"
    qf_v76 = b._build_query_features(q_v76)
    assert qf_v76 is not None and not qf_v76.q_mentioned_docs
    ph_v76, ah_v76 = legal.rank_hybrid_rrf(b._indexed, qf_v76, cos, bm, cfg)
    _, av_v76 = legal.rank_vector_only(b._indexed, qf_v76, cos, bm, cfg)
    assert av_v76[4] > av_v76[0] and av_v76[5] > av_v76[1]
    p_v76, _ = hy.extract_explicit_citations(qf_v76.q_norm)
    for tk in (2, 3):
        refs = _pin_refs(ph_v76, ah_v76, b._indexed, g, tk, p_v76, frozenset({"v76"}))
        assert refs[:2] == ["V76:Điều 12 khoản 1", "V76:Điều 12 khoản 2"]

    qf_nd = b._build_query_features("Điều 12 khoản 1 và 2 quy định gì?")
    assert qf_nd is not None and not qf_nd.q_mentioned_docs
    _, av_nd = legal.rank_vector_only(b._indexed, qf_nd, cos, bm, cfg)
    assert av_nd[0] == pytest.approx(0.35 + 0.65 * ((0.88 - 0.805) / 0.195) + 0.06, abs=1e-5)
    assert av_nd[2] == pytest.approx(0.35 + 0.65 * ((0.87 - 0.805) / 0.195), abs=1e-5)
    qf_nda = b._build_query_features("Điều 12 quy định gì?")
    assert qf_nda is not None
    _, av_nda = legal.rank_vector_only(b._indexed, qf_nda, cos, bm, cfg)
    assert av_nda[2] == pytest.approx(0.35 + 0.65 * ((0.87 - 0.805) / 0.195) + 0.02, abs=1e-5)


def test_directed_single_clause_vs_multi_clause_companion_pinning() -> None:
    """W1-02: single-clause queries run full directed pinning; multi-clause pins explicit pairs."""
    full = legal.InMemoryLegalBackend.from_json_file()
    es, g = full._indexed, legal.build_intra_article_companion_graph(full._indexed)
    by = {e.passage.ref: i for i, e in enumerate(es)}
    k38_1, k38_2, k38_3, k38_4 = (by[f"L91:Điều 38 khoản {n}"] for n in (1, 2, 3, 4))
    sc = [0.0] * len(es)
    sc[k38_1], sc[k38_2], sc[k38_3], sc[k38_4] = 0.94, 0.82, 0.80, 0.78
    prim = [(sc[i], i) for i in (k38_1, k38_2, k38_3, k38_4)]

    # Single explicit clause with no companions keeps natural rank 2.
    assert _pin_refs(prim, sc, es, g, 2, frozenset({("38", "1")})) == [
        "L91:Điều 38 khoản 1", "L91:Điều 38 khoản 2",
    ]  # fmt: skip

    # Multi-clause explicit mention: requested k2 pinned before higher-ranked unrequested k3/k4.
    sc_rev = list(sc)
    sc_rev[k38_3], sc_rev[k38_4], sc_rev[k38_2] = 0.90, 0.88, 0.45
    prim_rev = [(sc_rev[i], i) for i in (k38_1, k38_3, k38_4)]
    for tk in (2, 3):
        assert _pin_refs(prim_rev, sc_rev, es, g, tk, frozenset({("38", "1"), ("38", "2")}))[
            :2
        ] == ["L91:Điều 38 khoản 1", "L91:Điều 38 khoản 2"]

    # Single- and zero-clause queries both pin specific_reverse (L91 D8 k5->k4, V76 D26 k1->k3).
    k8_4, k8_5, k8_6 = (by[f"L91:Điều 8 khoản {n}"] for n in (4, 5, 6))
    v26_1, v26_2, v26_3 = (by[f"V76:Điều 26 khoản {n}"] for n in (1, 2, 3))
    sc_u = [0.0] * len(es)
    sc_u[k8_5], sc_u[k8_6], sc_u[k8_4] = 0.95, 0.90, 0.50
    sc_u[v26_1], sc_u[v26_2], sc_u[v26_3] = 0.95, 0.90, 0.45
    for pairs_k5 in (frozenset(), frozenset({("8", "5")})):
        assert _pin_refs([(0.95, k8_5), (0.90, k8_6)], sc_u, es, g, 2, pairs_k5) == [
            "L91:Điều 8 khoản 5", "L91:Điều 8 khoản 4",
        ]  # fmt: skip
    for pairs_v1 in (frozenset(), frozenset({("26", "1")})):
        assert _pin_refs([(0.95, v26_1), (0.90, v26_2)], sc_u, es, g, 2, pairs_v1) == [
            "V76:Điều 26 khoản 1", "V76:Điều 26 khoản 3",
        ]  # fmt: skip
    assert _pin_refs([(0.95, k8_4), (0.90, k8_6)], sc_u, es, g, 2, frozenset({("8", "4")})) == [
        "L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5",
    ]  # fmt: skip


def test_w1_03_to_05_vat_bank_interest_and_external_circular() -> None:
    """Verify W1-03..05: accented vật vs VAT, bank-deposit OOS & anchor gate, and TT-BTC."""
    assert not legal.is_unanchored_out_of_scope_domain(
        "Hóa đơn có ghi đặc điểm vật lý riêng biệt của một người được coi là gì?"
    )
    assert legal.is_unanchored_out_of_scope_domain("Hóa đơn VAT có được khấu trừ không?")
    assert not legal.is_unanchored_out_of_scope_domain("Hóa đơn có ký hiệu VAT nằm tách riêng")

    assert legal.is_unanchored_out_of_scope_domain(
        "Ngân hàng trả bao nhiêu tiền lãi mỗi tháng khi gửi 100 triệu đồng?"
    )
    assert legal.has_statutory_domain_anchor(("vi", "dien", "tu"))
    assert not legal.has_statutory_domain_anchor(("ngan", "hang", "tien", "lai", "gui"))
    b_un = legal.InMemoryLegalBackend(
        [
            LegalPassage(
                doc_id="V76", ref="V76:Điều 26 khoản 1", dieu="26", khoan="1",
                quote="100 triệu đồng mỗi tháng.",
            ),
            LegalPassage(
                doc_id="V76", ref="V76:Điều 26 khoản 2", dieu="26", khoan="2",
                quote="Quy định giao dịch khác.",
            ),
        ]
    )  # fmt: skip
    qf_un = b_un._build_query_features("ngan hang tra 100 trieu dong moi thang")
    assert qf_un is not None
    pv_un, _ = legal.rank_vector_only(
        b_un._indexed, qf_un, np.array([0.83, 0.80], dtype=_F4),
        [0.50, 0.10], legal.HybridRetrievalConfig(),
    )  # fmt: skip
    assert pv_un == []

    assert (
        hy._infer_statute_docs("dieu 8 khoan 1 thong tu so 40/2021/tt-btc quy dinh gi")
        == frozenset()
    )
    assert hy._infer_statute_docs("thong tu 40/2024/tt-nhnn quy dinh gi") == frozenset({"v76"})
    assert legal.is_unanchored_out_of_scope_domain(
        "Điều 8 khoản 1 Thông tư số 40/2021/TT-BTC quy định gì?"
    )


def test_w1_06_to_10_parent_context_cache_oos_early_and_dot_path(tmp_path: Path) -> None:
    """Verify W1-06..08 & W1-10: parent_context digest/cache, immutability, OOS early, Path('.')."""
    full = legal.InMemoryLegalBackend.from_json_file()
    p0 = full._passages[0]
    p0_ctx = p0.model_copy(update={"parent_context": "Bối cảnh bổ sung khác."})
    assert (
        legal.InMemoryLegalBackend([p0]).cache_descriptor
        != legal.InMemoryLegalBackend([p0_ctx]).cache_descriptor
    )
    mut_full = [p0_ctx, *full._passages[1:]]
    assert legal.InMemoryLegalBackend(mut_full).cache_descriptor != "bm25:default"

    stub = _StubEmbedder()
    b_lazy = legal.InMemoryLegalBackend([p0], retrieval_mode="hybrid", embedder=stub)
    desc_before = b_lazy.cache_descriptor
    asyncio.run(b_lazy.lookup("trung gian thanh toán", 1))
    assert b_lazy.cache_descriptor == desc_before

    idx_p0 = legal.LegalVectorIndex.build_from_passages([p0], embedder=stub)
    b_bad = legal.InMemoryLegalBackend(
        [p0_ctx], retrieval_mode="vector", vector_index=idx_p0, embedder=stub
    )
    with pytest.raises(legal.LegalVectorIntegrityError):
        asyncio.run(b_bad.lookup("trung gian thanh toán", 1))
    mut_json = tmp_path / "mut_chunks.json"
    mut_json.write_text(
        json.dumps({"passages": [p.model_dump(mode="json") for p in mut_full]}, ensure_ascii=False),
        encoding="utf-8",
    )
    b_disk_bad = legal.InMemoryLegalBackend.from_json_file(
        mut_json, retrieval_mode="vector",
        vector_index_path=legal.DEFAULT_LEGAL_VECTORS_PATH, embedder=stub,
    )  # fmt: skip
    with pytest.raises(legal.LegalVectorIntegrityError):
        asyncio.run(b_disk_bad.lookup("trung gian thanh toán", 1))

    b_missing = legal.InMemoryLegalBackend(
        [p0], retrieval_mode="hybrid", embedder=stub, vector_index_path=tmp_path / "missing.npz"
    )
    assert asyncio.run(b_missing.lookup("Lãi suất tiền gửi ngân hàng?", 3)) == []

    b_dot = legal.InMemoryLegalBackend(
        [p0], retrieval_mode="vector", embedder=stub, vector_index_path=Path(".")
    )
    assert b_dot.cache_descriptor[:7] == "vector:"
    with pytest.raises(legal.LegalVectorUnavailableError):
        asyncio.run(b_dot.lookup("trung gian thanh toán", 1))


def test_w1_rev_r2_mixed_citations_interest_and_external_instruments() -> None:
    """Verify W1-Rev R2 fixes: W1-02 mixed forward+reversed, W1-04 lai OOS, W1-05 ext override."""
    q_mix = "L91 Điều 8 khoản 4 và các khoản 1, 2 Điều 9"
    mix_p, mix_a = hy.extract_explicit_citations(q_mix)
    assert mix_p == frozenset({("8", "4"), ("9", "1"), ("9", "2")}) and mix_a == {"8", "9"}
    q_lai = "Ngân hàng trả bao nhiêu lãi mỗi tháng khi gửi 100 triệu đồng?"
    q_btc = "Điều 8 khoản 1 Thông tư số 40/2021/TT-BTC quy định gì về dữ liệu?"
    q_ew = "Ví điện tử có được ngân hàng trả lãi trên số dư không?"
    q_nd13 = "Nghị định 13/2023/NĐ-CP chuyển tiếp sang Luật Bảo vệ dữ liệu cá nhân"
    q_both = "L91 và Thông tư 40/2024/TT-NHNN quy định gì?"
    for oos in (
        q_lai, "ngan hang tra bao nhieu lai moi thang khi gui 100 trieu dong?",
        "Vay 200 triệu phải trả lãi bao nhiêu mỗi tháng?", "Gửi 50 triệu hưởng bao nhiêu lãi?",
        q_btc, "Thông tư 40/2021 quy định gì về thanh toán ví điện tử?",
        "Nghị định 123/2020/NĐ-CP quy định gì về dữ liệu?",
        "Quyết định 2345/2023/QĐ-NHNN về sinh trắc học", "Quyết định 2345/QĐ-NHNN về sinh trắc",
        "10/2020/VBHN-BTC quy định gì về dữ liệu?",
    ):  # fmt: skip
        assert legal.is_unanchored_out_of_scope_domain(oos) is True
    for ok_q in (
        q_ew, "Ngân hàng Nhà nước gửi lại văn bản yêu cầu bổ sung hồ sơ trong bao lâu?",
        q_both, q_nd13, "Nghị định 13/2023/NĐ-CP chuyển tiếp ra sao?",
        "76/VBHN-NHNN và Thông tư 40/2021/TT-BTC khác nhau thế nào?",
        "Thông tư 41/2025/TT-NHNN và Thông tư 22/2026/TT-NHNN quy định gì?",
    ):  # fmt: skip
        assert legal.is_unanchored_out_of_scope_domain(ok_q) is False
    cls = legal.InMemoryLegalBackend
    want = {"L91:Điều 8 khoản 4", "L91:Điều 9 khoản 1", "L91:Điều 9 khoản 2"}
    by_r = {e.passage.ref: e.passage for e in cls.from_json_file()._indexed}
    extra = ("L91:Điều 8 khoản 1", "V76:Điều 25 khoản 5", "L91:Điều 39 khoản 1")
    sub = [by_r[r] for r in (*want, *extra)]
    modes: tuple[legal.LegalRetrievalMode, ...] = ("vector", "hybrid")
    bks = [cls(sub, retrieval_mode=m, embedder=_StubEmbedder()) for m in modes]
    if legal.resolve_default_embed_model_dir().is_dir():
        e5 = legal.OnnxMultilingualE5Embedder.from_local_dir()
        bks += [cls.from_json_file(retrieval_mode=m, embedder=e5) for m in modes]

    async def run() -> None:
        for bk in bks:
            assert {p.ref for p in await bk.lookup(q_mix, 3)} == want
            assert await bk.lookup(q_lai, 3) == [] and await bk.lookup(q_btc, 3) == []
            assert "V76:Điều 25 khoản 5" in [p.ref for p in await bk.lookup(q_ew, 3)]
            assert await bk.lookup(q_both, 3)
            assert any(p.ref.startswith("L91:Điều 39") for p in await bk.lookup(q_nd13, 3))

    asyncio.run(run())


def test_w2_rev_tai_khoan_folding_and_foreign_instrument_suffixes() -> None:
    """Verify W2-02 accented/unaccented tại/tài khoản and W2-03 foreign VBHN/QH15 suffixes."""
    q_tai = "Theo quy định tại khoản 4 Điều 8 và tại khoản 2 Điều 9 L91"
    for text, exp_p, exp_a in (
        (q_tai, {("8", "4"), ("9", "2")}, {"8", "9"}), ("Điều 8 tại khoản 4", {("8", "4")}, {"8"}),
        ("tai khoan 4 dieu 8 l91", {("8", "4")}, {"8"}), ("tai khoan thanh toan", set(), set()),
        ("dieu 8 tai khoan 4", {("8", "4")}, {"8"}),
        ("mở tài khoản 2 tại ngân hàng", set(), set()), ("mo tai khoan 2 ngan hang", set(), set()),
        ("Điều 8 khoản 4 và tài khoản 2 tại ngân hàng", {("8", "4")}, {"8"}),
    ):  # fmt: skip
        assert hy.extract_explicit_citations(text) == (frozenset(exp_p), frozenset(exp_a))
    q_vbhn12 = "Điều 8 khoản 4 của 12/VBHN-NHNN về dữ liệu cá nhân"
    q_comma = "Khoản 4 Điều 8, 12/VBHN-NHNN quy định gì về dữ liệu cá nhân?"
    q_date = "Từ ngày 01/01/2026 quy định bảo vệ dữ liệu cá nhân xử phạt thế nào?"
    q_qh15 = "Điều 8 khoản 4 Luật 15/2023/QH15 về dữ liệu cá nhân"
    q_mixed = "Theo 12/VBHN-NHNN và Luật 91/2025/QH15 Điều 8 khoản 4"
    for oos in (
        q_vbhn12, q_comma, q_qh15, "Điều 8 khoản 4 của 08/VBHN-NHNN về ví điện tử",
        "Khoản 4 Điều 8, 08/VBHN-NHNN về ví điện tử", "Điều 8 khoản 4 của 76/VBHN-BTC",
        "Luật Bảo vệ dữ liệu cá nhân số 15/2023/QH15 Điều 8 khoản 4",
        "Lãi suất tiền gửi theo VBHN-NHNN", "Thuế GTGT theo QH15",
    ):  # fmt: skip
        assert legal.is_unanchored_out_of_scope_domain(oos) is True
    for ok_q in (
        q_mixed, q_date, "So sánh 12/VBHN-NHNN với 76/VBHN-NHNN",
        "Theo 12/VBHN-NHNN và 76/VBHN Điều 26 khoản 1",
        "So sánh 12/VBHN-NHNN với Luật Bảo vệ dữ liệu cá nhân", "Hạn mức 100/tháng theo V76",
    ):  # fmt: skip
        assert legal.is_unanchored_out_of_scope_domain(ok_q) is False
    cls = legal.InMemoryLegalBackend
    by_r = {e.passage.ref: e.passage for e in cls.from_json_file()._indexed}
    refs = ("L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5", "L91:Điều 9 khoản 2", "L91:Điều 9 khoản 1")
    modes: tuple[legal.LegalRetrievalMode, ...] = ("vector", "hybrid")
    bks = [cls([by_r[r] for r in refs], retrieval_mode=m, embedder=_StubEmbedder()) for m in modes]
    if legal.resolve_default_embed_model_dir().is_dir():
        e5 = legal.OnnxMultilingualE5Embedder.from_local_dir()
        bks += [cls.from_json_file(retrieval_mode=m, embedder=e5) for m in modes]

    async def run() -> None:
        for bk in bks:
            assert {p.ref for p in await bk.lookup(q_tai, 2)} == {refs[0], refs[2]}
            assert await bk.lookup(q_vbhn12, 3) == [] and await bk.lookup(q_comma, 3) == []
            assert await bk.lookup(q_qh15, 3) == [] and await bk.lookup(q_date, 3)
            assert any(p.ref.startswith(refs[0]) for p in await bk.lookup(q_mixed, 3))

    asyncio.run(run())
