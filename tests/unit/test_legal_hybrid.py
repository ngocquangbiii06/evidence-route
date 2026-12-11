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
    assert ah[1] == pytest.approx(0.70 * (61.0 / 62.0) + 0.1164 + 0.04, abs=1e-5)
    assert ah[0] == pytest.approx(0.70 * 0.5 + 0.1608 + 0.08, abs=1e-5)
    assert ah[2] == pytest.approx(0.70 * 0.5 + 0.0864, abs=1e-5)
    pv, av = legal.rank_vector_only(b._indexed, qf, cos, bm, cfg)
    assert [i for _, i in pv] == [2, 1, 0, 3] and av[4] < 0.35
    assert av[2] == pytest.approx(0.35 + 0.65 * ((0.93 - 0.805) / 0.195), abs=1e-5)
    assert av[1] == pytest.approx(0.35 + 0.65 * ((0.88 - 0.805) / 0.195) + 0.04, abs=1e-5)
    assert av[0] == pytest.approx(0.35 + 0.65 * ((0.86 - 0.805) / 0.195) + 0.08, abs=1e-5)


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
