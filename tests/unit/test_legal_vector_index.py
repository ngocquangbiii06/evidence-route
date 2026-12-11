"""Unit tests for deterministic LegalVectorIndex persistence, tamper checks, and search."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from evidence_route.contracts import LegalPassage
from evidence_route.legal import embedder as em
from evidence_route.legal import vector_contracts as vc
from evidence_route.legal import vector_index as vi

_F4, _DIM = np.dtype("<f4"), vc.E5_DIMENSION
_CORPUS_A, _CORPUS_B, _REV_OTHER = "a" * 64, "b" * 64, "9" * 40


def _unit(seed: int, dim: int = _DIM) -> NDArray[np.float32]:
    vec = np.random.default_rng(seed).standard_normal(dim).astype(_F4)
    return np.ascontiguousarray(vec / np.linalg.norm(vec), dtype=_F4)


def _passage(ref: str, dieu: str, khoan: str, quote: str) -> LegalPassage:
    return LegalPassage(
        doc_id="V76", ref=ref, dieu=dieu, khoan=khoan, so_hieu="76/VBHN-NHNN", quote=quote
    )


class _StubEmbedder:
    def __init__(
        self, fp: vc.EmbedderFingerprint, p_vecs: Any = None,
        q_vecs: dict[str, NDArray[np.float32]] | None = None, raw_q: Any = None,
    ) -> None:  # fmt: skip
        self._fp, self._p_vecs, self._q_vecs, self._raw_q = fp, p_vecs, q_vecs or {}, raw_q
        self.seen_passages: list[str] = []

    @property
    def fingerprint(self) -> vc.EmbedderFingerprint:
        return self._fp

    def encode_passages(self, passages: Sequence[str]) -> NDArray[np.float32]:
        self.seen_passages = list(passages)
        if self._p_vecs is not None:
            return self._p_vecs
        rows = [_unit(i + 1, self._fp.dimension) for i in range(len(passages))]
        return np.ascontiguousarray(np.vstack(rows), dtype=_F4)

    def encode_queries(self, queries: Sequence[str]) -> NDArray[np.float32]:
        if self._raw_q is not None:
            return self._raw_q
        d = self._fp.dimension
        rows = [self._q_vecs.get(q, _unit(101 + i, d)) for i, q in enumerate(queries)]
        return np.ascontiguousarray(np.vstack(rows), dtype=_F4)


def _resign_meta(meta_p: Path, npz_p: Path, emb: NDArray[Any] | None = None) -> None:
    d = json.loads(meta_p.read_text("utf-8"))
    d["archive_sha256"] = hashlib.sha256(npz_p.read_bytes()).hexdigest()
    if emb is not None:
        d["embeddings_npy_sha256"] = em.hash_npy_array(emb)
    meta_p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", "utf-8")


def test_deterministic_npz_and_index_roundtrip_bit_exact(tmp_path: Path) -> None:
    arr_a, arr_b = _unit(1).reshape(1, _DIM), np.array(["a" * 64], dtype="<U64")
    p1, p2 = tmp_path / "ord1.npz", tmp_path / "ord2.npz"
    h1 = vi.save_deterministic_npz(p1, {"embeddings": arr_a, "hashes": arr_b})
    h2 = vi.save_deterministic_npz(p2, {"hashes": arr_b, "embeddings": arr_a})
    assert h1 == h2 and p1.read_bytes() == p2.read_bytes()
    for bad in ({}, {"../escape": arr_a}, {"obj": np.array([object()], dtype=object)}):
        with pytest.raises(vc.LegalVectorIntegrityError):
            vi.save_deterministic_npz(tmp_path / "bad.npz", bad)

    fp = vc.DEFAULT_PINNED_E5_MODEL.fingerprint
    passages = [
        _passage("V76:Điều 26 khoản 1", "26", "1", "Hạn mức giao dịch ví điện tử cá nhân."),
        _passage("V76:Điều 26 khoản 3", "26", "3", "Ngoại lệ thanh toán dịch vụ thiết yếu."),
    ]
    stub = _StubEmbedder(fp)
    idx = vi.LegalVectorIndex.build_from_passages(passages, embedder=stub, corpus_sha256=_CORPUS_A)
    assert stub.seen_passages == [
        vc.format_passage_for_embedding(p, prefix=fp.passage_prefix) for p in passages
    ]
    assert idx.meta is None and idx.passage_count == 2 and idx.fingerprint == fp
    assert idx.embeddings.dtype == _F4 and not idx.embeddings.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        idx.embeddings[0, 0] = np.float32(0.0)

    a_npz, a_meta = tmp_path / "run_a" / "v.npz", tmp_path / "run_a" / "v.meta.json"
    b_npz, b_meta = tmp_path / "run_b" / "v.npz", tmp_path / "run_b" / "v.meta.json"
    meta_a, meta_b = idx.save_deterministic(a_npz, a_meta), idx.save_deterministic(b_npz, b_meta)
    assert meta_a == meta_b and idx.meta == meta_b
    assert a_npz.read_bytes() == b_npz.read_bytes() and a_meta.read_bytes() == b_meta.read_bytes()
    assert meta_a.archive_sha256 == hashlib.sha256(a_npz.read_bytes()).hexdigest()

    loaded = vi.LegalVectorIndex.load_verified(
        a_npz, a_meta, passages=passages, expected_corpus_sha256=_CORPUS_A, expected_fingerprint=fp
    )
    assert loaded.meta == meta_a and loaded.ev_rag_ids == idx.ev_rag_ids
    assert np.array_equal(loaded.embeddings, idx.embeddings)
    with pytest.raises(ValueError, match="read-only"):
        loaded.embeddings[0, 0] = np.float32(1.0)
    no_p = vi.LegalVectorIndex.load_verified(a_npz, a_meta)
    assert no_p.ev_rag_ids == () and no_p.passage_count == 2


def test_duplicate_quote_passages_swap_detected_via_ev_rag_ids(tmp_path: Path) -> None:
    same_quote = "Tổ chức cung ứng dịch vụ trung gian thanh toán phải báo cáo định kỳ."
    p52 = _passage("V76:Điều 52 khoản 1", "52", "1", same_quote)
    p53 = _passage("V76:Điều 53 khoản 1", "53", "1", same_quote)
    ids_fwd, dig_fwd = vi.compute_ev_rag_ids_sha256([p52, p53])
    ids_rev, dig_rev = vi.compute_ev_rag_ids_sha256([p53, p52])
    assert ids_fwd[0] != ids_fwd[1] and dig_fwd != dig_rev

    fp = vc.DEFAULT_PINNED_E5_MODEL.fingerprint
    idx = vi.LegalVectorIndex.build_from_passages([p52, p53], embedder=_StubEmbedder(fp))
    npz_p, meta_p = tmp_path / "dup.npz", tmp_path / "dup.meta.json"
    idx.save_deterministic(npz_p, meta_p)
    assert vi.LegalVectorIndex.load_verified(npz_p, meta_p, passages=[p52, p53]).passage_count == 2
    for bad in ([p53, p52], [p52], [p52, p53.model_copy(update={"quote": "Khác."})]):
        with pytest.raises(vc.LegalVectorIntegrityError):
            vi.LegalVectorIndex.load_verified(npz_p, meta_p, passages=bad)

    # W1-06: mutating parent_context changes passage_inputs & embed_inputs digests and fails verify.
    p53_ctx = p53.model_copy(update={"parent_context": "Bối cảnh điều luật đã sửa."})
    assert vi.compute_passage_inputs_sha256([p52, p53]) != vi.compute_passage_inputs_sha256(
        [p52, p53_ctx]
    )
    assert vi.compute_embed_inputs_sha256([p52, p53], fp) != vi.compute_embed_inputs_sha256(
        [p52, p53_ctx], fp
    )
    with pytest.raises(vc.LegalVectorIntegrityError):
        idx.verify_passages([p52, p53_ctx])
    with pytest.raises(vc.LegalVectorIntegrityError):
        vi.LegalVectorIndex.load_verified(npz_p, meta_p, passages=[p52, p53_ctx])


def test_load_verified_tamper_missing_and_mismatches(tmp_path: Path) -> None:
    fp, load = vc.DEFAULT_PINNED_E5_MODEL.fingerprint, vi.LegalVectorIndex.load_verified
    p0 = [_passage("V76:Điều 1 khoản 1", "1", "1", "Phạm vi điều chỉnh.")]
    idx = vi.LegalVectorIndex.build_from_passages(p0, embedder=_StubEmbedder(fp))
    npz_p, meta_p = tmp_path / "v.npz", tmp_path / "v.meta.json"
    idx.save_deterministic(npz_p, meta_p, corpus_sha256=_CORPUS_A)
    orig_npz, orig_meta = npz_p.read_bytes(), meta_p.read_bytes()

    for m_npz, m_meta in ((tmp_path / "no.npz", meta_p), (npz_p, tmp_path / "no.meta.json")):
        with pytest.raises(vc.LegalVectorUnavailableError):
            load(m_npz, m_meta)
    with pytest.raises(vc.LegalVectorIntegrityError):
        load(npz_p, meta_p, expected_corpus_sha256=_CORPUS_B)
    for upd in ({"model_revision": _REV_OTHER}, {"query_prefix": "q: "}, {"passage_prefix": "p: "}):
        with pytest.raises(vc.LegalVectorIntegrityError):
            load(npz_p, meta_p, expected_fingerprint=fp.model_copy(update=upd))

    tampered = json.loads(orig_meta.decode("utf-8"))
    h0 = tampered["embeddings_npy_sha256"]
    tampered["embeddings_npy_sha256"] = ("1" if h0[0] == "0" else "0") + h0[1:]
    bad_meta_json = (json.dumps(tampered, indent=2, sort_keys=True) + "\n").encode("utf-8")
    for raw_n, raw_m in (
        (orig_npz[:-1] + bytes([orig_npz[-1] ^ 0x01]), orig_meta),
        (orig_npz, bytes([orig_meta[0] ^ 0x01]) + orig_meta[1:]),
        (orig_npz, bad_meta_json),
    ):
        npz_p.write_bytes(raw_n)
        meta_p.write_bytes(raw_m)
        with pytest.raises(vc.LegalVectorIntegrityError):
            load(npz_p, meta_p)
    npz_p.write_bytes(orig_npz)
    meta_p.write_bytes(orig_meta)

    non_unit = np.full((1, _DIM), np.float32(0.5), dtype=_F4)
    for payload, resign_emb in (
        ({"embeddings": non_unit}, non_unit), ({"other": _unit(9).reshape(1, _DIM)}, None),
    ):  # fmt: skip
        vi.save_deterministic_npz(npz_p, payload)
        _resign_meta(meta_p, npz_p, resign_emb)
        with pytest.raises(vc.LegalVectorIntegrityError):
            load(npz_p, meta_p)
    np.savez(npz_p, embeddings=np.array([{"bad": 1}], dtype=object))
    _resign_meta(meta_p, npz_p)
    with pytest.raises(vc.LegalVectorIntegrityError):
        load(npz_p, meta_p)


def test_build_validation_and_search_accuracy_and_rejections() -> None:
    fp, build = vc.DEFAULT_PINNED_E5_MODEL.fingerprint, vi.LegalVectorIndex.build_from_passages
    p1 = _passage("V76:Điều 26 khoản 1", "26", "1", "Quy định hạn mức.")
    p2 = _passage("V76:Điều 26 khoản 3", "26", "3", "Quy định ngoại lệ.")
    v1, v2, q_vec = np.zeros(_DIM, _F4), np.zeros(_DIM, _F4), np.zeros(_DIM, _F4)
    v1[0], v2[0], v2[1] = np.float32(1.0), np.float32(0.6), np.float32(0.8)
    q_vec[0], q_vec[1] = np.float32(0.8), np.float32(0.6)
    p_mat, nan_mat = np.ascontiguousarray(np.vstack([v1, v2]), _F4), np.full((2, _DIM), np.nan, _F4)

    for bad_call in (
        lambda: build([], embedder=_StubEmbedder(fp)),
        lambda: build([p1], embedder=_StubEmbedder(fp), corpus_sha256="zz"),
        lambda: build([p1, p2], embedder=_StubEmbedder(fp, p_vecs=p_mat.astype(np.float64))),
        lambda: build([p1, p2], embedder=_StubEmbedder(fp, p_vecs=p_mat * np.float32(2.0))),
        lambda: build([p1, p2], embedder=_StubEmbedder(fp, p_vecs=nan_mat)),
    ):  # fmt: skip
        with pytest.raises(vc.LegalVectorIntegrityError):
            bad_call()

    stub = _StubEmbedder(fp, p_vecs=p_mat, q_vecs={"han muc": q_vec})
    idx = build([p1, p2], embedder=stub)
    scores = idx.search("han muc", embedder=stub)
    expected = np.asarray([float(v1 @ q_vec), float(v2 @ q_vec)], dtype=_F4)
    assert scores.dtype == _F4 and scores.shape == (2,)
    assert np.allclose(scores, expected, atol=1e-6) and float(scores[1]) > float(scores[0])

    for upd in ({"model_revision": _REV_OTHER}, {"query_prefix": "other: "}):
        bad_emb = _StubEmbedder(fp.model_copy(update=upd))
        with pytest.raises(vc.LegalVectorIntegrityError):
            idx.verify_compatible_embedder(bad_emb)
        with pytest.raises(vc.LegalVectorIntegrityError):
            idx.search("han muc", embedder=bad_emb)

    for bad_q in (
        np.ascontiguousarray(np.vstack([q_vec, q_vec]), dtype=_F4),
        q_vec.reshape(1, _DIM).astype(np.float64), (q_vec * np.float32(3.0)).reshape(1, _DIM),
        np.full((1, _DIM), np.nan, dtype=_F4), [[1.0] * _DIM],
    ):  # fmt: skip
        with pytest.raises(vc.LegalVectorIntegrityError):
            idx.search("han muc", embedder=_StubEmbedder(fp, raw_q=bad_q))
