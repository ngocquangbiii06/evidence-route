"""Unit tests for ONNX shard inspection, local E5 embedder, and precomputed query fixture."""

from __future__ import annotations

import ast
import hashlib
import json
import struct
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing

from evidence_route.legal import embedder as em
from evidence_route.legal import vector_contracts as vc
from evidence_route.legal.onnx_inspect import _scan_onnx_external_data_locations as scan_ext

_ROOT = Path(__file__).resolve().parents[2]
_TINY = _ROOT / "tests" / "fixtures" / "tiny_embedder_384.onnx"
_REAL = Path("D:/multi-agent-assistant/models/multilingual-e5-small-onnx")
_REV_A, _REV_B, _F4 = "1" * 40, "2" * 40, np.dtype("<f4")
_VOCAB = {
    "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "query:": 4, "passage:": 5, "han": 6, "muc": 7,
    "vi": 8, "dien": 9, "tu": 10, "dieu": 11, "luat": 12, "a": 13, "b": 14, "c": 15,
}  # fmt: skip


def _vi(n: int) -> bytes:
    return bytes([n]) if n < 128 else bytes([(n & 0x7F) | 0x80]) + _vi(n >> 7)


def _f(fno: int, v: int | bytes) -> bytes:
    return _vi(fno << 3) + _vi(v) if isinstance(v, int) else _vi((fno << 3) | 2) + _vi(len(v)) + v


def _ext_t(name: str, dims: list[int], dt: int, loc: str | None) -> bytes:
    b = b"".join(_f(1, d) for d in dims) + _f(2, dt) + _f(8, name.encode()) + _f(14, 1)
    return b + (_f(13, _f(1, b"location") + _f(2, loc.encode())) if loc is not None else b"")


def _make_ext_onnx(loc: str, nbytes: int) -> bytes:
    dp = _f(1, _f(2, b"b")) + _f(1, _f(2, b"t"))
    tw = _ext_t("w", [16, 16], 1, loc) + _f(13, _f(1, b"length") + _f(2, str(nbytes).encode()))
    tr = _f(1, 3) + _f(2, 7) + _f(8, b"r") + _f(9, struct.pack("<3q", 1, 1, 24))
    n1 = _f(1, b"w") + _f(1, b"input_ids") + _f(2, b"g") + _f(4, b"Gather")
    n2 = _f(1, b"g") + _f(1, b"r") + _f(2, b"o") + _f(4, b"Tile")
    tin = _f(2, _f(1, _f(1, 7) + _f(2, dp)))
    ins = _f(11, _f(1, b"input_ids") + tin) + _f(11, _f(1, b"attention_mask") + tin)
    out = _f(12, _f(1, b"o") + _f(2, _f(1, _f(1, 1) + _f(2, dp + _f(1, _f(1, 384))))))
    g = _f(1, n1) + _f(1, n2) + _f(5, tw) + _f(5, tr) + ins + out
    return _f(1, 8) + _f(7, g) + _f(8, _f(1, b"") + _f(2, 13))


def _write_model(
    root: Path, *, raw: bytes | None = None, max_len: int = 12,
    shards: tuple[tuple[str, str], ...] = (),
) -> vc.EmbedderFingerprint:  # fmt: skip
    (od := root / "onnx").mkdir(parents=True, exist_ok=True)
    (od / "model.onnx").write_bytes(data := _TINY.read_bytes() if raw is None else raw)
    tok = Tokenizer(WordLevel(vocab=_VOCAB, unk_token="<unk>"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.post_processor = TemplateProcessing("<s> $A </s>", None, [("<s>", 0), ("</s>", 2)])
    tok.save(str(tp := od / "tokenizer.json"))
    return vc.EmbedderFingerprint(
        model_revision=_REV_A, onnx_relpath="onnx/model.onnx",
        tokenizer_relpath="onnx/tokenizer.json", onnx_sha256=hashlib.sha256(data).hexdigest(),
        tokenizer_sha256=hashlib.sha256(tp.read_bytes()).hexdigest(),
        external_shards=shards, max_length=max_len,
    )  # fmt: skip


def test_lazy_ort_import_and_onnx_external_scanner() -> None:
    body = ast.parse((_ROOT / "src/evidence_route/legal/embedder.py").read_text("utf-8")).body
    assert "onnxruntime" not in [a.name for s in body if isinstance(s, ast.Import) for a in s.names]
    assert not any((s.module or "") == "onnxruntime" for s in body if isinstance(s, ast.ImportFrom))
    assert scan_ext(_TINY.read_bytes()) == ()
    c_node = _f(4, b"Constant") + _f(5, _f(1, b"value") + _f(5, _ext_t("c", [2], 1, "a.data")))
    m_ext = _f(1, 8) + _f(7, _f(1, c_node) + _f(5, _ext_t("w", [2], 1, "b.data")))
    assert scan_ext(m_ext) == ("a.data", "b.data")
    sp_init = _f(1, _ext_t("sv", [2], 1, "s_val.data")) + _f(2, _ext_t("si", [2], 7, "s_idx.data"))
    sp_attr = _f(1, _ext_t("cv", [1], 1, "c_sp.data"))
    sp_list = _f(1, _ext_t("lv", [1], 1, "l_sp.data"))
    sp_node = (
        _f(4, b"Constant")
        + _f(5, _f(1, b"sparse_value") + _f(22, sp_attr))
        + _f(5, _f(1, b"sparse_values") + _f(23, sp_list))
    )
    m_sp = _f(1, 8) + _f(7, _f(1, sp_node) + _f(15, sp_init))
    assert scan_ext(m_sp) == ("c_sp.data", "l_sp.data", "s_idx.data", "s_val.data")
    bad = ("../escape.data", "/abs.data", "C:\\win.data", "sub\\x.data", "", None)
    bad_sp = _f(1, 8) + _f(7, _f(15, _f(1, _ext_t("sv", [1], 1, "../bad.data"))))
    bad_payloads = (
        *(_f(1, 8) + _f(7, _f(5, _ext_t("w", [2], 1, b))) for b in bad),
        bad_sp, b"", b"\x3a\x05",
    )  # fmt: skip
    for p in bad_payloads:
        with pytest.raises(vc.LegalVectorIntegrityError):
            scan_ext(p)


def test_onnx_embedder_behavior_and_integrity_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m1, load = tmp_path / "m1", em.OnnxMultilingualE5Embedder.from_local_dir
    fp = _write_model(m1, max_len=12)
    monkeypatch.setenv("EVIDENCE_ROUTE_EMBED_MODEL_DIR", str(m1))
    assert em.resolve_default_embed_model_dir() == m1
    emb = load(expected_fingerprint=fp)
    assert isinstance(emb, vc.QueryEmbedder) and emb.fingerprint == fp
    long_q = " ".join(["han", "muc", "vi", "dien", "tu"] * 8)
    enc = emb._tok.encode(vc.normalize_query_for_embedding(long_q))
    assert (len(enc.ids), enc.ids[0], enc.ids[-1]) == (12, 0, 2)
    assert emb.encode_queries([long_q]).shape == (1, 384)
    s1, s2 = emb.encode_queries(["han"]), emb.encode_queries(["han", "han muc vi dien tu dieu"])
    assert np.allclose(s1[0], s2[0], atol=1e-6)
    assert np.allclose(emb.encode_queries(["han"] * 35)[34], s1[0], atol=1e-6)
    assert emb.encode_queries([]).shape == (0, 384) and emb.encode_passages([]).shape == (0, 384)
    ws = emb.encode_queries(["   \t\n "])
    assert ws.shape == (1, 384) and ws.dtype == _F4 and abs(float(np.linalg.norm(ws)) - 1.0) < 1e-3
    nfd = unicodedata.normalize("NFD", "query:  han  muc")
    assert np.array_equal(emb.encode_queries(["han muc"]), emb.encode_queries([nfd]))
    assert np.array_equal(emb.encode_passages(["dieu"]), emb.encode_passages(["passage: dieu"]))
    with pytest.raises(vc.LegalVectorUnavailableError):
        load(tmp_path / "absent", expected_fingerprint=fp)
    for k, pat in (("onnx_sha256", "ONNX"), ("tokenizer_sha256", "Tokenizer")):
        with pytest.raises(vc.LegalVectorIntegrityError, match=pat):
            load(m1, expected_fingerprint=fp.model_copy(update={k: "0" * 64}))
    (m1 / "model_manifest.json").write_text(json.dumps({"model_revision": _REV_B}), "utf-8")
    with pytest.raises(vc.LegalVectorIntegrityError, match="revision"):
        load(m1, expected_fingerprint=fp)
    m2, w_raw = tmp_path / "m2", np.ones((16, 16), dtype=_F4).tobytes()
    sh = (("onnx/w.bin", hashlib.sha256(w_raw).hexdigest()),)
    fp2 = _write_model(m2, raw=_make_ext_onnx("w.bin", len(w_raw)), shards=sh)
    for bad_fp2 in (fp2.model_copy(update={"external_shards": ()}), fp2):
        with pytest.raises(vc.LegalVectorIntegrityError):
            load(m2, expected_fingerprint=bad_fp2)
    (wp := m2 / "onnx" / "w.bin").write_bytes(b"\x00" * len(w_raw))
    with pytest.raises(vc.LegalVectorIntegrityError):
        load(m2, expected_fingerprint=fp2)
    wp.write_bytes(w_raw)
    assert load(m2, expected_fingerprint=fp2).encode_queries(["han"]).shape == (1, 384)


def test_precomputed_query_embedder_hits_misses_and_tamper(tmp_path: Path) -> None:
    fp, q1, q2 = vc.DEFAULT_PINNED_E5_MODEL.fingerprint, "hạn mức ví điện tử", "mức phạt dữ liệu"
    s = np.float32(np.sqrt(384.0))
    v1 = np.full(384, np.float32(1.0) / s, _F4)
    v2 = np.where(np.arange(384) % 2 == 0, 1.0, -1.0).astype(_F4) / s
    norm = vc.normalize_query_for_embedding
    hs = [hashlib.sha256(norm(q).encode()).hexdigest() for q in (q1, q2)]
    pairs = sorted(zip(hs, (v1, v2), strict=True), key=lambda x: x[0])
    hashes = [pairs[0][0], pairs[1][0]]
    embs = np.ascontiguousarray(np.vstack([pairs[0][1], pairs[1][1]]), _F4)
    npz_p, meta_p = tmp_path / "q.npz", tmp_path / "q.meta.json"
    np.savez(npz_p, query_hashes=np.array(hashes, dtype="<U64"), embeddings=embs)
    meta = vc.QueryVectorFixtureMeta(
        fingerprint=fp, query_count=2, query_hashes_sha256=em.hash_string_lines(hashes),
        embeddings_npy_sha256=em.hash_npy_array(embs),
        archive_sha256=hashlib.sha256(npz_p.read_bytes()).hexdigest(),
    )  # fmt: skip
    meta_p.write_text(meta.model_dump_json(), "utf-8")
    load_pre = em.PrecomputedQueryEmbedder.from_files
    emb = load_pre(npz_p, meta_p, expected_fingerprint=fp)
    assert isinstance(emb, vc.QueryEmbedder) and emb.encode_queries([]).shape == (0, 384)
    got = emb.encode_queries([q1, unicodedata.normalize("NFD", f"query:  {q2} ")])
    assert got.dtype == _F4 and np.array_equal(got[0], v1) and np.array_equal(got[1], v2)
    for fn in (lambda: emb.encode_queries(["x"]), lambda: emb.encode_passages(["p"]),
               lambda: load_pre(tmp_path / "no.npz", meta_p, expected_fingerprint=fp)):  # fmt: skip
        with pytest.raises(vc.LegalVectorUnavailableError):
            fn()
    bad_rev = fp.model_copy(update={"model_revision": _REV_B})
    with pytest.raises(vc.LegalVectorIntegrityError):
        load_pre(npz_p, meta_p, expected_fingerprint=bad_rev)
    raw = npz_p.read_bytes()
    npz_p.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
    with pytest.raises(vc.LegalVectorIntegrityError):
        load_pre(npz_p, meta_p, expected_fingerprint=fp)


@pytest.mark.skipif(not _REAL.is_dir(), reason="Local pinned E5 model not present")
def test_real_pinned_e5_smoke() -> None:
    emb = em.OnnxMultilingualE5Embedder.from_local_dir(_REAL)
    qs = ["Hạn mức ví điện tử cá nhân một tháng", "Mức phạt chuyển dữ liệu cá nhân ra nước ngoài"]
    o1, o2 = emb.encode_queries(qs), emb.encode_queries(qs)
    assert o1.shape == (2, 384) and o1.dtype == _F4 and np.array_equal(o1, o2)
    assert float(o1[0] @ o1[1]) < 0.999
