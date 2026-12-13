"""Deterministic legal vector index persistence, tamper verification, and cosine search."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
import math
import os
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib import format as npy_format
from numpy.typing import NDArray
from pydantic import ValidationError

from evidence_route.contracts import LegalPassage
from evidence_route.legal import vector_contracts as vc
from evidence_route.legal.embedder import (
    OnnxMultilingualE5Embedder,
    _check_unit_vecs,
    hash_npy_array,
    hash_string_lines,
)
from evidence_route.legal.validation import make_legal_evidence_id

type _FP = vc.EmbedderFingerprint
_IE, _UE, _F4 = vc.LegalVectorIntegrityError, vc.LegalVectorUnavailableError, np.dtype("<f4")
_ZIP_TIME, _UNIX_ATTR = (2026, 1, 1, 0, 0, 0), 0o644 << 16
_DEFAULT_CHUNKS_PATH = vc.DEFAULT_LEGAL_VECTORS_PATH.parent / "legal_chunks.json"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def save_deterministic_npz(npz_path: Path | str, arrays: Mapping[str, NDArray[Any]]) -> str:
    """Write ``arrays`` into a deterministic ``.npz`` archive and return its SHA-256 hex digest."""
    if not arrays:
        raise _IE("Cannot write an empty .npz archive.")
    with zipfile.ZipFile(zip_buf := io.BytesIO(), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            if not name or name != name.strip() or "/" in name or "\\" in name or ".." in name:
                raise _IE(f"Invalid .npz array key: {name!r}.")
            arr_buf = io.BytesIO()
            try:
                arr = np.ascontiguousarray(arrays[name])
                npy_format.write_array(arr_buf, arr, version=(1, 0), allow_pickle=False)
            except (TypeError, ValueError) as exc:
                raise _IE(f"Cannot serialize array {name!r} without pickle: {exc}") from exc
            info = zipfile.ZipInfo(filename=f"{name}.npy", date_time=_ZIP_TIME)
            info.create_system, info.external_attr = 3, _UNIX_ATTR
            zf.writestr(info, arr_buf.getvalue(), compress_type=zipfile.ZIP_DEFLATED)
    _atomic_write_bytes(Path(npz_path), raw := zip_buf.getvalue())
    return hashlib.sha256(raw).hexdigest()


def compute_ev_rag_ids_sha256(passages: Sequence[LegalPassage]) -> tuple[tuple[str, ...], str]:
    """Return ordered ``EV_RAG_*`` IDs for ``passages`` and their line-joined SHA-256 digest."""
    ids = tuple(make_legal_evidence_id(p.ref, p.quote) for p in passages)
    return ids, hash_string_lines(ids)


def compute_passage_inputs_sha256(passages: Sequence[LegalPassage]) -> str:
    """Return a SHA-256 hex digest covering all retrieval-relevant fields of ``passages``."""
    return hash_string_lines([json.dumps(
        [p.doc_id, p.so_hieu, p.ref, p.dieu, p.khoan, p.diem, p.parent_context, p.quote],
        ensure_ascii=False, separators=(",", ":"),
    ) for p in passages])  # fmt: skip


def compute_embed_inputs_sha256(passages: Sequence[LegalPassage], fp: _FP) -> str:
    """Return a SHA-256 hex digest of formatted E5 embedding inputs for ``passages``."""
    fmt, pfx = vc.format_passage_for_embedding, fp.passage_prefix
    return hash_string_lines([json.dumps(fmt(p, prefix=pfx), ensure_ascii=False) for p in passages])


def _load_embeddings_from_npz(raw_npz: bytes, meta: vc.LegalVectorMeta) -> NDArray[np.float32]:
    if not zipfile.is_zipfile(io.BytesIO(raw_npz)):
        raise _IE("Legal vector archive is not a valid .npz zip file.")
    try:
        with np.load(io.BytesIO(raw_npz), allow_pickle=False) as arc:
            raw_emb = np.asarray(arc["embeddings"])
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise _IE(f"Failed to load 'embeddings' from legal vector archive: {exc}") from exc
    emb = _check_unit_vecs(raw_emb, meta.passage_count, meta.fingerprint.dimension)
    if hash_npy_array(emb) != meta.embeddings_npy_sha256:
        raise _IE("Legal vector embeddings_npy_sha256 mismatch.")
    return emb


class LegalVectorIndex:
    """Verified, immutable in-memory dense vector index aligned to legal passages."""

    def __init__(
        self, fp: _FP, emb: NDArray[np.float32], ev_sha: str, emb_in_sha: str, emb_sha: str,
        corpus_sha: str, ev_ids: tuple[str, ...] = (), meta: vc.LegalVectorMeta | None = None,
    ) -> None:  # fmt: skip
        emb.setflags(write=False)
        self._fp, self._emb, self._meta, self._ev_ids = fp, emb, meta, ev_ids
        self._ev_sha, self._embed_inputs_sha = ev_sha, emb_in_sha
        self._emb_sha, self._corpus_sha = emb_sha, corpus_sha

    @property
    def fingerprint(self) -> _FP:
        return self._fp

    @property
    def meta(self) -> vc.LegalVectorMeta | None:
        return self._meta

    @property
    def passage_count(self) -> int:
        return int(self._emb.shape[0])

    @property
    def ev_rag_ids(self) -> tuple[str, ...]:
        return self._ev_ids

    @property
    def ev_rag_ids_sha256(self) -> str:
        return self._ev_sha

    @property
    def embed_inputs_sha256(self) -> str:
        return self._embed_inputs_sha

    @property
    def embeddings_npy_sha256(self) -> str:
        return self._emb_sha

    @property
    def embeddings(self) -> NDArray[np.float32]:
        return self._emb

    @classmethod
    def build_from_passages(
        cls, passages: Sequence[LegalPassage], *, embedder: vc.QueryEmbedder,
        corpus_sha256: str = "0" * 64,
    ) -> LegalVectorIndex:  # fmt: skip
        """Encode ``passages`` with ``embedder`` and construct a validated ``LegalVectorIndex``."""
        if not passages or not vc.is_hex_digest(corpus_sha256):
            raise _IE("Passages must be non-empty and corpus_sha256 must be 64-char lowercase hex.")
        fp = embedder.fingerprint
        texts = [vc.format_passage_for_embedding(p, prefix=fp.passage_prefix) for p in passages]
        if not isinstance(raw := embedder.encode_passages(texts), np.ndarray):
            raise _IE("QueryEmbedder.encode_passages must return a NumPy ndarray.")
        emb = _check_unit_vecs(raw, len(passages), fp.dimension).copy()
        ev_ids, ev_sha = compute_ev_rag_ids_sha256(passages)
        emb_in_sha = compute_embed_inputs_sha256(passages, fp)
        return cls(fp, emb, ev_sha, emb_in_sha, hash_npy_array(emb), corpus_sha256, ev_ids)

    def save_deterministic(
        self, npz_path: Path | str, meta_path: Path | str, *, corpus_sha256: str | None = None
    ) -> vc.LegalVectorMeta:
        """Write deterministic ``.npz`` and ``.meta.json`` snapshots and return metadata."""
        c_sha = self._corpus_sha if corpus_sha256 is None else corpus_sha256
        if not vc.is_hex_digest(c_sha):
            raise _IE("corpus_sha256 must be a 64-char lowercase hex digest.")
        arc_sha = save_deterministic_npz(npz_path, {"embeddings": self._emb})
        meta = vc.LegalVectorMeta(
            fingerprint=self._fp, corpus_sha256=c_sha, passage_count=self.passage_count,
            ev_rag_ids_sha256=self._ev_sha, embed_inputs_sha256=self._embed_inputs_sha,
            embeddings_npy_sha256=self._emb_sha, archive_sha256=arc_sha,
        )  # fmt: skip
        js = json.dumps(meta.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False)
        _atomic_write_bytes(Path(meta_path), f"{js}\n".encode())
        self._corpus_sha, self._meta = c_sha, meta
        return meta

    def verify_passages(self, passages: Sequence[LegalPassage]) -> tuple[str, ...]:
        """Verify ``passages`` match count, ``ev_rag_ids_sha256``, and ``embed_inputs_sha256``."""
        ev_ids, ev_sha = compute_ev_rag_ids_sha256(passages)
        got = (len(passages), ev_sha, compute_embed_inputs_sha256(passages, self._fp))
        if got != (self.passage_count, self._ev_sha, self._embed_inputs_sha):
            raise _IE("Legal vector passage count, ev_rag_ids, or embed_inputs mismatch.")
        return ev_ids

    @classmethod
    def load_verified(
        cls, npz_path: Path | str, meta_path: Path | str, *,
        passages: Sequence[LegalPassage] | None = None,
        expected_corpus_sha256: str | None = None, expected_fingerprint: _FP | None = None,
    ) -> LegalVectorIndex:  # fmt: skip
        """Load and tamper-verify a persisted ``.npz`` + ``.meta.json`` legal vector snapshot."""
        npz_p, meta_p = Path(npz_path), Path(meta_path)
        if not (npz_p.is_file() and meta_p.is_file()):
            raise _UE(f"Missing legal vector snapshot files: {npz_p}, {meta_p}")
        try:
            meta = vc.LegalVectorMeta.model_validate_json(meta_p.read_text(encoding="utf-8"))
            raw_npz = npz_p.read_bytes()
        except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
            raise _IE(f"Invalid legal vector metadata or unreadable archive: {exc}") from exc
        bad_fp = expected_fingerprint is not None and meta.fingerprint != expected_fingerprint
        bad_c = expected_corpus_sha256 is not None and meta.corpus_sha256 != expected_corpus_sha256
        if bad_fp or bad_c or hashlib.sha256(raw_npz).hexdigest() != meta.archive_sha256:
            raise _IE("Legal vector snapshot fingerprint, corpus_sha256, or archive mismatch.")
        emb = _load_embeddings_from_npz(raw_npz, meta)
        idx = cls(
            meta.fingerprint, emb, meta.ev_rag_ids_sha256, meta.embed_inputs_sha256,
            meta.embeddings_npy_sha256, meta.corpus_sha256, (), meta,
        )  # fmt: skip
        if passages is not None:
            idx._ev_ids = idx.verify_passages(passages)
        return idx

    def verify_compatible_embedder(self, embedder: vc.QueryEmbedder) -> None:
        """Raise ``LegalVectorIntegrityError`` if ``embedder`` has a different fingerprint."""
        if embedder.fingerprint != self._fp:
            raise _IE("QueryEmbedder fingerprint does not match LegalVectorIndex fingerprint.")

    def search(self, query: str, *, embedder: vc.QueryEmbedder) -> NDArray[np.float32]:
        """Encode ``query`` with ``embedder`` and return cosine similarity scores ``(N,)``."""
        self.verify_compatible_embedder(embedder)
        if not isinstance(q_raw := embedder.encode_queries([query]), np.ndarray):
            raise _IE("QueryEmbedder.encode_queries must return a NumPy ndarray.")
        q_mat = _check_unit_vecs(q_raw, 1, self._fp.dimension)
        scores = (self._emb @ q_mat[0]).astype(_F4, copy=False)
        if scores.shape != (self.passage_count,) or not bool(np.all(np.isfinite(scores))):
            raise _IE("Vector similarity search produced non-finite or invalid scores.")
        return scores


@functools.lru_cache(maxsize=1)
def _default_corpus_digests() -> tuple[str | None, str | None]:
    try:
        raw_b = _DEFAULT_CHUNKS_PATH.read_bytes()
        raw = json.loads(raw_b.decode("utf-8"))
        items = raw["passages"] if isinstance(raw, dict) else raw
        p_sha = (
            compute_passage_inputs_sha256([LegalPassage.model_validate(x) for x in items])
            if isinstance(items, list) and items else None
        )  # fmt: skip
        return hashlib.sha256(raw_b).hexdigest(), p_sha
    except (OSError, UnicodeDecodeError, ValueError):
        return None, None


type _MetaOpt = vc.LegalVectorMeta | None


def _meta_ok(m: _MetaOpt, n: int, ein: str, fp: _FP) -> bool:
    return bool(m and (m.passage_count, m.embed_inputs_sha256, m.fingerprint) == (n, ein, fp))


def _vec_meta(ip: Path | None, mp: Path | None) -> tuple[Path, Path | None, _MetaOpt]:
    r_ip, d_mp = ip or vc.DEFAULT_LEGAL_VECTORS_PATH, vc.DEFAULT_LEGAL_VECTORS_META_PATH
    try:
        r_mp = mp or (d_mp if ip is None else r_ip.with_suffix(".meta.json"))
    except ValueError:
        return r_ip, None, None
    try:
        return r_ip, r_mp, vc.LegalVectorMeta.model_validate_json(r_mp.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return r_ip, r_mp, None


def _init_vector_token(
    mode: vc.LegalRetrievalMode, ps: Sequence[LegalPassage], p_sha: str,
    vi: LegalVectorIndex | None, paths: tuple[Path | None, Path | None], fp: _FP, has_emb: bool,
) -> str:  # fmt: skip
    if mode == "bm25":
        return "none"
    if vi is not None:
        return f"idx:{vi.embeddings_npy_sha256}:{vi.embed_inputs_sha256}"
    ein, (r_ip, r_mp, m) = compute_embed_inputs_sha256(ps, fp), _vec_meta(*paths)
    exp, is_def = paths != (None, None), p_sha == _default_corpus_digests()[1]
    if m and _meta_ok(m, len(ps), ein, fp) and (exp or is_def):
        return f"meta:{m.embeddings_npy_sha256}:{m.embed_inputs_sha256}"
    if exp:
        for p in (r_mp, r_ip):
            with contextlib.suppress(OSError):
                if p is not None and p.is_file():
                    return f"file:{hashlib.sha256(p.read_bytes()).hexdigest()}"
        return f"path:{r_ip}"
    return f"build:{ein}" if has_emb else f"default:{r_ip}"


def _compute_cache_descriptor(
    mode: vc.LegalRetrievalMode, min_s: float, def_min: float, ps: Sequence[LegalPassage],
    p_sha: str, vi: LegalVectorIndex | None, paths: tuple[Path | None, Path | None],
    emb: vc.QueryEmbedder | None, cfg: vc.HybridRetrievalConfig,
) -> str:  # fmt: skip
    if isinstance(min_s, bool) or not math.isfinite(min_s):
        raise ValueError("min_score must be a finite number.")
    min_f = float(min_s) + 0.0
    if mode == "bm25" and min_f == def_min and p_sha == _default_corpus_digests()[1]:
        return "bm25:default"
    fp = emb.fingerprint if emb else vc.DEFAULT_PINNED_E5_MODEL.fingerprint
    tok = _init_vector_token(mode, ps, p_sha, vi, paths, fp, emb is not None)
    raw = "\n".join((mode, min_f.hex(), p_sha, tok, fp.model_dump_json(), cfg.model_dump_json()))
    return f"{mode}:{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


def _resolve_vector_index(
    ps: Sequence[LegalPassage], p_sha: str, mode: vc.LegalRetrievalMode,
    vi: LegalVectorIndex | None, paths: tuple[Path | None, Path | None],
    emb: vc.QueryEmbedder | None, corpus_sha: str | None = None, *, require_snapshot: bool = False,
) -> tuple[LegalVectorIndex, vc.QueryEmbedder]:  # fmt: skip
    inj, r_emb = emb is not None, emb or OnnxMultilingualE5Embedder.from_local_dir()
    fp = r_emb.fingerprint
    if vi is not None:
        vi.verify_compatible_embedder(r_emb)
        vi.verify_passages(ps)
        return vi, r_emb
    ip, mp, m = _vec_meta(*paths)
    if mp is None:
        raise _UE(f"Invalid legal vector index path ({ip}) for {mode}.")
    ein, is_def = compute_embed_inputs_sha256(ps, fp), p_sha == _default_corpus_digests()[1]
    ok = bool(
        is_def and m and _meta_ok(m, len(ps), ein, fp)
        and (corpus_sha is None or m.corpus_sha256 == corpus_sha)
    )  # fmt: skip
    must = require_snapshot or paths != (None, None)
    if must or (ip.is_file() and (ok or (not inj and mp.is_file()))):
        idx = LegalVectorIndex.load_verified(
            ip, mp, passages=ps, expected_corpus_sha256=corpus_sha, expected_fingerprint=fp
        )
        idx.verify_compatible_embedder(r_emb)
        return idx, r_emb
    if inj:
        return LegalVectorIndex.build_from_passages(ps, embedder=r_emb), r_emb
    raise _UE(f"Missing legal vector snapshot ({ip}) for {mode}.")


__all__ = [
    "LegalVectorIndex", "compute_embed_inputs_sha256", "compute_ev_rag_ids_sha256",
    "compute_passage_inputs_sha256", "save_deterministic_npz",
]  # fmt: skip
