"""Local ONNX multilingual-E5 embedder and precomputed query-vector embedder."""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer

from evidence_route.legal import vector_contracts as vc
from evidence_route.legal.onnx_inspect import _scan_onnx_external_data_locations

if TYPE_CHECKING:
    from onnxruntime import InferenceSession as _Sess

type _FP = vc.EmbedderFingerprint
_IE, _UE = vc.LegalVectorIntegrityError, vc.LegalVectorUnavailableError
_LOCAL_DIR = Path(__file__).resolve().parents[3] / "models" / "multilingual-e5-small-onnx"
_SHARED_DIR = Path("D:/multi-agent-assistant/models/multilingual-e5-small-onnx")
_ENV_DIR, _BATCH, _F4 = "EVIDENCE_ROUTE_EMBED_MODEL_DIR", 32, np.dtype("<f4")


def resolve_default_embed_model_dir() -> Path:
    """Resolve local ONNX E5 model directory from env, repo, or shared fallback."""
    if env_val := os.environ.get(_ENV_DIR, "").strip():
        return Path(env_val)
    return _SHARED_DIR if not _LOCAL_DIR.is_dir() and _SHARED_DIR.is_dir() else _LOCAL_DIR


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def hash_string_lines(items: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def hash_npy_array(arr: NDArray[Any]) -> str:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _check_unit_vecs(arr: NDArray[Any], rows: int, dim: int) -> NDArray[np.float32]:
    if arr.ndim != 2 or arr.shape != (rows, dim) or arr.dtype != _F4 or not arr.flags.c_contiguous:
        raise _IE(f"Invalid embeddings shape/dtype/layout: {arr.shape}, {arr.dtype}.")
    if rows > 0:
        norms = np.linalg.norm(arr, ord=2, axis=1)
        if not bool(np.all(np.isfinite(arr)) and np.all((norms >= 0.999) & (norms <= 1.001))):
            raise _IE("Embeddings failed finite/unit L2-norm check.")
    return arr


def _check_manifest(root: Path, root_res: Path, fp: _FP) -> None:
    if not (mp := root / "model_manifest.json").is_file():
        return
    try:
        d = json.loads(mp.read_text("utf-8")) if mp.resolve().is_relative_to(root_res) else None
    except Exception as exc:
        raise _IE(f"Invalid model_manifest.json: {exc}") from exc
    bad = not isinstance(d, dict) or d.get("model_revision") not in (None, fp.model_revision)
    if bad or (isinstance(d, dict) and d.get("model_id") not in (None, fp.model_id)):
        raise _IE("Local model manifest invalid or revision/model_id mismatch.")


def _verify_model_files(root: Path, fp: _FP) -> tuple[Path, Path]:
    onnx_p, tok_p = root / fp.onnx_relpath, root / fp.tokenizer_relpath
    if not (root.is_dir() and onnx_p.is_file() and tok_p.is_file()):
        raise _UE(f"Missing local embedding model directory or pinned files in {root}")
    root_res = root.resolve()
    if not (onnx_p.resolve().is_relative_to(root_res) and tok_p.resolve().is_relative_to(root_res)):
        raise _IE("Model artifact path escapes model root directory.")
    _check_manifest(root, root_res, fp)
    if hashlib.sha256(onnx_bytes := onnx_p.read_bytes()).hexdigest() != fp.onnx_sha256:
        raise _IE("ONNX model SHA-256 mismatch.")
    p_dir = PurePosixPath(fp.onnx_relpath).parent
    locs = _scan_onnx_external_data_locations(onnx_bytes)
    if {(p_dir / x).as_posix() for x in locs} != {rel for rel, _ in fp.external_shards}:
        raise _IE("ONNX external shards do not match pinned fingerprint.")
    for rel, sha in fp.external_shards:
        s = root / rel
        if not (s.is_file() and s.resolve().is_relative_to(root_res)) or _sha256_file(s) != sha:
            raise _IE(f"Missing, unsafe, or corrupted ONNX external shard: {rel!r}.")
    if _sha256_file(tok_p) != fp.tokenizer_sha256:
        raise _IE("Tokenizer SHA-256 mismatch.")
    return onnx_p, tok_p


class OnnxMultilingualE5Embedder:
    """Air-gapped local ONNX embedder implementing ``QueryEmbedder`` with SHA-256 verification."""

    def __init__(self, fp: _FP, sess: _Sess, tok: Tokenizer, pad: int, tids: bool) -> None:
        self._fp, self._sess, self._tok, self._pad_id, self._has_tids = fp, sess, tok, pad, tids

    @property
    def fingerprint(self) -> _FP:
        return self._fp

    @classmethod
    def from_local_dir(
        cls, model_dir: Path | str | None = None, *, expected_fingerprint: _FP | None = None,
        deterministic_threads: bool = True,
    ) -> OnnxMultilingualE5Embedder:  # fmt: skip
        import onnxruntime as ort

        fp = expected_fingerprint or vc.DEFAULT_PINNED_E5_MODEL.fingerprint
        root = Path(model_dir) if model_dir is not None else resolve_default_embed_model_dir()
        onnx_p, tok_p = _verify_model_files(root, fp)
        try:
            tok, opts = Tokenizer.from_file(str(tok_p)), ort.SessionOptions()
            tok.enable_truncation(max_length=fp.max_length)
            tok.no_padding()
            if deterministic_threads:
                opts.intra_op_num_threads = opts.inter_op_num_threads = 1
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            sess = ort.InferenceSession(str(onnx_p), opts, ["CPUExecutionProvider"])
        except Exception as exc:
            raise _IE(f"Failed to initialize ONNX embedder: {exc}") from exc
        pad = p if (p := tok.token_to_id("<pad>")) is not None else tok.token_to_id("[PAD]")
        inputs = {inp.name: True for inp in sess.get_inputs()}
        if pad is None or not (inputs.get("input_ids") and inputs.get("attention_mask")):
            raise _IE("Tokenizer missing <pad>/[PAD] or ONNX missing input_ids/attention_mask.")
        return cls(fp, sess, tok, int(pad), bool(inputs.get("token_type_ids")))

    def encode_queries(self, queries: Sequence[str]) -> NDArray[np.float32]:
        return self._encode(queries, self._fp.query_prefix)

    def encode_passages(self, passages: Sequence[str]) -> NDArray[np.float32]:
        return self._encode(passages, self._fp.passage_prefix)

    def _encode(self, texts: Sequence[str], pfx: str) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self._fp.dimension), dtype=_F4)
        norm = [vc.normalize_query_for_embedding(t, prefix=pfx) for t in texts]
        parts = [self._encode_batch(norm[i : i + _BATCH]) for i in range(0, len(norm), _BATCH)]
        return parts[0] if len(parts) == 1 else np.ascontiguousarray(np.vstack(parts), dtype=_F4)

    def _encode_batch(self, batch: Sequence[str]) -> NDArray[np.float32]:
        encs = self._tok.encode_batch(list(batch))
        n, seq = len(encs), max((len(e.ids) for e in encs), default=0)
        if seq == 0:
            raise _IE("Tokenizer produced zero tokens for batch.")
        ids, mask = np.full((n, seq), self._pad_id, np.int64), np.zeros((n, seq), np.int64)
        feeds: dict[str, NDArray[np.int64]] = {"input_ids": ids, "attention_mask": mask}
        if self._has_tids:
            feeds["token_type_ids"] = np.zeros((n, seq), np.int64)
        tids = feeds.get("token_type_ids")
        for i, enc in enumerate(encs):
            ids[i, : (k := len(enc.ids))], mask[i, :k] = enc.ids, enc.attention_mask
            if tids is not None and len(enc.type_ids) == k:
                tids[i, :k] = enc.type_ids
        outputs = self._sess.run(None, feeds)
        raw = np.asarray(outputs[0], np.float32) if outputs else np.empty(0, np.float32)
        if raw.ndim == 3 and raw.shape[:2] == (n, seq):
            w = mask.astype(np.float32)
            pooled = (raw * w[:, :, None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
        elif raw.ndim == 2:
            pooled = raw
        else:
            raise _IE(f"Unexpected ONNX output shape {raw.shape}.")
        norms = np.maximum(np.linalg.norm(pooled, ord=2, axis=1, keepdims=True), 1e-12)
        return _check_unit_vecs(np.ascontiguousarray(pooled / norms, _F4), n, self._fp.dimension)


class PrecomputedQueryEmbedder:
    """Verified offline query-vector fixture embedder implementing ``QueryEmbedder``."""

    def __init__(self, fp: _FP, vecs: dict[str, NDArray[np.float32]]) -> None:
        self._fp, self._vectors = fp, vecs

    @property
    def fingerprint(self) -> _FP:
        return self._fp

    @classmethod
    def from_files(
        cls, npz_path: Path | str, meta_path: Path | str, *, expected_fingerprint: _FP | None = None
    ) -> PrecomputedQueryEmbedder:
        npz_p, meta_p = Path(npz_path), Path(meta_path)
        if not (npz_p.is_file() and meta_p.is_file()):
            raise _UE("Missing precomputed query vector fixture files.")
        raw_npz = npz_p.read_bytes()
        try:
            meta = vc.QueryVectorFixtureMeta.model_validate_json(meta_p.read_text("utf-8"))
            with np.load(io.BytesIO(raw_npz), allow_pickle=False) as arc:
                h_arr, e_arr = np.asarray(arc["query_hashes"]), np.asarray(arc["embeddings"])
        except Exception as exc:
            raise _IE(f"Invalid query vector fixture: {exc}") from exc
        bad_fp = expected_fingerprint is not None and meta.fingerprint != expected_fingerprint
        if bad_fp or hashlib.sha256(raw_npz).hexdigest() != meta.archive_sha256:
            raise _IE("Query vector fixture fingerprint or archive SHA-256 mismatch.")
        hashes = [str(x) for x in h_arr] if h_arr.ndim == 1 and h_arr.dtype.kind == "U" else []
        bad_h = len(hashes) != meta.query_count or not all(vc.is_hex_digest(h) for h in hashes)
        if bad_h or any(hashes[i] >= hashes[i + 1] for i in range(len(hashes) - 1)):
            raise _IE("query_hashes invalid, unsorted, or mismatched count.")
        emb = _check_unit_vecs(e_arr, meta.query_count, meta.fingerprint.dimension)
        ok_sha = hash_string_lines(hashes) == meta.query_hashes_sha256
        if not ok_sha or hash_npy_array(emb) != meta.embeddings_npy_sha256:
            raise _IE("Query vector fixture hash digest mismatch.")
        emb.setflags(write=False)
        return cls(meta.fingerprint, {h: emb[i] for i, h in enumerate(hashes)})

    def encode_queries(self, queries: Sequence[str]) -> NDArray[np.float32]:
        if not queries:
            return np.empty((0, self._fp.dimension), dtype=_F4)
        rows, pfx = [], self._fp.query_prefix
        for q in queries:
            raw_q = vc.normalize_query_for_embedding(q, prefix=pfx).encode("utf-8")
            if (vec := self._vectors.get(key := hashlib.sha256(raw_q).hexdigest())) is None:
                raise _UE(f"Query missing from fixture (key={key[:12]}).")
            rows.append(vec)
        return np.ascontiguousarray(np.vstack(rows), dtype=_F4)

    def encode_passages(self, passages: Sequence[str]) -> NDArray[np.float32]:
        raise _UE("PrecomputedQueryEmbedder supports pre-encoded queries only.")
