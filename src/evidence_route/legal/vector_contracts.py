"""Frozen contracts, model fingerprint, and text normalization for v3.5 vector retrieval."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Annotated, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import AfterValidator, Field, StrictInt, field_validator, model_validator

from evidence_route.contracts import ContractModel, LegalPassage, NonEmptyStr
from evidence_route.legal.titles import STATUTORY_ARTICLE_TITLES
from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace

LegalRetrievalMode = Literal["bm25", "vector", "hybrid"]
VALID_LEGAL_RETRIEVAL_MODES: tuple[LegalRetrievalMode, ...] = ("bm25", "vector", "hybrid")
E5_MODEL_ID, E5_DIMENSION, E5_MAX_LENGTH = "intfloat/multilingual-e5-small", 384, 512
PASSAGE_EMBED_FORMAT_VERSION = "v3.5-hier-1"
DEFAULT_LEGAL_VECTORS_PATH = Path(__file__).resolve().parents[3] / "data/replay/legal_vectors.npz"
DEFAULT_LEGAL_VECTORS_META_PATH = DEFAULT_LEGAL_VECTORS_PATH.with_suffix(".meta.json")


class LegalVectorError(RuntimeError):
    """Base error for local legal vector indexing and embedding operations."""


class LegalVectorIntegrityError(LegalVectorError):
    """Raised when model files, shards, or vector snapshot integrity checks fail."""


class LegalVectorUnavailableError(LegalVectorError):
    """Raised when required local model files or precomputed query vectors are missing."""


def is_hex_digest(value: str, *, length: int = 64) -> bool:
    """Return True if ``value`` is a lowercase hexadecimal digest of exact ``length``."""
    return len(value) == length > 0 and all(("0" <= c <= "9") or ("a" <= c <= "f") for c in value)


def _require_hex(value: str, *, length: int) -> str:
    if not is_hex_digest(value, length=length):
        raise ValueError(f"Expected {length}-char lowercase hex digest.")
    return value


def _validate_relpath(p: str) -> str:
    bad = not p or p != p.strip() or p[0] in ("/", "\\") or (len(p) >= 2 and p[1] == ":")
    if bad or "\\" in p or any(seg in ("", ".", "..") for seg in p.split("/")):
        raise ValueError(f"Invalid relative POSIX path: {p!r}.")
    return p


Hex40Str = Annotated[NonEmptyStr, AfterValidator(partial(_require_hex, length=40))]
Hex64Str = Annotated[NonEmptyStr, AfterValidator(partial(_require_hex, length=64))]
RelPathStr = Annotated[NonEmptyStr, AfterValidator(_validate_relpath)]


class EmbedderFingerprint(ContractModel):
    model_id: NonEmptyStr = E5_MODEL_ID
    model_revision: Hex40Str
    onnx_relpath: RelPathStr
    onnx_sha256: Hex64Str
    external_shards: tuple[tuple[RelPathStr, Hex64Str], ...] = ()
    tokenizer_relpath: RelPathStr
    tokenizer_sha256: Hex64Str
    dimension: StrictInt = Field(default=E5_DIMENSION, ge=1)
    max_length: StrictInt = Field(default=E5_MAX_LENGTH, ge=8)
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    passage_format_version: NonEmptyStr = PASSAGE_EMBED_FORMAT_VERSION

    @field_validator("external_shards")
    @classmethod
    def _unique_shards(cls, v: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
        if len({p for p, _ in v}) != len(v):
            raise ValueError("external_shards contains duplicate relpaths.")
        return v


class PinnedModelSpec(ContractModel):
    fingerprint: EmbedderFingerprint
    repo_url: NonEmptyStr = "https://huggingface.co/intfloat/multilingual-e5-small"


DEFAULT_PINNED_E5_MODEL = PinnedModelSpec(
    fingerprint=EmbedderFingerprint(
        model_revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        onnx_relpath="onnx/model.onnx", tokenizer_relpath="onnx/tokenizer.json",
        onnx_sha256="ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
        tokenizer_sha256="0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
)  # fmt: skip


class LegalVectorMeta(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    fingerprint: EmbedderFingerprint
    dtype: Literal["float32"] = "float32"
    normalized_l2: Literal[True] = True
    corpus_sha256: Hex64Str
    passage_count: StrictInt = Field(ge=1)
    ev_rag_ids_sha256: Hex64Str
    embed_inputs_sha256: Hex64Str
    embeddings_npy_sha256: Hex64Str
    archive_sha256: Hex64Str


class QueryVectorFixtureMeta(ContractModel):
    schema_version: Literal["1.0"] = "1.0"
    fingerprint: EmbedderFingerprint
    query_count: StrictInt = Field(ge=1)
    query_hashes_sha256: Hex64Str
    embeddings_npy_sha256: Hex64Str
    archive_sha256: Hex64Str


class HybridRetrievalConfig(ContractModel):
    rrf_k: StrictInt = Field(default=60, ge=1, le=500)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=10.0, allow_inf_nan=False)
    vector_weight: float = Field(default=1.0, ge=0.0, le=10.0, allow_inf_nan=False)
    candidate_pool_size: StrictInt = Field(default=20, ge=1, le=50)
    min_vector_score: float = Field(default=0.805, gt=0.0, lt=1.0, allow_inf_nan=False)
    min_vector_dense_rescue: float = Field(default=0.850, gt=0.0, lt=1.0, allow_inf_nan=False)
    min_bm25_lexical_support: float = Field(default=0.22, ge=0.0, le=2.0, allow_inf_nan=False)
    min_vector_margin_over_median: float = Field(default=0.060, ge=0.0, lt=1.0, allow_inf_nan=False)
    doc_conflict_penalty: float = Field(default=0.08, ge=0.0, le=0.5, allow_inf_nan=False)
    article_conflict_penalty: float = Field(default=0.05, ge=0.0, le=0.5, allow_inf_nan=False)
    populate_parent_context: bool = True

    @model_validator(mode="after")
    def _validate_bounds(self) -> HybridRetrievalConfig:
        if self.bm25_weight + self.vector_weight <= 0.0:
            raise ValueError("bm25_weight + vector_weight must be > 0.")
        if self.min_vector_score > self.min_vector_dense_rescue:
            raise ValueError("min_vector_score must be <= min_vector_dense_rescue.")
        return self


@runtime_checkable
class QueryEmbedder(Protocol):
    @property
    def fingerprint(self) -> EmbedderFingerprint: ...
    def encode_queries(self, queries: Sequence[str]) -> NDArray[np.float32]: ...
    def encode_passages(self, passages: Sequence[str]) -> NDArray[np.float32]: ...


def _nfc_ws(text: str) -> str:
    return normalize_whitespace(unicodedata.normalize("NFC", text))


def resolve_statutory_parent_context(passage: LegalPassage) -> str:
    """Resolve NFC, whitespace-collapsed statutory parent context capped at 160 chars."""
    if passage.parent_context.strip():
        raw = _nfc_ws(passage.parent_context)
    else:
        doc_id, so_hieu, dieu = map(_nfc_ws, (passage.doc_id, passage.so_hieu, passage.dieu))
        fd = fold_ascii(dieu)
        i = next((k for k, c in enumerate(fd) if c.isdigit()), len(fd))
        j = next((k for k in range(i, len(fd)) if not fd[k].isdigit()), len(fd))
        d_key = fd[i : j + (1 if i < j < len(fd) and "a" <= fd[j] <= "z" else 0)]
        title = STATUTORY_ARTICLE_TITLES.get((normalize_whitespace(fold_ascii(doc_id)), d_key), "")
        head = f"{doc_id} ({so_hieu})" if so_hieu else doc_id
        art = f"Điều {dieu}" if dieu and dieu[0].isdigit() else dieu
        raw = _nfc_ws(f"{head} — {art}" + (f": {title}" if title else ""))
    cut = raw[:160]
    head, sep, _ = cut.rpartition(" ")
    return (head if len(raw) > 160 and raw[160] != " " and sep and head.strip() else cut).rstrip()


def normalize_query_for_embedding(query: str, *, prefix: str = "query: ") -> str:
    """Normalize text with NFC + collapsed whitespace and an idempotent E5 prefix."""
    cleaned, p_trim, step = _nfc_ws(query), prefix.strip(), len(prefix)
    while cleaned and ((step and cleaned[:step] == prefix) or (p_trim and cleaned == p_trim)):
        cleaned = "" if (p_trim and cleaned == p_trim) else cleaned[step:].lstrip()
    return f"{prefix}{cleaned}"


def format_passage_for_embedding(passage: LegalPassage, *, prefix: str = "passage: ") -> str:
    """Format a legal passage deterministically for E5 embedding with an idempotent prefix."""
    ctx = resolve_statutory_parent_context(passage)
    raw = f"{ctx} | {passage.ref}: {passage.quote}" if ctx else f"{passage.ref}: {passage.quote}"
    return normalize_query_for_embedding(raw, prefix=prefix)
