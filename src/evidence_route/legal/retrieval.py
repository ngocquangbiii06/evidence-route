"""Legal retrieval backends (HTTP trust-layer-rag adapter and offline BM25 store)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from evidence_route.contracts import LegalPassage
from evidence_route.legal import hybrid as _hy
from evidence_route.legal import vector_contracts as _vc
from evidence_route.legal import vector_index as _vi
from evidence_route.legal.scoring import (
    _COMPOUND_ID_RE,
    _DEFAULT_MIN_SCORE,
    _QUERY_ARTICLE_RE,
    _QUERY_DIEM_RE,
    _REF_ARTICLE_RE,
    _bigrams,
    _IndexedPassage,
    _normalize_legal_query,
    _QueryFeatures,
    _tokenize_with_accents,
    build_indexed_passage,
    score_indexed_passage,
)
from evidence_route.legal.validation import LOCKED_CORPUS, is_fictional_vimay
from evidence_route.legal.vector_index import LegalVectorIndex
from evidence_route.shared.text_norm import fold_ascii, fold_keep_d_bar, normalize_whitespace

DEFAULT_LEGAL_CHUNKS_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "replay" / "legal_chunks.json"
)

_SEARCH_LIST_KEYS = ("hits", "results", "passages", "chunks", "citations", "sources")
_ASK_LIST_KEYS = ("citations", "passages", "hits", "results", "chunks", "sources")


@runtime_checkable
class LegalBackend(Protocol):
    """Async backend interface for retrieving grounded legal passages."""

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]: ...


def _pick_str(item: dict[str, Any], meta: dict[str, Any], *keys: str) -> str:
    for key in keys:
        for mapping in (item, meta):
            val = mapping.get(key)
            if val is None or isinstance(val, bool):
                continue
            if isinstance(val, int | str):
                text = str(val).strip()
                if text:
                    return text
    return ""


def _resolve_doc_and_article(raw_ref: str, doc_id: str, dieu: str) -> tuple[str, str]:
    if not doc_id and raw_ref:
        doc_id = raw_ref.split(":", 1)[0].strip() if ":" in raw_ref else raw_ref.split()[0].strip()
    if not dieu and raw_ref:
        art_match = _REF_ARTICLE_RE.search(raw_ref)
        if art_match:
            dieu = art_match.group(1).strip()
        elif ":" in raw_ref:
            dieu = raw_ref.split(":", 1)[1].strip()
    return doc_id, dieu


def _format_passage_ref(raw_ref: str, doc_id: str, dieu: str, khoan: str, diem: str) -> str:
    if raw_ref:
        return raw_ref
    ref_parts = [f"{doc_id}:{dieu}"]
    if khoan:
        khoan_norm = fold_ascii(khoan)
        ref_parts.append(khoan if khoan_norm.startswith("khoan") else f"khoản {khoan}")
    if diem:
        diem_norm = fold_ascii(diem)
        ref_parts.append(diem if diem_norm.startswith("diem") else f"điểm {diem}")
    return " ".join(ref_parts)


def _parse_passage_item(item: Any) -> LegalPassage | None:
    if not isinstance(item, dict):
        return None
    raw_meta = item.get("metadata")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}

    item_corpus = item.get("corpus") or meta.get("corpus")
    if (
        isinstance(item_corpus, str)
        and item_corpus.strip()
        and item_corpus.strip().lower() != LOCKED_CORPUS
    ):
        return None

    quote = _pick_str(item, meta, "quote", "text", "content", "snippet", "passage")
    if not quote:
        return None

    raw_ref = _pick_str(item, meta, "ref", "citation", "source_ref")
    doc_id = _pick_str(item, meta, "doc_id", "document_id", "doc")
    dieu = _pick_str(item, meta, "dieu", "article", "section", "heading")
    khoan = _pick_str(item, meta, "khoan", "clause")
    diem = _pick_str(item, meta, "diem", "point")
    so_hieu = _pick_str(item, meta, "so_hieu", "doc_number", "document_number")
    parent_context = _pick_str(item, meta, "parent_context")

    doc_id, dieu = _resolve_doc_and_article(raw_ref, doc_id, dieu)
    if not doc_id or not dieu:
        return None
    if is_fictional_vimay(doc_id) or (raw_ref and is_fictional_vimay(raw_ref)):
        return None

    ref = _format_passage_ref(raw_ref, doc_id, dieu, khoan, diem)
    return LegalPassage(
        doc_id=doc_id,
        ref=ref,
        dieu=dieu,
        khoan=khoan,
        diem=diem,
        so_hieu=so_hieu,
        parent_context=parent_context,
        quote=quote,
    )


def _dedupe_passages(passages: Sequence[LegalPassage], top_k: int) -> list[LegalPassage]:
    seen: set[tuple[str, str]] = set()
    unique: list[LegalPassage] = []
    for passage in passages:
        key = (passage.ref, passage.quote)
        if key in seen:
            continue
        seen.add(key)
        unique.append(passage)
        if len(unique) >= top_k:
            break
    return unique


class HttpLegalBackend:
    """HTTP adapter for ``trust-layer-rag`` with ``corpus="legal"`` strictly locked."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        endpoint: Literal["/search", "/ask", "search", "ask"] = "/search",
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must be a non-empty string.")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive.")

        normalized_endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        if normalized_endpoint not in {"/search", "/ask"}:
            raise ValueError(f"endpoint must be '/search' or '/ask', got {endpoint!r}.")

        self._base_url = cleaned_url
        self._timeout_s = timeout_s
        self._transport = transport
        self._endpoint = normalized_endpoint

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def endpoint(self) -> str:
        return self._endpoint

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]:
        clean_query = query.strip()
        if not clean_query or top_k <= 0:
            return []

        query_key = "question" if self._endpoint == "/ask" else "query"
        payload: dict[str, Any] = {
            query_key: clean_query,
            "top_k": top_k,
            "corpus": LOCKED_CORPUS,
        }

        url = f"{self._base_url}{self._endpoint}"
        async with httpx.AsyncClient(
            timeout=self._timeout_s,
            transport=self._transport,
        ) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            body = response.json()

        raw_items = self._extract_items(body)
        parsed = [
            passage for item in raw_items if (passage := _parse_passage_item(item)) is not None
        ]
        return _dedupe_passages(parsed, top_k)

    def _extract_items(self, body: Any) -> list[Any]:
        if isinstance(body, list):
            return body
        if not isinstance(body, dict):
            return []

        keys = _ASK_LIST_KEYS if self._endpoint == "/ask" else _SEARCH_LIST_KEYS
        for key in keys:
            candidate = body.get(key)
            if isinstance(candidate, list):
                return candidate
        return []


def _upsert_candidate(
    candidates: dict[tuple[str, str], tuple[float, LegalPassage]],
    passage: LegalPassage,
    score: float,
) -> None:
    key = (passage.ref, passage.quote)
    prev = candidates.get(key)
    if prev is None or score > prev[0]:
        candidates[key] = (score, passage)


class InMemoryLegalBackend:
    """Pure-Python normalized Vietnamese BM25 + token-overlap + ref legal retriever."""

    def __init__(
        self,
        passages: Sequence[LegalPassage],
        *,
        min_score: float = _DEFAULT_MIN_SCORE,
        retrieval_mode: _vc.LegalRetrievalMode = "bm25",
        vector_index: LegalVectorIndex | None = None, vector_index_path: Path | str | None = None,
        vector_meta_path: Path | str | None = None, embedder: _vc.QueryEmbedder | None = None,
        hybrid_config: _vc.HybridRetrievalConfig | None = None,
        allow_in_memory_index_build: bool = False,
    ) -> None:  # fmt: skip
        if min_score < 0:
            raise ValueError("min_score must be non-negative.")
        if retrieval_mode != "bm25" and retrieval_mode != "vector" and retrieval_mode != "hybrid":
            raise ValueError(f"Unsupported retrieval_mode: {retrieval_mode!r}.")

        self._min_score = min_score
        self._passages = tuple(passages)
        self._retrieval_mode: _vc.LegalRetrievalMode = retrieval_mode
        self._vector_index, self._embedder, self._resolved_vector = vector_index, embedder, None
        ip, mp = vector_index_path, vector_meta_path
        p_ip = Path(ip) if ip is not None else None
        self._vec_paths = (p_ip, Path(mp) if mp is not None else None)
        self._hybrid_config = hybrid_config or _vc.HybridRetrievalConfig()
        self._vector_lock, self._source_corpus_sha256 = threading.Lock(), None
        self._allow_in_memory_index_build, self._from_json_file = allow_in_memory_index_build, False
        self._passage_inputs_sha256 = _vi.compute_passage_inputs_sha256(self._passages)
        self._cache_descriptor = _vi._compute_cache_descriptor(
            self._retrieval_mode, self._min_score, _DEFAULT_MIN_SCORE, self._passages,
            self._passage_inputs_sha256, self._vector_index, self._vec_paths,
            self._embedder, self._hybrid_config,
        )  # fmt: skip
        self._indexed: list[_IndexedPassage] = []
        self._doc_freq: Counter[str] = Counter()
        self._known_doc_ids: set[str] = set()
        self._known_so_hieu: set[str] = set()
        self._by_doc_article_clause: dict[tuple[str, str, str], list[LegalPassage]] = {}

        total_length = 0
        for passage in passages:
            entry = build_indexed_passage(passage)
            self._indexed.append(entry)
            if entry.doc_id_norm and entry.article_num and entry.clause_num:
                self._by_doc_article_clause.setdefault(
                    (entry.doc_id_norm, entry.article_num, entry.clause_num), []
                ).append(passage)
            for token in entry.unique_tokens:
                self._doc_freq[token] += 1
            if entry.doc_id_norm:
                self._known_doc_ids.add(entry.doc_id_norm)
            if entry.so_hieu_norm:
                self._known_so_hieu.add(entry.so_hieu_norm)
            total_length += entry.length

        self._avg_len = (total_length / len(self._indexed)) if self._indexed else 1.0

    @classmethod
    def from_json_file(
        cls,
        path: Path | str = DEFAULT_LEGAL_CHUNKS_PATH,
        *,
        min_score: float = _DEFAULT_MIN_SCORE,
        retrieval_mode: _vc.LegalRetrievalMode = "bm25",
        vector_index: LegalVectorIndex | None = None, vector_index_path: Path | str | None = None,
        vector_meta_path: Path | str | None = None, embedder: _vc.QueryEmbedder | None = None,
        hybrid_config: _vc.HybridRetrievalConfig | None = None,
        allow_in_memory_index_build: bool = False,
    ) -> InMemoryLegalBackend:  # fmt: skip
        raw_bytes = Path(path).read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict) and isinstance(raw.get("passages"), list):
            items = raw["passages"]
        else:
            raise ValueError(
                "Legal passages JSON must be a list of LegalPassage objects or "
                "an object containing a 'passages' list."
            )
        passages = [LegalPassage.model_validate(item) for item in items]
        res, def_p = Path(path).resolve(), DEFAULT_LEGAL_CHUNKS_PATH.resolve()
        sib = vector_index_path is None and not allow_in_memory_index_build and res != def_p
        v_ip = res.parent / "legal_vectors.npz" if sib else vector_index_path
        backend = cls(
            passages, min_score=min_score, retrieval_mode=retrieval_mode, vector_index=vector_index,
            vector_index_path=v_ip, vector_meta_path=vector_meta_path, embedder=embedder,
            hybrid_config=hybrid_config, allow_in_memory_index_build=allow_in_memory_index_build,
        )  # fmt: skip
        backend._source_corpus_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        backend._from_json_file = True
        return backend

    @property
    def retrieval_mode(self) -> _vc.LegalRetrievalMode:
        return self._retrieval_mode

    @property
    def cache_descriptor(self) -> str:
        return self._cache_descriptor

    def _ensure_vector_ready(self) -> Any:
        with self._vector_lock:
            if self._resolved_vector is None:
                def_c, def_p = _vi._default_corpus_digests()
                shipped = self._passage_inputs_sha256 == def_p or (
                    self._source_corpus_sha256 is not None and self._source_corpus_sha256 == def_c
                )
                req = self._vec_paths != (None, None) or (
                    not self._allow_in_memory_index_build and (self._from_json_file or shipped)
                )
                idx, emb = _vi._resolve_vector_index(
                    self._passages, self._passage_inputs_sha256, self._retrieval_mode,
                    self._vector_index, self._vec_paths, self._embedder,
                    self._source_corpus_sha256, require_snapshot=req,
                )  # fmt: skip
                g = _hy.build_intra_article_companion_graph(self._indexed)
                self._resolved_vector = (idx, emb, g)
            return self._resolved_vector

    def _idf(self, token: str) -> float:
        n_docs = len(self._indexed)
        df = self._doc_freq.get(token, 0)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _build_query_features(self, query: str) -> _QueryFeatures | None:
        expanded_query, alias_docs = _normalize_legal_query(query)
        q_norm = normalize_whitespace(fold_ascii(expanded_query))
        if not q_norm:
            return None

        q_tokens, q_accented_by_folded = _tokenize_with_accents(expanded_query)
        if not q_tokens:
            return None

        q_tokens_unique = list(dict.fromkeys(q_tokens))
        q_compound_ids = set(_COMPOUND_ID_RE.findall(q_norm))
        q_mentioned_docs = (
            {
                doc_id
                for doc_id in self._known_doc_ids
                if re.search(rf"\b{re.escape(doc_id)}\b", q_norm)
            }
            | {
                so_hieu
                for so_hieu in self._known_so_hieu
                if so_hieu in q_compound_ids or so_hieu in q_norm
            }
            | (alias_docs & self._known_doc_ids)
        )
        return _QueryFeatures(
            q_norm=q_norm,
            q_compound_ids=q_compound_ids,
            q_tokens_unique=q_tokens_unique,
            q_accented_by_folded=q_accented_by_folded,
            q_bigrams=_bigrams(q_tokens),
            q_mentioned_docs=q_mentioned_docs,
            q_mentioned_articles=set(_QUERY_ARTICLE_RE.findall(q_norm)),
            q_mentioned_diems=set(_QUERY_DIEM_RE.findall(fold_keep_d_bar(expanded_query))),
            ideal_bm25=sum(self._idf(tok) for tok in q_tokens_unique),
        )

    def _expand_intra_article_siblings(
        self,
        primary_scored: list[tuple[float, _IndexedPassage]],
    ) -> dict[tuple[str, str], tuple[float, LegalPassage]]:
        top_score = primary_scored[0][0]
        candidates: dict[tuple[str, str], tuple[float, LegalPassage]] = {}
        for score, entry in primary_scored:
            _upsert_candidate(candidates, entry.passage, score)

        expand_floor = max(self._min_score, top_score * 0.70)
        expanded_parents = 0
        for parent_score, parent_entry in primary_scored:
            if parent_score < expand_floor or expanded_parents >= 2:
                break
            if not parent_entry.intra_article_clauses or not parent_entry.article_num:
                continue
            expanded_parents += 1
            for offset, target_clause in enumerate(parent_entry.intra_article_clauses):
                siblings = self._by_doc_article_clause.get(
                    (parent_entry.doc_id_norm, parent_entry.article_num, target_clause),
                    (),
                )
                sib_score = min(parent_score - 1e-4, parent_score * 0.92) - (1e-6 * offset)
                for sib in siblings:
                    _upsert_candidate(candidates, sib, sib_score)
        return candidates

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]:
        if not self._indexed or top_k <= 0 or (qf := self._build_query_features(query)) is None:
            return []

        if self._retrieval_mode != "bm25":
            if _hy.is_unanchored_out_of_scope_domain(query):
                return []
            vec_idx, emb, graph = self._ensure_vector_ready()
            return _hy.execute_non_bm25_lookup(
                query, top_k, self._retrieval_mode, self._indexed, qf, self._avg_len,
                self._idf, self._min_score, vec_idx, emb, graph, self._hybrid_config,
            )  # fmt: skip

        primary_scored = [
            (score, entry)
            for entry in self._indexed
            if (score := score_indexed_passage(entry, qf, avg_len=self._avg_len, idf_fn=self._idf))
            >= self._min_score
        ]
        if not primary_scored:
            return []

        primary_scored.sort(
            key=lambda pair: (-pair[0], pair[1].passage.ref, pair[1].passage.doc_id)
        )
        if top_k == 1:
            return [primary_scored[0][1].passage]

        candidate_scores = self._expand_intra_article_siblings(primary_scored)
        top_passage = primary_scored[0][1].passage
        top_key = (top_passage.ref, top_passage.quote)
        remaining = [
            (score, passage) for key, (score, passage) in candidate_scores.items() if key != top_key
        ]
        remaining.sort(key=lambda pair: (-pair[0], pair[1].ref, pair[1].doc_id))
        ordered = [top_passage, *(passage for _, passage in remaining)]
        return _dedupe_passages(ordered, top_k)


__all__ = [
    "DEFAULT_LEGAL_CHUNKS_PATH",
    "HttpLegalBackend",
    "InMemoryLegalBackend",
    "LegalBackend",
    "_dedupe_passages",
    "_parse_passage_item",
]
