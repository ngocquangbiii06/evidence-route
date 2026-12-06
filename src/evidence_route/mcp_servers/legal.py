"""Stdio MCP server and backends for EvidenceRoute legal rule lookup.

Locks every upstream query to ``corpus="legal"`` and enforces pure-rule queries
(rejecting personal-case rulings, receipt IDs, and corpus-override attempts).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from evidence_route.contracts import EvidenceItem, LegalPassage, ToolResult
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
from evidence_route.legal.scoring import _tokenize_content as _tokenize_content
from evidence_route.legal.titles import _STATUTORY_ARTICLE_TITLES as _STATUTORY_ARTICLE_TITLES
from evidence_route.legal.validation import (
    LEGAL_SOURCE_VERSION,
    LOCKED_CORPUS,
    MAX_QUERY_LENGTH,
    MAX_TOP_K,
    MIN_QUERY_LENGTH,
    MIN_TOP_K,
    is_fictional_vimay,
    is_personal_case_query,
    make_legal_evidence_id,
)
from evidence_route.shared.text_norm import fold_ascii, fold_keep_d_bar, normalize_whitespace

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

_SERVER_INSTRUCTIONS = (
    "Read-only legal rule lookup locked to corpus='legal'. Send pure statutory rule "
    "queries only (never personal rulings, receipt IDs, or corpus overrides). Cite "
    "returned EV_RAG_* evidence items verbatim."
)

_SEARCH_LIST_KEYS = ("hits", "results", "passages", "chunks", "citations", "sources")
_ASK_LIST_KEYS = ("citations", "passages", "hits", "results", "chunks", "sources")


@runtime_checkable
class LegalBackend(Protocol):
    """Async backend interface for retrieving grounded legal passages."""

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]: ...


_strip_diacritics = fold_ascii
_fold_keep_d_bar = fold_keep_d_bar
_normalize_whitespace = normalize_whitespace
_is_fictional_vimay = is_fictional_vimay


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


def _parse_passage_item(item: Any) -> LegalPassage | None:
    if not isinstance(item, dict):
        return None
    raw_meta = item.get("metadata")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}

    item_corpus = item.get("corpus") or meta.get("corpus")
    if isinstance(item_corpus, str) and item_corpus.strip():
        if item_corpus.strip().lower() != LOCKED_CORPUS:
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

    if not doc_id and raw_ref:
        if ":" in raw_ref:
            doc_id = raw_ref.split(":", 1)[0].strip()
        else:
            doc_id = raw_ref.split()[0].strip()

    if not dieu and raw_ref:
        art_match = _REF_ARTICLE_RE.search(raw_ref)
        if art_match:
            dieu = art_match.group(1).strip()
        elif ":" in raw_ref:
            dieu = raw_ref.split(":", 1)[1].strip()

    if not doc_id or not dieu:
        return None

    if _is_fictional_vimay(doc_id) or (raw_ref and _is_fictional_vimay(raw_ref)):
        return None

    if raw_ref:
        ref = raw_ref
    else:
        ref_parts = [f"{doc_id}:{dieu}"]
        if khoan:
            khoan_norm = _strip_diacritics(khoan)
            khoan_label = khoan if khoan_norm.startswith("khoan") else f"khoản {khoan}"
            ref_parts.append(khoan_label)
        if diem:
            diem_norm = _strip_diacritics(diem)
            diem_label = diem if diem_norm.startswith("diem") else f"điểm {diem}"
            ref_parts.append(diem_label)
        ref = " ".join(ref_parts)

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

        if self._endpoint == "/ask":
            payload: dict[str, Any] = {
                "question": clean_query,
                "top_k": top_k,
                "corpus": LOCKED_CORPUS,
            }
        else:
            payload = {
                "query": clean_query,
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


class InMemoryLegalBackend:
    """Pure-Python normalized Vietnamese BM25 + token-overlap + ref legal retriever."""

    def __init__(
        self,
        passages: Sequence[LegalPassage],
        *,
        min_score: float = _DEFAULT_MIN_SCORE,
    ) -> None:
        if min_score < 0:
            raise ValueError("min_score must be non-negative.")

        self._min_score = min_score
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
        path: Path | str,
        *,
        min_score: float = _DEFAULT_MIN_SCORE,
    ) -> InMemoryLegalBackend:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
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
        return cls(passages, min_score=min_score)

    def _idf(self, token: str) -> float:
        n_docs = len(self._indexed)
        df = self._doc_freq.get(token, 0)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _score_entry(self, entry: _IndexedPassage, qf: _QueryFeatures) -> float:
        return score_indexed_passage(entry, qf, avg_len=self._avg_len, idf_fn=self._idf)

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]:
        if not self._indexed or top_k <= 0:
            return []

        expanded_query, alias_docs = _normalize_legal_query(query)
        q_norm = _normalize_whitespace(_strip_diacritics(expanded_query))
        if not q_norm:
            return []

        q_tokens, q_accented_by_folded = _tokenize_with_accents(expanded_query)
        if not q_tokens:
            return []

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
        qf = _QueryFeatures(
            q_norm=q_norm,
            q_compound_ids=q_compound_ids,
            q_tokens_unique=q_tokens_unique,
            q_accented_by_folded=q_accented_by_folded,
            q_bigrams=_bigrams(q_tokens),
            q_mentioned_docs=q_mentioned_docs,
            q_mentioned_articles=set(_QUERY_ARTICLE_RE.findall(q_norm)),
            q_mentioned_diems=set(_QUERY_DIEM_RE.findall(_fold_keep_d_bar(expanded_query))),
            ideal_bm25=sum(self._idf(tok) for tok in q_tokens_unique),
        )

        primary_scored: list[tuple[float, _IndexedPassage]] = []
        for entry in self._indexed:
            score = self._score_entry(entry, qf)
            if score >= self._min_score:
                primary_scored.append((score, entry))

        if not primary_scored:
            return []

        primary_scored.sort(
            key=lambda pair: (-pair[0], pair[1].passage.ref, pair[1].passage.doc_id)
        )
        if top_k == 1:
            return [primary_scored[0][1].passage]

        # 1-hop intra-article cross-reference expansion for top primary matches.
        top_score = primary_scored[0][0]
        candidate_scores: dict[tuple[str, str], tuple[float, LegalPassage]] = {}
        for score, entry in primary_scored:
            key = (entry.passage.ref, entry.passage.quote)
            prev = candidate_scores.get(key)
            if prev is None or score > prev[0]:
                candidate_scores[key] = (score, entry.passage)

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
                    key = (sib.ref, sib.quote)
                    prev = candidate_scores.get(key)
                    if prev is None or sib_score > prev[0]:
                        candidate_scores[key] = (sib_score, sib)

        top_passage = primary_scored[0][1].passage
        top_key = (top_passage.ref, top_passage.quote)
        remaining = [
            (score, passage) for key, (score, passage) in candidate_scores.items() if key != top_key
        ]
        remaining.sort(key=lambda pair: (-pair[0], pair[1].ref, pair[1].doc_id))
        ordered = [top_passage, *(passage for _, passage in remaining)]
        return _dedupe_passages(ordered, top_k)


def build_legal_server(
    backend: LegalBackend,
    *,
    default_run_id: str = "run_local",
) -> MCPServer:
    """Build a read-only MCPServer exposing only ``legal_lookup``."""
    clean_default_run_id = default_run_id.strip()
    if not clean_default_run_id:
        raise ValueError("default_run_id must be a non-empty string.")

    server = MCPServer(name="evidence-route-legal", instructions=_SERVER_INSTRUCTIONS)

    @server.tool(annotations=_READ_ONLY_ANNOTATIONS)
    async def legal_lookup(
        query: str,
        top_k: int = 3,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Look up pure Vietnamese legal rules from the locked ``legal`` corpus."""
        clean_query = query.strip()
        if not (MIN_QUERY_LENGTH <= len(clean_query) <= MAX_QUERY_LENGTH):
            raise ToolError(
                f"INVALID_QUERY_LENGTH: query length must be between {MIN_QUERY_LENGTH} and "
                f"{MAX_QUERY_LENGTH} characters (got {len(clean_query)})."
            )
        if isinstance(top_k, bool) or not (MIN_TOP_K <= top_k <= MAX_TOP_K):
            raise ToolError(
                f"INVALID_TOP_K: top_k must be an integer between {MIN_TOP_K} and "
                f"{MAX_TOP_K} (got {top_k!r})."
            )

        if is_personal_case_query(clean_query):
            return ToolResult(
                status="insufficient",
                evidence=[],
                data={
                    "query": clean_query,
                    "corpus": LOCKED_CORPUS,
                    "reason": "pure_rule_query_required",
                },
                warnings=["PURE_RULE_QUERY_REQUIRED"],
            ).model_dump(mode="json")

        try:
            raw_passages = await backend.lookup(clean_query, top_k)
        except httpx.HTTPError as exc:
            return ToolResult(
                status="error",
                evidence=[],
                data={
                    "query": clean_query,
                    "corpus": LOCKED_CORPUS,
                    "error": type(exc).__name__,
                },
                warnings=["LEGAL_BACKEND_ERROR"],
            ).model_dump(mode="json")

        passages = _dedupe_passages(raw_passages, top_k)
        if not passages:
            return ToolResult(
                status="insufficient",
                evidence=[],
                data={"query": clean_query, "corpus": LOCKED_CORPUS},
                warnings=["NO_GROUNDED_LEGAL_CLAUSE"],
            ).model_dump(mode="json")

        effective_run_id = (
            run_id.strip() if (run_id is not None and run_id.strip()) else clean_default_run_id
        )
        items = [
            EvidenceItem(
                evidence_id=make_legal_evidence_id(passage.ref, passage.quote),
                run_id=effective_run_id,
                agent="legal",
                tool="legal_lookup",
                source_ref=passage.ref,
                source_version=LEGAL_SOURCE_VERSION,
                value=passage.ref,
                unit=None,
                quote=passage.quote,
            )
            for passage in passages
        ]
        return ToolResult(
            status="ok",
            evidence=items,
            data={
                "corpus": LOCKED_CORPUS,
                "query": clean_query,
                "passages": [passage.model_dump(mode="json") for passage in passages],
            },
            warnings=[],
        ).model_dump(mode="json")

    return server


def main(argv: list[str] | None = None) -> None:
    """Serve ``legal_lookup`` over stdio MCP."""
    parser = argparse.ArgumentParser(
        description="Serve the read-only EvidenceRoute legal MCP server over stdio."
    )
    parser.add_argument(
        "--passages",
        type=Path,
        default=None,
        help="Path to a JSON file of LegalPassage records for offline InMemoryLegalBackend.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Internal HTTP base URL of trust-layer-rag for HttpLegalBackend.",
    )
    parser.add_argument(
        "--endpoint",
        choices=("/search", "/ask"),
        default="/search",
        help="HTTP endpoint on trust-layer-rag (default: /search).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="HTTP timeout in seconds for HttpLegalBackend (default: 10.0).",
    )
    parser.add_argument(
        "--default-run-id",
        type=str,
        default="run_local",
        help="Default run_id attached to EV_RAG_* evidence items.",
    )
    args = parser.parse_args(argv)

    passages_path = args.passages or (
        Path(env_path) if (env_path := os.getenv("EVIDENCE_ROUTE_LEGAL_PASSAGES")) else None
    )
    base_url = args.base_url or os.getenv("EVIDENCE_ROUTE_LEGAL_URL")

    backend: LegalBackend
    if passages_path is not None:
        backend = InMemoryLegalBackend.from_json_file(passages_path)
    elif base_url:
        backend = HttpLegalBackend(
            base_url=base_url,
            timeout_s=args.timeout,
            endpoint=args.endpoint,
        )
    else:
        backend = InMemoryLegalBackend([])

    build_legal_server(backend, default_run_id=args.default_run_id).run("stdio")


if __name__ == "__main__":
    main()


__all__ = [
    "HttpLegalBackend",
    "InMemoryLegalBackend",
    "LEGAL_SOURCE_VERSION",
    "LOCKED_CORPUS",
    "LegalBackend",
    "LegalPassage",
    "MAX_QUERY_LENGTH",
    "MAX_TOP_K",
    "MIN_QUERY_LENGTH",
    "MIN_TOP_K",
    "build_legal_server",
    "is_personal_case_query",
    "main",
    "make_legal_evidence_id",
]
