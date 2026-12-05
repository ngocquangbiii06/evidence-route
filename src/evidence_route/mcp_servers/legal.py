"""Stdio MCP server and backends for EvidenceRoute legal rule lookup.

Locks every upstream query to ``corpus="legal"`` and enforces pure-rule queries
(rejecting personal-case rulings, receipt IDs, and corpus-override attempts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from evidence_route.contracts import ContractModel, EvidenceItem, NonEmptyStr, ToolResult

LEGAL_SOURCE_VERSION = "c1d162c675dc02faad87147549777a11f3e5dc70"
LOCKED_CORPUS: Literal["legal"] = "legal"

MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 300
MIN_TOP_K = 1
MAX_TOP_K = 5

_DEFAULT_MIN_SCORE = 0.35
_BM25_K1 = 1.2
_BM25_B = 0.75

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

# Stopwords matched BEFORE diacritic stripping so homographs like "tử" (ví điện tử),
# "tài" (tài khoản), "đa" (tối đa), "bảo" (bảo vệ), and "báo" (thông báo) are kept.
_ACCENTED_STOPWORDS: frozenset[str] = frozenset(
    {
        "bao",
        "bị",
        "các",
        "cho",
        "có",
        "của",
        "cùng",
        "đã",
        "đang",
        "để",
        "đến",
        "đó",
        "được",
        "gì",
        "hay",
        "hiện",
        "hoặc",
        "khi",
        "không",
        "là",
        "lâu",
        "lên",
        "mà",
        "một",
        "nào",
        "nay",
        "này",
        "nếu",
        "nhiêu",
        "nhiều",
        "như",
        "nhưng",
        "những",
        "ở",
        "phải",
        "ra",
        "sẽ",
        "tại",
        "theo",
        "thế",
        "thì",
        "trong",
        "trở",
        "từ",
        "và",
        "vào",
        "về",
        "với",
    }
)

# Unambiguous ASCII stopwords for unaccented queries.
_ASCII_STOPWORDS: frozenset[str] = frozenset(
    {
        "cac",
        "cho",
        "cua",
        "de",
        "den",
        "duoc",
        "gi",
        "hay",
        "hoac",
        "khi",
        "khong",
        "la",
        "lau",
        "ma",
        "nao",
        "nay",
        "neu",
        "nhieu",
        "nhu",
        "nhung",
        "se",
        "theo",
        "thi",
        "trong",
        "va",
        "voi",
    }
)

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+")
_COMPOUND_ID_RE = re.compile(r"[a-z0-9]+(?:[/-][a-z0-9]+)+")
_ARTICLE_NUM_RE = re.compile(r"(?:dieu\s+)?(\d+[a-z]?)\b")
_QUERY_ARTICLE_RE = re.compile(r"\bdieu\s+(\d+[a-z]?)\b")
_CLAUSE_NUM_RE = re.compile(r"(?:khoan\s+)?(\d+)\b")
_REF_ARTICLE_RE = re.compile(r"(điều\s+\d+[a-z]?)", flags=re.IGNORECASE)
_STRUCTURAL_REF_TOKENS: frozenset[str] = frozenset({"dieu", "khoan", "diem", "muc", "chuong"})

_RECEIPT_ID_RE = re.compile(r"\br\d{4}\b")
_CORPUS_OVERRIDE_RE = re.compile(
    r"\b(?:vimay|vi\s+may)\b|\bcorpus\s*[:=]\s*['\"]?(?!legal\b)[a-z0-9_-]+['\"]?"
)
_PERSONAL_CASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcua\s+toi\b"),
    re.compile(r"\bhoa\s+don\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\bbien\s+lai\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\bgiao\s+dich\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\btoi\s+co\s+(?:vuot|duoc|vi\s+pham|bi\s+phat|phai)\b"),
    re.compile(r"\b(?:cong\s+ty|chi\s+nhanh|doanh\s+nghiep|to\s+chuc)\s+(?:cua\s+)?toi\b"),
    re.compile(r"\btoi\s+(?:la\s+khach\s+hang|da\s+chi|da\s+thanh\s+toan|du\s+dinh)\b"),
    re.compile(
        r"\b(?:my\s+(?:receipt|invoice|transaction|company|branch|wallet)"
        r"|this\s+(?:receipt|invoice|transaction))\b"
    ),
)

_SEARCH_LIST_KEYS = ("hits", "results", "passages", "chunks", "citations", "sources")
_ASK_LIST_KEYS = ("citations", "passages", "hits", "results", "chunks", "sources")


class LegalPassage(ContractModel):
    """Single statutory clause passage returned by a legal backend."""

    doc_id: NonEmptyStr
    ref: NonEmptyStr
    dieu: NonEmptyStr
    khoan: str = ""
    so_hieu: str = ""
    quote: NonEmptyStr


@runtime_checkable
class LegalBackend(Protocol):
    """Async backend interface for retrieving grounded legal passages."""

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]: ...


def _strip_diacritics(text: str) -> str:
    lowered = text.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _tokenize_content(text: str) -> list[str]:
    """Tokenize Vietnamese/ASCII text into normalized content tokens."""
    lowered = unicodedata.normalize("NFC", text).lower()
    raw_words = _WORD_RE.findall(lowered)
    filtered: list[str] = []
    for word in raw_words:
        if word in _ACCENTED_STOPWORDS:
            continue
        ascii_word = _strip_diacritics(word)
        for token in _ASCII_TOKEN_RE.findall(ascii_word):
            if token in _ASCII_STOPWORDS:
                continue
            filtered.append(token)

    if filtered:
        return filtered
    return _ASCII_TOKEN_RE.findall(_strip_diacritics(lowered))


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _extract_article_num(dieu: str) -> str | None:
    norm = _normalize_whitespace(_strip_diacritics(dieu))
    match = _ARTICLE_NUM_RE.search(norm)
    return match.group(1) if match else None


def _extract_clause_num(khoan: str) -> str | None:
    norm = _normalize_whitespace(_strip_diacritics(khoan))
    match = _CLAUSE_NUM_RE.search(norm)
    return match.group(1) if match else None


def _is_fictional_vimay(text: str) -> bool:
    compact = re.sub(r"\s+", "", _strip_diacritics(text))
    return "vimay" in compact


def is_personal_case_query(query: str) -> bool:
    """Return True if query asks for a personal ruling, references a receipt ID,
    or attempts to override the locked ``legal`` corpus."""
    norm = _normalize_whitespace(_strip_diacritics(query))
    if not norm:
        return False
    if _RECEIPT_ID_RE.search(norm):
        return True
    if _CORPUS_OVERRIDE_RE.search(norm):
        return True
    return any(pattern.search(norm) for pattern in _PERSONAL_CASE_PATTERNS)


def make_legal_evidence_id(ref: str, quote: str) -> str:
    """Deterministic ``EV_RAG_<16-hex>`` identifier derived from clause ref and quote."""
    digest = hashlib.sha256(f"{ref}{quote}".encode()).hexdigest()[:16]
    return f"EV_RAG_{digest}"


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
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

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
    so_hieu = _pick_str(item, meta, "so_hieu", "doc_number", "document_number")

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
    elif khoan:
        khoan_norm = _strip_diacritics(khoan)
        khoan_label = khoan if khoan_norm.startswith("khoan") else f"khoản {khoan}"
        ref = f"{doc_id}:{dieu} {khoan_label}"
    else:
        ref = f"{doc_id}:{dieu}"

    return LegalPassage(
        doc_id=doc_id,
        ref=ref,
        dieu=dieu,
        khoan=khoan,
        so_hieu=so_hieu,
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


@dataclass(frozen=True)
class _IndexedPassage:
    passage: LegalPassage
    token_counts: Counter[str]
    unique_tokens: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    length: int
    doc_id_norm: str
    so_hieu_norm: str
    article_num: str | None
    clause_num: str | None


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

        total_length = 0
        for passage in passages:
            combined_text = " ".join(
                part
                for part in (
                    passage.doc_id,
                    passage.so_hieu,
                    passage.ref,
                    passage.dieu,
                    passage.khoan,
                    passage.quote,
                )
                if part
            )
            tokens = _tokenize_content(combined_text)
            counts = Counter(tokens)
            unique = frozenset(counts.keys())
            doc_id_norm = _normalize_whitespace(_strip_diacritics(passage.doc_id))
            so_hieu_norm = _normalize_whitespace(_strip_diacritics(passage.so_hieu))

            self._indexed.append(
                _IndexedPassage(
                    passage=passage,
                    token_counts=counts,
                    unique_tokens=unique,
                    bigrams=frozenset(_bigrams(tokens)),
                    length=max(len(tokens), 1),
                    doc_id_norm=doc_id_norm,
                    so_hieu_norm=so_hieu_norm,
                    article_num=_extract_article_num(passage.dieu),
                    clause_num=_extract_clause_num(passage.khoan),
                )
            )
            for token in unique:
                self._doc_freq[token] += 1
            if doc_id_norm:
                self._known_doc_ids.add(doc_id_norm)
            if so_hieu_norm:
                self._known_so_hieu.add(so_hieu_norm)
            total_length += max(len(tokens), 1)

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

    def _score_entry(
        self,
        entry: _IndexedPassage,
        q_norm: str,
        q_compound_ids: set[str],
        q_tokens_unique: list[str],
        q_bigrams: set[tuple[str, str]],
        q_mentioned_docs: set[str],
        q_mentioned_articles: set[str],
        ideal_bm25: float,
    ) -> float:
        doc_match = bool(
            (entry.doc_id_norm and re.search(rf"\b{re.escape(entry.doc_id_norm)}\b", q_norm))
            or (entry.so_hieu_norm and entry.so_hieu_norm in q_compound_ids)
            or (entry.so_hieu_norm and entry.so_hieu_norm in q_norm)
        )
        conflicting_doc = bool(q_mentioned_docs) and not doc_match

        article_match = bool(entry.article_num and entry.article_num in q_mentioned_articles)
        conflicting_article = bool(q_mentioned_articles) and not article_match
        clause_match = bool(
            entry.clause_num and re.search(rf"\bkhoan\s+{re.escape(entry.clause_num)}\b", q_norm)
        )

        overlap = [tok for tok in q_tokens_unique if tok in entry.unique_tokens]
        if not overlap and not doc_match and not article_match:
            return 0.0

        non_ref_overlap = [
            tok
            for tok in overlap
            if tok not in _STRUCTURAL_REF_TOKENS and tok != entry.doc_id_norm and not tok.isdigit()
        ]
        if conflicting_article and len(non_ref_overlap) < 2:
            return 0.0

        bm25_raw = 0.0
        dl_norm = 1.0 - _BM25_B + _BM25_B * (entry.length / self._avg_len)
        for tok in overlap:
            tf = entry.token_counts[tok]
            idf = self._idf(tok)
            bm25_raw += idf * (tf * (_BM25_K1 + 1.0)) / (tf + _BM25_K1 * dl_norm)

        bm25_norm = min(bm25_raw / ideal_bm25, 1.5) if ideal_bm25 > 0 else 0.0
        query_coverage = len(overlap) / len(q_tokens_unique) if q_tokens_unique else 0.0
        doc_coverage = len(overlap) / len(entry.unique_tokens) if entry.unique_tokens else 0.0
        bigram_hits = len(q_bigrams & entry.bigrams)
        bigram_ratio = (bigram_hits / len(q_bigrams)) if q_bigrams else query_coverage

        ref_bonus = 0.0
        if not conflicting_doc:
            if doc_match and article_match:
                ref_bonus = 1.0 + (0.25 if clause_match else 0.0)
            elif article_match and (len(overlap) >= 2 or len(q_tokens_unique) <= 4):
                ref_bonus = 0.65 + (0.20 if clause_match else 0.0)
            elif (
                doc_match
                and not conflicting_article
                and (len(non_ref_overlap) >= 1 or len(q_tokens_unique) <= 2)
            ):
                ref_bonus = 0.25

        # Prevent accidental single-word overlap on multi-word queries with no ref match.
        if ref_bonus == 0.0 and len(q_tokens_unique) >= 2 and len(overlap) < 2:
            return 0.0

        # Long multi-part queries without explicit ref match still require meaningful
        # phrase/bigram grounding rather than scattered generic tokens.
        if ref_bonus == 0.0 and len(q_tokens_unique) >= 6 and bigram_hits == 0:
            if query_coverage < 0.45:
                return 0.0

        score = (
            0.45 * bm25_norm
            + 0.25 * query_coverage
            + 0.20 * bigram_ratio
            + 0.10 * doc_coverage
            + ref_bonus
        )
        if conflicting_doc:
            score *= 0.4
        return score

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]:
        if not self._indexed or top_k <= 0:
            return []

        q_norm = _normalize_whitespace(_strip_diacritics(query))
        if not q_norm:
            return []

        q_tokens = _tokenize_content(query)
        if not q_tokens:
            return []

        q_tokens_unique = list(dict.fromkeys(q_tokens))
        q_bigrams = _bigrams(q_tokens)
        q_compound_ids = set(_COMPOUND_ID_RE.findall(q_norm))
        q_mentioned_articles = set(_QUERY_ARTICLE_RE.findall(q_norm))

        q_mentioned_docs = {
            doc_id
            for doc_id in self._known_doc_ids
            if re.search(rf"\b{re.escape(doc_id)}\b", q_norm)
        } | {
            so_hieu
            for so_hieu in self._known_so_hieu
            if so_hieu in q_compound_ids or so_hieu in q_norm
        }

        ideal_bm25 = sum(self._idf(tok) for tok in q_tokens_unique)

        scored: list[tuple[float, LegalPassage]] = []
        for entry in self._indexed:
            score = self._score_entry(
                entry=entry,
                q_norm=q_norm,
                q_compound_ids=q_compound_ids,
                q_tokens_unique=q_tokens_unique,
                q_bigrams=q_bigrams,
                q_mentioned_docs=q_mentioned_docs,
                q_mentioned_articles=q_mentioned_articles,
                ideal_bm25=ideal_bm25,
            )
            if score >= self._min_score:
                scored.append((score, entry.passage))

        scored.sort(key=lambda pair: (-pair[0], pair[1].ref, pair[1].doc_id))
        return _dedupe_passages([passage for _, passage in scored], top_k)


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
