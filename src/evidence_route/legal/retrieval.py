"""Legal retrieval backends (HTTP trust-layer-rag adapter and offline BM25 store)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx

from evidence_route.contracts import LegalPassage
from evidence_route.legal.scoring import _REF_ARTICLE_RE
from evidence_route.legal.validation import LOCKED_CORPUS, is_fictional_vimay
from evidence_route.shared.text_norm import fold_ascii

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
