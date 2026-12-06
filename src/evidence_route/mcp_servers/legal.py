"""Thin stdio MCP entrypoint for EvidenceRoute legal rule lookup.

Delegates validation, tokenization/scoring, and retrieval backends to
``evidence_route.legal.*`` while exposing ``build_legal_server`` and ``main``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from evidence_route.contracts import EvidenceItem, LegalPassage, ToolResult
from evidence_route.legal.retrieval import (
    HttpLegalBackend,
    InMemoryLegalBackend,
    LegalBackend,
    _dedupe_passages,
)
from evidence_route.legal.retrieval import _parse_passage_item as _parse_passage_item
from evidence_route.legal.scoring import _tokenize_content as _tokenize_content
from evidence_route.legal.titles import _STATUTORY_ARTICLE_TITLES as _STATUTORY_ARTICLE_TITLES
from evidence_route.legal.validation import (
    LEGAL_SOURCE_VERSION,
    LOCKED_CORPUS,
    MAX_QUERY_LENGTH,
    MAX_TOP_K,
    MIN_QUERY_LENGTH,
    MIN_TOP_K,
    is_personal_case_query,
    make_legal_evidence_id,
)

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


def _validate_lookup_args(query: str, top_k: int) -> str:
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
    return clean_query


def _build_evidence_items(
    passages: list[LegalPassage],
    effective_run_id: str,
) -> list[EvidenceItem]:
    return [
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
        clean_query = _validate_lookup_args(query, top_k)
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
        return ToolResult(
            status="ok",
            evidence=_build_evidence_items(passages, effective_run_id),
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
    parser.add_argument("--passages", type=Path, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--endpoint", choices=("/search", "/ask"), default="/search")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--default-run-id", type=str, default="run_local")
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
            base_url=base_url, timeout_s=args.timeout, endpoint=args.endpoint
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
