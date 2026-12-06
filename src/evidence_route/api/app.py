"""FastAPI service, bounded sanitized trace store, and demo presets for EvidenceRoute."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from evidence_route.api.schemas import (
    CURATED_DEMO_PRESETS,
    SERVICE_NAME,
    SERVICE_VERSION,
    ApiMode,
    DemoPreset,
    DemoPresetsResponse,
    HealthResponse,
    QueryResponse,
    TraceSummary,
    build_query_response,
)
from evidence_route.api.schemas import QueryRequest as QueryRequest
from evidence_route.api.schemas import StoredTraceRecord as StoredTraceRecord
from evidence_route.api.trace_store import TraceStore as TraceStore
from evidence_route.api.trace_store import collect_runtime_secrets
from evidence_route.api.trace_store import sanitize_trace_data as sanitize_trace_data
from evidence_route.api.trace_store import sanitize_trace_record as sanitize_trace_record
from evidence_route.contracts import LLMClient
from evidence_route.orchestrator.engine import OrchestratorEngine, build_default_mcp_pool
from evidence_route.orchestrator.llm import build_default_llm_client
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.single_agent import SingleAgentRunner

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_MODE: Literal["offline", "live"] = "offline"

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

INDEX_CSP_HEADER = (
    "default-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; "
    "img-src 'self' data:"
)


def _resolve_mode(mode: str | None = None) -> ApiMode:
    raw = mode if mode is not None else os.environ.get("EVIDENCE_ROUTE_MODE", DEFAULT_MODE)
    normalized = raw.strip().lower() or DEFAULT_MODE
    if normalized == "offline":
        return "offline"
    if normalized == "live":
        return "live"
    raise ValueError(f"Unsupported EVIDENCE_ROUTE_MODE {raw!r}; expected 'offline' or 'live'.")


class _LazyRuntimeDeps:
    def __init__(
        self, mode: ApiMode, mcp_pool: MCPToolPool | None, llm_client: LLMClient | None
    ) -> None:
        self._mode, self._lock = mode, threading.Lock()
        self._pool, self._llm = mcp_pool, llm_client

    def resolve(self) -> tuple[MCPToolPool, LLMClient]:
        if self._pool is None or self._llm is None:
            with self._lock:
                if self._pool is None:
                    self._pool = build_default_mcp_pool(mode=self._mode)
                if self._llm is None:
                    self._llm = build_default_llm_client(mode=self._mode)
        return self._pool, self._llm


async def _execute_query(
    request: QueryRequest, mode: ApiMode, deps: _LazyRuntimeDeps, trace_store: TraceStore
) -> QueryResponse:
    try:
        pool, client = deps.resolve()
        runner: OrchestratorEngine | SingleAgentRunner = (
            OrchestratorEngine(mcp_pool=pool, variant=request.variant, llm_client=client)
            if request.variant in ("M", "K")
            else SingleAgentRunner(mcp_pool=pool, llm_client=client)
        )
        res = await runner.run(request.query, attached_receipt_ids=request.attached_receipt_ids)
        raw = StoredTraceRecord(
            trace_id=res.trace_id,
            run_id=res.run_id,
            variant=request.variant,
            mode=mode,
            response=res.response,
            trace=res.trace,
            evidence=res.evidence,
            states_visited=list(res.states_visited),
        )
        return build_query_response(trace_store.put(raw, secrets=collect_runtime_secrets()))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500, detail="Internal error while processing query."
        ) from None


def create_app(
    *,
    mode: str | None = None,
    mcp_pool: MCPToolPool | None = None,
    llm_client: LLMClient | None = None,
    trace_max_entries: int = 256,
) -> FastAPI:
    """Create a configured EvidenceRoute FastAPI application without global state."""
    resolved_mode: ApiMode = _resolve_mode(mode)
    trace_store = TraceStore(max_entries=trace_max_entries)
    deps = _LazyRuntimeDeps(resolved_mode, mcp_pool, llm_client)

    fastapi_app = FastAPI(
        title=SERVICE_NAME,
        version=SERVICE_VERSION,
        description="Evidence-grounded Vietnamese legal, BI, and receipt multi-agent workstation.",
    )
    fastapi_app.state.mode = resolved_mode
    fastapi_app.state.trace_store = trace_store

    @fastapi_app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_index() -> HTMLResponse:
        if not INDEX_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="UI asset not found.")
        return HTMLResponse(
            content=INDEX_HTML_PATH.read_text(encoding="utf-8"),
            media_type="text/html; charset=utf-8",
            headers={
                "Content-Security-Policy": INDEX_CSP_HEADER,
                "X-Content-Type-Options": "nosniff",
            },
        )

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health() -> JSONResponse:
        payload = HealthResponse(
            status="ok", service=SERVICE_NAME, version=SERVICE_VERSION, mode=resolved_mode
        )
        return JSONResponse(
            content=payload.model_dump(mode="json"),
            headers={"X-Content-Type-Options": "nosniff"},
        )

    @fastapi_app.get("/v1/demo/presets", response_model=DemoPresetsResponse)
    async def demo_presets() -> DemoPresetsResponse:
        return DemoPresetsResponse(presets=list(CURATED_DEMO_PRESETS))

    @fastapi_app.post("/v1/query", response_model=QueryResponse)
    async def run_query(request: QueryRequest) -> QueryResponse:
        return await _execute_query(request, resolved_mode, deps, trace_store)

    @fastapi_app.get("/v1/traces/{trace_id}", response_model=StoredTraceRecord)
    async def get_trace(trace_id: str) -> StoredTraceRecord:
        record = trace_store.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Trace not found.")
        return record

    return fastapi_app


def _resolve_bind_host() -> str:
    raw = os.environ.get("EVIDENCE_ROUTE_HOST", "").strip()
    return raw or DEFAULT_HOST


def _resolve_bind_port() -> int:
    raw = os.environ.get("EVIDENCE_ROUTE_PORT", "").strip()
    if not raw:
        return DEFAULT_PORT
    port = int(raw)
    if not (1 <= port <= 65535):
        raise ValueError(f"EVIDENCE_ROUTE_PORT must be between 1 and 65535, got {port}.")
    return port


def main() -> None:
    """Run EvidenceRoute API bound to 127.0.0.1:8080 by default."""
    host = _resolve_bind_host()
    port = _resolve_bind_port()
    mode = _resolve_mode()
    uvicorn.run(create_app(mode=mode), host=host, port=port)


app = create_app()

__all__ = [
    "CURATED_DEMO_PRESETS",
    "DEFAULT_HOST",
    "DEFAULT_MODE",
    "DEFAULT_PORT",
    "INDEX_CSP_HEADER",
    "INDEX_HTML_PATH",
    "SERVICE_NAME",
    "SERVICE_VERSION",
    "DemoPreset",
    "DemoPresetsResponse",
    "HealthResponse",
    "QueryRequest",
    "QueryResponse",
    "StoredTraceRecord",
    "TraceStore",
    "TraceSummary",
    "app",
    "create_app",
    "main",
    "sanitize_trace_data",
    "sanitize_trace_record",
]


if __name__ == "__main__":
    main()
