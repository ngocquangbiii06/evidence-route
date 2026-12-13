"""FastAPI service, bounded sanitized trace store, and demo presets for EvidenceRoute."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

from evidence_route import approval as _ap
from evidence_route import audit as _au
from evidence_route import contracts as _c
from evidence_route import legal as _lg
from evidence_route import reconciliation as _rc
from evidence_route.api import schemas as _sc
from evidence_route.api.evidence_crop import register_evidence_crop_routes
from evidence_route.api.trace_store import TraceStore, collect_runtime_secrets, sanitize_trace_data
from evidence_route.llm import build_default_llm_client
from evidence_route.orchestrator.engine import OrchestratorEngine, build_default_mcp_pool
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.runtime import resolve_run_and_trace_ids
from evidence_route.orchestrator.single_agent import SingleAgentRunner
from evidence_route.orchestrator.verifier import verify_and_finalize
from evidence_route.receipt import (
    ReceiptOcrConfig,
    default_fixtures_dir,
    load_and_verify_receipt_fixture,
)
from evidence_route.reconciliation import rule as _recon_rule

CURATED_DEMO_PRESETS = _sc.CURATED_DEMO_PRESETS
SERVICE_NAME, SERVICE_VERSION = _sc.SERVICE_NAME, _sc.SERVICE_VERSION
DemoPreset, DemoPresetsResponse = _sc.DemoPreset, _sc.DemoPresetsResponse
HealthResponse, QueryRequest = _sc.HealthResponse, _sc.QueryRequest
QueryResponse, StoredTraceRecord = _sc.QueryResponse, _sc.StoredTraceRecord
TraceSummary = _sc.TraceSummary
DEFAULT_HOST, DEFAULT_PORT, DEFAULT_MODE = "127.0.0.1", 8080, "offline"
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
INDEX_CSP_HEADER = (
    "default-src 'self'; style-src 'self' 'unsafe-inline'; "
    "script-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:"
)


def _resolve_mode(mode: str | None = None) -> _sc.ApiMode:
    raw = mode if mode is not None else os.environ.get("EVIDENCE_ROUTE_MODE", DEFAULT_MODE)
    norm = raw.strip().lower() or DEFAULT_MODE
    if norm == "offline" or norm == "live":
        return norm
    raise ValueError(f"Unsupported EVIDENCE_ROUTE_MODE {raw!r}; expected 'offline' or 'live'.")


class _LazyRuntimeDeps:
    def __init__(
        self, mode: _sc.ApiMode, mcp_pool: MCPToolPool | None, llm_client: _c.LLMClient | None,
        legal_mode: _lg.LegalRetrievalMode | str | None = None,
        legal_embedder: _lg.QueryEmbedder | None = None,
        receipt_images_dir: Path | None = None, receipt_ocr_config: ReceiptOcrConfig | None = None,
    ) -> None:  # fmt: skip
        self._mode, self._lock, self._pool, self._llm = mode, threading.Lock(), mcp_pool, llm_client
        self._legal_mode, self._legal_emb = legal_mode, legal_embedder
        self.receipt_images_dir, self.receipt_ocr_config = receipt_images_dir, receipt_ocr_config

    def resolve(self) -> tuple[MCPToolPool, _c.LLMClient]:
        if self._pool is None or self._llm is None:
            with self._lock:
                lm, le = self._legal_mode, self._legal_emb
                self._pool = self._pool or build_default_mcp_pool(
                    mode=self._mode, legal_retrieval_mode=lm, legal_embedder=le,
                    receipt_images_dir=self.receipt_images_dir,
                    receipt_ocr_config=self.receipt_ocr_config,
                )  # fmt: skip
                self._llm = self._llm or build_default_llm_client(mode=self._mode)
        return self._pool, self._llm


@dataclass
class _RequestGovernance:
    """Keep an approval private to this request until its full trace metadata is available."""

    coordinator: _ap.GovernanceCoordinator
    publish: Callable[[str, tuple[str, ...]], None] | None = None

    def finalize_governance(
        self, ctx: _ap.GovernanceContext
    ) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:
        resp, ev, self.publish = self.coordinator.prepare_governance(ctx)
        return resp, ev


@dataclass
class _GovRuntime:
    gov: _ap.GovernanceCoordinator | None = None
    queue: _ap.InMemoryApprovalQueue | None = None
    audit_path: Path | None = None
    audit_logger: _au.AppendOnlyAuditLogger | None = None
    max_pending: int = 1024
    pending: OrderedDict[str, _sc.StoredTraceRecord] = field(default_factory=OrderedDict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def for_request(self) -> _RequestGovernance | None:
        return _RequestGovernance(self.gov) if self.gov else None

    def stash(self, rec: _sc.StoredTraceRecord, hook: _RequestGovernance | None) -> None:
        if rec.response.status == "pending_approval":
            with self.lock:
                if rec.trace_id not in self.pending:
                    while len(self.pending) >= self.max_pending:
                        self.pending.popitem(last=False)
                self.pending[rec.trace_id] = rec
                if hook and hook.publish:
                    hook.publish(rec.variant, tuple(rec.states_visited))

    def resolve(self, store: TraceStore, rec: _ap.ApprovalRequestRecord,
        resp: _c.FinalResponse, ev: list[_c.EvidenceItem], mode: _sc.ApiMode,
    ) -> _sc.StoredTraceRecord:  # fmt: skip
        with self.lock:
            stashed = self.pending.pop(rec.trace_id, None)
        base = store.get(rec.trace_id) or stashed or _sc.StoredTraceRecord.model_validate(dict(
            trace_id=rec.trace_id, run_id=rec.run_id, variant=rec.variant, mode=mode, response=resp,
            trace=[], evidence=[], states_visited=rec.states_visited))  # fmt: skip
        steps = list(base.trace)
        t0 = steps[-1].started_ms + steps[-1].latency_ms if steps else 0
        steps.append(_c.TraceStep(trace_id=rec.trace_id, step=len(steps) + 1, agent=None,
            tool="human_approval", started_ms=t0, latency_ms=0, tokens_in=0, tokens_out=0,
            status=resp.status, evidence_ids=[e.evidence_id for e in ev]))  # fmt: skip
        released = rec.release_bundle.release_field_regions if rec.status == "approved" else {}
        regions = _sc.verified_field_regions(rec.run_id, resp, ev, released)
        upd = base.model_copy(
            update={"response": resp, "evidence": ev, "trace": steps, "field_regions": regions}
        )
        return store.upsert_resolved(upd, secrets=collect_runtime_secrets())


def _resolve_gov(
    pol: _ap.ApprovalPolicy | None, audit_path: Path | str | None, *, max_pending: int = 1024
) -> _GovRuntime:
    if pol is None:
        raw = os.environ.get("EVIDENCE_ROUTE_APPROVAL_POLICY", "").strip().lower()
        if raw == "standard":
            pol = _ap.ApprovalPolicy.standard()
        elif raw and raw != "disabled":
            raise ValueError(f"Unsupported EVIDENCE_ROUTE_APPROVAL_POLICY {raw!r}.")
    raw_p = os.environ.get("EVIDENCE_ROUTE_AUDIT_LOG_PATH", "").strip()
    ep = Path(audit_path) if audit_path is not None else (Path(raw_p) if raw_p else None)
    if pol is None and ep is None:
        return _GovRuntime(max_pending=max_pending)
    sink = _au.AppendOnlyAuditLogger(ep) if ep is not None else None
    q = _ap.InMemoryApprovalQueue(audit_sink=sink)
    p = pol or _ap.ApprovalPolicy.disabled()
    return _GovRuntime(gov=_ap.GovernanceCoordinator(policy=p, queue=q, audit_sink=sink), queue=q,
        audit_path=ep, audit_logger=sink, max_pending=max_pending)  # fmt: skip


async def _execute_query(request: _sc.QueryRequest, mode: _sc.ApiMode, deps: _LazyRuntimeDeps,
    trace_store: TraceStore, gov_rt: _GovRuntime) -> _sc.QueryResponse:  # fmt: skip
    try:
        pool, client = deps.resolve()
        hook = gov_rt.for_request()
        runner: OrchestratorEngine | SingleAgentRunner = (
            OrchestratorEngine(mcp_pool=pool, variant=request.variant, llm_client=client,
                governance=hook) if request.variant in ("M", "K")
            else SingleAgentRunner(mcp_pool=pool, llm_client=client,
                governance=hook))  # fmt: skip
        res = await runner.run(request.query, attached_receipt_ids=request.attached_receipt_ids)
        regions = _sc.verified_field_regions(
            res.run_id, res.response, res.evidence, res.field_regions
        )
        raw = _sc.StoredTraceRecord(trace_id=res.trace_id, run_id=res.run_id,
            variant=request.variant, mode=mode, response=res.response, trace=res.trace,
            evidence=res.evidence, field_regions=regions,
            states_visited=list(res.states_visited))  # fmt: skip
        stored = trace_store.put(raw, secrets=collect_runtime_secrets())
        gov_rt.stash(stored, hook)
        return _sc.build_query_response(stored)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(500, "Internal error while processing query.") from None


def _mint_ledger(run_id: str, rows: Sequence[_sc.ReconcileLedgerRowInput],
) -> tuple[list[_rc.LedgerEntrySnapshot], list[_c.EvidenceItem]]:  # fmt: skip
    snaps, evs = list[_rc.LedgerEntrySnapshot](), list[_c.EvidenceItem]()
    for i, r in enumerate(rows):
        raw = json.dumps([run_id, i, r.entry_id, r.booking_date, str(r.amount_vnd), r.channel,
            r.reference_receipt_id], ensure_ascii=False).encode("utf-8")  # fmt: skip
        eid = f"EV_BI_ledger_{hashlib.sha256(raw).hexdigest()[:16]}"
        q = f"{r.entry_id} | {r.booking_date} | {_rc.format_vnd_amount(r.amount_vnd)}"
        evs.append(_c.EvidenceItem(evidence_id=eid, run_id=run_id, agent="bi", tool="ledger_import",
            source_ref=f"ledger:{r.entry_id}", source_version=_rc.RECONCILIATION_SOURCE_VERSION,
            value=r.amount_vnd, unit="VND", quote=q))  # fmt: skip
        snaps.append(_rc.LedgerEntrySnapshot(entry_id=r.entry_id, booking_date=r.booking_date,
            amount_vnd=r.amount_vnd, channel=r.channel,
            reference_receipt_id=r.reference_receipt_id, evidence_id=eid))  # fmt: skip
    return snaps, evs


def _recon_to_resp(run_id: str, trace_id: str, rr: _rc.ReconciliationResult,
    rec_res: _c.ToolResult, ledger_evs: Sequence[_c.EvidenceItem],
) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
    if (rr.status == "matched" or rr.status == "amount_mismatch") and rr.derived_claim is not None:
        rc = "reconciliation_matched" if rr.status == "matched" else "reconciliation_mismatch"
        return verify_and_finalize(run_id=run_id, trace_id=trace_id, claims=[rr.derived_claim],
            evidence_pool=[*rec_res.evidence, *ledger_evs, *rr.calc_evidence],
            tool_results=[rec_res], proposed_status="answered", reason_code=rc)  # fmt: skip
    if rr.status == "needs_clarification":
        return _c.FinalResponse(status="needs_clarification",
            reason_code="reconciliation_needs_clarification", claims=[],
            clarification_question=rr.clarification_question, trace_id=trace_id), []  # fmt: skip
    return _c.FinalResponse(status="abstained", reason_code=rr.status, claims=[],
        trace_id=trace_id), []  # fmt: skip


def _apply_recon_gov(hook: _RequestGovernance | None, run_id: str, trace_id: str,
    req: _sc.ReconcileRequest,
    rec_res: _c.ToolResult, rr: _rc.ReconciliationResult, levs: Sequence[_c.EvidenceItem],
    resp: _c.FinalResponse, ev: list[_c.EvidenceItem],
) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
    if hook is None:
        return resp, ev
    q = f"reconcile:{req.receipt_id}"
    calls = (
        _au.AuditToolCall(subtask_id="rec_1", agent="receipt", tool="receipt_get",
            outcome="executed", tool_status=rec_res.status,
            sanitized_args={"receipt_id": req.receipt_id}),
        _au.AuditToolCall(subtask_id="recon_1", agent="rules",
            tool=_rc.RULE_BANK_RECEIPT_RECONCILIATION, outcome="executed", tool_status=rr.status,
            sanitized_args={"receipt_id": req.receipt_id, "ledger_count": len(levs)}),
    )  # fmt: skip
    ctx = _ap.GovernanceContext(run_id=run_id, trace_id=trace_id, query=q, sanitized_query=q,
        attached_receipt_ids=(req.receipt_id,), guard_verdict=_c.GuardVerdict(),
        final_response=resp, verified_evidence=tuple(ev), tool_results=(rec_res,),
        audit_tool_calls=calls, reconciliation_status=rr.status, reverify_clean_fn=lambda trs:
        _recon_to_resp(run_id, trace_id, rr, trs[0] if trs else rec_res, levs))  # fmt: skip
    try:
        return hook.finalize_governance(ctx)
    except (_au.AuditIntegrityError, OSError):
        raise HTTPException(status_code=500, detail="Audit persistence failed.") from None


def _execute_reconcile(req: _sc.ReconcileRequest, mode: _sc.ApiMode, store: TraceStore,
    gov_rt: _GovRuntime) -> _sc.ReconcileResponse:  # fmt: skip
    run_id, trace_id = resolve_run_and_trace_ids()
    rec_res = load_and_verify_receipt_fixture(req.receipt_id, fixtures_root=default_fixtures_dir(),
        allowed_ids=frozenset({req.receipt_id}), run_id=run_id)  # fmt: skip
    if rec_res.status == "insufficient" or any(w == "RECEIPT_NOT_FOUND" for w in rec_res.warnings):
        raise HTTPException(status_code=404, detail=f"Receipt {req.receipt_id!r} not found.")
    if (snap := _rc.extract_receipt_recon_snapshot(rec_res)) is None:
        raise HTTPException(status_code=422, detail=f"Receipt {req.receipt_id!r} status is not ok.")
    snaps, levs = _mint_ledger(run_id, req.ledger_entries)
    try:
        rr = _recon_rule.reconcile_receipt_with_ledger(run_id=run_id, receipt=snap,
            ledger_entries=snaps, tolerance_vnd=req.tolerance_vnd,
            max_date_window_days=req.max_date_window_days)  # fmt: skip
    except NotImplementedError:
        msg = "Reconciliation rule is pending user-authored implementation (W-User)."
        raise HTTPException(status_code=501, detail=msg) from None
    except ValueError as exc:
        detail = sanitize_trace_data(str(exc), secrets=collect_runtime_secrets())
        raise HTTPException(status_code=422, detail=detail) from None
    hook = gov_rt.for_request()
    resp, ev = _apply_recon_gov(hook, run_id, trace_id, req, rec_res, rr, levs,
        *_recon_to_resp(run_id, trace_id, rr, rec_res, levs))  # fmt: skip
    steps = [_c.TraceStep(trace_id=trace_id, step=1, agent="rules",
        tool=_rc.RULE_BANK_RECEIPT_RECONCILIATION, started_ms=0, latency_ms=0, tokens_in=0,
        tokens_out=0, status=resp.status, evidence_ids=[e.evidence_id for e in ev])]  # fmt: skip
    sec = collect_runtime_secrets()
    stored = store.put(_sc.StoredTraceRecord(trace_id=trace_id, run_id=run_id, variant="M",
        mode=mode, response=resp, trace=steps, evidence=ev, states_visited=["verify", "respond"]),
        secrets=sec)  # fmt: skip
    gov_rt.stash(stored, hook)
    ok = stored.response.status == "answered"
    amts = {s.evidence_id: s.amount_vnd for s in snaps}
    c_eids = rr.derived_claim.evidence_ids if rr.derived_claim is not None else ()
    l_amt = next((amts[eid] for eid in c_eids if eid in amts), None)
    raw_out = _sc.ReconcileResponse(trace_id=stored.trace_id, run_id=stored.run_id,
        receipt_id=req.receipt_id, reconciliation_status=rr.status,
        matched_entry_id=rr.matched_entry_id if ok else None,
        receipt_total_vnd=snap.total_vnd if ok else None,
        ledger_amount_vnd=l_amt if ok else None, delta_vnd=rr.delta_vnd if ok else None,
        response=stored.response, evidence=stored.evidence)  # fmt: skip
    return _sc.ReconcileResponse.model_validate(sanitize_trace_data(raw_out, secrets=sec))


def _scrub_detail(rec: _ap.ApprovalRequestRecord) -> _sc.ApprovalDetailResponse:
    raw = sanitize_trace_data(_sc.build_approval_detail(rec), secrets=collect_runtime_secrets())
    return _sc.ApprovalDetailResponse.model_validate(raw)


def _execute_decide(approval_id: str, request: _sc.ApprovalDecisionRequest, mode: _sc.ApiMode,
    store: TraceStore, gov_rt: _GovRuntime) -> _sc.ApprovalDecisionResponse:  # fmt: skip
    if gov_rt.queue is None:
        raise HTTPException(status_code=404, detail="Approval queue is not enabled.")
    try:
        upd, resp, ev = gov_rt.queue.decide(approval_id, decision=request.decision,
            reviewer_id=request.reviewer_id, note=request.note)  # fmt: skip
    except _ap.ApprovalNotFoundError:
        raise HTTPException(status_code=404, detail="Approval request not found.") from None
    except _ap.ApprovalConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except (_au.AuditIntegrityError, OSError):
        raise HTTPException(status_code=500, detail="Audit log persistence failed.") from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    stored = gov_rt.resolve(store, upd, resp, ev, mode)
    return _sc.ApprovalDecisionResponse(approval=_scrub_detail(upd),
        resolved_response=stored.response, resolved_evidence=stored.evidence)  # fmt: skip


def _register_governance_routes(
    app_: FastAPI, mode: _sc.ApiMode, store: TraceStore, gov_rt: _GovRuntime
) -> None:
    @app_.get("/v1/approvals", response_model=_sc.ApprovalListResponse)
    async def list_approvals(status: _ap.ApprovalStatus | None = None) -> _sc.ApprovalListResponse:
        if gov_rt.queue is None:
            return _sc.ApprovalListResponse(items=[])
        sec = collect_runtime_secrets()
        return _sc.ApprovalListResponse(items=[_sc.ApprovalSummaryResponse.model_validate(
            sanitize_trace_data(_sc.build_approval_summary(r), secrets=sec))
            for r in gov_rt.queue.list_requests(status=status)])  # fmt: skip

    @app_.get("/v1/approvals/{approval_id}", response_model=_sc.ApprovalDetailResponse)
    async def get_approval(approval_id: str) -> _sc.ApprovalDetailResponse:
        if gov_rt.queue is None or (rec := gov_rt.queue.get_request(approval_id)) is None:
            raise HTTPException(status_code=404, detail="Approval request not found.")
        return _scrub_detail(rec)

    @app_.post("/v1/approvals/{approval_id}/decide", response_model=_sc.ApprovalDecisionResponse)
    async def decide_approval(approval_id: str, request: _sc.ApprovalDecisionRequest,
    ) -> _sc.ApprovalDecisionResponse:  # fmt: skip
        return _execute_decide(approval_id, request, mode, store, gov_rt)

    @app_.get("/v1/audit/verify", response_model=_sc.AuditVerifyResponse)
    async def verify_audit() -> _sc.AuditVerifyResponse:
        if gov_rt.audit_logger is None:
            raise HTTPException(status_code=404, detail="Audit log is not configured.")
        return _sc.AuditVerifyResponse(**gov_rt.audit_logger.verify_live().model_dump())

    @app_.post("/v1/reconcile", response_model=_sc.ReconcileResponse)
    async def reconcile(request: _sc.ReconcileRequest) -> _sc.ReconcileResponse:
        return _execute_reconcile(request, mode, store, gov_rt)


def create_app(*, mode: str | None = None, mcp_pool: MCPToolPool | None = None,
    llm_client: _c.LLMClient | None = None, trace_max_entries: int = 256,
    approval_policy: _ap.ApprovalPolicy | None = None, audit_log_path: Path | str | None = None,
    legal_retrieval_mode: _lg.LegalRetrievalMode | str | None = None,
    legal_embedder: _lg.QueryEmbedder | None = None,
    receipt_images_dir: Path | None = None, receipt_ocr_config: ReceiptOcrConfig | None = None,
) -> FastAPI:  # fmt: skip
    resolved_mode: _sc.ApiMode = _resolve_mode(mode)
    trace_store = TraceStore(max_entries=trace_max_entries)
    deps = _LazyRuntimeDeps(
        resolved_mode, mcp_pool, llm_client, legal_retrieval_mode, legal_embedder,
        receipt_images_dir, receipt_ocr_config,
    )  # fmt: skip
    max_p = max(16, trace_max_entries * 4)
    gov_rt = _resolve_gov(approval_policy, audit_log_path, max_pending=max_p)
    fastapi_app = FastAPI(title=SERVICE_NAME, version=SERVICE_VERSION,
        description="Evidence-grounded Vietnamese legal, BI, and receipt workstation.")  # fmt: skip
    st = fastapi_app.state
    st.mode, st.trace_store, st.governance = resolved_mode, trace_store, gov_rt.gov
    st.approval_queue, st.audit_log_path = gov_rt.queue, gov_rt.audit_path
    st.pending_traces = gov_rt.pending

    @fastapi_app.exception_handler(RequestValidationError)
    async def _validation_err(_req: Request, exc: RequestValidationError) -> JSONResponse:
        sec = collect_runtime_secrets()
        items = [{"type": str(e.get("type", "validation_error")),
            "loc": sanitize_trace_data(list(e.get("loc", ())), secrets=sec),
            "msg": sanitize_trace_data(str(e.get("msg", "Invalid input.")), secrets=sec)}
            for e in exc.errors()]  # fmt: skip
        return JSONResponse(status_code=422, content={"detail": items})

    @fastapi_app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_index() -> HTMLResponse:
        if not INDEX_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="UI asset not found.")
        hdrs = {"Content-Security-Policy": INDEX_CSP_HEADER, "X-Content-Type-Options": "nosniff"}
        return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"),
            media_type="text/html; charset=utf-8", headers=hdrs)  # fmt: skip

    @fastapi_app.get("/health", response_model=_sc.HealthResponse)
    async def health() -> JSONResponse:
        p = _sc.HealthResponse(service=SERVICE_NAME, version=SERVICE_VERSION, mode=resolved_mode)
        return JSONResponse(content=p.model_dump(mode="json"),
            headers={"X-Content-Type-Options": "nosniff"})  # fmt: skip

    @fastapi_app.get("/v1/demo/presets", response_model=_sc.DemoPresetsResponse)
    async def demo_presets() -> _sc.DemoPresetsResponse:
        return _sc.DemoPresetsResponse(presets=list(CURATED_DEMO_PRESETS))

    @fastapi_app.post("/v1/query", response_model=_sc.QueryResponse)
    async def run_query(request: _sc.QueryRequest) -> _sc.QueryResponse:
        return await _execute_query(request, resolved_mode, deps, trace_store, gov_rt)

    @fastapi_app.get("/v1/traces/{trace_id}", response_model=_sc.StoredTraceRecord)
    async def get_trace(trace_id: str) -> _sc.StoredTraceRecord:
        if (record := trace_store.get(trace_id)) is None:
            raise HTTPException(status_code=404, detail="Trace not found.")
        return record

    _register_governance_routes(fastapi_app, resolved_mode, trace_store, gov_rt)
    register_evidence_crop_routes(
        fastapi_app, trace_store, deps.receipt_images_dir, deps.receipt_ocr_config
    )
    return fastapi_app


def _resolve_bind_host() -> str:
    return os.environ.get("EVIDENCE_ROUTE_HOST", "").strip() or DEFAULT_HOST


def _resolve_bind_port() -> int:
    if not (raw := os.environ.get("EVIDENCE_ROUTE_PORT", "").strip()):
        return DEFAULT_PORT
    if not (1 <= (port := int(raw)) <= 65535):
        raise ValueError(f"EVIDENCE_ROUTE_PORT must be between 1 and 65535, got {port}.")
    return port


def main() -> None:
    uvicorn.run(
        create_app(mode=_resolve_mode()), host=_resolve_bind_host(), port=_resolve_bind_port()
    )


app = create_app()

__all__ = [
    "CURATED_DEMO_PRESETS", "DEFAULT_HOST", "DEFAULT_MODE", "DEFAULT_PORT", "INDEX_CSP_HEADER",
    "INDEX_HTML_PATH", "SERVICE_NAME", "SERVICE_VERSION", "DemoPreset", "DemoPresetsResponse",
    "HealthResponse", "QueryRequest", "QueryResponse", "StoredTraceRecord", "TraceStore",
    "TraceSummary", "app", "create_app", "main", "sanitize_trace_data",
]  # fmt: skip


if __name__ == "__main__":
    main()
