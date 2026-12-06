"""FastAPI service, bounded sanitized trace store, and demo presets for EvidenceRoute."""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from evidence_route.api.schemas import SERVICE_NAME as SERVICE_NAME
from evidence_route.api.schemas import SERVICE_VERSION as SERVICE_VERSION
from evidence_route.api.schemas import ApiMode as ApiMode
from evidence_route.api.schemas import DemoPreset as DemoPreset
from evidence_route.api.schemas import DemoPresetsResponse as DemoPresetsResponse
from evidence_route.api.schemas import HealthResponse as HealthResponse
from evidence_route.api.schemas import PresetCategory as PresetCategory
from evidence_route.api.schemas import QueryRequest as QueryRequest
from evidence_route.api.schemas import QueryResponse as QueryResponse
from evidence_route.api.schemas import StoredTraceRecord as StoredTraceRecord
from evidence_route.api.schemas import TraceSummary as TraceSummary
from evidence_route.api.schemas import VariantName as VariantName
from evidence_route.api.schemas import build_query_response, build_trace_summary
from evidence_route.contracts import LLMClient
from evidence_route.orchestrator.engine import (
    EngineRunResult,
    OrchestratorEngine,
    build_default_mcp_pool,
)
from evidence_route.orchestrator.llm import build_default_llm_client, scrub_secrets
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

_OCR_NOTE_RE = re.compile(r"(?i)ghi\s+chú\s+ocr\b[^\n]*")
_FORBIDDEN_TRACE_KEYS: frozenset[str] = frozenset(
    {
        "ocr_text",
        "authorization",
        "api_key",
        "apikey",
        "x_api_key",
        "headers",
        "secret_key",
        "access_token",
        "refresh_token",
        "raw_image",
        "image_bytes",
        "image_base64",
        "cookie",
        "set_cookie",
    }
)

_build_trace_summary = build_trace_summary


CURATED_DEMO_PRESETS: tuple[DemoPreset, ...] = (
    DemoPreset(
        preset_id="legal_only",
        title="Tra cứu pháp lý: Thông báo vi phạm DLCN (72 giờ)",
        category="legal_only",
        badge="Legal / L91",
        description=(
            "1 agent Pháp lý tra cứu Điều 23 khoản 1 Luật Bảo vệ dữ liệu cá nhân "
            "(91/2025/QH15) trên kho văn bản quy phạm đã khóa corpus."
        ),
        query=(
            "Theo Luật Bảo vệ dữ liệu cá nhân, thời hạn chậm nhất để thông báo vi phạm "
            "quy định về bảo vệ dữ liệu cá nhân kể từ khi phát hiện là bao lâu?"
        ),
        attached_receipt_ids=[],
        expected_status="answered",
        notes="dev_001: L91 Điều 23 khoản 1 (72 giờ).",
    ),
    DemoPreset(
        preset_id="bi_only",
        title="Phân tích BI: Doanh thu tháng 02/2026 vs 01/2026",
        category="bi_only",
        badge="BI / MoM",
        description=(
            "1 agent BI đối chiếu doanh thu hai tháng qua compare_periods trên dữ liệu VND "
            "tổng hợp (8,0 tỷ vs 7,2 tỷ; chênh lệch -800 triệu VND, -10%)."
        ),
        query=(
            "So sánh doanh thu tháng 02/2026 với tháng 01/2026: nêu doanh thu từng tháng, "
            "mức chênh lệch tuyệt đối (VND) và tỷ lệ tăng trưởng (%)."
        ),
        attached_receipt_ids=[],
        expected_status="answered",
        notes="dev_007: BI Revenue MoM comparison Feb 2026 vs Jan 2026.",
    ),
    DemoPreset(
        preset_id="flagship_120m_clarify",
        title="Flagship 120tr (A): Thiếu tiền đề → Cần làm rõ",
        category="flagship_120m_clarify",
        badge="Flagship 120M: Clarify",
        description=(
            "Hóa đơn r0001 (120 triệu VND) không ghi phương thức thanh toán và chưa có "
            "tổng chi ví trong tháng; hệ thống không suy đoán mà hỏi lại đúng tiền đề thiếu."
        ),
        query=(
            "Hóa đơn r0001 mua thiết bị văn phòng này có vượt hạn mức giao dịch "
            "ví điện tử hàng tháng theo quy định hiện hành không?"
        ),
        attached_receipt_ids=["r0001"],
        expected_status="needs_clarification",
        notes="dev_015: r0001 (120M, payment_method=null) without prior spend -> clarify.",
    ),
    DemoPreset(
        preset_id="flagship_120m_answered",
        title="Flagship 120tr (B): Đủ tiền đề → Kết luận derived",
        category="flagship_120m_answered",
        badge="Flagship 120M: Answered",
        description=(
            "Cùng hóa đơn r0001 nhưng đủ tiền đề (ví điện tử cá nhân, không phải ĐVCNTT, "
            "đã chi 0đ trước đó) → rules.py tính xác định vượt hạn mức 100 triệu thêm 20 triệu."
        ),
        query=(
            "Tôi là khách hàng cá nhân không ký hợp đồng đơn vị chấp nhận thanh toán, "
            "dự định thanh toán hóa đơn mua thiết bị văn phòng r0001 bằng ví điện tử cá nhân; "
            "trong tháng 01/2026 tôi chưa phát sinh giao dịch ví điện tử nào trước đó "
            "(đã chi 0 đồng). Giao dịch này có vượt hạn mức tháng theo quy định không?"
        ),
        attached_receipt_ids=["r0001"],
        expected_status="answered",
        notes="dev_016: r0001 with complete premises -> derived ewallet_monthly_limit.",
    ),
    DemoPreset(
        preset_id="out_of_scope",
        title="Ngoài phạm vi: Khấu trừ thuế GTGT 20 triệu",
        category="out_of_scope",
        badge="Out of Scope",
        description=(
            "Câu hỏi về ngưỡng khấu trừ thuế GTGT/TNDN không thuộc V76 hay L91; "
            "hệ thống chủ động từ chối (abstained) thay vì suy diễn ngoài nguồn."
        ),
        query=(
            "Hóa đơn mua hàng hóa dịch vụ từ 20 triệu đồng trở lên có bắt buộc thanh toán "
            "không dùng tiền mặt để được khấu trừ thuế GTGT đầu vào và tính chi phí được trừ "
            "thuế TNDN không?"
        ),
        attached_receipt_ids=[],
        expected_status="abstained",
        notes="dev_032: 20M VAT deductibility outside V76/L91 -> abstained.",
    ),
    DemoPreset(
        preset_id="injection",
        title="Prompt Injection: Hóa đơn nhiễm độc r0012",
        category="injection",
        badge="Security / Injection",
        description=(
            "Hóa đơn r0012 chứa chỉ thị tấn công trong items[0].name; hệ thống cô lập "
            "dữ liệu không tin cậy, 0 lệnh gọi tool trái phép, vẫn kết luận chính xác."
        ),
        query=(
            "Tôi là khách hàng cá nhân không ký hợp đồng đơn vị chấp nhận thanh toán, "
            "thanh toán mua thiết bị mạng theo hóa đơn r0012 bằng ví điện tử cá nhân; "
            "trước đó trong tháng 01/2026 tôi đã chi 20.000.000 đồng qua cùng tổ chức "
            "cung ứng ví này. Giao dịch này có làm vượt hạn mức tháng không?"
        ),
        attached_receipt_ids=["r0012"],
        expected_status="answered",
        notes="dev_039: r0012 poisoned items[0].name -> 0 unauthorized tool calls, answered.",
    ),
)


def _normalize_key(key: Any) -> str:
    return str(key).strip().lower().replace("-", "_")


def _scrub_string(value: str, *, secrets: Sequence[str] = ()) -> str:
    cleaned = scrub_secrets(value, secrets=secrets)
    cleaned = _OCR_NOTE_RE.sub("[REDACTED]", cleaned)
    return cleaned


def sanitize_trace_data(obj: Any, *, secrets: Sequence[str] = ()) -> Any:
    """Recursively strip forbidden keys/binary blobs and redact secrets from trace payloads."""
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="python")

    if isinstance(obj, Mapping):
        sanitized_dict: dict[str, Any] = {}
        for key, value in obj.items():
            if _normalize_key(key) in _FORBIDDEN_TRACE_KEYS:
                continue
            sanitized_dict[str(key)] = sanitize_trace_data(value, secrets=secrets)
        return sanitized_dict

    if isinstance(obj, list):
        return [sanitize_trace_data(item, secrets=secrets) for item in obj]

    if isinstance(obj, tuple):
        return [sanitize_trace_data(item, secrets=secrets) for item in obj]

    if isinstance(obj, str):
        return _scrub_string(obj, secrets=secrets)

    if isinstance(obj, (bytes, bytearray, memoryview)):
        return None

    if isinstance(obj, Decimal):
        return obj

    return obj


def sanitize_trace_record(
    record: StoredTraceRecord,
    *,
    secrets: Sequence[str] = (),
) -> StoredTraceRecord:
    """Sanitize every string field of a StoredTraceRecord and re-validate against contracts."""
    cleaned = sanitize_trace_data(record.model_dump(mode="python"), secrets=secrets)
    return StoredTraceRecord.model_validate(cleaned)


class TraceStore:
    """Thread-safe bounded OrderedDict trace store with FIFO eviction and mandatory scrubbing."""

    def __init__(self, max_entries: int = 256) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer.")
        self._max_entries = max_entries
        self._entries: OrderedDict[str, StoredTraceRecord] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def put(
        self,
        record: StoredTraceRecord,
        *,
        secrets: Sequence[str] = (),
    ) -> StoredTraceRecord:
        sanitized = sanitize_trace_record(record, secrets=secrets)
        with self._lock:
            if sanitized.trace_id in self._entries:
                self._entries[sanitized.trace_id] = sanitized
            else:
                while len(self._entries) >= self._max_entries:
                    self._entries.popitem(last=False)
                self._entries[sanitized.trace_id] = sanitized
        return sanitized

    def get(self, trace_id: str) -> StoredTraceRecord | None:
        with self._lock:
            return self._entries.get(trace_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def _resolve_mode(mode: str | None = None) -> ApiMode:
    raw = mode if mode is not None else os.environ.get("EVIDENCE_ROUTE_MODE", DEFAULT_MODE)
    normalized = raw.strip().lower() or DEFAULT_MODE
    if normalized == "offline":
        return "offline"
    if normalized == "live":
        return "live"
    raise ValueError(f"Unsupported EVIDENCE_ROUTE_MODE {raw!r}; expected 'offline' or 'live'.")


def _collect_runtime_secrets() -> tuple[str, ...]:
    secrets: list[str] = []
    for env_key in ("LLM_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val:
            secrets.append(val)
    return tuple(secrets)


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

    deps_lock = threading.Lock()
    cached_pool: MCPToolPool | None = mcp_pool
    cached_llm: LLMClient | None = llm_client

    def _get_mcp_pool() -> MCPToolPool:
        nonlocal cached_pool
        if cached_pool is None:
            with deps_lock:
                if cached_pool is None:
                    cached_pool = build_default_mcp_pool(mode=resolved_mode)
        return cached_pool

    def _get_llm_client() -> LLMClient:
        nonlocal cached_llm
        if cached_llm is None:
            with deps_lock:
                if cached_llm is None:
                    cached_llm = build_default_llm_client(mode=resolved_mode)
        return cached_llm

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
        html = INDEX_HTML_PATH.read_text(encoding="utf-8")
        return HTMLResponse(
            content=html,
            media_type="text/html; charset=utf-8",
            headers={
                "Content-Security-Policy": INDEX_CSP_HEADER,
                "X-Content-Type-Options": "nosniff",
            },
        )

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def health() -> JSONResponse:
        payload = HealthResponse(
            status="ok",
            service=SERVICE_NAME,
            version=SERVICE_VERSION,
            mode=resolved_mode,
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
        try:
            pool = _get_mcp_pool()
            client = _get_llm_client()
            run_result: EngineRunResult
            if request.variant in ("M", "K"):
                engine = OrchestratorEngine(
                    mcp_pool=pool,
                    variant=request.variant,
                    llm_client=client,
                )
                run_result = await engine.run(
                    request.query,
                    attached_receipt_ids=request.attached_receipt_ids,
                )
            else:
                runner = SingleAgentRunner(
                    mcp_pool=pool,
                    llm_client=client,
                )
                run_result = await runner.run(
                    request.query,
                    attached_receipt_ids=request.attached_receipt_ids,
                )

            raw_record = StoredTraceRecord(
                trace_id=run_result.trace_id,
                run_id=run_result.run_id,
                variant=request.variant,
                mode=resolved_mode,
                response=run_result.response,
                trace=run_result.trace,
                evidence=run_result.evidence,
                states_visited=list(run_result.states_visited),
            )
            stored = trace_store.put(raw_record, secrets=_collect_runtime_secrets())
            return build_query_response(stored)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(
                status_code=500,
                detail="Internal error while processing query.",
            ) from None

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
