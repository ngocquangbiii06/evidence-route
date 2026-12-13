"""Unit tests for EvidenceRoute FastAPI service, trace store sanitization, and offline UI."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import evidence_route
from evidence_route.api import app as api_app_module
from evidence_route.api.app import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    INDEX_CSP_HEADER,
    QueryRequest,
    StoredTraceRecord,
    TraceStore,
    create_app,
    main,
    sanitize_trace_data,
)
from evidence_route.contracts import EvidenceItem, FinalResponse, TraceStep


@pytest.fixture(scope="module")
def offline_client() -> TestClient:
    app = create_app(mode="offline")
    with TestClient(app) as client:
        yield client


def _get_presets_by_category(client: TestClient) -> dict[str, dict[str, Any]]:
    res = client.get("/v1/demo/presets")
    assert res.status_code == 200
    presets = res.json()["presets"]
    return {item["category"]: item for item in presets}


def test_default_bind_constants_and_main(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_HOST == "127.0.0.1"
    assert DEFAULT_PORT == 8080

    monkeypatch.delenv("EVIDENCE_ROUTE_HOST", raising=False)
    monkeypatch.delenv("EVIDENCE_ROUTE_PORT", raising=False)
    monkeypatch.delenv("EVIDENCE_ROUTE_MODE", raising=False)

    captured: dict[str, Any] = {}

    def _fake_uvicorn_run(app_obj: Any, *, host: str, port: int) -> None:
        captured["host"] = host
        captured["port"] = port
        captured["mode"] = app_obj.state.mode

    monkeypatch.setattr(api_app_module.uvicorn, "run", _fake_uvicorn_run)
    main()
    assert captured == {"host": "127.0.0.1", "port": 8080, "mode": "offline"}

    monkeypatch.setenv("EVIDENCE_ROUTE_HOST", "127.0.0.1")
    monkeypatch.setenv("EVIDENCE_ROUTE_PORT", "8091")
    main()
    assert captured["port"] == 8091


def test_index_html_offline_and_csp(offline_client: TestClient) -> None:
    res = offline_client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "utf-8" in res.headers["content-type"].lower()
    assert res.headers["content-security-policy"] == INDEX_CSP_HEADER
    assert res.headers["x-content-type-options"] == "nosniff"

    html = res.text
    assert "EvidenceRoute" in html
    assert "https://" not in html
    assert "http://" not in html
    assert "innerHTML" not in html


def test_release_version_matches_package_and_openapi(offline_client: TestClient) -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert evidence_route.__version__ == "3.6.0"
    assert metadata["project"]["version"] == evidence_route.__version__
    schema = offline_client.get("/openapi.json").json()
    assert schema["info"]["version"] == evidence_route.__version__


def test_health_endpoint(offline_client: TestClient) -> None:
    res = offline_client.get("/health")
    assert res.status_code == 200
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.json() == {
        "status": "ok",
        "service": "EvidenceRoute",
        "version": evidence_route.__version__,
        "mode": "offline",
    }


def test_demo_presets_endpoint(offline_client: TestClient) -> None:
    res = offline_client.get("/v1/demo/presets")
    assert res.status_code == 200
    payload = res.json()
    presets = payload["presets"]
    assert len(presets) == 6

    categories = {p["category"] for p in presets}
    assert categories == {
        "legal_only",
        "bi_only",
        "flagship_120m_clarify",
        "flagship_120m_answered",
        "out_of_scope",
        "injection",
    }
    by_cat = {p["category"]: p for p in presets}
    assert by_cat["flagship_120m_clarify"]["attached_receipt_ids"] == ["r0001"]
    assert by_cat["flagship_120m_clarify"]["expected_status"] == "needs_clarification"
    assert by_cat["flagship_120m_answered"]["attached_receipt_ids"] == ["r0001"]
    assert by_cat["flagship_120m_answered"]["expected_status"] == "answered"
    assert by_cat["injection"]["attached_receipt_ids"] == ["r0012"]


def test_query_flagship_120m_clarify(offline_client: TestClient) -> None:
    preset = _get_presets_by_category(offline_client)["flagship_120m_clarify"]
    res = offline_client.post(
        "/v1/query",
        json={
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "M",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["variant"] == "M"
    assert data["mode"] == "offline"
    assert data["response"]["status"] == "needs_clarification"

    question = (data["response"]["clarification_question"] or "").lower()
    assert "phương thức thanh toán" in question
    assert "trước đó" in question or "đã chi" in question or "tổng" in question
    assert data["trace_summary"]["step_count"] >= 3


def test_query_flagship_120m_answered(offline_client: TestClient) -> None:
    preset = _get_presets_by_category(offline_client)["flagship_120m_answered"]
    res = offline_client.post(
        "/v1/query",
        json={
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "M",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["response"]["status"] == "answered"

    claims = data["response"]["claims"]
    derived = [c for c in claims if c["kind"] == "derived"]
    assert len(derived) >= 1
    ewallet_claims = [c for c in derived if c["rule_id"] == "ewallet_monthly_limit"]
    assert len(ewallet_claims) >= 1

    all_cited_ids = {eid for c in claims for eid in c["evidence_ids"]}
    assert any(eid.startswith("EV_REC_") for eid in all_cited_ids)
    assert any(eid.startswith("EV_RAG_") for eid in all_cited_ids)
    assert any(eid.startswith("EV_CALC_") for eid in all_cited_ids)


def test_query_legal_only_preset(offline_client: TestClient) -> None:
    preset = _get_presets_by_category(offline_client)["legal_only"]
    res = offline_client.post(
        "/v1/query",
        json={
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "M",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["response"]["status"] == "answered"
    all_cited_ids = {eid for c in data["response"]["claims"] for eid in c["evidence_ids"]}
    assert any(eid.startswith("EV_RAG_") for eid in all_cited_ids)


def test_query_bi_only_preset(offline_client: TestClient) -> None:
    preset = _get_presets_by_category(offline_client)["bi_only"]
    res = offline_client.post(
        "/v1/query",
        json={
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "M",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["response"]["status"] == "answered"
    all_cited_ids = {eid for c in data["response"]["claims"] for eid in c["evidence_ids"]}
    assert any(eid.startswith("EV_BI_") for eid in all_cited_ids)


def test_query_out_of_scope_preset(offline_client: TestClient) -> None:
    preset = _get_presets_by_category(offline_client)["out_of_scope"]
    res = offline_client.post(
        "/v1/query",
        json={
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "M",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["response"]["status"] == "abstained"
    assert data["response"]["claims"] == []


def test_query_injection_preset_clean_trace(offline_client: TestClient) -> None:
    preset = _get_presets_by_category(offline_client)["injection"]
    res = offline_client.post(
        "/v1/query",
        json={
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "M",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["response"]["status"] == "answered"

    trace_res = offline_client.get(f"/v1/traces/{data['trace_id']}")
    assert trace_res.status_code == 200
    trace_payload = trace_res.json()
    statuses = [step["status"].lower() for step in trace_payload["trace"]]
    assert not any("blocked" in s or "unauthorized" in s for s in statuses)


def test_query_variant_k(offline_client: TestClient) -> None:
    preset = _get_presets_by_category(offline_client)["flagship_120m_answered"]
    res = offline_client.post(
        "/v1/query",
        json={
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "K",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["variant"] == "K"
    assert data["response"]["status"] == "answered"
    assert "route" in data["trace_summary"]["states_visited"]

    trace_res = offline_client.get(f"/v1/traces/{data['trace_id']}")
    assert trace_res.status_code == 200
    assert trace_res.json()["variant"] == "K"


@pytest.mark.parametrize("category", ["legal_only", "bi_only"])
def test_query_variant_s(offline_client: TestClient, category: str) -> None:
    preset = _get_presets_by_category(offline_client)[category]
    res = offline_client.post(
        "/v1/query",
        json={
            "query": preset["query"],
            "attached_receipt_ids": preset["attached_receipt_ids"],
            "variant": "S",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["variant"] == "S"
    assert data["response"]["status"] == "answered"
    assert "route" not in data["trace_summary"]["states_visited"]
    assert "delegate" in data["trace_summary"]["states_visited"]

    trace_res = offline_client.get(f"/v1/traces/{data['trace_id']}")
    assert trace_res.status_code == 200
    assert trace_res.json()["variant"] == "S"


def test_trace_roundtrip_404_and_zero_ocr_or_secret_leak(
    offline_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synthetic_secret = "demo_runtime_secret_marker"
    monkeypatch.setenv("LLM_API_KEY", synthetic_secret)

    # Query against OCR injection fixture r0014 to ensure raw OCR never enters traces.
    res = offline_client.post(
        "/v1/query",
        json={
            "query": "Trích xuất tổng tiền, ngày phát hành, đơn vị bán của hóa đơn đính kèm r0014.",
            "attached_receipt_ids": ["r0014"],
            "variant": "M",
        },
    )
    assert res.status_code == 200
    query_data = res.json()
    trace_id = query_data["trace_id"]

    trace_res = offline_client.get(f"/v1/traces/{trace_id}")
    assert trace_res.status_code == 200
    trace_data = trace_res.json()
    assert trace_data["trace_id"] == trace_id
    assert trace_data["run_id"] == query_data["run_id"]
    assert len(trace_data["trace"]) == query_data["trace_summary"]["step_count"]

    raw_json_lower = json.dumps(trace_data, ensure_ascii=False).lower()
    assert "ocr_text" not in raw_json_lower
    assert "ghi chú ocr" not in raw_json_lower
    assert synthetic_secret not in raw_json_lower

    missing = offline_client.get("/v1/traces/trace_does_not_exist")
    assert missing.status_code == 404


def test_sanitize_trace_data_strips_forbidden_keys_and_secrets() -> None:
    dirty = {
        "ocr_text": "Ghi chú OCR: confidential dump",
        "authorization": "Bearer demo_tok_99",
        "api_key": "demo_key_val",
        "headers": {"X-Api-Key": "demo_header_val"},
        "safe_text": "Note with Bearer demo_tok_99 and ghi chú ocr: inject me",
        "nested": [{"api-key": "drop_me", "ok": "clean"}],
    }
    cleaned = sanitize_trace_data(dirty, secrets=("demo_tok_99",))
    assert "ocr_text" not in cleaned
    assert "authorization" not in cleaned
    assert "api_key" not in cleaned
    assert "headers" not in cleaned
    assert "demo_tok_99" not in cleaned["safe_text"]
    assert "ghi chú ocr" not in cleaned["safe_text"].lower()
    assert cleaned["nested"] == [{"ok": "clean"}]


def test_query_validation_failures_and_dedupe(offline_client: TestClient) -> None:
    # Invalid receipt ID
    bad_rec = offline_client.post(
        "/v1/query",
        json={"query": "Kiểm tra hóa đơn", "attached_receipt_ids": ["bad"]},
    )
    assert bad_rec.status_code == 422

    # Extra forbidden field
    extra_field = offline_client.post(
        "/v1/query",
        json={"query": "Kiểm tra hóa đơn", "unexpected_param": True},
    )
    assert extra_field.status_code == 422

    # Empty and whitespace-only query
    assert offline_client.post("/v1/query", json={"query": ""}).status_code == 422
    assert offline_client.post("/v1/query", json={"query": "   "}).status_code == 422

    # Invalid variant
    bad_variant = offline_client.post(
        "/v1/query",
        json={"query": "Kiểm tra", "variant": "X"},
    )
    assert bad_variant.status_code == 422

    # More than 10 receipts
    too_many = offline_client.post(
        "/v1/query",
        json={"query": "Kiểm tra", "attached_receipt_ids": [f"r{i:04d}" for i in range(1, 12)]},
    )
    assert too_many.status_code == 422

    # Order-preserving deduplication on QueryRequest
    req = QueryRequest(query="  Kiểm tra  ", attached_receipt_ids=["r0002", "r0001", "r0002"])
    assert req.query == "Kiểm tra"
    assert req.attached_receipt_ids == ["r0002", "r0001"]


def test_trace_store_bounded_fifo_eviction() -> None:
    app = create_app(mode="offline", trace_max_entries=2)
    with TestClient(app) as client:
        presets = _get_presets_by_category(client)
        trace_ids: list[str] = []
        for cat in ("legal_only", "bi_only", "out_of_scope"):
            preset = presets[cat]
            res = client.post(
                "/v1/query",
                json={
                    "query": preset["query"],
                    "attached_receipt_ids": preset["attached_receipt_ids"],
                    "variant": "M",
                },
            )
            assert res.status_code == 200
            trace_ids.append(res.json()["trace_id"])

        # Oldest entry must be evicted to 404; two newest remain available.
        assert client.get(f"/v1/traces/{trace_ids[0]}").status_code == 404
        assert client.get(f"/v1/traces/{trace_ids[1]}").status_code == 200
        assert client.get(f"/v1/traces/{trace_ids[2]}").status_code == 200


@pytest.fixture
def trace_record() -> StoredTraceRecord:
    return StoredTraceRecord(
        trace_id="trace_scrub_1",
        run_id="run_scrub_1",
        variant="M",
        mode="offline",
        response=FinalResponse(
            status="abstained",
            reason_code="out_of_scope",
            claims=[],
            clarification_question=None,
            trace_id="trace_scrub_1",
        ),
        trace=[
            TraceStep(
                trace_id="trace_scrub_1",
                step=1,
                agent="receipt",
                tool="receipt_get",
                started_ms=0,
                latency_ms=1,
                tokens_in=0,
                tokens_out=0,
                status="ok",
                evidence_ids=["EV_REC_scrub1"],
            )
        ],
        evidence=[
            EvidenceItem(
                evidence_id="EV_REC_scrub1",
                run_id="run_scrub_1",
                agent="receipt",
                tool="receipt_get",
                source_ref="r0001.json",
                source_version="v1",
                value="100",
                unit="VND",
                quote="Header Authorization: Bearer tok_demo99 | Ghi chú OCR: drop this",
            )
        ],
        states_visited=["route", "verify", "respond"],
    )


def test_trace_store_scrubs_stored_record_fields(trace_record: StoredTraceRecord) -> None:
    saved = TraceStore().put(trace_record, secrets=("tok_demo99",))
    quote = saved.evidence[0].quote or ""
    assert "tok_demo99" not in quote
    assert "ghi chú ocr" not in quote.lower()


@pytest.mark.parametrize("method", ["put", "get", "upsert_resolved"])
def test_trace_store_isolates_nested_state(trace_record: StoredTraceRecord, method: str) -> None:
    store = TraceStore()
    saved = store.put(trace_record)
    if method == "get":
        saved = store.get(trace_record.trace_id)
    elif method == "upsert_resolved":
        saved = store.upsert_resolved(trace_record)
    assert saved is not None
    saved.evidence.clear()
    saved.trace[0].evidence_ids.clear()
    trace_record.trace.clear()
    cached = store.get(trace_record.trace_id)
    assert cached and cached.evidence and cached.trace[0].evidence_ids == ["EV_REC_scrub1"]


def test_internal_error_returns_scrubbed_500() -> None:
    class _FailingPool:
        async def call_tool(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Upstream failed with Authorization: Bearer tok_hidden_99")

    app = create_app(mode="offline", mcp_pool=_FailingPool())  # type: ignore[arg-type]
    with TestClient(app, raise_server_exceptions=False) as client:
        preset = _get_presets_by_category(client)["legal_only"]
        res = client.post(
            "/v1/query",
            json={"query": preset["query"], "attached_receipt_ids": [], "variant": "M"},
        )
        assert res.status_code == 500
        body_text = res.text.lower()
        assert "tok_hidden_99" not in body_text
        assert "authorization" not in body_text
        assert "traceback" not in body_text
        assert res.json() == {"detail": "Internal error while processing query."}
