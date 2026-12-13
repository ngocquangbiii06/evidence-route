"""Offline regression checks for the v3.6 LLM, approval and OCR boundaries."""

import json
from decimal import Decimal, localcontext
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from evidence_route import approval as ap
from evidence_route import contracts as c
from evidence_route.api.app import create_app
from evidence_route.api.schemas import ReconcileLedgerRowInput
from evidence_route.llm import anthropic, base, replay
from evidence_route.orchestrator.runtime import EngineRunResult
from scripts import v34_ocr_eval as ocr


def test_schema_cache_isolated_from_nested_mutation() -> None:
    class Sample(BaseModel):
        title: str

    with patch.object(Sample, "model_json_schema", wraps=Sample.model_json_schema) as build:
        first = base._normalize_schema(Sample)
        assert first
        first[1]["properties"]["title"].clear()
        second = base._normalize_schema(Sample)
        assert second and second[1]["properties"]["title"]["type"] == "string"
        assert build.call_count == 1


def test_strip_only_schema_metadata() -> None:
    leaf = {"type": "string", "title": "Title"}
    schema = {"title": "Object", "properties": {"title": leaf}, "default": {"title": "data"}}
    assert anthropic.strip_schema_titles(schema) == {
        "properties": {"title": {"type": "string"}},
        "default": {"title": "data"},
    }
    assert leaf["title"] == "Title"
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        nested = {"$defs": {"title": {"items": {key: [{"additionalProperties": leaf}]}}}}
        result = anthropic.strip_schema_titles(nested)
        assert result["$defs"]["title"]["items"][key] == [
            {"additionalProperties": {"type": "string"}}
        ]


@pytest.mark.parametrize("tool", [True, False])
def test_replay_scrubbed_before_atomic_replace(tmp_path: Path, tool: bool) -> None:
    store = replay.ReplayStore(tmp_path)
    data = {"nested": [{" Access-Token ": "hidden", "ocr-text": "raw", "text": "Bearer abcdef"}]}

    def write() -> Path:
        if tool:
            return store.put_tool("key", c.ToolResult(status="ok", data=data))
        return store.put_llm("key", {"data": data})

    path = write()
    saved = path.read_bytes()
    assert json.loads(saved)["data"] == {"nested": [{"text": "Bearer [REDACTED]"}]}
    data.clear()
    with patch("os.replace", side_effect=OSError), pytest.raises(OSError):
        write()
    assert path.read_bytes() == saved


def test_persisting_scrubbed_llm_payload_preserves_single_redaction(tmp_path: Path) -> None:
    store = replay.ReplayStore(tmp_path)
    payload = {"content": "ocr_text: raw\nauthorization: Bearer abcdef"}
    store.put_llm("key", replay.scrub_replay_payload(payload))
    assert store.get_llm("key") == {"content": "ocr_text: [REDACTED]\nauthorization: [REDACTED]"}


def test_bearer_header_with_explicit_secret_is_redacted_once() -> None:
    secret = "sk-ant-" + "dummy-test-key"
    header = f"authorization: Bearer {secret}"
    scrubbed = replay.scrub_secrets(header, secrets=(secret,))
    assert scrubbed == "authorization: [REDACTED]"
    assert replay.scrub_secrets(scrubbed) == scrubbed


def _context(tid: str) -> ap.GovernanceContext:
    ev = c.EvidenceItem(evidence_id="EV_CALC_value", run_id="run", agent="rules", tool="rule",
        source_ref="calc", source_version="v1", value=Decimal("-99999999"), unit="VND")  # fmt: skip
    claim = c.Claim(claim_id="c1", kind="derived", text="Amount", rule_id="rule",
        evidence_ids=[ev.evidence_id])  # fmt: skip
    response = c.FinalResponse(status="answered", reason_code="ok", trace_id=tid, claims=[claim])
    return ap.GovernanceContext(run_id="run", trace_id=tid, query="q", sanitized_query="q",
        attached_receipt_ids=(), guard_verdict=c.GuardVerdict(), final_response=response,
        verified_evidence=(ev,), tool_results=(), audit_tool_calls=())  # fmt: skip


def test_approval_threshold_ignores_low_caller_precision() -> None:
    with localcontext(prec=4):
        resp, _ = ap.GovernanceCoordinator().finalize_governance(_context("trace"))
        assert resp.status == "answered"


class _Runner:
    def __init__(self, *, governance: ap.GovernanceHook, **kwargs: object) -> None:
        self.gov = governance

    async def run(self, query: str, **kwargs: object) -> EngineRunResult:
        resp, ev = self.gov.finalize_governance(_context(query))
        return EngineRunResult(
            run_id="run",
            trace_id=query,
            trace=[],
            evidence=ev,
            response=resp,
            states_visited=["route", "delegate", "verify", "respond"],
        )


@pytest.mark.parametrize("variant", ["S", "K", "M"])
@pytest.mark.parametrize("decision", ["approved", "rejected"])
def test_resolve_after_both_caches_evict(variant: str, decision: str) -> None:
    app = create_app(
        mode="offline",
        trace_max_entries=1,
        approval_policy=ap.ApprovalPolicy(amount_threshold_vnd=Decimal(1)),
    )
    with (
        patch("evidence_route.api.app.SingleAgentRunner", _Runner),
        patch("evidence_route.api.app.OrchestratorEngine", _Runner),
        TestClient(app) as client,
    ):
        for i in range(17):
            result = client.post("/v1/query", json={"query": f"t{i}", "variant": variant})
            assert result.json()["response"]["status"] == "pending_approval"
        assert "t0" not in app.state.pending_traces and app.state.trace_store.get("t0") is None
        aid = client.get("/v1/approvals").json()["items"][0]["approval_id"]
        res = client.post(
            f"/v1/approvals/{aid}/decide", json={"decision": decision, "reviewer_id": "tester"}
        )
        assert res.json()["approval"]["status"] == decision
        trace = client.get("/v1/traces/t0").json()
        assert trace["variant"] == variant
        assert trace["states_visited"] == ["route", "delegate", "verify", "respond"]


def test_fifo_retains_pending_and_evicts_by_decision_order() -> None:
    queue = ap.InMemoryApprovalQueue()
    bundle = ap.SanitizedReleaseBundle(approvable=False)
    ids = [
        queue.enqueue(
            _context(f"t{i}"), risk_reasons=["low_confidence_review"], release_bundle=bundle
        ).approval_id
        for i in range(2050)
    ]
    assert len(queue.list_requests("pending")) == 2050
    for aid in reversed(ids[1:]):
        queue.decide(aid, decision="reject", reviewer_id="tester")
    assert queue.get_request(ids[-1]) is None
    assert queue.get_request(ids[1]) is not None and queue.get_request(ids[0]) is not None
    assert len(queue.list_requests("rejected")) == 2048
    assert ids[-1] not in queue._tool_calls


@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_vnd_ceiling(sign: int) -> None:
    def row(amount: int) -> ReconcileLedgerRowInput:
        return ReconcileLedgerRowInput(
            entry_id="x",
            booking_date="2026-01-01",
            channel="bank",
            amount_vnd=Decimal(amount * sign),
        )

    assert row(10**18).amount_vnd == sign * 10**18
    with pytest.raises(ValidationError):
        row(10**18 + 1)


def test_benchmark_reuses_verified_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = ocr.LocalOcrReceiptBackend
    read = backend.resolve_verified_image_bytes
    seen: set[str] = set()

    def once(self: ocr.LocalOcrReceiptBackend, receipt_id: str) -> bytes:
        assert receipt_id not in seen
        seen.add(receipt_id)
        return read(self, receipt_id)

    monkeypatch.setattr(backend, "resolve_verified_image_bytes", once)
    ocr.verify_eval_completeness(ocr.run_v34_benchmark_eval(), check_thresholds=True)
    assert seen
