"""v3.6 W1-C unit tests: B07, B08, B13, B25-producer, and B28 hardening."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import mcp
import pytest
from mcp.types import TextContent
from pydantic import BaseModel

import evidence_route.contracts as _c
from evidence_route import legal as _leg
from evidence_route.legal import vector_index as vi
from evidence_route.mcp_servers.receipt import build_receipt_server
from evidence_route.orchestrator import OrchestratorEngine, SingleAgentRunner
from evidence_route.orchestrator import build_default_mcp_pool as _pool
from evidence_route.planning.decomposer import Decomposer
from evidence_route.planning.premises import extract_premises
from evidence_route.receipt.verify import extract_and_verify_live_receipt_image as _live_img
from evidence_route.routing.oos import detect_oos_reason

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "data" / "receipts"
_SAMPLE_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


class _StubLLM:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    async def complete(
        self, messages: Sequence[_c.LLMMessage], tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> _c.LLMResponse:  # fmt: skip
        del messages, tools, schema
        u = _c.LLMUsage(tokens_in=20, tokens_out=10)
        return _c.LLMResponse(parsed=self._payload, usage=u, model="stub")


def _install_mock_http(monkeypatch: pytest.MonkeyPatch, raw_r1: dict[str, Any]) -> list[str]:
    calls: list[str] = []
    body = {"receipt": raw_r1["receipt"], "ocr_text": raw_r1["ocr_text"]}
    resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    class _Client:
        async def __aenter__(self) -> _Client:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def post(self, url: str, **_kw: Any) -> Any:
            calls.append(url)
            return resp

    monkeypatch.setattr(httpx, "AsyncClient", lambda **_kw: _Client())
    return calls


async def _call_extract(srv: Any, image_path: str) -> _c.ToolResult:
    args = {"receipt_id": "r0001", "image_path": image_path}
    async with mcp.Client(srv) as cli:
        res = await cli.call_tool("receipt_extract_image", args)
    assert isinstance(first := res.content[0], TextContent)
    return _c.ToolResult.model_validate_json(first.text)


def test_b07_premise_signed_amount_parsing() -> None:
    neg, pos = Decimal("-40000000"), Decimal("40000000")
    neg_qs = (
        "Tôi đã chi tiêu trước đó là -40 triệu đồng", "Trước đó là -40 triệu đồng",
        "Prior monthly spend is -40 triệu đồng", "Prior spend=-40 triệu đồng",
        "Đã chi tiêu trước đó: (-40 triệu đồng)", "Đã chi tiêu trước đó là \u221240 triệu đồng",
    )  # fmt: skip
    for q in neg_qs:
        assert extract_premises(q).monthly_prior_spend_vnd == neg, q
    pos_qs = (
        "Chi tiêu trước đó - 40 triệu đồng", "Tôi đã chi tiêu - 40 triệu đồng",
        "Đã chi tiêu khoảng 10-40 triệu đồng",
    )  # fmt: skip
    for q in pos_qs:
        assert extract_premises(q).monthly_prior_spend_vnd == pos, q


def test_b08_attached_receipt_tax_oos_routing_and_zero_drift() -> None:
    q_tax = "Hóa đơn r0003 trên 20 triệu đồng có bắt buộc chuyển khoản để khấu trừ thuế GTGT không?"
    assert detect_oos_reason(q_tax, has_attached_receipts=True) == "tax_law_out_of_scope"
    assert extract_premises(q_tax, ["r0003"]).scope_out_of_bounds_reason == "tax_law_out_of_scope"
    # Unattached queries stay untouched to preserve 360/360 G1 outputs.
    assert extract_premises(q_tax, []).scope_out_of_bounds_reason is None
    assert extract_premises(q_tax, ["bad"]).scope_out_of_bounds_reason is None
    for q_keep, att in (
        ("Hóa đơn r0015: cho tôi tiền VAT và tổng cộng là bao nhiêu?", ["r0015"]),
        ("Hóa đơn r0003 chiếm bao nhiêu % doanh thu năm 2025 (đã gồm thuế GTGT)?", ["r0003"]),
        ("Hóa đơn r0003 theo V76 Điều 26 (gồm thuế GTGT) có vượt hạn mức không?", ["r0003"]),
        ("Chính sách hoàn tiền nội bộ của Ví Mây là gì?", ["r0003"]),
    ):
        assert detect_oos_reason(q_keep, has_attached_receipts=True) is None, q_keep
        assert extract_premises(q_keep, att).scope_out_of_bounds_reason is None

    async def _run_all() -> list[_c.FinalResponse]:
        p = _pool()
        rs: tuple[Any, ...] = (
            OrchestratorEngine(p, variant="M"), OrchestratorEngine(p, variant="K"),
            SingleAgentRunner(p),
        )  # fmt: skip
        return [(await r.run(q_tax, attached_receipt_ids=["r0003"])).response for r in rs]

    for resp in asyncio.run(_run_all()):
        assert resp.status == "abstained" and resp.reason_code == "tax_law_out_of_scope"


def test_b25_decomposer_omitted_receipts_deterministic_and_llm() -> None:
    dec, nine = Decomposer().decompose, [f"r000{i}" for i in range(1, 10)]
    q_all, q_sub = "Tổng tiền 9 hóa đơn đính kèm.", "Tổng tiền hóa đơn r0001 và r0002?"
    q_mix = "Tổng hợp 7 hóa đơn, doanh thu năm 2025 và hạn mức V76 Điều 26."
    ags: tuple[list[_c.SpecialistAgentName], ...] = (
        ["receipt"], ["bi"], ["receipt", "bi"], ["receipt", "bi", "legal"],
    )  # fmt: skip
    ags_r, ags_bi, ags_rb, ags_3 = ags
    for q, ag, att, exp_n, exp_om, exp_rec in (
        (q_all, ags_r, nine, 8, True, 8), (q_all, ags_r, nine[:8], 8, False, 8),
        (q_sub, ags_r, nine, 2, False, 2), (q_mix, ags_3, nine[:7], 8, True, 6),
        ("Tổng doanh thu năm 2025?", ags_bi, nine, 1, False, 0),
    ):  # fmt: skip
        dr = asyncio.run(dec(q, ag, attached_receipt_ids=att))
        assert (len(dr.plan.subtasks), dr.omitted_receipts) == (exp_n, exp_om)
        assert sum(t.agent == "receipt" for t in dr.plan.subtasks) == exp_rec

    def _mk(rids: Sequence[str], extra: Sequence[dict[str, Any]] = ()) -> Decomposer:
        t = "receipt_get"
        subs = [
            {"subtask_id": f"r{i}", "agent": "receipt", "tool": t, "args": {"receipt_id": r}}
            for i, r in enumerate(rids, 1)
        ] + list(extra)
        return Decomposer(_StubLLM({"intent": "rec", "subtasks": subs}))

    bi2 = [
        {"subtask_id": f"b{i}", "agent": "bi", "tool": "describe_dataset", "args": {}}
        for i in (1, 2)
    ]
    for d, q, ag, att, exp_om in (
        (_mk(nine[:8]), q_all, ags_r, nine, True),
        (_mk(["r0001", "r0002"]), q_sub, ags_r, nine, False),
        (_mk(nine[:6], bi2), q_all, ags_rb, nine[:7], True),
    ):
        assert asyncio.run(d.decompose(q, ag, attached_receipt_ids=att)).omitted_receipts is exp_om


def test_b13_legal_cache_descriptor_hex_precision_and_non_finite() -> None:
    chunks = json.loads((REPO_ROOT / "data/replay/legal_chunks.json").read_text("utf-8"))
    items = chunks["passages"] if isinstance(chunks, dict) else chunks
    default_ps = [_c.LegalPassage.model_validate(x) for x in items]
    assert _leg.InMemoryLegalBackend(default_ps).cache_descriptor == "bm25:default"

    p = default_ps[:1]
    sha, cfg = vi.compute_passage_inputs_sha256(p), _leg.HybridRetrievalConfig()

    def cd(ms: float) -> str:
        return vi._compute_cache_descriptor("bm25", ms, 0.25, p, sha, None, (None, None), None, cfg)

    assert cd(0.2500001) != cd(0.2500002) and cd(0.2500001).startswith("bm25:")
    assert cd(-0.0) == cd(0.0)
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="finite"):
            cd(bad)


@pytest.mark.anyio
async def test_b28_live_image_confinement_and_mocked_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed, url, allow = tmp_path / "sample_images", "http://127.0.0.1:9999", frozenset({"r0001"})
    allowed.mkdir()
    valid_img, outside_img = allowed / "r0001.png", tmp_path / "outside.png"
    for p in (valid_img, outside_img):
        p.write_bytes(_SAMPLE_PNG)
    raw_r1 = json.loads((FIXTURES_DIR / "r0001.json").read_text("utf-8"))
    http_calls = _install_mock_http(monkeypatch, raw_r1)
    monkeypatch.delenv("EVIDENCE_ROUTE_RECEIPT_IMAGES_DIR", raising=False)
    srv_kw: dict[str, Any] = {
        "allowed_receipt_ids": {"r0001"}, "live_image_enabled": True, "live_api_url": url,
    }  # fmt: skip

    async def _call(path: str) -> _c.ToolResult:
        return await _live_img(
            "r0001", path, allowed_ids=allow, live_api_url=url, images_root=allowed, run_id="r"
        )

    no_root = build_receipt_server(FIXTURES_DIR, **srv_kw)
    for arg in ("<sample_path>", str(valid_img)):
        res = await _call_extract(no_root, arg)
        assert res.status == "error" and res.warnings == ["IMAGE_NOT_FOUND"]

    for bad, exp in (
        (str(outside_img), "error"), ("../outside.png", "error"), ("missing.png", "insufficient"),
    ):  # fmt: skip
        r_bad = await _call(bad)
        assert r_bad.status == exp and r_bad.warnings == ["IMAGE_NOT_FOUND"]

    sym = allowed / "sym_r0001.png"
    try:
        sym.symlink_to(valid_img)
    except OSError:
        sym.write_bytes(_SAMPLE_PNG)
        orig = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == sym.name or orig(self))
    r_sym = await _call(str(sym))
    assert r_sym.status == "error" and r_sym.warnings == ["IMAGE_NOT_FOUND"] and not http_calls

    srv = build_receipt_server(FIXTURES_DIR, images_dir=allowed, **srv_kw)
    ok = await _call_extract(srv, "r0001.png")
    assert ok.status == "ok" and ok.data["total"] == 120000000 and len(http_calls) == 1
