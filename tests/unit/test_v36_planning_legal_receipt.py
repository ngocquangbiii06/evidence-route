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
from evidence_route.planning.decomposer import Decomposer, _reconcile_plan_receipts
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
    neg, neg_half, pos = Decimal("-40000000"), Decimal("-40500000"), Decimal("40000000")
    neg_qs = (
        ("Tôi đã chi tiêu trước đó là -40 triệu đồng", neg),
        ("Trước đó là -40 triệu đồng", neg),
        ("Prior monthly spend is -40 triệu đồng", neg),
        ("Prior spend=-40 triệu đồng", neg),
        ("Đã chi tiêu trước đó: (-40 triệu đồng)", neg),
        ("Đã chi tiêu trước đó là \u221240 triệu đồng", neg),
        ("Đã chi \u201c-40 triệu\u201d", neg),
        ("Trước đó là (-40,5 triệu)", neg_half),
        ("Trước đó là \u201c-40 triệu\u201d", neg),
        ("Đã chi [-40 triệu]", neg),
        ("Đã chi '-40 triệu'", neg),
        ('Đã chi "-40 triệu"', neg),
        ("Đã chi \u2018-40 triệu\u2019", neg),
        ("Prior monthly spend is (-40,5 triệu)", neg_half),
    )
    for q, exp in neg_qs:
        assert extract_premises(q).monthly_prior_spend_vnd == exp, q
    pos_qs = (
        "Chi tiêu trước đó - 40 triệu đồng", "Tôi đã chi tiêu - 40 triệu đồng",
        "Đã chi tiêu khoảng 10-40 triệu đồng", "Đã chi 30-40 triệu",
    )  # fmt: skip
    for q in pos_qs:
        assert extract_premises(q).monthly_prior_spend_vnd == pos, q
    q_lim = (
        "Hóa đơn r0003 trả bằng ví điện tử cá nhân (không phải ĐVCNTT, hàng thương mại). "
        "Đã chi \u201c-40 triệu\u201d. Có vượt hạn mức V76 Điều 26 không?"
    )
    r_lim = asyncio.run(
        OrchestratorEngine(_pool(), variant="M").run(q_lim, attached_receipt_ids=["r0003"])
    )
    assert r_lim.response.status == "needs_clarification"


def test_b08_attached_receipt_tax_oos_routing_and_zero_drift() -> None:
    q_tax = "Hóa đơn r0003 trên 20 triệu đồng có bắt buộc chuyển khoản để khấu trừ thuế GTGT không?"
    q_bad = "Khấu trừ thuế GTGT có cần chuyển khoản không?"
    q_vat = "Hóa đơn r0015: tiền thuế GTGT là bao nhiêu?"
    q_ds = "Hóa đơn r0003 chiếm bao nhiêu % doanh số năm 2025 (đã gồm thuế GTGT)?"
    for q in (
        q_tax,
        "Hóa đơn r0003 có được hoàn thuế GTGT không?",
        "Hóa đơn r0003 có phải kê khai thuế GTGT không?",
        "Hóa đơn r0003 áp dụng thuế suất GTGT theo quy định 8% hay 10%?",
    ):
        assert detect_oos_reason(q, True, attached_receipt_ids=["r0003"]) == "tax_law_out_of_scope"
        assert extract_premises(q, ["r0003"]).scope_out_of_bounds_reason == "tax_law_out_of_scope"
    # Invalid/missing receipt IDs never activate the attached-receipt tax branch.
    assert detect_oos_reason(q_tax, has_attached_receipts=True) is None
    assert detect_oos_reason(q_tax, True, attached_receipt_ids=["bad"]) is None
    assert extract_premises(q_tax, []).scope_out_of_bounds_reason is None
    assert extract_premises(q_tax, ["bad"]).scope_out_of_bounds_reason is None
    for q_keep, att in (
        (q_vat, ["r0015"]),
        ("Hóa đơn r0015: cho tôi tiền VAT và tổng cộng là bao nhiêu?", ["r0015"]),
        ("Thuế GTGT trên hóa đơn r0015 là bao nhiêu?", ["r0015"]),
        ("Hóa đơn r0015: trường vat là bao nhiêu?", ["r0015"]),
        ("Hóa đơn r0003 chiếm bao nhiêu % doanh thu năm 2025 (đã gồm thuế GTGT)?", ["r0003"]),
        (q_ds, ["r0003"]),
        ("Lấy doanh số năm 2025 làm mẫu số, tỷ trọng hóa đơn r0003 (gồm thuế GTGT)?", ["r0003"]),
        ("Hóa đơn r0003 theo V76 Điều 26 (gồm thuế GTGT) có vượt hạn mức không?", ["r0003"]),
        ("Chính sách hoàn tiền nội bộ của Ví Mây là gì?", ["r0003"]),
    ):
        assert detect_oos_reason(q_keep, True, attached_receipt_ids=att) is None, q_keep
        assert extract_premises(q_keep, att).scope_out_of_bounds_reason is None, q_keep

    async def _run_all(q: str, att: list[str]) -> list[_c.FinalResponse]:
        p = _pool()
        rs: tuple[Any, ...] = (
            OrchestratorEngine(p, variant="M"), OrchestratorEngine(p, variant="K"),
            SingleAgentRunner(p),
        )  # fmt: skip
        return [(await r.run(q, attached_receipt_ids=att)).response for r in rs]

    for resp in asyncio.run(_run_all(q_tax, ["r0003"])):
        assert resp.status == "abstained" and resp.reason_code == "tax_law_out_of_scope"
    for q_ok, att in ((q_vat, ["r0015"]), (q_ds, ["r0003"])):
        for resp in asyncio.run(_run_all(q_ok, att)):
            assert resp.reason_code != "tax_law_out_of_scope", (q_ok, resp)
    bad_m, bad_k, _ = asyncio.run(_run_all(q_bad, ["bad"]))
    assert bad_m.reason_code == "planned_specialist_missing_or_failed"
    assert bad_k.reason_code == "planned_specialist_missing_or_failed"
    unatt_m, unatt_k, _ = asyncio.run(_run_all(q_bad, []))
    assert unatt_m.reason_code == "out_of_scope_or_no_agent"
    assert unatt_k.reason_code == "out_of_scope_or_no_agent"


def test_b08_attached_receipt_vat_lookup_vs_deductibility() -> None:
    q_fp = "Hóa đơn r0003 đã thanh toán 20 triệu bằng tiền mặt, VAT là bao nhiêu?"
    q_fn = "Thuế GTGT trên hóa đơn r0003 có được khấu trừ không?"
    for q in (
        q_fp,
        "Hóa đơn r0003 thanh toán 20 triệu bằng chuyển khoản, thuế GTGT là bao nhiêu?",
        "Hóa đơn r0003 trị giá 20 triệu bằng tiền mặt, tiền thuế GTGT là bao nhiêu?",
        "Thuế suất trên hóa đơn r0003 là bao nhiêu (%)?",
        "Hóa đơn r0003 (đã gồm thuế GTGT) có vượt hạn mức ví điện tử theo quy định không?",
    ):
        assert detect_oos_reason(q, True, attached_receipt_ids=["r0003"]) is None, q
        assert extract_premises(q, ["r0003"]).scope_out_of_bounds_reason is None, q
    for q in (
        q_fn,
        "Tiền thuế GTGT trên hóa đơn r0003 có được khấu trừ không?",
        "VAT trên hóa đơn r0003 có được hoàn thuế không?",
        "Thuế trên hóa đơn r0003 có phải kê khai không?",
        "Hóa đơn r0003 trên 20 triệu trả tiền mặt có được khấu trừ không?",
        "Hóa đơn r0003 trên 20 triệu trả tiền mặt có hợp lệ về thuế không?",
        "Hóa đơn r0003 trên 20 triệu trả tiền mặt có đủ điều kiện thuế GTGT không?",
    ):
        assert detect_oos_reason(q, True, attached_receipt_ids=["r0003"]) == "tax_law_out_of_scope"
        assert extract_premises(q, ["r0003"]).scope_out_of_bounds_reason == "tax_law_out_of_scope"

    async def _run_all(q: str) -> list[_c.FinalResponse]:
        p = _pool()
        rs: tuple[Any, ...] = (
            OrchestratorEngine(p, variant="M"),
            OrchestratorEngine(p, variant="K"),
            SingleAgentRunner(p),
        )
        return [(await r.run(q, attached_receipt_ids=["r0003"])).response for r in rs]

    for resp in asyncio.run(_run_all(q_fp)):
        assert resp.reason_code != "tax_law_out_of_scope", resp
    for resp in asyncio.run(_run_all(q_fn)):
        assert resp.status == "abstained" and resp.reason_code == "tax_law_out_of_scope", resp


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


def test_b25_llm_receipt_restore_slot_reservation_and_short_plan() -> None:
    eight = [f"r000{i}" for i in range(1, 9)]

    def _mk(rids: Sequence[str], extra: Sequence[dict[str, Any]] = ()) -> Decomposer:
        subs = [
            {
                "subtask_id": f"r{i}",
                "agent": "receipt",
                "tool": "receipt_get",
                "args": {"receipt_id": r},
            }  # fmt: skip
            for i, r in enumerate(rids, 1)
        ] + list(extra)
        return Decomposer(_StubLLM({"intent": "rec", "subtasks": subs}))

    # Missing requested receipt in <8-step LLM draft is restored in deterministic order.
    dr_restored = asyncio.run(
        _mk(["r0001"]).decompose(
            "Tổng tiền 2 hóa đơn đính kèm.", ["receipt"], attached_receipt_ids=["r0001", "r0002"]
        )  # fmt: skip
    )
    r_ids = [t.args["receipt_id"] for t in dr_restored.plan.subtasks if t.agent == "receipt"]
    assert r_ids == ["r0001", "r0002"] and dr_restored.omitted_receipts is False

    # 8-receipt LLM draft must preserve BI and legal specialist slots within max_steps=8.
    dr_rb = asyncio.run(
        _mk(eight).decompose(
            "Tổng hợp 8 hóa đơn và doanh thu 2025.", ["receipt", "bi"], attached_receipt_ids=eight
        )  # fmt: skip
    )
    assert len(dr_rb.plan.subtasks) == 8 and dr_rb.omitted_receipts is True
    assert sum(t.agent == "receipt" for t in dr_rb.plan.subtasks) == 7
    assert sum(t.agent == "bi" for t in dr_rb.plan.subtasks) == 1

    dr_3 = asyncio.run(
        _mk(eight).decompose(
            "Tổng hợp 8 hóa đơn, doanh thu 2025 và V76 Điều 26.",
            ["receipt", "bi", "legal"],
            attached_receipt_ids=eight,
        )  # fmt: skip
    )
    assert len(dr_3.plan.subtasks) == 8 and dr_3.omitted_receipts is True
    assert sum(t.agent == "receipt" for t in dr_3.plan.subtasks) == 6
    assert sum(t.agent == "bi" for t in dr_3.plan.subtasks) == 1
    assert sum(t.agent == "legal" for t in dr_3.plan.subtasks) == 1

    # Short plan (<8 steps) still flags omitted_receipts when remaining capacity is 0.
    short_plan = _c.ExecutionPlan(
        intent="rec",
        subtasks=[
            _c.SubTask(
                subtask_id="r1", agent="receipt", tool="receipt_get", args={"receipt_id": "r0001"}
            ),  # fmt: skip
            *[
                _c.SubTask(subtask_id=f"b{i}", agent="bi", tool="describe_dataset", args={})
                for i in range(1, 7)
            ],  # fmt: skip
        ],
    )
    _, om_short = _reconcile_plan_receipts(
        short_plan, ["receipt", "bi", "legal"], ["r0001", "r0002"]
    )
    assert len(short_plan.subtasks) == 7 and om_short is True


def test_b25_llm_excess_non_receipt_subtasks_cap_and_slot_reservation() -> None:
    q = "Tổng hợp 2 hóa đơn r0001 và r0002, doanh thu năm 2025 và V76 Điều 26."
    two: list[str] = ["r0001", "r0002"]
    ags3: list[_c.SpecialistAgentName] = ["receipt", "bi", "legal"]

    def _bi(n: int) -> list[dict[str, Any]]:
        return [{"subtask_id": f"b{i}", "agent": "bi", "tool": "describe_dataset", "args": {}}
                for i in range(1, n + 1)]  # fmt: skip

    def _rec(rids: Sequence[str]) -> list[dict[str, Any]]:
        return [{"subtask_id": f"r{i}", "agent": "receipt", "tool": "receipt_get",
                 "args": {"receipt_id": r}} for i, r in enumerate(rids, 1)]  # fmt: skip

    def _leg(n: int) -> list[dict[str, Any]]:
        return [{"subtask_id": f"l{i}", "agent": "legal", "tool": "legal_lookup",
                 "args": {"query": f"V76 Điều {25 + i} quy định ví điện tử", "top_k": 5}}
                for i in range(1, n + 1)]  # fmt: skip

    def _counts(plan: _c.ExecutionPlan) -> tuple[int, int, int]:
        _c.ExecutionPlan.model_validate(plan.model_dump())
        ts = plan.subtasks
        return (sum(t.agent == "bi" for t in ts), sum(t.agent == "receipt" for t in ts),
                sum(t.agent == "legal" for t in ts))  # fmt: skip

    # Repro (a) 8 BI, Repro (b) 7 BI+1 rec, 6 BI+3 legal, and 5 BI (both receipts fit).
    for subs, exp_om, exp_cnt in (
        (_bi(8), True, (6, 1, 1)),
        (_bi(7) + _rec(["r0001"]), True, (6, 1, 1)),
        (_bi(6) + _leg(3), True, (4, 1, 3)),
        (_bi(5), False, (5, 2, 1)),
    ):
        dr = asyncio.run(
            Decomposer(_StubLLM({"intent": "mix", "subtasks": subs})).decompose(
                q, ags3, attached_receipt_ids=two
            )
        )
        assert len(dr.plan.subtasks) == 8 and dr.omitted_receipts is exp_om
        assert _counts(dr.plan) == exp_cnt

    dr_nr = asyncio.run(
        Decomposer(_StubLLM({"intent": "bl", "subtasks": _bi(8)})).decompose(
            "Doanh thu năm 2025 và V76 Điều 26.", ["bi", "legal"]
        )
    )
    assert len(dr_nr.plan.subtasks) == 8 and dr_nr.omitted_receipts is False
    assert _counts(dr_nr.plan) == (7, 0, 1)

    # Direct _reconcile_plan_receipts trims oversized plans while keeping specialists & rules.
    over_plan = _c.ExecutionPlan(
        intent="over",
        subtasks=[
            _c.SubTask(
                subtask_id="r1", agent="receipt", tool="receipt_get", args={"receipt_id": "r0001"}
            ),  # fmt: skip
            *[
                _c.SubTask(subtask_id=f"b{i}", agent="bi", tool="describe_dataset", args={})
                for i in range(1, 9)
            ],  # fmt: skip
        ],
        rule_id="receipt_to_segment_revenue_ratio",
        rule_steps=(
            _c.RuleStep(
                step_id="step_1",
                rule_id="receipt_to_segment_revenue_ratio",
                inputs={"receipt": "r1", "bi": "b1"},
            ),
        ),  # fmt: skip
    )
    trimmed, om_over = _reconcile_plan_receipts(over_plan, ags3, two)
    assert len(trimmed.subtasks) == 7 and om_over is True and len(trimmed.rule_steps) == 1
    assert _counts(trimmed) == (6, 1, 0)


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

    orig_resolve = Path.resolve

    def _eloop(self: Path, strict: bool = False) -> Path:
        if self.name == "<sample_path>":
            raise RuntimeError("Symlink loop from <sample_path>")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _eloop)
    r_loop = await _call("<sample_path>")
    assert r_loop.status == "error" and r_loop.warnings == ["IMAGE_NOT_FOUND"] and not http_calls
    monkeypatch.setattr(Path, "resolve", orig_resolve)

    srv = build_receipt_server(FIXTURES_DIR, images_dir=allowed, **srv_kw)
    ok = await _call_extract(srv, "r0001.png")
    assert ok.status == "ok" and ok.data["total"] == 120000000 and len(http_calls) == 1
