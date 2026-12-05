"""Offline integration tests across all 3 specialist MCP servers and ReplayStore."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from evidence_route.contracts import ExecutionPlan, SubTask
from evidence_route.orchestrator.engine import OrchestratorEngine, build_default_mcp_pool
from evidence_route.orchestrator.replay import ReplayStore


@pytest.mark.anyio
async def test_offline_e2e_single_agent_legal_and_bi() -> None:
    engine = OrchestratorEngine(build_default_mcp_pool())

    legal_res = await engine.run(
        "Thời hạn chậm nhất thông báo vi phạm bảo vệ dữ liệu cá nhân là bao lâu?",
        run_id="run_e2e_legal",
        trace_id="trace_e2e_legal",
    )
    assert legal_res.states_visited == ["route", "decompose", "delegate", "verify", "respond"]
    assert legal_res.response.status == "answered"
    assert any(ev.evidence_id.startswith("EV_RAG_") for ev in legal_res.evidence)
    assert all(ev.run_id == "run_e2e_legal" for ev in legal_res.evidence)

    bi_res = await engine.run(
        "Tổng doanh thu năm 2025 toàn công ty là bao nhiêu VND?",
        run_id="run_e2e_bi",
        trace_id="trace_e2e_bi",
    )
    assert bi_res.response.status == "answered"
    assert any(
        ev.evidence_id.startswith("EV_BI_") and ev.value == Decimal("84000000000")
        for ev in bi_res.evidence
    )


@pytest.mark.anyio
async def test_offline_e2e_multi_agent_parallel_receipt_and_legal() -> None:
    engine = OrchestratorEngine(build_default_mcp_pool())

    res = await engine.run(
        "Kiểm tra hóa đơn r0002 với quy định hạn mức ví điện tử hàng tháng theo V76.",
        attached_receipt_ids=["r0002"],
        run_id="run_e2e_multi",
        trace_id="trace_e2e_multi",
    )
    assert res.response.status == "answered"
    prefixes = {ev.evidence_id.split("_", 2)[1] for ev in res.evidence}
    assert prefixes == {"REC", "RAG"}
    assert any(
        ev.evidence_id == "EV_REC_r0002_total" and ev.value == Decimal("120000000")
        for ev in res.evidence
    )


@pytest.mark.anyio
async def test_offline_e2e_preserves_receipt_review_status() -> None:
    engine = OrchestratorEngine(build_default_mcp_pool())

    mismatch = await engine.run(
        "Kiểm tra tổng tiền hóa đơn r0009 và hạn mức ví điện tử.",
        attached_receipt_ids=["r0009"],
        run_id="run_e2e_r0009",
    )
    assert mismatch.response.status == "abstained"
    assert mismatch.response.reason_code == "receipt_requires_review"

    missing_total = await engine.run(
        "Cho biết tổng tiền hóa đơn r0010.",
        attached_receipt_ids=["r0010"],
        run_id="run_e2e_r0010",
    )
    assert missing_total.response.status == "needs_clarification"
    assert missing_total.response.clarification_question is not None
    assert "total_missing" in missing_total.response.clarification_question


@pytest.mark.anyio
async def test_offline_e2e_out_of_scope_and_unattached_receipt_blocked() -> None:
    pool = build_default_mcp_pool()
    engine = OrchestratorEngine(pool)

    oos = await engine.run(
        "Hóa đơn từ 20 triệu đồng có được khấu trừ thuế GTGT đầu vào không?",
        run_id="run_e2e_oos",
    )
    assert oos.response.status == "abstained"
    assert oos.response.reason_code == "out_of_scope_or_no_agent"

    blocked = await pool.call_tool(
        role="receipt",
        agent="receipt",
        tool="receipt_get",
        args={"receipt_id": "r0002"},
        run_id="run_e2e_blocked",
        attached_receipt_ids=["r0001"],
    )
    assert blocked.status == "error"
    assert "RECEIPT_NOT_ATTACHED_TO_REQUEST" in blocked.warnings


@pytest.mark.anyio
async def test_offline_e2e_max_steps_and_replay_roundtrip(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")
    recording_pool = build_default_mcp_pool(replay_store=store, record_replay=True)
    recording_engine = OrchestratorEngine(recording_pool)

    first = await recording_engine.run(
        "Tổng doanh thu năm 2025 toàn công ty và quy định hạn mức ví điện tử V76.",
        attached_receipt_ids=["r0002"],
        run_id="run_record_1",
    )
    assert first.response.status == "answered"
    assert list(store.tools_dir.glob("*.json"))

    # Replay-only pool with zero live servers rebinds run_id from disk snapshots cleanly.
    replay_only_pool = build_default_mcp_pool(replay_store=store, replay_only=True)
    replay_only_pool.servers.clear()
    replay_engine = OrchestratorEngine(replay_only_pool)

    second = await replay_engine.run(
        "Tổng doanh thu năm 2025 toàn công ty và quy định hạn mức ví điện tử V76.",
        attached_receipt_ids=["r0002"],
        run_id="run_replay_2",
    )
    assert second.response.status == "answered"
    assert all(ev.run_id == "run_replay_2" for ev in second.evidence)

    # Max-steps guard rejects oversized plans without executing tools past budget.
    tight_engine = OrchestratorEngine(
        recording_pool,
        max_steps=3,
        router=lambda _q, _r: ["legal", "bi", "receipt"],
        decomposer=lambda _q, _a, _r: ExecutionPlan(
            intent="oversized",
            subtasks=[
                SubTask(
                    subtask_id="t1",
                    agent="legal",
                    tool="legal_lookup",
                    args={"query": "điều 26 ví điện tử"},
                ),
                SubTask(
                    subtask_id="t2",
                    agent="receipt",
                    tool="receipt_get",
                    args={"receipt_id": "r0002"},
                ),
            ],
        ),
    )
    capped = await tight_engine.run(
        "Check max steps",
        attached_receipt_ids=["r0002"],
        run_id="run_capped",
    )
    assert capped.response.status == "abstained"
    assert capped.response.reason_code == "max_steps_exceeded"
