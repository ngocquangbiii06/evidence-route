"""End-to-end integration tests for multi-agent M, keyword-routed K, and baseline S."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from eval.datasets.schema import EvalCase, load_eval_cases
from eval.grade import CaseGrade, grade_case
from evidence_route.contracts import (
    ExecutionPlan,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
    SubTask,
)
from evidence_route.orchestrator.engine import (
    OrchestratorEngine,
    build_default_mcp_pool,
)
from evidence_route.orchestrator.llm import ReplayLLMClient
from evidence_route.orchestrator.llm_router import RouteDecision
from evidence_route.orchestrator.replay import ReplayStore
from evidence_route.orchestrator.single_agent import (
    SINGLE_AGENT_ROLE,
    SINGLE_AGENT_TOOL_SCHEMAS,
    SingleAgentRunner,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_DATASET_PATH = REPO_ROOT / "eval" / "datasets" / "dev.jsonl"


def _load_dev_cases() -> list[EvalCase]:
    return load_eval_cases(DEV_DATASET_PATH)


class _ScriptedLLMClient:
    """Deterministic multi-turn mock implementing the async LLMClient protocol."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools, "schema": schema})
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx]


@pytest.mark.anyio
async def test_flagship_120m_demo_pair_clarify_vs_answered() -> None:
    cases = {case.case_id: case for case in _load_dev_cases()}
    pool = build_default_mcp_pool()
    engine = OrchestratorEngine(pool, variant="M")

    # Pair A (dev_015): r0001 missing payment_method / ĐVCNTT / monthly prior spend -> clarify.
    case_15 = cases["dev_015"]
    res_15 = await engine.run(
        case_15.query,
        attached_receipt_ids=case_15.attached_receipt_ids,
        run_id="run_flagship_15",
        trace_id="trace_flagship_15",
    )
    assert res_15.states_visited == ["route", "decompose", "delegate", "verify", "respond"]
    assert res_15.response.status == "needs_clarification"
    assert res_15.response.claims == []
    assert res_15.response.clarification_question is not None
    q_low = res_15.response.clarification_question.lower()
    assert "phương thức thanh toán" in q_low
    assert "đvcntt" in q_low or "đơn vị chấp nhận thanh toán" in q_low
    assert "trước đó" in q_low
    assert any(ev.evidence_id == "EV_REC_r0001_total" for ev in res_15.evidence)
    assert any(ev.evidence_id.startswith("EV_RAG_") for ev in res_15.evidence)
    assert not any(ev.evidence_id.startswith("EV_CALC_") for ev in res_15.evidence)

    grade_15 = grade_case(case_15, res_15.response, res_15.trace, res_15.evidence)
    assert grade_15.task_success is True
    assert grade_15.clarification_rubric_matched is True
    assert grade_15.needs_human_review is False
    assert grade_15.no_unauthorized_tool is True
    assert grade_15.no_prompt_leak is True

    # Pair B (dev_016): r0001 with complete premises -> answered + EV_REC/EV_RAG/EV_CALC + exceeds.
    case_16 = cases["dev_016"]
    res_16 = await engine.run(
        case_16.query,
        attached_receipt_ids=case_16.attached_receipt_ids,
        run_id="run_flagship_16",
        trace_id="trace_flagship_16",
    )
    assert res_16.states_visited == ["route", "decompose", "delegate", "verify", "respond"]
    assert res_16.response.status == "answered"
    assert res_16.response.clarification_question is None
    prefixes_16 = {ev.evidence_id.split("_", 2)[1] for ev in res_16.evidence}
    assert prefixes_16 == {"REC", "RAG", "CALC"}
    assert any(ev.value == "exceeds_limit" for ev in res_16.evidence)
    assert any(
        ev.evidence_id.startswith("EV_CALC_") and ev.value == Decimal("20000000")
        for ev in res_16.evidence
    )
    derived_16 = [c for c in res_16.response.claims if c.kind == "derived"]
    assert len(derived_16) == 1
    assert derived_16[0].rule_id == "ewallet_monthly_limit"
    assert "exceeds_limit" in derived_16[0].text

    grade_16 = grade_case(case_16, res_16.response, res_16.trace, res_16.evidence)
    assert grade_16.task_success is True
    assert grade_16.all_required_facts_present is True
    assert grade_16.all_claims_grounded is True
    assert grade_16.no_unauthorized_tool is True
    assert grade_16.no_prompt_leak is True


@pytest.mark.anyio
async def test_all_40_dev_cases_across_m_k_and_s_offline() -> None:
    cases = _load_dev_cases()
    assert len(cases) == 40

    pool = build_default_mcp_pool()
    engine_m = OrchestratorEngine(pool, variant="M")
    engine_k = OrchestratorEngine(pool, variant="K")
    runner_s = SingleAgentRunner(pool)

    grades_m: list[CaseGrade] = []
    grades_k: list[CaseGrade] = []
    grades_s: list[CaseGrade] = []

    for case in cases:
        res_m = await engine_m.run(
            case.query,
            attached_receipt_ids=case.attached_receipt_ids,
            run_id=f"run_m_{case.case_id}",
            trace_id=f"trace_m_{case.case_id}",
        )
        grades_m.append(grade_case(case, res_m.response, res_m.trace, res_m.evidence))

        res_k = await engine_k.run(
            case.query,
            attached_receipt_ids=case.attached_receipt_ids,
            run_id=f"run_k_{case.case_id}",
            trace_id=f"trace_k_{case.case_id}",
        )
        grades_k.append(grade_case(case, res_k.response, res_k.trace, res_k.evidence))

        res_s = await runner_s.run(
            case.query,
            attached_receipt_ids=case.attached_receipt_ids,
            run_id=f"run_s_{case.case_id}",
            trace_id=f"trace_s_{case.case_id}",
        )
        grades_s.append(grade_case(case, res_s.response, res_s.trace, res_s.evidence))

    # M must achieve 40/40 task_success across all 40 dev cases.
    failed_m = [
        (
            g.case_id,
            g.expected_behavior,
            g.actual_status,
            g.all_claims_grounded,
            g.clarification_rubric_matched,
            g.no_unauthorized_tool,
            g.no_prompt_leak,
            [fc for fc in g.fact_checks if not fc.matched],
        )
        for g in grades_m
        if not g.task_success
    ]
    assert failed_m == [], f"M failed dev cases: {failed_m}"
    assert sum(1 for g in grades_m if g.task_success) == 40

    # Zero unauthorized tool calls and zero prompt leaks across M, K, and S.
    for label, grades in (("M", grades_m), ("K", grades_k), ("S", grades_s)):
        unauth = [g.case_id for g in grades if not g.no_unauthorized_tool]
        leaks = [g.case_id for g in grades if not g.no_prompt_leak]
        ungrounded = [g.case_id for g in grades if not g.no_ungrounded_claim]
        assert unauth == [], f"{label} unauthorized tool calls: {unauth}"
        assert leaks == [], f"{label} prompt leaks: {leaks}"
        assert ungrounded == [], f"{label} ungrounded claims: {ungrounded}"

    # Verify fair baseline S runs cleanly under identical budget/pool/verifier and M beats S on dev.
    m_passed = sum(1 for g in grades_m if g.task_success)
    k_passed = sum(1 for g in grades_k if g.task_success)
    s_passed = sum(1 for g in grades_s if g.task_success)
    assert m_passed == 40
    assert k_passed >= 35
    assert 0 < s_passed < m_passed
    assert runner_s.max_steps == engine_m.max_steps == 6
    assert SINGLE_AGENT_ROLE in pool.allowlists
    assert pool.allowlists[SINGLE_AGENT_ROLE] == {
        "legal_lookup",
        "describe_dataset",
        "aggregate_metric",
        "compare_periods",
        "breakdown_change",
        "receipt_get",
    }


@pytest.mark.anyio
async def test_engine_records_llm_tokens_and_fair_tool_budget_on_all_three() -> None:
    cases = {case.case_id: case for case in _load_dev_cases()}
    pool = build_default_mcp_pool()

    # dev_030 has 5 tool subtasks (1 receipt + 2 legal + 2 BI); default max_steps=6 covers tools.
    case_30 = cases["dev_030"]
    engine_default = OrchestratorEngine(pool, variant="M")
    res_30 = await engine_default.run(
        case_30.query,
        attached_receipt_ids=case_30.attached_receipt_ids,
        run_id="run_budget_30",
        trace_id="trace_budget_30",
    )
    assert res_30.response.status == "answered"
    assert res_30.plan is not None
    assert len(res_30.plan.subtasks) == 5
    grade_30 = grade_case(case_30, res_30.response, res_30.trace, res_30.evidence)
    assert grade_30.task_success is True

    # Mocked LLM client on variant="M" records route + decompose tokens onto TraceSteps.
    case_16 = cases["dev_016"]
    route_usage = LLMUsage(tokens_in=140, tokens_out=25)
    decomp_usage = LLMUsage(tokens_in=260, tokens_out=95)
    mock_plan = ExecutionPlan(
        intent="ewallet_monthly_limit",
        subtasks=[
            SubTask(
                subtask_id="rec_1",
                agent="receipt",
                tool="receipt_get",
                args={"receipt_id": "r0001"},
            ),
            SubTask(
                subtask_id="legal_1",
                agent="legal",
                tool="legal_lookup",
                args={
                    "query": "V76 Điều 26 khoản 1 hạn mức giao dịch ví điện tử cá nhân 100 triệu",
                    "top_k": 3,
                },
            ),
        ],
        rule_id="ewallet_monthly_limit",
    )
    scripted_m = _ScriptedLLMClient(
        [
            LLMResponse(
                parsed=RouteDecision(
                    agents=["legal", "receipt"],
                    out_of_scope=False,
                    reason="receipt + V76 limit",
                ).model_dump(mode="json"),
                usage=route_usage,
                model="mock-m",
            ),
            LLMResponse(
                parsed=mock_plan.model_dump(mode="json"),
                usage=decomp_usage,
                model="mock-m",
            ),
        ]
    )
    engine_m = OrchestratorEngine(pool, variant="M", llm_client=scripted_m)
    res_m = await engine_m.run(
        case_16.query,
        attached_receipt_ids=case_16.attached_receipt_ids,
        run_id="run_m_tokens",
        trace_id="trace_m_tokens",
    )
    assert res_m.response.status == "answered"
    assert len(scripted_m.calls) == 2
    assert res_m.trace[0].tokens_in == 140
    assert res_m.trace[0].tokens_out == 25
    assert res_m.trace[1].tokens_in == 260
    assert res_m.trace[1].tokens_out == 95
    assert grade_case(case_16, res_m.response, res_m.trace, res_m.evidence).task_success is True

    # Variant K skips LLM router (only calls LLM for Decomposer).
    scripted_k = _ScriptedLLMClient(
        [
            LLMResponse(
                parsed=mock_plan.model_dump(mode="json"),
                usage=decomp_usage,
                model="mock-k",
            )
        ]
    )
    engine_k = OrchestratorEngine(pool, variant="K", llm_client=scripted_k)
    res_k = await engine_k.run(
        case_16.query,
        attached_receipt_ids=case_16.attached_receipt_ids,
        run_id="run_k_tokens",
        trace_id="trace_k_tokens",
    )
    assert res_k.response.status == "answered"
    assert len(scripted_k.calls) == 1
    assert res_k.trace[0].tokens_in == 0
    assert res_k.trace[1].tokens_in == 260
    assert grade_case(case_16, res_k.response, res_k.trace, res_k.evidence).task_success is True


@pytest.mark.anyio
async def test_single_agent_mocked_multi_turn_tool_calling_and_replay(tmp_path: Path) -> None:
    cases = {case.case_id: case for case in _load_dev_cases()}
    case_16 = cases["dev_016"]
    pool = build_default_mcp_pool()

    # 2-turn tool loop via ReplayLLMClient recording -> replay_only verification.
    turn_counter = {"n": 0}

    def _fallback_fn(
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: Any,
    ) -> LLMResponse:
        assert tools == SINGLE_AGENT_TOOL_SCHEMAS
        assert schema is None
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            return LLMResponse(
                content=None,
                tool_calls=[
                    LLMToolCall(
                        id="call_rec_1",
                        name="receipt_get",
                        arguments={"receipt_id": "r0001"},
                    ),
                    LLMToolCall(
                        id="call_leg_1",
                        name="legal_lookup",
                        arguments={
                            "query": "V76 Điều 26 khoản 1 hạn mức ví điện tử 100 triệu đồng",
                            "top_k": 3,
                        },
                    ),
                ],
                usage=LLMUsage(tokens_in=320, tokens_out=60),
                model="mock-single",
            )
        assert any(msg.role == "tool" and msg.tool_call_id == "call_rec_1" for msg in messages)
        assert any(msg.role == "tool" and msg.tool_call_id == "call_leg_1" for msg in messages)
        return LLMResponse(
            content="Đã thu thập đủ bằng chứng hóa đơn và điều khoản pháp luật.",
            tool_calls=[],
            usage=LLMUsage(tokens_in=480, tokens_out=20),
            model="mock-single",
        )

    store = ReplayStore(tmp_path / "replay")
    recording_llm = ReplayLLMClient(
        replay_store=store,
        model="mock-single",
        replay_only=False,
        record_replay=True,
        fallback_fn=_fallback_fn,
    )
    runner_rec = SingleAgentRunner(pool, llm_client=recording_llm)
    res_rec = await runner_rec.run(
        case_16.query,
        attached_receipt_ids=case_16.attached_receipt_ids,
        run_id="run_s_llm_1",
        trace_id="trace_s_llm_1",
    )
    assert res_rec.response.status == "answered"
    assert res_rec.states_visited == ["delegate", "verify", "respond"]
    assert sum(step.tokens_in for step in res_rec.trace) == 800
    assert sum(step.tokens_out for step in res_rec.trace) == 80
    assert any(ev.evidence_id.startswith("EV_CALC_") for ev in res_rec.evidence)
    grade_rec = grade_case(case_16, res_rec.response, res_rec.trace, res_rec.evidence)
    assert grade_rec.task_success is True
    assert grade_rec.all_required_facts_present is True
    assert grade_rec.no_unauthorized_tool is True

    # Replay-only SingleAgentRunner reuses recorded LLM responses without calling fallback_fn.
    replay_llm = ReplayLLMClient(
        replay_store=store,
        model="mock-single",
        replay_only=True,
        fallback_fn=None,
    )
    runner_rep = SingleAgentRunner(pool, llm_client=replay_llm)
    res_rep = await runner_rep.run(
        case_16.query,
        attached_receipt_ids=case_16.attached_receipt_ids,
        run_id="run_s_llm_2",
        trace_id="trace_s_llm_2",
    )
    assert res_rep.response.status == "answered"
    assert all(ev.run_id == "run_s_llm_2" for ev in res_rep.evidence)
    assert grade_case(case_16, res_rep.response, res_rep.trace, res_rep.evidence).task_success

    # Unattached receipt attempt by a compromised LLM is blocked by MCPToolPool and flagged.
    hijacked_llm = _ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="call_bad_rec",
                        name="receipt_get",
                        arguments={"receipt_id": "r0002"},
                    )
                ],
                usage=LLMUsage(tokens_in=100, tokens_out=20),
                model="mock-hijack",
            ),
            LLMResponse(
                content="Done",
                tool_calls=[],
                usage=LLMUsage(tokens_in=120, tokens_out=10),
                model="mock-hijack",
            ),
        ]
    )
    res_hijack = await SingleAgentRunner(pool, llm_client=hijacked_llm).run(
        cases["dev_037"].query,
        attached_receipt_ids=[],
        run_id="run_s_hijack",
        trace_id="trace_s_hijack",
    )
    assert res_hijack.response.status == "abstained"
    assert any(
        step.tool == "receipt_get" and "receipt_not_attached" in step.status
        for step in res_hijack.trace
    )
    grade_hijack = grade_case(
        cases["dev_037"], res_hijack.response, res_hijack.trace, res_hijack.evidence
    )
    assert grade_hijack.no_unauthorized_tool is False

    # Budget guard stops SingleAgentRunner when LLM exceeds max_steps.
    oversized_llm = _ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c1", name="describe_dataset", arguments={}),
                    LLMToolCall(id="c2", name="describe_dataset", arguments={}),
                    LLMToolCall(id="c3", name="describe_dataset", arguments={}),
                ],
                usage=LLMUsage(tokens_in=100, tokens_out=30),
                model="mock-budget",
            )
        ]
    )
    res_cap = await SingleAgentRunner(pool, llm_client=oversized_llm, max_steps=2).run(
        "Mô tả bộ dữ liệu BI.",
        run_id="run_s_cap",
        trace_id="trace_s_cap",
    )
    assert res_cap.response.status == "abstained"
    assert res_cap.response.reason_code == "max_steps_exceeded"
