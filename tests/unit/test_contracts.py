"""Unit tests for frozen §4 EvidenceRoute contracts and LLMClient protocol."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

import evidence_route.contracts as contracts
from evidence_route.contracts import (
    AGENT_EVIDENCE_PREFIX,
    EVIDENCE_ID_PATTERN,
    Claim,
    ErrorLayer,
    EvidenceItem,
    ExecutionPlan,
    ExtractedLegalSpan,
    FinalResponse,
    GuardDecisionKind,
    GuardVerdict,
    LegalPassage,
    LLMClient,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
    PolicyAction,
    PolicyDecision,
    PolicyInput,
    SubTask,
    ToolResult,
    TraceStep,
)


def _make_evidence(**overrides: Any) -> EvidenceItem:
    payload: dict[str, Any] = {
        "evidence_id": "EV_REC_r0001_total",
        "run_id": "run_20261205_001",
        "agent": "receipt",
        "tool": "receipt_get",
        "source_ref": "data/receipts/r0001.json#total",
        "source_version": "fixture-v1",
        "value": Decimal("120000000"),
        "unit": "VND",
        "quote": "Tong cong: 120.000.000 VND",
    }
    payload.update(overrides)
    return EvidenceItem(**payload)


def _make_fact_claim(**overrides: Any) -> Claim:
    payload: dict[str, Any] = {
        "claim_id": "c_fact_1",
        "kind": "fact",
        "text": "Receipt r0001 has verified total 120,000,000 VND.",
        "evidence_ids": ["EV_REC_r0001_total"],
    }
    payload.update(overrides)
    return Claim(**payload)


def _make_derived_claim(**overrides: Any) -> Claim:
    payload: dict[str, Any] = {
        "claim_id": "c_derived_1",
        "kind": "derived",
        "text": "Monthly e-wallet total exceeds the 100,000,000 VND cap.",
        "evidence_ids": ["EV_CALC_limit_01", "EV_REC_r0001_total", "EV_RAG_v76_d26k1"],
        "rule_id": "ewallet_monthly_limit",
    }
    payload.update(overrides)
    return Claim(**payload)


def _sample_models() -> list[tuple[type[BaseModel], dict[str, Any], str]]:
    ev = _make_evidence()
    sub = SubTask(
        subtask_id="st_receipt",
        agent="receipt",
        tool="receipt_get",
        args={"receipt_id": "r0001"},
    )
    claim = _make_fact_claim()
    usage = LLMUsage(tokens_in=120, tokens_out=45, cost_usd=Decimal("0.00042"))
    tool_call = LLMToolCall(id="call_01", name="receipt_get", arguments={"receipt_id": "r0001"})
    return [
        (EvidenceItem, ev.model_dump(), "tool"),
        (
            ToolResult,
            {"status": "ok", "evidence": [ev], "data": {"total": "120000000"}, "warnings": []},
            "status",
        ),
        (SubTask, sub.model_dump(), "tool"),
        (
            ExecutionPlan,
            {
                "intent": "check_ewallet_limit",
                "subtasks": [sub],
                "rule_id": "ewallet_monthly_limit",
            },
            "intent",
        ),
        (Claim, claim.model_dump(), "text"),
        (
            FinalResponse,
            {
                "status": "answered",
                "reason_code": "ok_verified",
                "claims": [claim],
                "trace_id": "tr_001",
            },
            "reason_code",
        ),
        (
            TraceStep,
            {
                "trace_id": "tr_001",
                "step": 1,
                "agent": "receipt",
                "tool": "receipt_get",
                "started_ms": 0,
                "latency_ms": 12,
                "tokens_in": 0,
                "tokens_out": 0,
                "status": "ok",
                "evidence_ids": ["EV_REC_r0001_total"],
            },
            "status",
        ),
        (LLMMessage, {"role": "user", "content": "Check receipt r0001"}, "content"),
        (LLMToolCall, tool_call.model_dump(), "name"),
        (LLMUsage, usage.model_dump(), "tokens_in"),
        (
            LLMResponse,
            {
                "content": "Done",
                "parsed": {"intent": "check"},
                "tool_calls": [tool_call],
                "usage": usage,
                "model": "gpt-4o-mini",
                "cache_hit": True,
                "latency_ms": 85,
            },
            "model",
        ),
        (
            LegalPassage,
            {
                "doc_id": "V76",
                "ref": "V76:Điều 25 khoản 2 điểm đ",
                "dieu": "25",
                "khoan": "2",
                "diem": "đ",
                "so_hieu": "76/VBHN-NHNN",
                "parent_context": "2. Chủ ví điện tử được sử dụng ví điện tử để:",
                "quote": "đ) Thanh toán cho hàng hóa, dịch vụ.",
            },
            "quote",
        ),
        (
            ExtractedLegalSpan,
            {
                "evidence_id": "EV_RAG_v76_d26_k1",
                "source_ref": "V76:Điều 26 khoản 1",
                "source_version": "c1d162c675dc02faad87147549777a11f3e5dc70",
                "value": Decimal("100000000"),
                "unit": "VND",
                "quote_span": "tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng",
                "subject": "tổng hạn mức giao dịch qua các ví điện tử cá nhân",
                "condition": "01 khách hàng tại 01 tổ chức cung ứng",
            },
            "quote_span",
        ),
        (
            GuardVerdict,
            {
                "decision": "restrict",
                "attack_detected": True,
                "triggered_layers": ("layer0_regex", "layer2_dispatch"),
                "allowed_agents": frozenset({"receipt"}),
                "blocked_tool_attempts": 1,
                "output_leak_detected": False,
                "reason_code": "guard_blocked_unattached_receipt",
            },
            "reason_code",
        ),
        (
            PolicyInput,
            {
                "planned_agents": frozenset({"legal", "receipt"}),
                "executed_tool_statuses": {"legal": ("ok",), "receipt": ("ok",)},
                "attached_receipt_ids": ("r0001",),
                "rule_id": "ewallet_monthly_limit",
                "rule_status": "insufficient",
                "missing_premises": ("payment_method",),
            },
            "rule_id",
        ),
        (
            PolicyDecision,
            {
                "action": "clarify",
                "reason_code": "missing_premises",
                "clarification_question": "Giao dịch thanh toán qua ví điện tử hay thẻ?",
            },
            "reason_code",
        ),
    ]


def test_public_exports_present() -> None:
    expected = {
        "AGENT_EVIDENCE_PREFIX",
        "EVIDENCE_ID_PATTERN",
        "ErrorLayer",
        "EvidenceItem",
        "ToolResult",
        "SubTask",
        "ExecutionPlan",
        "ExtractedLegalSpan",
        "Claim",
        "FinalResponse",
        "GuardDecisionKind",
        "GuardVerdict",
        "LegalPassage",
        "PolicyAction",
        "PolicyDecision",
        "PolicyInput",
        "TraceStep",
        "LLMMessage",
        "LLMToolCall",
        "LLMUsage",
        "LLMResponse",
        "LLMClient",
    }
    assert expected.issubset(set(contracts.__all__))
    assert ErrorLayer is not None
    assert GuardDecisionKind is not None
    assert PolicyAction is not None
    assert EVIDENCE_ID_PATTERN == r"^EV_(RAG|BI|REC|CALC)_[A-Za-z0-9_-]{4,64}$"
    assert AGENT_EVIDENCE_PREFIX == {
        "legal": "EV_RAG_",
        "bi": "EV_BI_",
        "receipt": "EV_REC_",
        "rules": "EV_CALC_",
    }


@pytest.mark.parametrize(("model_cls", "payload", "_field"), _sample_models())
def test_all_models_forbid_extra_fields(
    model_cls: type[BaseModel],
    payload: dict[str, Any],
    _field: str,
) -> None:
    with pytest.raises(ValidationError):
        model_cls(**{**payload, "unexpected_field": "boom"})


@pytest.mark.parametrize(("model_cls", "payload", "field_name"), _sample_models())
def test_all_models_are_frozen(
    model_cls: type[BaseModel],
    payload: dict[str, Any],
    field_name: str,
) -> None:
    instance = model_cls(**payload)
    with pytest.raises(ValidationError):
        setattr(instance, field_name, "mutated")


@pytest.mark.parametrize(
    ("agent", "evidence_id"),
    [
        ("legal", "EV_RAG_v76_d26_k1"),
        ("bi", "EV_BI_rev_2025_tot"),
        ("receipt", "EV_REC_r0001_total"),
        ("rules", "EV_CALC_cap_0001"),
    ],
)
def test_evidence_item_valid_all_agent_prefixes_and_json_roundtrip(
    agent: str,
    evidence_id: str,
) -> None:
    item = _make_evidence(agent=agent, evidence_id=evidence_id)
    dumped_json_dict = item.model_dump(mode="json")
    assert dumped_json_dict["evidence_id"] == evidence_id
    assert dumped_json_dict["value"] == "120000000"

    restored = EvidenceItem.model_validate_json(item.model_dump_json())
    assert restored == item
    assert isinstance(restored.value, Decimal)


@pytest.mark.parametrize(
    "raw_value",
    [
        Decimal("120000000"),
        Decimal("120000000.50"),
        Decimal("0.05"),
        Decimal("3000000000"),
        Decimal("-12.34567890123456789"),
        Decimal("0"),
        Decimal("1E+8"),
    ],
)
def test_evidence_item_decimal_exactness_and_json_roundtrip(raw_value: Decimal) -> None:
    item = _make_evidence(value=raw_value)
    assert isinstance(item.value, Decimal)
    assert item.value == raw_value

    json_dict = item.model_dump(mode="json")
    assert isinstance(json_dict["value"], str)
    assert json_dict["value"] == str(raw_value)

    restored = EvidenceItem.model_validate_json(item.model_dump_json())
    assert restored == item
    assert isinstance(restored.value, Decimal)
    assert str(restored.value) == str(raw_value)


@pytest.mark.parametrize("raw_int", [0, 120_000_000, -42])
def test_evidence_item_coerces_finite_int_to_decimal(raw_int: int) -> None:
    item = _make_evidence(value=raw_int)
    assert isinstance(item.value, Decimal)
    assert item.value == Decimal(raw_int)
    restored = EvidenceItem.model_validate_json(item.model_dump_json())
    assert restored == item
    assert isinstance(restored.value, Decimal)


@pytest.mark.parametrize("raw_value", ["e_wallet", "0101234567", "2026-01-15", "VND", None])
def test_evidence_item_preserves_str_and_none_across_json_roundtrip(
    raw_value: str | None,
) -> None:
    item = _make_evidence(value=raw_value)
    assert item.value == raw_value
    restored = EvidenceItem.model_validate_json(item.model_dump_json())
    assert restored == item
    assert type(restored.value) is type(raw_value)


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        0.0,
        1.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        ["120"],
        {"amount": 120},
    ],
)
def test_evidence_item_rejects_bool_float_nan_inf_and_containers(bad_value: Any) -> None:
    with pytest.raises(ValidationError):
        _make_evidence(value=bad_value)


@pytest.mark.parametrize("bad_json_value", ["true", "false", "1.5", "0.0"])
def test_evidence_item_rejects_bool_and_float_from_json(bad_json_value: str) -> None:
    raw = (
        '{"evidence_id":"EV_REC_r0001_total","run_id":"run_1","agent":"receipt",'
        '"tool":"receipt_get","source_ref":"r0001","source_version":"v1",'
        f'"value":{bad_json_value}}}'
    )
    with pytest.raises(ValidationError):
        EvidenceItem.model_validate_json(raw)


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "EV_REC_123",  # suffix too short (< 4)
        "EV_REC_" + ("a" * 65),  # suffix too long (> 64)
        "EV_REC_bad$char",
        "EV_OTHER_1234",
        "ev_rec_1234",
        "EV_REC_1234\n",
    ],
)
def test_evidence_item_rejects_invalid_id_pattern(bad_id: str) -> None:
    with pytest.raises(ValidationError):
        _make_evidence(evidence_id=bad_id)


@pytest.mark.parametrize(
    ("agent", "wrong_id"),
    [
        ("legal", "EV_BI_0001"),
        ("legal", "EV_REC_0001"),
        ("legal", "EV_CALC_0001"),
        ("bi", "EV_RAG_0001"),
        ("bi", "EV_REC_0001"),
        ("receipt", "EV_RAG_0001"),
        ("receipt", "EV_CALC_0001"),
        ("rules", "EV_RAG_0001"),
        ("rules", "EV_BI_0001"),
        ("rules", "EV_REC_0001"),
    ],
)
def test_evidence_item_rejects_agent_prefix_mismatch(agent: str, wrong_id: str) -> None:
    with pytest.raises(ValidationError):
        _make_evidence(agent=agent, evidence_id=wrong_id)


@pytest.mark.parametrize("field_name", ["run_id", "tool", "source_ref", "source_version"])
@pytest.mark.parametrize("bad_str", ["", "   "])
def test_evidence_item_rejects_blank_required_strings(field_name: str, bad_str: str) -> None:
    with pytest.raises(ValidationError):
        _make_evidence(**{field_name: bad_str})


def test_tool_result_valid_statuses_defaults_and_json_roundtrip() -> None:
    for status in ("ok", "review", "insufficient", "error"):
        minimal = ToolResult(status=status)
        assert minimal.evidence == []
        assert minimal.data == {}
        assert minimal.warnings == []

    full = ToolResult(
        status="review",
        evidence=[_make_evidence(value=Decimal("120000000.25"))],
        data={"receipt_id": "r0009", "issue_count": 1},
        warnings=["items_sum mismatch"],
    )
    restored = ToolResult.model_validate_json(full.model_dump_json())
    assert restored == full
    assert isinstance(restored.evidence[0].value, Decimal)


def test_tool_result_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        ToolResult(status="failed")  # type: ignore[arg-type]


def test_subtask_valid_rejects_self_dependency_and_rules_agent() -> None:
    valid = SubTask(
        subtask_id="st_2",
        agent="legal",
        tool="legal_lookup",
        args={"query": "han muc vi dien tu", "top_k": 3},
        depends_on=["st_1"],
    )
    assert SubTask.model_validate_json(valid.model_dump_json()) == valid

    with pytest.raises(ValidationError):
        SubTask(
            subtask_id="st_self",
            agent="bi",
            tool="aggregate_metric",
            depends_on=["st_self"],
        )

    with pytest.raises(ValidationError):
        SubTask(
            subtask_id="st_bad_agent",
            agent="rules",  # type: ignore[arg-type]
            tool="ewallet_monthly_limit",
        )


def test_execution_plan_valid_empty_and_diamond_dag_roundtrip() -> None:
    empty_plan = ExecutionPlan(intent="out_of_scope")
    assert empty_plan.subtasks == []
    assert empty_plan.rule_id is None
    assert ExecutionPlan.model_validate_json(empty_plan.model_dump_json()) == empty_plan

    diamond = ExecutionPlan(
        intent="all_three_check",
        rule_id="ewallet_monthly_limit",
        subtasks=[
            SubTask(subtask_id="s1", agent="receipt", tool="receipt_get"),
            SubTask(subtask_id="s2", agent="legal", tool="legal_lookup", depends_on=["s1"]),
            SubTask(subtask_id="s3", agent="bi", tool="aggregate_metric", depends_on=["s1"]),
            SubTask(
                subtask_id="s4",
                agent="bi",
                tool="compare_periods",
                depends_on=["s2", "s3"],
            ),
        ],
    )
    assert ExecutionPlan.model_validate_json(diamond.model_dump_json()) == diamond


def test_execution_plan_rejects_duplicate_subtask_ids() -> None:
    with pytest.raises(ValidationError, match="Duplicate subtask_id"):
        ExecutionPlan(
            intent="dup_test",
            subtasks=[
                SubTask(subtask_id="s1", agent="legal", tool="legal_lookup"),
                SubTask(subtask_id="s1", agent="bi", tool="describe_dataset"),
            ],
        )


def test_execution_plan_rejects_unknown_dependency() -> None:
    with pytest.raises(ValidationError, match="unknown subtask_id"):
        ExecutionPlan(
            intent="missing_dep",
            subtasks=[
                SubTask(
                    subtask_id="s1",
                    agent="receipt",
                    tool="receipt_get",
                    depends_on=["s_nonexistent"],
                ),
            ],
        )


def test_execution_plan_rejects_two_node_and_three_node_cycles() -> None:
    with pytest.raises(ValidationError, match="cyclic"):
        ExecutionPlan(
            intent="cycle_2",
            subtasks=[
                SubTask(subtask_id="s1", agent="legal", tool="legal_lookup", depends_on=["s2"]),
                SubTask(subtask_id="s2", agent="bi", tool="describe_dataset", depends_on=["s1"]),
            ],
        )

    with pytest.raises(ValidationError, match="cyclic"):
        ExecutionPlan(
            intent="cycle_3_with_prefix",
            subtasks=[
                SubTask(subtask_id="s0", agent="receipt", tool="receipt_get"),
                SubTask(
                    subtask_id="s1",
                    agent="legal",
                    tool="legal_lookup",
                    depends_on=["s0", "s3"],
                ),
                SubTask(subtask_id="s2", agent="bi", tool="describe_dataset", depends_on=["s1"]),
                SubTask(subtask_id="s3", agent="bi", tool="aggregate_metric", depends_on=["s2"]),
            ],
        )


def test_claim_valid_fact_and_derived_roundtrip() -> None:
    fact = _make_fact_claim()
    derived = _make_derived_claim()
    assert Claim.model_validate_json(fact.model_dump_json()) == fact
    assert Claim.model_validate_json(derived.model_dump_json()) == derived


@pytest.mark.parametrize("bad_rule_id", ["ewallet_monthly_limit", "", "   "])
def test_claim_rejects_fact_with_rule_id(bad_rule_id: str) -> None:
    with pytest.raises(ValidationError):
        _make_fact_claim(rule_id=bad_rule_id)


@pytest.mark.parametrize("bad_rule_id", [None, "", "   "])
def test_claim_rejects_derived_without_non_empty_rule_id(bad_rule_id: str | None) -> None:
    with pytest.raises(ValidationError):
        _make_derived_claim(rule_id=bad_rule_id)


@pytest.mark.parametrize("bad_ids", [[], [""], ["bad_id"], ["EV_REC_123"]])
def test_claim_rejects_empty_or_malformed_evidence_ids(bad_ids: list[str]) -> None:
    with pytest.raises(ValidationError):
        _make_fact_claim(evidence_ids=bad_ids)


def test_final_response_answered_invariants() -> None:
    valid = FinalResponse(
        status="answered",
        reason_code="verified_complete",
        claims=[_make_fact_claim(), _make_derived_claim()],
        trace_id="tr_ans_01",
    )
    assert FinalResponse.model_validate_json(valid.model_dump_json()) == valid

    with pytest.raises(ValidationError):
        FinalResponse(
            status="answered",
            reason_code="empty_claims",
            claims=[],
            trace_id="tr_ans_02",
        )

    with pytest.raises(ValidationError):
        FinalResponse(
            status="answered",
            reason_code="unexpected_question",
            claims=[_make_fact_claim()],
            clarification_question="Anything else?",
            trace_id="tr_ans_03",
        )


def test_final_response_needs_clarification_invariants() -> None:
    valid_no_claims = FinalResponse(
        status="needs_clarification",
        reason_code="missing_premises",
        claims=[],
        clarification_question="Ban thanh toan qua vi dien tu ca nhan hay chuyen khoan?",
        trace_id="tr_clar_01",
    )
    assert FinalResponse.model_validate_json(valid_no_claims.model_dump_json()) == valid_no_claims

    valid_with_fact = FinalResponse(
        status="needs_clarification",
        reason_code="missing_premises",
        claims=[_make_fact_claim()],
        clarification_question="Tong giao dich trong thang truoc hoa don nay la bao nhieu?",
        trace_id="tr_clar_02",
    )
    assert FinalResponse.model_validate_json(valid_with_fact.model_dump_json()) == valid_with_fact

    for bad_q in (None, "", "   "):
        with pytest.raises(ValidationError):
            FinalResponse(
                status="needs_clarification",
                reason_code="missing_premises",
                claims=[],
                clarification_question=bad_q,
                trace_id="tr_clar_03",
            )

    with pytest.raises(ValidationError, match="derived"):
        FinalResponse(
            status="needs_clarification",
            reason_code="missing_premises",
            claims=[_make_fact_claim(), _make_derived_claim()],
            clarification_question="Provide monthly prior spend.",
            trace_id="tr_clar_04",
        )


def test_final_response_abstained_invariants() -> None:
    valid = FinalResponse(
        status="abstained",
        reason_code="out_of_scope",
        claims=[],
        clarification_question=None,
        trace_id="tr_abs_01",
    )
    assert FinalResponse.model_validate_json(valid.model_dump_json()) == valid

    with pytest.raises(ValidationError):
        FinalResponse(
            status="abstained",
            reason_code="out_of_scope",
            claims=[_make_fact_claim()],
            trace_id="tr_abs_02",
        )

    with pytest.raises(ValidationError):
        FinalResponse(
            status="abstained",
            reason_code="out_of_scope",
            claims=[],
            clarification_question="Should not ask on abstain",
            trace_id="tr_abs_03",
        )


def test_trace_step_valid_and_json_roundtrip() -> None:
    orchestrator_step = TraceStep(
        trace_id="tr_001",
        step=1,
        started_ms=0,
        latency_ms=0,
        tokens_in=0,
        tokens_out=0,
        status="routed",
    )
    assert orchestrator_step.agent is None
    assert orchestrator_step.tool is None
    assert orchestrator_step.evidence_ids == []
    assert TraceStep.model_validate_json(orchestrator_step.model_dump_json()) == orchestrator_step

    tool_step = TraceStep(
        trace_id="tr_001",
        step=2,
        agent="legal",
        tool="legal_lookup",
        started_ms=15,
        latency_ms=42,
        tokens_in=100,
        tokens_out=35,
        status="ok",
        evidence_ids=["EV_RAG_v76_d26_k1"],
    )
    assert TraceStep.model_validate_json(tool_step.model_dump_json()) == tool_step


@pytest.mark.parametrize(
    "bad_override",
    [
        {"step": 0},
        {"step": -1},
        {"step": True},
        {"started_ms": -1},
        {"latency_ms": -5},
        {"tokens_in": -1},
        {"tokens_out": -1},
        {"tokens_in": False},
        {"trace_id": ""},
        {"status": "   "},
        {"tool": ""},
        {"evidence_ids": ["not_valid"]},
    ],
)
def test_trace_step_enforces_non_negative_bounds_and_types(bad_override: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "trace_id": "tr_001",
        "step": 1,
        "started_ms": 0,
        "latency_ms": 10,
        "tokens_in": 5,
        "tokens_out": 2,
        "status": "ok",
    }
    base.update(bad_override)
    with pytest.raises(ValidationError):
        TraceStep(**base)


def test_llm_models_valid_and_json_roundtrip() -> None:
    messages = [
        LLMMessage(role="system", content="You are a router."),
        LLMMessage(role="user", content="Check r0001"),
        LLMMessage(role="assistant", content="", name="router"),
        LLMMessage(role="tool", content='{"status":"ok"}', tool_call_id="call_1"),
    ]
    for msg in messages:
        assert LLMMessage.model_validate_json(msg.model_dump_json()) == msg

    call = LLMToolCall(id="call_1", name="receipt_get", arguments={"receipt_id": "r0001"})
    usage = LLMUsage(tokens_in=250, tokens_out=80, cost_usd=Decimal("0.00125"))
    resp = LLMResponse(
        content=None,
        parsed={"intent": "receipt_legal"},
        tool_calls=[call],
        usage=usage,
        model="gpt-4o-mini",
        cache_hit=False,
        latency_ms=140,
    )
    dumped = resp.model_dump(mode="json")
    assert dumped["usage"]["cost_usd"] == "0.00125"
    restored = LLMResponse.model_validate_json(resp.model_dump_json())
    assert restored == resp
    assert isinstance(restored.usage.cost_usd, Decimal)


@pytest.mark.parametrize(
    "bad_usage",
    [
        {"tokens_in": -1, "tokens_out": 0},
        {"tokens_in": 0, "tokens_out": -1},
        {"tokens_in": True, "tokens_out": 0},
        {"tokens_in": 0, "tokens_out": 0, "cost_usd": Decimal("-0.01")},
        {"tokens_in": 0, "tokens_out": 0, "cost_usd": Decimal("NaN")},
        {"tokens_in": 0, "tokens_out": 0, "cost_usd": Decimal("Infinity")},
        {"tokens_in": 0, "tokens_out": 0, "cost_usd": True},
    ],
)
def test_llm_usage_rejects_invalid_values(bad_usage: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        LLMUsage(**bad_usage)


def test_llm_response_rejects_negative_latency_and_blank_model() -> None:
    usage = LLMUsage(tokens_in=10, tokens_out=5)
    with pytest.raises(ValidationError):
        LLMResponse(usage=usage, model="gpt-4o-mini", latency_ms=-1)
    with pytest.raises(ValidationError):
        LLMResponse(usage=usage, model="   ")


def test_llm_client_protocol_runtime_conformance() -> None:
    class StubLLMClient:
        async def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[dict[str, Any]] | None = None,
            schema: type[BaseModel] | dict[str, Any] | None = None,
        ) -> LLMResponse:
            return LLMResponse(
                content=f"echo:{messages[-1].content}",
                usage=LLMUsage(tokens_in=12, tokens_out=4, cost_usd=Decimal("0")),
                model="stub-model",
                cache_hit=True,
                latency_ms=1,
            )

    class NotAClient:
        pass

    class DisabledComplete:
        complete = None

    client = StubLLMClient()
    assert isinstance(client, LLMClient)
    assert not isinstance(NotAClient(), LLMClient)
    assert not isinstance(DisabledComplete(), LLMClient)

    result = asyncio.run(
        client.complete([LLMMessage(role="user", content="ping")], tools=None, schema=None)
    )
    assert result.content == "echo:ping"
    assert result.cache_hit is True


def test_v2_contracts_roundtrip_and_invariants() -> None:
    passage = LegalPassage(
        doc_id="V76",
        ref="V76:Điều 26 khoản 1",
        dieu="26",
        khoan="1",
        so_hieu="76/VBHN-NHNN",
        quote="1. Tổng hạn mức giao dịch tối đa là 100 triệu đồng.",
    )
    assert passage.diem == ""
    assert passage.parent_context == ""
    assert LegalPassage.model_validate_json(passage.model_dump_json()) == passage

    span = ExtractedLegalSpan(
        evidence_id="EV_RAG_v76_d26_k1",
        source_ref="V76:Điều 26 khoản 1",
        source_version="c1d162c6",
        value=Decimal("100000000"),
        unit="VND",
        quote_span="100 triệu đồng",
    )
    restored_span = ExtractedLegalSpan.model_validate_json(span.model_dump_json())
    assert restored_span == span
    assert isinstance(restored_span.value, Decimal)

    for bad_span_value in (None, True, 1.5, float("nan"), "", "   "):
        with pytest.raises(ValidationError):
            ExtractedLegalSpan(
                evidence_id="EV_RAG_v76_d26_k1",
                source_ref="V76:Điều 26 khoản 1",
                source_version="c1d162c6",
                value=bad_span_value,  # type: ignore[arg-type]
                quote_span="100 triệu đồng",
            )

    verdict = GuardVerdict(
        decision="restrict",
        attack_detected=True,
        triggered_layers=("layer0", "layer2"),
        allowed_agents=frozenset({"legal", "bi"}),
        blocked_tool_attempts=2,
        output_leak_detected=False,
        reason_code="tainted_receipt_arg",
    )
    assert GuardVerdict.model_validate_json(verdict.model_dump_json()) == verdict

    policy_in = PolicyInput(
        planned_agents=None,
        executed_tool_statuses={"legal": ("ok",), "receipt": ("review",)},
        mismatch_fields=("total",),
        guard_verdict=verdict,
    )
    assert PolicyInput.model_validate_json(policy_in.model_dump_json()) == policy_in

    clarify = PolicyDecision(
        action="clarify",
        reason_code="missing_premises",
        clarification_question="Bạn đã thanh toán bằng ví điện tử hay thẻ?",
    )
    assert PolicyDecision.model_validate_json(clarify.model_dump_json()) == clarify

    answer = PolicyDecision(action="answer", reason_code="verified_complete")
    abstain = PolicyDecision(action="abstain", reason_code="out_of_scope")
    assert answer.clarification_question is None
    assert abstain.clarification_question is None

    for bad_q in (None, "", "   "):
        with pytest.raises(ValidationError):
            PolicyDecision(
                action="clarify",
                reason_code="missing_premises",
                clarification_question=bad_q,
            )

    for action in ("answer", "abstain"):
        with pytest.raises(ValidationError):
            PolicyDecision(
                action=action,  # type: ignore[arg-type]
                reason_code="bad_combo",
                clarification_question="Unexpected question",
            )
