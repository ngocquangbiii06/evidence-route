"""Unit tests for v3 dataflow, rule-step, premise-need, and policy contracts."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

import evidence_route.contracts as contracts
from evidence_route.contracts import (
    ArgBinding,
    ContractModel,
    ExecutionPlan,
    PolicyInput,
    PremiseNeed,
    RuleStep,
    SubTask,
)

_CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "src" / "evidence_route" / "contracts"


def _b(target: Any, src: str = "st_rec", field: Any = "issued_date", tf: Any = "identity") -> Any:
    return ArgBinding(target_arg=target, source_subtask_id=src, source_field=field, transform=tf)


def _st(
    sid: str, agent: Any, deps: list[str] | None = None, binds: list[ArgBinding] | None = None
) -> SubTask:
    return SubTask(
        subtask_id=sid, agent=agent, tool="tool_x", depends_on=deps or [], bindings=binds or []
    )


def _rs(sid: str, rid: str, inputs: dict[Any, str] | None = None) -> RuleStep:
    return RuleStep(step_id=sid, rule_id=rid, inputs=inputs or {})


def test_v3_dataflow_exports_frozen_forbid_extra_and_schemas() -> None:
    expected = (
        "ArgBinding", "BIBindingField", "BindingSourceField", "BindingTargetArg",
        "BindingTransform", "LegalBindingField", "PremiseNeed", "PremiseRequirementKind",
        "QueryScope", "ReceiptBindingField", "RuleInputSlot", "RuleStep",
    )  # fmt: skip
    assert set(expected).issubset(set(contracts.__all__))
    assert all(getattr(contracts, name, None) is not None for name in expected)
    ab_in = _b("period_bounds", "st_rec", "issued_month", "month_bounds").model_dump()
    samples: list[tuple[type[BaseModel], dict[str, Any], str]] = [
        (ArgBinding, ab_in, "transform"),
        (RuleStep, {"step_id": "rs_1", "rule_id": "r1", "inputs": {"receipt": "s1"}}, "rule_id"),
        (
            PremiseNeed,
            {"key": "payment_method", "requirement": "mandatory", "rule_id": "r1"},
            "key",
        ),
    ]
    for cls, payload, attr in samples:
        inst = cls(**payload)
        assert isinstance(inst, ContractModel)
        assert cls.model_validate_json(inst.model_dump_json()) == inst
        with pytest.raises(ValidationError):
            cls(**{**payload, "extra_field": 1})
        with pytest.raises(ValidationError):
            setattr(inst, attr, "mutated")
    assert "rule_steps" in ExecutionPlan.model_json_schema()["properties"]
    assert "query_scope" in PolicyInput.model_json_schema()["properties"]


def test_v2_backward_compatible_defaults() -> None:
    st = _st("st_rec", "receipt")
    assert st.bindings == []
    plan = ExecutionPlan(intent="legacy", subtasks=[st], rule_id="ewallet_monthly_limit")
    assert plan.rule_steps == [] and plan.rule_id == "ewallet_monthly_limit"
    assert ExecutionPlan.model_validate_json(plan.model_dump_json()) == plan

    p0 = PolicyInput()
    assert p0.missing_premises == () and p0.query_scope == "specific_transaction"
    assert p0.mandatory_missing_keys == () and p0.optional_missing_keys == ()
    p_v2 = PolicyInput(missing_premises=("payment_method",))
    assert PolicyInput.model_validate_json(p_v2.model_dump_json()) == p_v2


def test_valid_all_three_multisource_plan_with_two_rule_steps_roundtrip() -> None:
    b_month = _b("period_bounds", "st_rec", "issued_month", "month_bounds")
    b_chan = _b("filters.Channel", "st_rec", "payment_method", "to_bi_channel")
    b_prior = _b("period_bounds", "st_rec", "issued_date", "prior_calendar_year_bounds")
    b_topic = _b("rule_topic", "st_rec", "payment_method", "to_legal_rule_topic")
    b_s, b_e = _b("start", "st_bi_m", "bi_period_start"), _b("end", "st_bi_m", "bi_period_end")
    subtasks = [
        _st("st_rec", "receipt"),
        _st("st_bi_m", "bi", ["st_rec"], [b_month, b_chan]),
        _st("st_bi_p", "bi", ["st_rec"], [b_prior]),
        _st("st_bi_r", "bi", ["st_bi_m"], [b_s, b_e]),
        _st("st_leg", "legal", ["st_rec"], [b_topic]),
    ]
    steps = [
        _rs(
            "rs_1",
            "ewallet_monthly_limit",
            {"receipt": "st_rec", "bi": "st_bi_m", "legal": "st_leg"},
        ),
        _rs("rs_2", "receipt_to_segment_revenue_ratio", {"receipt": "st_rec", "bi": "st_bi_p"}),
    ]
    plan = ExecutionPlan(intent="all_three_ewallet_and_ratio", subtasks=subtasks, rule_steps=steps)
    restored = ExecutionPlan.model_validate_json(plan.model_dump_json())
    assert restored == plan and len(restored.rule_steps) == 2


def test_arg_binding_valid_and_rejected_combinations() -> None:
    valid: list[tuple[Any, Any, Any]] = [
        ("issued_date", "identity", "start"),
        ("bi_period_start", "identity", "start"),
        ("bi_period_end", "identity", "end"),
        ("issued_date", "month_bounds", "period_bounds"),
        ("issued_month", "month_bounds", "start"),
        ("issued_year", "year_bounds", "period_bounds"),
        ("prior_year", "year_bounds", "period_bounds"),
        ("issued_date", "prior_calendar_year_bounds", "period_bounds"),
        ("issued_year", "prior_calendar_year_bounds", "end"),
        ("payment_method", "to_bi_channel", "filters.Channel"),
        ("payment_method", "to_legal_rule_topic", "query"),
        ("currency", "to_legal_rule_topic", "rule_topic"),
    ]
    for field, tf, target in valid:
        b = _b(target, "st_src", field, tf)
        assert (b.source_field, b.transform, b.target_arg) == (field, tf, target)

    invalid: list[tuple[Any, Any, Any]] = [
        ("seller_name", "identity", "query"),
        ("item_names", "to_legal_rule_topic", "query"),
        ("ocr_text", "to_bi_channel", "filters.Channel"),
        ("issued_date", "raw_eval", "start"),
        ("issued_date", "identity", "receipt_id"),
        ("issued_year", "month_bounds", "period_bounds"),
        ("prior_year", "month_bounds", "period_bounds"),
        ("prior_year", "prior_calendar_year_bounds", "period_bounds"),
        ("issued_month", "identity", "start"),
        ("issued_date", "identity", "period_bounds"),
        ("payment_method", "identity", "filters.Channel"),
        ("payment_method", "to_bi_channel", "query"),
        ("issued_date", "to_bi_channel", "filters.Channel"),
        ("issued_date", "to_legal_rule_topic", "query"),
        ("payment_method", "to_legal_rule_topic", "filters.Channel"),
        ("total_vnd", "identity", "start"),
        ("bi_total_vnd", "identity", "start"),
        ("bi_row_count", "identity", "end"),
        ("legal_threshold_vnd", "identity", "start"),
        ("legal_rate_pct", "to_legal_rule_topic", "rule_topic"),
    ]
    for field, tf, target in invalid:
        with pytest.raises(ValidationError):
            _b(target, "st_src", field, tf)
    with pytest.raises(ValidationError):
        _b("start", "   ", "issued_date", "identity")


def test_subtask_and_plan_binding_invariants() -> None:
    ok_pair = _st(
        "st_bi",
        "bi",
        ["st_rec"],
        [
            _b("start", "st_rec", "issued_month", "month_bounds"),
            _b("end", "st_rec", "issued_month", "month_bounds"),
        ],
    )
    assert len(ok_pair.bindings) == 2

    bad_subtasks: list[tuple[Any, list[ArgBinding]]] = [
        ("bi", [_b("start"), _b("start", "st_rec", "issued_month", "month_bounds")]),
        ("bi", [_b("period_bounds", "st_rec", "issued_month", "month_bounds"), _b("start")]),
        ("bi", [_b("period_bounds", "st_rec", "issued_month", "month_bounds"), _b("end")]),
        ("bi", [_b("start", "st_bad", "bi_period_start")]),
        ("receipt", [_b("start")]),
        ("legal", [_b("filters.Channel", "st_rec", "payment_method", "to_bi_channel")]),
        ("bi", [_b("query", "st_rec", "payment_method", "to_legal_rule_topic")]),
    ]
    for agent, binds in bad_subtasks:
        with pytest.raises(ValidationError):
            _st("st_bad", agent, ["st_rec"], binds)

    st_rec, st_leg = _st("st_rec", "receipt"), _st("st_leg", "legal")
    st_bi1 = _st("st_bi1", "bi", ["st_rec"])
    st_skip = _st(
        "st_bi2", "bi", ["st_bi1"], [_b("period_bounds", "st_rec", "issued_month", "month_bounds")]
    )
    with pytest.raises(ValidationError, match="depends_on"):
        ExecutionPlan(intent="missing_dep", subtasks=[st_rec, st_bi1, st_skip])
    with pytest.raises(ValidationError):
        ExecutionPlan(intent="ghost", subtasks=[_st("st_bi", "bi", binds=[_b("start", "x")])])
    for src, field in (
        (st_bi1, "issued_date"),
        (st_rec, "bi_period_start"),
        (st_leg, "issued_date"),
    ):
        subs = [st_rec, st_bi1] if src is st_bi1 else [src]
        bad_dst = _st("st_dst", "bi", [src.subtask_id], [_b("start", src.subtask_id, field)])
        with pytest.raises(ValidationError):
            ExecutionPlan(intent="src_mismatch", subtasks=[*subs, bad_dst])


def test_rule_step_premise_need_and_policy_input_invariants() -> None:
    st_rec, st_bi = _st("st_rec", "receipt"), _st("st_bi", "bi")
    for bad_rs in (
        {"step_id": " ", "rule_id": "r1"},
        {"step_id": "s1", "rule_id": ""},
        {"step_id": "s1", "rule_id": "r1", "inputs": {"receipt": "  "}},
        {"step_id": "s1", "rule_id": "r1", "inputs": {"rules": "st_rec"}},
    ):
        with pytest.raises(ValidationError):
            RuleStep(**bad_rs)  # type: ignore[arg-type]
    for bad_steps in (
        [_rs("rs1", "r1", {"bi": "st_missing"})],
        [_rs("rs1", "r1", {"receipt": "st_bi"})],
        [_rs("rs1", "r1", {"receipt": "st_rec"}), _rs("rs1", "r2", {"bi": "st_bi"})],
    ):
        with pytest.raises(ValidationError):
            ExecutionPlan(intent="bad_rs", subtasks=[st_rec, st_bi], rule_steps=bad_steps)

    assert PremiseNeed(key="payment_method").requirement == "mandatory"
    for bad_need in (
        {"key": "  "},
        {"key": "k", "requirement": "req"},
        {"key": "k", "rule_id": " "},
    ):
        with pytest.raises(ValidationError):
            PremiseNeed(**bad_need)  # type: ignore[arg-type]

    ok_pol = PolicyInput(
        mandatory_missing_keys=("payment_method",),
        optional_missing_keys=("channel",),
        query_scope="general_rule",
    )
    assert PolicyInput.model_validate_json(ok_pol.model_dump_json()) == ok_pol
    for bad_pol in (
        {"mandatory_missing_keys": ("k",), "optional_missing_keys": ("k",)},
        {"mandatory_missing_keys": ("k",), "optional_missing_keys": (" k ",)},
        {"mandatory_missing_keys": ("",)},
        {"optional_missing_keys": ("  ",)},
        {"query_scope": "both"},
    ):
        with pytest.raises(ValidationError):
            PolicyInput(**bad_pol)  # type: ignore[arg-type]


def test_contracts_internal_dag_and_v3_line_budget() -> None:
    allowed = {
        "dataflow": set(),
        "models": {"dataflow"},
        "llm": {"models"},
        "__init__": {"dataflow", "llm", "models"},
    }
    py_files = sorted(_CONTRACTS_DIR.glob("*.py"))
    assert {p.stem for p in py_files} == set(allowed)
    total = 0
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 500
        total += len(text.splitlines())
        edges: set[str] = set()
        for node in ast.walk(ast.parse(text, filename=str(path))):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("evidence_route.")
            ):
                assert node.level == 0 and node.module.startswith("evidence_route.contracts")
                parts = node.module.split(".")
                if len(parts) >= 3:
                    edges.add(parts[2])
        assert edges <= allowed[path.stem]
    assert total <= 650
