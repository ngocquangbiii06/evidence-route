"""Unit tests for v3 dataflow, rule-step, premise-need, and policy contracts."""

from __future__ import annotations

import ast
import tomllib
import warnings
from pathlib import Path
from types import MappingProxyType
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
from evidence_route.contracts.dataflow import AGENT_SOURCE_FIELDS

_CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "src" / "evidence_route" / "contracts"
_R_EW = "ewallet_monthly_limit"
_R_DPL = "dpl_cross_border_penalty_cap"
_R_RAT = "receipt_to_segment_revenue_ratio"


def _b(target: Any, src: str = "st_rec", field: Any = "issued_date", tf: Any = "identity") -> Any:
    return ArgBinding(target_arg=target, source_subtask_id=src, source_field=field, transform=tf)


def _st(
    sid: str, agent: Any, deps: list[str] | None = None, binds: list[ArgBinding] | None = None
) -> SubTask:
    return SubTask(
        subtask_id=sid, agent=agent, tool="tool_x", depends_on=deps or [], bindings=binds or []
    )


def _rs(sid: str, rid: Any, inputs: dict[Any, str]) -> RuleStep:
    return RuleStep(step_id=sid, rule_id=rid, inputs=inputs)


def test_v3_dataflow_exports_frozen_forbid_extra_and_schemas() -> None:
    expected = (
        "ArgBinding", "BIBindingField", "BindingSourceField", "BindingTargetArg",
        "BindingTransform", "KnownRuleId", "PremiseNeed", "PremiseRequirementKind",
        "QueryScope", "ReceiptBindingField", "RuleInputSlot", "RuleStep",
    )  # fmt: skip
    assert set(expected).issubset(set(contracts.__all__))
    assert "LegalBindingField" not in contracts.__all__
    assert AGENT_SOURCE_FIELDS["legal"] == frozenset()
    assert all(getattr(contracts, name, None) is not None for name in expected)
    ab_in = _b("period_bounds", "st_rec", "issued_month", "month_bounds").model_dump()
    samples: list[tuple[type[BaseModel], dict[str, Any], str]] = [
        (ArgBinding, ab_in, "transform"),
        (RuleStep, {"step_id": "rs_1", "rule_id": _R_EW, "inputs": {"receipt": "s1"}}, "rule_id"),
        (
            PremiseNeed,
            {"key": "payment_method", "requirement": "mandatory", "rule_id": _R_EW, "step_id": "s"},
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
    assert "blocking_missing_keys" not in PolicyInput.model_fields


def test_v2_backward_compatible_defaults() -> None:
    st = _st("st_rec", "receipt")
    assert st.bindings == ()
    plan = ExecutionPlan(intent="legacy", subtasks=[st], rule_id=_R_EW)
    assert plan.rule_steps == () and plan.rule_id == _R_EW
    assert ExecutionPlan.model_validate_json(plan.model_dump_json()) == plan

    p0 = PolicyInput()
    assert p0.missing_premises == () and p0.query_scope == "specific_transaction"
    assert p0.mandatory_missing_keys == () and p0.optional_missing_keys == ()
    assert p0.blocking_missing_keys == ()
    p_v2 = PolicyInput(missing_premises=("payment_method",))
    assert p_v2.blocking_missing_keys == ("payment_method",)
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
        _rs("rs_1", _R_EW, {"receipt": "st_rec", "bi": "st_bi_m", "legal": "st_leg"}),
        _rs("rs_2", _R_RAT, {"receipt": "st_rec", "bi": "st_bi_p"}),
    ]
    plan = ExecutionPlan(
        intent="all_three_ewallet_and_ratio", rule_id=_R_EW, subtasks=subtasks, rule_steps=steps
    )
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
        ("prior_year", "year_bounds", "period_bounds"),
        ("issued_date", "raw_eval", "start"),
        ("issued_date", "identity", "receipt_id"),
        ("issued_year", "month_bounds", "period_bounds"),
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


def test_rule_step_receipt_lineage_and_rule_id_consistency() -> None:
    r1, r2 = _st("r1", "receipt"), _st("r2", "receipt")
    bi1 = _st("bi1", "bi", ["r1"], [_b("period_bounds", "r1", "issued_month", "month_bounds")])
    bi2 = _st("bi2", "bi", ["r2"], [_b("period_bounds", "r2", "issued_month", "month_bounds")])
    bi2_t = _st("bi2_t", "bi", ["bi2"], [_b("start", "bi2", "bi_period_start")])
    leg2 = _st(
        "leg2", "legal", ["r2"], [_b("rule_topic", "r2", "payment_method", "to_legal_rule_topic")]
    )
    bi_mix = _st(
        "bi_mix",
        "bi",
        ["r1", "r2"],
        [
            _b("period_bounds", "r1", "issued_month", "month_bounds"),
            _b("filters.Channel", "r2", "payment_method", "to_bi_channel"),
        ],
    )
    # Valid: separate RuleSteps per receipt, plus sequential receipt ordering without bindings
    r2_seq = _st("r2", "receipt", ["r1"])
    ok_two = ExecutionPlan(
        intent="two_receipts",
        subtasks=[r1, r2_seq, bi1, bi2],
        rule_steps=[
            _rs("s1", _R_EW, {"receipt": "r1", "bi": "bi1"}),
            _rs("s2", _R_RAT, {"receipt": "r2", "bi": "bi2"}),
        ],
    )
    assert len(ok_two.rule_steps) == 2

    # P1-1: direct, transitive, cross-slot, and dual-bound cross-receipt mixing rejected
    for bad_inputs in (
        {"receipt": "r1", "bi": "bi2"},
        {"receipt": "r1", "bi": "bi2_t"},
        {"bi": "bi1", "legal": "leg2"},
        {"bi": "bi_mix"},
    ):
        with pytest.raises(ValidationError, match="mixes receipts"):
            ExecutionPlan(
                intent="cross_receipt",
                subtasks=[r1, r2, bi1, bi2, bi2_t, leg2, bi_mix],
                rule_steps=[_rs("rs_bad", _R_EW, bad_inputs)],
            )

    # P2-1: empty inputs, unknown rule_id, and ExecutionPlan.rule_id mismatch rejected
    for bad_rs in (
        {"step_id": " ", "rule_id": _R_EW, "inputs": {"receipt": "r1"}},
        {"step_id": "s1", "rule_id": "unknown_rule", "inputs": {"receipt": "r1"}},
        {"step_id": "s1", "rule_id": _R_EW, "inputs": {}},
        {"step_id": "s1", "rule_id": _R_EW},
        {"step_id": "s1", "rule_id": _R_EW, "inputs": {"receipt": "  "}},
        {"step_id": "s1", "rule_id": _R_EW, "inputs": {"rules": "r1"}},
    ):
        with pytest.raises(ValidationError):
            RuleStep(**bad_rs)  # type: ignore[arg-type]
    for kw in (
        {"rule_steps": [_rs("rs1", _R_EW, {"bi": "st_missing"})]},
        {"rule_steps": [_rs("rs1", _R_EW, {"receipt": "bi1"})]},
        {"rule_steps": [_rs("rs1", _R_EW, {"receipt": "r1"}), _rs("rs1", _R_RAT, {"bi": "bi1"})]},
        {"rule_id": _R_DPL, "rule_steps": [_rs("rs1", _R_EW, {"receipt": "r1"})]},
    ):
        with pytest.raises(ValidationError):
            ExecutionPlan(intent="bad_rs", subtasks=[r1, bi1], **kw)  # type: ignore[arg-type]


def test_premise_need_and_policy_input_v3_invariants() -> None:
    need = PremiseNeed(key="payment_method", step_id="rs_1")
    assert need.requirement == "mandatory" and need.step_id == "rs_1"
    for bad_need in (
        {"key": "  "},
        {"key": "k", "requirement": "req"},
        {"key": "k", "rule_id": " "},
        {"key": "k", "step_id": ""},
    ):
        with pytest.raises(ValidationError):
            PremiseNeed(**bad_need)  # type: ignore[arg-type]

    # P1-2: unclassified keys remain blocking (fail-closed)
    pol_spec = PolicyInput(
        missing_premises=("payment_method", "bi_period_year", "channel"),
        mandatory_missing_keys=("payment_method",),
        optional_missing_keys=("channel",),
    )
    assert pol_spec.blocking_missing_keys == ("payment_method", "bi_period_year")
    assert PolicyInput.model_validate_json(pol_spec.model_dump_json()) == pol_spec

    pol_gen = PolicyInput(
        missing_premises=("channel",),
        optional_missing_keys=("channel",),
        query_scope="general_rule",
    )
    assert pol_gen.blocking_missing_keys == ()
    assert PolicyInput.model_validate_json(pol_gen.model_dump_json()) == pol_gen

    for bad_pol in (
        {
            "missing_premises": ("k",),
            "mandatory_missing_keys": ("k",),
            "optional_missing_keys": ("k",),
        },
        {
            "missing_premises": ("k",),
            "mandatory_missing_keys": ("k",),
            "optional_missing_keys": (" k ",),
        },
        {"missing_premises": (), "mandatory_missing_keys": ("k",)},
        {"missing_premises": ("a",), "optional_missing_keys": ("b",)},
        {
            "missing_premises": ("k",),
            "mandatory_missing_keys": ("k",),
            "query_scope": "general_rule",
        },
        {"missing_premises": ("k",), "mandatory_missing_keys": ("",)},
        {"missing_premises": ("k",), "optional_missing_keys": ("  ",)},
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


def test_p1_8_deep_immutability_and_serialization_of_plan_bindings_and_rule_steps() -> None:
    raw_inputs: dict[Any, str] = {"receipt": "r1", "bi": "bi1"}
    r1 = _st("r1", "receipt")
    bi1 = _st("bi1", "bi", ["r1"], [_b("period_bounds", "r1", "issued_month", "month_bounds")])
    plan = ExecutionPlan(
        intent="deep_freeze_check",
        subtasks=[r1, bi1],
        rule_steps=[_rs("rs_1", _R_EW, raw_inputs)],
    )
    # Mutating caller dict after construction must not mutate RuleStep.inputs
    raw_inputs["receipt"] = "r2"
    assert plan.rule_steps[0].inputs["receipt"] == "r1"
    assert isinstance(plan.rule_steps[0].inputs, MappingProxyType)
    assert isinstance(plan.rule_steps, tuple)
    assert isinstance(plan.subtasks[1].bindings, tuple)

    with pytest.raises(TypeError):
        plan.rule_steps[0].inputs["receipt"] = "r2"  # type: ignore[index]
    with pytest.raises(TypeError):
        plan.rule_steps[0] = _rs("rs_2", _R_EW, {"receipt": "r1"})  # type: ignore[index]
    with pytest.raises(ValidationError):
        plan.rule_steps = ()  # type: ignore[misc]
    with pytest.raises(TypeError):
        plan.subtasks[1].bindings[0] = _b("start", "r1")  # type: ignore[index]
    with pytest.raises(ValidationError):
        plan.subtasks[1].bindings = ()  # type: ignore[misc]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        schema = ExecutionPlan.model_json_schema()
        dumped = plan.model_dump()
        dumped_json = plan.model_dump_json()
        restored = ExecutionPlan.model_validate_json(dumped_json)
    assert schema["$defs"]["RuleStep"]["properties"]["inputs"]["type"] == "object"
    assert type(dumped["rule_steps"][0]["inputs"]) is dict
    assert restored == plan and isinstance(restored.rule_steps[0].inputs, MappingProxyType)


def test_p2_6_demo_presets_wheel_resource_and_missing_fallback(tmp_path: Path) -> None:
    from evidence_route.api.schemas import CURATED_DEMO_PRESETS, _load_demo_presets

    repo_root = _CONTRACTS_DIR.parents[2]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    force_include = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert force_include["configs/demo_presets.json"] == "evidence_route/api/_demo_presets.json"
    assert len(CURATED_DEMO_PRESETS) > 0

    wheel_copy = tmp_path / "_demo_presets.json"
    wheel_copy.write_text(
        (repo_root / "configs" / "demo_presets.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    missing = tmp_path / "missing" / "demo_presets.json"
    assert _load_demo_presets((missing, wheel_copy)) == CURATED_DEMO_PRESETS
    assert _load_demo_presets((missing,)) == ()
