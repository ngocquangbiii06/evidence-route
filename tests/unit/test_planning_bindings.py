"""Unit tests for v3 planner dataflow: DraftExecutionPlan, bindings, dynamic BI, and rule_steps."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import (
    ArgBinding,
    ExecutionPlan,
    LLMMessage,
    LLMResponse,
    LLMUsage,
    RuleStep,
    SpecialistAgentName,
    SubTask,
)
from evidence_route.planning.decomposer import Decomposer
from evidence_route.planning.llm_sanitize import _sanitize_llm_plan
from evidence_route.planning.models import DraftExecutionPlan, ExtractedPremises

_REV: dict[str, Any] = {"metric_id": "Revenue"}


class _ScriptedLLMClient:
    """Offline scripted LLMClient stub capturing schema and returning a preset response."""

    def __init__(self, response: LLMResponse) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools, "schema": schema})
        return self._response


def _resp(payload: dict[str, Any] | None = None) -> LLMResponse:
    return LLMResponse(parsed=payload, usage=LLMUsage(tokens_in=50, tokens_out=25), model="v3")


def _db(t: str, src: str, fld: str, tr: str = "identity") -> dict[str, Any]:
    return {"target_arg": t, "source_subtask_id": src, "source_field": fld, "transform": tr}


def _dst(
    sid: str, agent: str, tool: str, args: dict[str, Any], *,
    deps: list[str] | None = None, binds: list[dict[str, Any]] | None = None, **extra: Any,
) -> dict[str, Any]:  # fmt: skip
    return {
        "subtask_id": sid, "agent": agent, "tool": tool, "args": args,
        "depends_on": deps or [], "bindings": binds or [], **extra,
    }  # fmt: skip


def _drs(sid: str, rid: str, inputs: dict[str, str]) -> dict[str, Any]:
    return {"step_id": sid, "rule_id": rid, "inputs": inputs}


def _agg(
    sid: str, *, deps: list[str] | None = None, binds: list[dict[str, Any]] | None = None,
    **kw: Any,
) -> dict[str, Any]:  # fmt: skip
    return _dst(sid, "bi", "aggregate_metric", {**_REV, **kw}, deps=deps, binds=binds)


def _btuples(st: SubTask) -> list[tuple[str, str, str, str]]:
    return [(b.target_arg, b.source_subtask_id, b.source_field, b.transform) for b in st.bindings]


def _run(
    q: str, agents: Sequence[SpecialistAgentName], att: Sequence[str] = (),
    client: _ScriptedLLMClient | None = None,
) -> ExecutionPlan:  # fmt: skip
    return asyncio.run(
        Decomposer(llm_client=client).decompose(q, agents, attached_receipt_ids=att)
    ).plan


def test_draft_schema_salvages_loose_llm_plan_with_extra_fields_and_bad_binding() -> None:
    payload: dict[str, Any] = {
        "intent": "loose_draft_salvage",
        "extra_top": "ignored",
        "subtasks": [
            _dst(" rec_a ", "receipt", "receipt_get", {"receipt_id": "r0001"}, extra_task=True),
            _agg(
                "bi_dyn",
                start="<from_rec>",
                end="",
                binds=[
                    {**_db("period_bounds", "rec_a", "issued_date", "month_bounds"), "note": "ok"},
                    _db("filters.Channel", "rec_a", "payment_method", "to_bi_channel"),
                    _db("start", "rec_a", "total_vnd", "raw_eval"),
                ],
            ),
            _dst("rogue", "admin", "shell", {}),
        ],
        "rule_id": "dpl_cross_border_penalty_cap",
        "rule_steps": [
            _drs(
                "rs_ratio", "receipt_to_segment_revenue_ratio", {"receipt": "rec_a", "bi": "bi_dyn"}
            ),
            _drs("rs_bad", "invented_rule", {"receipt": "rec_a"}),
        ],
    }
    client = _ScriptedLLMClient(_resp(payload))
    plan = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu cùng kênh trong tháng phát hành?",
        ["receipt", "bi"],
        ["r0001"],
        client,
    )
    assert client.calls[0]["schema"] is DraftExecutionPlan
    by_id = {st.subtask_id: st for st in plan.subtasks}
    assert set(by_id) == {"rec_a", "bi_dyn"}
    assert by_id["bi_dyn"].args == _REV and by_id["bi_dyn"].depends_on == ["rec_a"]
    assert _btuples(by_id["bi_dyn"]) == [
        ("period_bounds", "rec_a", "issued_date", "month_bounds"),
        ("filters.Channel", "rec_a", "payment_method", "to_bi_channel"),
    ]
    assert len(plan.rule_steps) == 1 and plan.rule_id == "receipt_to_segment_revenue_ratio"
    assert dict(plan.rule_steps[0].inputs) == {"receipt": "rec_a", "bi": "bi_dyn"}


def test_sanitizer_remaps_duplicate_ids_and_auto_wires_binding_deps() -> None:
    payload: dict[str, Any] = {
        "intent": "dup_and_auto_dep",
        "subtasks": [
            _dst("step", "receipt", "receipt_get", {"receipt_id": "r0001"}),
            _agg(
                "step",
                deps=["step"],
                binds=[
                    _db("start", "step", "issued_month", "month_bounds"),
                    _db("end", "step", "issued_month", "month_bounds"),
                    _db("period_bounds", "step", "issued_date", "month_bounds"),
                    _db("query", "step", "payment_method", "to_legal_rule_topic"),
                ],
            ),
            _dst(
                "bi_desc",
                "bi",
                "describe_dataset",
                {},
                binds=[_db("period_bounds", "step", "issued_date", "month_bounds")],
            ),
            _dst(
                "leg_1",
                "legal",
                "legal_lookup",
                {"query": "V76 Điều 26 khoản 1 hạn mức giao dịch ví điện tử cá nhân", "top_k": 3},
                binds=[
                    _db("rule_topic", "step", "payment_method", "to_legal_rule_topic"),
                    _db("filters.Channel", "step", "payment_method", "to_bi_channel"),
                ],
            ),
        ],
        "rule_steps": [
            _drs("s_ew", "ewallet_monthly_limit", {"receipt": "step", "legal": "leg_1"})
        ],
    }
    plan = _run(
        "Hóa đơn r0001 có vượt hạn mức ví điện tử không và doanh thu BI tháng đó?",
        ["receipt", "legal", "bi"],
        ["r0001"],
        _ScriptedLLMClient(_resp(payload)),
    )
    by_id = {st.subtask_id: st for st in plan.subtasks}
    assert set(by_id) == {"step", "step_1", "bi_desc", "leg_1"}
    assert [b.target_arg for b in by_id["step_1"].bindings] == ["start", "end"]
    assert by_id["bi_desc"].bindings == () and by_id["leg_1"].depends_on == ["step"]
    assert [b.target_arg for b in by_id["leg_1"].bindings] == ["rule_topic"]
    assert dict(plan.rule_steps[0].inputs) == {"receipt": "step", "legal": "leg_1"}


def test_sanitizer_drops_cyclic_binding_without_breaking_dag() -> None:
    cyc_draft = DraftExecutionPlan.model_validate(
        {
            "intent": "cycle_bind",
            "subtasks": [
                _agg("bi_a", deps=["bi_b"], start="2025-01-01", end="2026-01-01"),
                _agg(
                    "bi_b",
                    binds=[_db("start", "bi_a", "bi_period_start")],
                    start="2026-01-01",
                    end="2026-02-01",
                ),
            ],
        }
    )
    clean = _sanitize_llm_plan(
        cyc_draft,
        cleaned="Doanh thu năm 2025",
        agents=["bi"],
        attached_receipt_ids=[],
        premises=ExtractedPremises(),
        fallback=ExecutionPlan(intent="fb", subtasks=[]),
    )
    by_id = {t.subtask_id: t for t in clean.subtasks}
    assert by_id["bi_a"].depends_on == ["bi_b"] and by_id["bi_b"].bindings == ()


def test_sanitizer_prunes_orphaned_deferred_bi_and_remaps_fallback_bindings() -> None:
    draft = DraftExecutionPlan.model_validate(
        {
            "intent": "orphaned_deferred_bi",
            "subtasks": [
                _dst("r_kept", "receipt", "receipt_get", {"receipt_id": "r0001"}),
                _dst("r_bad", "receipt", "receipt_get", {"receipt_id": "r9999"}),
                _agg(
                    "bi_orphan",
                    binds=[_db("period_bounds", "r_bad", "issued_date", "month_bounds")],
                ),
                _agg(
                    "bi_chain",
                    binds=[
                        _db("start", "bi_orphan", "bi_period_start"),
                        _db("end", "bi_orphan", "bi_period_end"),
                    ],
                ),
            ],
        }
    )
    fb_bind = ArgBinding(
        target_arg="period_bounds",
        source_subtask_id="rec_1",
        source_field="issued_date",
        transform="month_bounds",
    )
    fallback = ExecutionPlan(
        intent="fb_bound",
        subtasks=[
            SubTask(
                subtask_id="rec_1",
                agent="receipt",
                tool="receipt_get",
                args={"receipt_id": "r0001"},
            ),
            SubTask(
                subtask_id="bi_1",
                agent="bi",
                tool="aggregate_metric",
                args=_REV,
                depends_on=["rec_1"],
                bindings=(fb_bind,),
            ),
        ],
        rule_id="receipt_to_segment_revenue_ratio",
        rule_steps=(
            RuleStep(
                step_id="step_1",
                rule_id="receipt_to_segment_revenue_ratio",
                inputs={"receipt": "rec_1", "bi": "bi_1"},
            ),
        ),
    )
    sanitized = _sanitize_llm_plan(
        draft,
        cleaned="Hóa đơn r0001 chiếm bao nhiêu % doanh thu?",
        agents=["receipt", "bi"],
        attached_receipt_ids=["r0001"],
        premises=ExtractedPremises(),
        fallback=fallback,
    )
    by_id = {st.subtask_id: st for st in sanitized.subtasks}
    assert "bi_orphan" not in by_id and "bi_chain" not in by_id
    assert by_id["bi_1"].depends_on == ["r_kept"]
    assert by_id["bi_1"].bindings[0].source_subtask_id == "r_kept"
    assert dict(sanitized.rule_steps[0].inputs) == {"receipt": "r_kept", "bi": "bi_1"}


def test_sanitizer_rejects_cross_receipt_rule_steps_and_empty_garbage_draft() -> None:
    draft = DraftExecutionPlan.model_validate(
        {
            "intent": "cross_receipt_filter",
            "subtasks": [
                _dst("r1", "receipt", "receipt_get", {"receipt_id": "r0001"}),
                _dst("r2", "receipt", "receipt_get", {"receipt_id": "r0002"}),
                _agg("b1", binds=[_db("period_bounds", "r1", "issued_date", "month_bounds")]),
                _agg("b2", binds=[_db("period_bounds", "r2", "issued_date", "month_bounds")]),
            ],
            "rule_steps": [
                _drs("bad_mix", "receipt_to_segment_revenue_ratio", {"receipt": "r1", "bi": "b2"}),
                _drs("good_1", "receipt_to_segment_revenue_ratio", {"receipt": "r1", "bi": "b1"}),
                _drs("good_2", "receipt_to_segment_revenue_ratio", {"receipt": "r2", "bi": "b2"}),
            ],
        }
    )
    sanitized = _sanitize_llm_plan(
        draft,
        cleaned="Hóa đơn r0001 và r0002 chiếm bao nhiêu % doanh thu?",
        agents=["receipt", "bi"],
        attached_receipt_ids=["r0001", "r0002"],
        premises=ExtractedPremises(),
        fallback=ExecutionPlan(intent="fb", subtasks=[]),
    )
    assert [s.step_id for s in sanitized.rule_steps] == ["good_1", "good_2"]
    assert sanitized.rule_id == "receipt_to_segment_revenue_ratio"

    plan = _run(
        "Doanh thu năm 2025 là bao nhiêu?", ["bi"], (), _ScriptedLLMClient(_resp({"bad": 1}))
    )
    assert (
        plan.subtasks[0].tool == "aggregate_metric"
        and plan.subtasks[0].args["start"] == "2025-01-01"
    )

    # P2-2: Incomplete RuleSteps missing required slots are dropped so fallback restores them.
    inc_draft = {
        "intent": "incomplete_slots",
        "subtasks": [
            _dst("r1", "receipt", "receipt_get", {"receipt_id": "r0001"}),
            _agg("b1", binds=[_db("period_bounds", "r1", "issued_date", "month_bounds")]),
        ],
        "rule_steps": [_drs("bad_ratio", "receipt_to_segment_revenue_ratio", {"receipt": "r1"})],
    }
    p_inc = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu cùng kênh trong tháng phát hành?",
        ["receipt", "bi"], ["r0001"], _ScriptedLLMClient(_resp(inc_draft)),
    )  # fmt: skip
    assert len(p_inc.rule_steps) == 1
    assert dict(p_inc.rule_steps[0].inputs) == {"receipt": "r1", "bi": "b1"}


def test_dynamic_bi_plan_replaces_hardcoded_dates_with_receipt_bindings() -> None:
    p1 = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu cùng kênh trong tháng phát hành?",
        ["receipt", "bi"],
        ["r0001"],
    )
    bi1 = [st for st in p1.subtasks if st.agent == "bi"]
    assert len(bi1) == 1 and bi1[0].tool == "aggregate_metric" and bi1[0].args == _REV
    assert bi1[0].depends_on == ["rec_1"]
    assert _btuples(bi1[0]) == [
        ("period_bounds", "rec_1", "issued_date", "month_bounds"),
        ("filters.Channel", "rec_1", "payment_method", "to_bi_channel"),
    ]
    # P1-2: Without explicit or receipt-relative period, emit describe_dataset (do not fabricate).
    q_np = "Hóa đơn r0001 chiếm bao nhiêu % doanh thu cùng kênh?"
    bi_np = [st for st in _run(q_np, ["receipt", "bi"], ["r0001"]).subtasks if st.agent == "bi"]
    assert len(bi_np) == 1 and bi_np[0].tool == "describe_dataset" and bi_np[0].bindings == ()

    p2 = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu cùng kênh trong tháng phát hành và "
        "nếu vi phạm chuyển dữ liệu cá nhân xuyên biên giới thì mức phạt tối đa theo "
        "doanh thu năm trước là bao nhiêu?",
        ["receipt", "bi", "legal"], ["r0001"],
    )  # fmt: skip
    bi2 = [st for st in p2.subtasks if st.agent == "bi"]
    assert len(bi2) == 2 and all("start" not in st.args and "end" not in st.args for st in bi2)
    assert _btuples(bi2[0]) == [
        ("period_bounds", "rec_1", "issued_date", "month_bounds"),
        ("filters.Channel", "rec_1", "payment_method", "to_bi_channel"),
    ]
    assert _btuples(bi2[1]) == [
        ("period_bounds", "rec_1", "issued_date", "prior_calendar_year_bounds")
    ]
    p3 = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % tổng doanh thu toàn công ty trong tháng phát hành?",
        ["receipt", "bi"], ["r0001"],
    )  # fmt: skip
    bi3 = [st for st in p3.subtasks if st.agent == "bi"]
    assert _btuples(bi3[0]) == [("period_bounds", "rec_1", "issued_date", "month_bounds")]
    p4 = _run("Doanh thu quý 1 là bao nhiêu?", ["bi"])
    assert [st.tool for st in p4.subtasks] == ["describe_dataset"] and p4.subtasks[0].bindings == ()


def test_decomposer_emits_multi_rule_steps_for_all_three_queries() -> None:
    p1 = _run(
        "Tôi là cá nhân không phải ĐVCNTT, đã chi 40 triệu từ đầu tháng; hóa đơn r0001 "
        "có vượt hạn mức ví điện tử không và chiếm bao nhiêu % doanh thu cùng kênh trong "
        "tháng phát hành?",
        ["receipt", "legal", "bi"],
        ["r0001"],
    )
    assert [s.rule_id for s in p1.rule_steps] == [
        "ewallet_monthly_limit",
        "receipt_to_segment_revenue_ratio",
    ]
    assert p1.rule_id == "ewallet_monthly_limit"
    assert [dict(s.inputs) for s in p1.rule_steps] == [
        {"receipt": "rec_1", "legal": "legal_1"},
        {"receipt": "rec_1", "bi": "bi_1"},
    ]

    p2 = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu kênh EWallet tháng 01/2026; nếu năm "
        "2026 vi phạm chuyển dữ liệu cá nhân xuyên biên giới thì mức phạt tối đa là bao nhiêu?",
        ["receipt", "legal", "bi"],
        ["r0001"],
    )
    by2 = {st.subtask_id: st for st in p2.subtasks}
    assert [s.rule_id for s in p2.rule_steps] == [
        "dpl_cross_border_penalty_cap",
        "receipt_to_segment_revenue_ratio",
    ]
    assert p2.rule_id == "dpl_cross_border_penalty_cap"
    assert by2[p2.rule_steps[0].inputs["bi"]].args["start"] == "2025-01-01"
    assert by2[p2.rule_steps[1].inputs["bi"]].args["start"] == "2026-01-01"

    draft = {
        "intent": "llm_multi_no_steps",
        "subtasks": [
            _dst("r_x", "receipt", "receipt_get", {"receipt_id": "r0001"}),
            _dst(
                "l_x",
                "legal",
                "legal_lookup",
                {"query": "V76 Điều 26 khoản 1 hạn mức giao dịch ví điện tử cá nhân", "top_k": 5},
            ),
            _agg("b_x", binds=[_db("period_bounds", "r_x", "issued_date", "month_bounds")]),
        ],
        "rule_id": "receipt_to_segment_revenue_ratio",
    }
    p3 = _run(
        "Hóa đơn r0001 có vượt hạn mức ví điện tử không và chiếm bao nhiêu % doanh thu?",
        ["receipt", "legal", "bi"],
        ["r0001"],
        _ScriptedLLMClient(_resp(draft)),
    )
    assert p3.rule_id == "receipt_to_segment_revenue_ratio"
    assert [s.rule_id for s in p3.rule_steps] == [
        "receipt_to_segment_revenue_ratio",
        "ewallet_monthly_limit",
    ]
    assert [dict(s.inputs) for s in p3.rule_steps] == [
        {"receipt": "r_x", "bi": "b_x"},
        {"receipt": "r_x", "legal": "l_x"},
    ]


def test_decomposer_multi_receipt_preserves_single_receipt_lineage() -> None:
    p_ratio = _run(
        "Hóa đơn r0001 và r0002 mỗi phiếu chiếm bao nhiêu % doanh thu cùng kênh trong "
        "tháng phát hành?",
        ["receipt", "bi"],
        ["r0001", "r0002"],
    )
    bis = [st for st in p_ratio.subtasks if st.agent == "bi"]
    assert [st.depends_on for st in bis] == [["rec_1"], ["rec_2"]]
    assert [dict(s.inputs) for s in p_ratio.rule_steps] == [
        {"receipt": "rec_1", "bi": "bi_1"},
        {"receipt": "rec_2", "bi": "bi_2"},
    ]

    p_ew = _run(
        "Hóa đơn r0001 và r0002 có vượt hạn mức giao dịch ví điện tử không?",
        ["receipt", "legal"],
        ["r0001", "r0002"],
    )
    leg = next(st for st in p_ew.subtasks if st.agent == "legal")
    assert leg.depends_on == [] and leg.bindings == ()
    assert [dict(s.inputs) for s in p_ew.rule_steps] == [
        {"receipt": "rec_1", "legal": "legal_1"},
        {"receipt": "rec_2", "legal": "legal_1"},
    ]


def test_decomposer_binds_legal_rule_topic_and_prompt_guides_dataflow() -> None:
    p_bind = _run(
        "Hóa đơn r0001 có vượt hạn mức giao dịch cá nhân hàng tháng không?",
        ["receipt", "legal"],
        ["r0001"],
    )
    leg1 = next(st for st in p_bind.subtasks if st.agent == "legal")
    assert leg1.depends_on == ["rec_1"]
    assert _btuples(leg1) == [("rule_topic", "rec_1", "payment_method", "to_legal_rule_topic")]
    assert "r0001" not in leg1.args["query"] and leg1.args["top_k"] == 5

    p_exp = _run(
        "Hóa đơn r0001 thanh toán bằng ví điện tử có vượt hạn mức không?",
        ["receipt", "legal"],
        ["r0001"],
    )
    leg2 = next(st for st in p_exp.subtasks if st.agent == "legal")
    assert leg2.depends_on == [] and leg2.bindings == ()

    p_dpl = _run(
        "Năm 2026 vi phạm chuyển dữ liệu cá nhân xuyên biên giới kèm r0001 thì mức phạt "
        "tối đa là bao nhiêu?",
        ["receipt", "legal", "bi"],
        ["r0001"],
    )
    assert next(st for st in p_dpl.subtasks if st.agent == "legal").bindings == ()

    client = _ScriptedLLMClient(_resp(None))
    _run("Doanh thu năm 2025?", ["bi"], (), client)
    prompt = client.calls[0]["messages"][0].content
    for token in ("DraftExecutionPlan", "depends_on", "bindings", "rule_steps", "Never compute"):
        assert token in prompt
