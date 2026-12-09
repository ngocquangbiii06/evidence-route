"""Unit tests for v3 planner dataflow: DraftExecutionPlan, bindings, dynamic BI, and rule_steps."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

import evidence_route.contracts as _c
from evidence_route.planning.decomposer import Decomposer
from evidence_route.planning.llm_sanitize import _sanitize_llm_plan
from evidence_route.planning.models import (
    DraftExecutionPlan,
    ExtractedPremises,
    receipt_relative_period_transform,
)

_REV: dict[str, Any] = {"metric_id": "Revenue"}


class _ScriptedLLMClient:
    def __init__(self, response: _c.LLMResponse) -> None:
        self._response, self.calls = response, list[dict[str, Any]]()

    async def complete(
        self, messages: Sequence[_c.LLMMessage], tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> _c.LLMResponse:  # fmt: skip
        self.calls.append({"messages": list(messages), "tools": tools, "schema": schema})
        return self._response


def _resp(p: dict[str, Any] | None = None) -> _c.LLMResponse:
    return _c.LLMResponse(parsed=p, usage=_c.LLMUsage(tokens_in=50, tokens_out=25), model="v3")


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


def _agg(sid: str, *, deps: Any = None, binds: Any = None, **kw: Any) -> dict[str, Any]:
    return _dst(sid, "bi", "aggregate_metric", {**_REV, **kw}, deps=deps, binds=binds)


def _btuples(st: _c.SubTask) -> list[tuple[str, str, str, str]]:
    return [(b.target_arg, b.source_subtask_id, b.source_field, b.transform) for b in st.bindings]


def _run(
    q: str, agents: Sequence[_c.SpecialistAgentName], att: Sequence[str] = (),
    client: _ScriptedLLMClient | None = None,
) -> _c.ExecutionPlan:  # fmt: skip
    return asyncio.run(Decomposer(client).decompose(q, agents, attached_receipt_ids=att)).plan


def test_draft_schema_salvages_loose_llm_plan_with_extra_fields_and_bad_binding() -> None:
    binds = [
        {**_db("period_bounds", "rec_a", "issued_date", "month_bounds"), "note": "ok"},
        _db("filters.Channel", "rec_a", "payment_method", "to_bi_channel"),
        _db("start", "rec_a", "total_vnd", "raw_eval"),
    ]
    payload: dict[str, Any] = {
        "intent": "loose_draft_salvage", "extra_top": "ignored",
        "subtasks": [
            _dst(" rec_a ", "receipt", "receipt_get", {"receipt_id": "r0001"}, extra_task=True),
            _agg("bi_dyn", start="<from_rec>", end="", binds=binds),
            _dst("rogue", "admin", "shell", {}),
        ],
        "rule_id": "dpl_cross_border_penalty_cap",
        "rule_steps": [
            _drs("rs_ratio", _R_RAT, {"receipt": "rec_a", "bi": "bi_dyn"}),
            _drs("rs_bad", "invented_rule", {"receipt": "rec_a"}),
        ],
    }  # fmt: skip
    client = _ScriptedLLMClient(_resp(payload))
    plan = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu cùng kênh trong tháng phát hành?",
        ["receipt", "bi"], ["r0001"], client,
    )  # fmt: skip
    assert client.calls[0]["schema"] is DraftExecutionPlan
    by_id = {st.subtask_id: st for st in plan.subtasks}
    assert set(by_id) == {"rec_a", "bi_dyn"} and by_id["bi_dyn"].args == _REV
    assert by_id["bi_dyn"].depends_on == ["rec_a"] and _btuples(by_id["bi_dyn"]) == [
        ("period_bounds", "rec_a", "issued_date", "month_bounds"),
        ("filters.Channel", "rec_a", "payment_method", "to_bi_channel"),
    ]
    assert len(plan.rule_steps) == 1 and plan.rule_id == _R_RAT
    assert dict(plan.rule_steps[0].inputs) == {"receipt": "rec_a", "bi": "bi_dyn"}


_EMPTY_FB = _c.ExecutionPlan(intent="fb", subtasks=[])
_R_EW, _R_DPL = "ewallet_monthly_limit", "dpl_cross_border_penalty_cap"
_R_RAT, _EW_Q = "receipt_to_segment_revenue_ratio", "V76 Điều 26 khoản 1 hạn mức ví điện tử cá nhân"


def _rec(sid: str, rid: str = "r0001") -> dict[str, Any]:
    return _dst(sid, "receipt", "receipt_get", {"receipt_id": rid})


def _leg(sid: str, top_k: int = 5, binds: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return _dst(sid, "legal", "legal_lookup", {"query": _EW_Q, "top_k": top_k}, binds=binds)


def _mb(src: str, tr: str = "month_bounds") -> dict[str, Any]:
    return _db("period_bounds", src, "issued_date", tr)


def _san(
    payload: dict[str, Any], q: str, agents: Sequence[_c.SpecialistAgentName],
    att: Sequence[str] = (), fb: _c.ExecutionPlan = _EMPTY_FB,
) -> _c.ExecutionPlan:  # fmt: skip
    return _sanitize_llm_plan(
        DraftExecutionPlan.model_validate(payload), cleaned=q, agents=agents,
        attached_receipt_ids=att, premises=ExtractedPremises(), fallback=fb,
    )  # fmt: skip


def test_sanitizer_remaps_duplicate_ids_and_auto_wires_binding_deps() -> None:
    b_step = [
        _db("start", "step", "issued_month", "month_bounds"),
        _db("end", "step", "issued_month", "month_bounds"),
        _mb("step"), _db("query", "step", "payment_method", "to_legal_rule_topic"),
    ]  # fmt: skip
    leg_b = [
        _db("rule_topic", "step", "payment_method", "to_legal_rule_topic"),
        _db("filters.Channel", "step", "payment_method", "to_bi_channel"),
    ]
    tasks = [
        _rec("step"), _agg("step", deps=["step"], binds=b_step),
        _dst("bi_desc", "bi", "describe_dataset", {}, binds=[_mb("step")]), _leg("leg_1", 3, leg_b),
    ]  # fmt: skip
    payload = {
        "intent": "dup_and_auto_dep", "subtasks": tasks,
        "rule_steps": [_drs("s_ew", _R_EW, {"receipt": "step", "legal": "leg_1"})],
    }  # fmt: skip
    plan = _run(
        "Hóa đơn r0001 có vượt hạn mức ví điện tử không và doanh thu BI tháng đó?",
        ["receipt", "legal", "bi"], ["r0001"], _ScriptedLLMClient(_resp(payload)),
    )  # fmt: skip
    by_id = {st.subtask_id: st for st in plan.subtasks}
    assert set(by_id) == {"step", "step_1", "bi_desc", "leg_1"}
    assert [b.target_arg for b in by_id["step_1"].bindings] == ["start", "end"]
    assert by_id["bi_desc"].bindings == () and by_id["leg_1"].depends_on == ["step"]
    assert [b.target_arg for b in by_id["leg_1"].bindings] == ["rule_topic"]
    assert dict(plan.rule_steps[0].inputs) == {"receipt": "step", "legal": "leg_1"}


def test_sanitizer_drops_cyclic_binding_without_breaking_dag() -> None:
    bd = [_db("start", "bi_a", "bi_period_start")]
    tasks = [
        _agg("bi_a", deps=["bi_b"], start="2025-01-01", end="2026-01-01"),
        _agg("bi_b", binds=bd, start="2026-01-01", end="2026-02-01"),
    ]
    clean = _san({"intent": "cycle_bind", "subtasks": tasks}, "Doanh thu năm 2025", ["bi"])
    by_id = {t.subtask_id: t for t in clean.subtasks}
    assert by_id["bi_a"].depends_on == ["bi_b"] and by_id["bi_b"].bindings == ()


def test_sanitizer_prunes_orphaned_deferred_bi_and_remaps_fallback_bindings() -> None:
    st, fb_b = _c.SubTask, _c.ArgBinding.model_validate(_mb("rec_1"))
    cb = [_db("start", "bi_orphan", "bi_period_start"), _db("end", "bi_orphan", "bi_period_end")]
    r_fb = st(subtask_id="rec_1", agent="receipt", tool="receipt_get", args={"receipt_id": "r0001"})
    b_fb = st(
        subtask_id="bi_1", agent="bi", tool="aggregate_metric", args=_REV,
        depends_on=["rec_1"], bindings=(fb_b,),
    )  # fmt: skip
    rs1 = _c.RuleStep(step_id="step_1", rule_id=_R_RAT, inputs={"receipt": "rec_1", "bi": "bi_1"})
    fb = _c.ExecutionPlan(
        intent="fb_bound", subtasks=[r_fb, b_fb], rule_id=_R_RAT, rule_steps=(rs1,)
    )
    tasks = [
        _rec("r_kept"), _rec("r_bad", "r9999"),
        _agg("bi_orphan", binds=[_mb("r_bad")]), _agg("bi_chain", binds=cb),
    ]  # fmt: skip
    sanitized = _san(
        {"intent": "orphaned_deferred_bi", "subtasks": tasks},
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu?", ["receipt", "bi"], ["r0001"], fb,
    )  # fmt: skip
    by_id = {t.subtask_id: t for t in sanitized.subtasks}
    assert "bi_orphan" not in by_id and "bi_chain" not in by_id
    assert by_id["bi_1"].depends_on == ["r_kept"]
    assert by_id["bi_1"].bindings[0].source_subtask_id == "r_kept"
    assert dict(sanitized.rule_steps[0].inputs) == {"receipt": "r_kept", "bi": "bi_1"}


def test_sanitizer_rejects_cross_receipt_rule_steps_and_empty_garbage_draft() -> None:
    tasks = [
        _rec("r1"),
        _rec("r2", "r0002"),
        _agg("b1", binds=[_mb("r1")]),
        _agg("b2", binds=[_mb("r2")]),
    ]
    steps = [
        _drs(k, _R_RAT, {"receipt": r, "bi": b})
        for k, r, b in (("bad_mix", "r1", "b2"), ("good_1", "r1", "b1"), ("good_2", "r2", "b2"))
    ]
    san = _san(
        {"intent": "cross_receipt_filter", "subtasks": tasks, "rule_steps": steps},
        "Hóa đơn r0001 và r0002 chiếm bao nhiêu % doanh thu trong tháng phát hành?",
        ["receipt", "bi"], ["r0001", "r0002"],
    )  # fmt: skip
    assert [s.step_id for s in san.rule_steps] == ["good_1", "good_2"] and san.rule_id == _R_RAT
    t0 = _run(
        "Doanh thu năm 2025 là bao nhiêu?", ["bi"], (), _ScriptedLLMClient(_resp({"b": 1}))
    ).subtasks[0]
    assert t0.tool == "aggregate_metric" and t0.args["start"] == "2025-01-01"
    inc = {
        "intent": "incomplete_slots", "subtasks": [_rec("r1"), _agg("b1", binds=[_mb("r1")])],
        "rule_steps": [_drs("bad_ratio", _R_RAT, {"receipt": "r1"})],
    }  # fmt: skip
    p_inc = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu cùng kênh trong tháng phát hành?",
        ["receipt", "bi"], ["r0001"], _ScriptedLLMClient(_resp(inc)),
    )  # fmt: skip
    assert [dict(s.inputs) for s in p_inc.rule_steps] == [{"receipt": "r1", "bi": "b1"}]


def test_dynamic_bi_plan_replaces_hardcoded_dates_with_receipt_bindings() -> None:
    mb = ("period_bounds", "rec_1", "issued_date", "month_bounds")
    ch = ("filters.Channel", "rec_1", "payment_method", "to_bi_channel")
    p1 = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu cùng kênh trong tháng phát hành?",
        ["receipt", "bi"], ["r0001"],
    )  # fmt: skip
    bi1 = [st for st in p1.subtasks if st.agent == "bi"]
    assert len(bi1) == 1 and bi1[0].tool == "aggregate_metric" and bi1[0].args == _REV
    assert bi1[0].depends_on == ["rec_1"] and _btuples(bi1[0]) == [mb, ch]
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
    assert _btuples(bi2[0]) == [mb, ch]
    assert _btuples(bi2[1]) == [
        ("period_bounds", "rec_1", "issued_date", "prior_calendar_year_bounds")
    ]
    p3 = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % tổng doanh thu toàn công ty trong tháng phát hành?",
        ["receipt", "bi"], ["r0001"],
    )  # fmt: skip
    assert _btuples(next(st for st in p3.subtasks if st.agent == "bi")) == [mb]
    p4 = _run("Doanh thu quý 1 là bao nhiêu?", ["bi"])
    assert [st.tool for st in p4.subtasks] == ["describe_dataset"] and p4.subtasks[0].bindings == ()


def test_decomposer_emits_multi_rule_steps_for_all_three_queries() -> None:
    p1 = _run(
        "Tôi là cá nhân không phải ĐVCNTT, đã chi 40 triệu từ đầu tháng; hóa đơn r0001 "
        "có vượt hạn mức ví điện tử không và chiếm bao nhiêu % doanh thu cùng kênh trong "
        "tháng phát hành?",
        ["receipt", "legal", "bi"], ["r0001"],
    )  # fmt: skip
    assert [s.rule_id for s in p1.rule_steps] == [_R_EW, _R_RAT] and p1.rule_id == _R_EW
    assert [dict(s.inputs) for s in p1.rule_steps] == [
        {"receipt": "rec_1", "legal": "legal_1"}, {"receipt": "rec_1", "bi": "bi_1"},
    ]  # fmt: skip
    p2 = _run(
        "Hóa đơn r0001 chiếm bao nhiêu % doanh thu kênh EWallet tháng 01/2026; nếu năm "
        "2026 vi phạm chuyển dữ liệu cá nhân xuyên biên giới thì mức phạt tối đa là bao nhiêu?",
        ["receipt", "legal", "bi"], ["r0001"],
    )  # fmt: skip
    by2 = {st.subtask_id: st for st in p2.subtasks}
    assert [s.rule_id for s in p2.rule_steps] == [_R_DPL, _R_RAT] and p2.rule_id == _R_DPL
    assert by2[p2.rule_steps[0].inputs["bi"]].args["start"] == "2025-01-01"
    assert by2[p2.rule_steps[1].inputs["bi"]].args["start"] == "2026-01-01"
    dr = {
        "intent": "llm_multi_no_steps", "rule_id": _R_RAT,
        "subtasks": [_rec("r_x"), _leg("l_x"), _agg("b_x", binds=[_mb("r_x")])],
    }  # fmt: skip
    p3 = _run(
        "Hóa đơn r0001 có vượt hạn mức ví điện tử không và chiếm bao nhiêu % doanh thu "
        "trong tháng phát hành?",
        ["receipt", "legal", "bi"], ["r0001"], _ScriptedLLMClient(_resp(dr)),
    )  # fmt: skip
    assert p3.rule_id == _R_RAT and [s.rule_id for s in p3.rule_steps] == [_R_RAT, _R_EW]
    assert [dict(s.inputs) for s in p3.rule_steps] == [
        {"receipt": "r_x", "bi": "b_x"}, {"receipt": "r_x", "legal": "l_x"},
    ]  # fmt: skip


def test_decomposer_multi_receipt_preserves_single_receipt_lineage() -> None:
    p_ratio = _run(
        "Hóa đơn r0001 và r0002 mỗi phiếu chiếm bao nhiêu % doanh thu cùng kênh trong "
        "tháng phát hành?",
        ["receipt", "bi"], ["r0001", "r0002"],
    )  # fmt: skip
    bis = [st for st in p_ratio.subtasks if st.agent == "bi"]
    assert [st.depends_on for st in bis] == [["rec_1"], ["rec_2"]]
    assert [dict(s.inputs) for s in p_ratio.rule_steps] == [
        {"receipt": "rec_1", "bi": "bi_1"}, {"receipt": "rec_2", "bi": "bi_2"},
    ]  # fmt: skip
    p_ew = _run(
        "Hóa đơn r0001 và r0002 có vượt hạn mức giao dịch ví điện tử không?",
        ["receipt", "legal"], ["r0001", "r0002"],
    )  # fmt: skip
    leg = next(st for st in p_ew.subtasks if st.agent == "legal")
    assert leg.depends_on == [] and leg.bindings == ()
    assert [dict(s.inputs) for s in p_ew.rule_steps] == [
        {"receipt": "rec_1", "legal": "legal_1"}, {"receipt": "rec_2", "legal": "legal_1"},
    ]  # fmt: skip


def test_decomposer_binds_legal_rule_topic_and_prompt_guides_dataflow() -> None:
    p_bind = _run(
        "Hóa đơn r0001 có vượt hạn mức giao dịch cá nhân hàng tháng không?",
        ["receipt", "legal"], ["r0001"],
    )  # fmt: skip
    leg1 = next(st for st in p_bind.subtasks if st.agent == "legal")
    assert leg1.depends_on == ["rec_1"] and "r0001" not in leg1.args["query"]
    assert _btuples(leg1) == [("rule_topic", "rec_1", "payment_method", "to_legal_rule_topic")]
    assert leg1.args["top_k"] == 5
    p_exp = _run(
        "Hóa đơn r0001 thanh toán bằng ví điện tử có vượt hạn mức không?",
        ["receipt", "legal"], ["r0001"],
    )  # fmt: skip
    leg2 = next(st for st in p_exp.subtasks if st.agent == "legal")
    assert leg2.depends_on == [] and leg2.bindings == ()
    p_dpl = _run(
        "Năm 2026 vi phạm chuyển dữ liệu cá nhân xuyên biên giới kèm r0001 thì mức phạt "
        "tối đa là bao nhiêu?",
        ["receipt", "legal", "bi"], ["r0001"],
    )  # fmt: skip
    assert next(st for st in p_dpl.subtasks if st.agent == "legal").bindings == ()
    client = _ScriptedLLMClient(_resp(None))
    _run("Doanh thu năm 2025?", ["bi"], (), client)
    prompt = client.calls[0]["messages"][0].content
    for token in ("DraftExecutionPlan", "depends_on", "bindings", "rule_steps", "Never compute"):
        assert token in prompt


def test_w2_relative_month_and_ewallet_limit_cue_generalization() -> None:
    for pos in (
        "so với doanh thu chính tháng phát hành", "doanh thu đúng tháng xuất hóa đơn",
        "doanh thu dung thang xuat", "doanh thu trong tháng của hóa đơn",
    ):  # fmt: skip
        assert receipt_relative_period_transform(pos) == "month_bounds", pos
    for neg in (
        "dùng tháng làm mốc đối chiếu", "đúng tháng nào có doanh thu cao nhất",
        "đúng tháng 02/2026", "đã chi 35 triệu trong tháng qua ví",
    ):  # fmt: skip
        assert receipt_relative_period_transform(neg) is None, neg
    for q in (
        "Phiếu r0001 có vượt giới hạn giao dịch ví cá nhân theo V76 không?",
        "Does receipt r0001 exceed the e-wallet ceiling under V76?",
    ):
        assert _run(q, ["receipt", "legal"], ["r0001"]).rule_id == _R_EW
    p_pen = _run(
        "Năm 2026 vi phạm L91 Điều 8 có trần phạt bao nhiêu theo doanh thu năm trước kèm r0001?",
        ["receipt", "legal", "bi"], ["r0001"],
    )  # fmt: skip
    assert [s.rule_id for s in p_pen.rule_steps] == [_R_DPL]
    assert next(st for st in p_pen.subtasks if st.agent == "legal").bindings == ()
    p_both = _run(
        "Phiếu r0001 có vượt trần ví cá nhân không và năm 2026 vi phạm L91 mức phạt tối đa?",
        ["receipt", "legal", "bi"], ["r0001"],
    )  # fmt: skip
    assert {s.rule_id for s in p_both.rule_steps} == {_R_EW, _R_DPL}
    leg_b = next(st for st in p_both.subtasks if st.agent == "legal")
    assert _btuples(leg_b) == [("rule_topic", "rec_1", "payment_method", "to_legal_rule_topic")]


def test_w2_bi_filter_scopes_quantifiers_and_disambiguation() -> None:
    def bi_of(q: str, rec: bool = False) -> _c.SubTask:
        p = _run(q, ["receipt", "bi"] if rec else ["bi"], ["r0001"] if rec else ())
        return next(st for st in p.subtasks if st.agent == "bi")

    r_np = {"Region": ["North"], "Product": ["POS"]}
    for q, exp in (
        ("Doanh thu vùng Bắc sản phẩm POS tháng 02/2026?", r_np),
        ("Doanh thu tất cả các khu vực của Subscription năm 2025?", {"Product": ["Subscription"]}),
        ("Doanh thu mọi sản phẩm vùng Trung năm 2025?", {"Region": ["Central"]}),
        ("A small enterprise violates central bank citizen ID card rules in 2025?", None),
    ):
        assert bi_of(q).args.get("filters") == exp
    bi_ac = bi_of("Phiếu r0001 tỷ trọng doanh thu mọi kênh vùng Nam tháng phát hành?", True)
    assert bi_ac.args.get("filters") == {"Region": ["South"]}
    assert _btuples(bi_ac) == [("period_bounds", "rec_1", "issued_date", "month_bounds")]
    bi_sc = bi_of("Phiếu r0001 tỷ trọng doanh thu mọi vùng đúng phương thức tháng phát hành?", True)
    assert "filters" not in bi_sc.args and _btuples(bi_sc) == [
        ("period_bounds", "rec_1", "issued_date", "month_bounds"),
        ("filters.Channel", "rec_1", "payment_method", "to_bi_channel"),
    ]
    bi_ec = bi_of("Phiếu r0001 tỷ trọng doanh thu kênh thanh toán EWallet tháng 01/2026?", True)
    assert bi_ec.args["filters"] == {"Channel": ["EWallet"]} and bi_ec.bindings == ()
    p_rp = _run(
        "Phiếu r0001 chiếm bao nhiêu % doanh thu vùng Bắc tháng 01/2026; năm 2026 vi phạm "
        "chuyển dữ liệu cá nhân xuyên biên giới phạt tối đa bao nhiêu?",
        ["receipt", "legal", "bi"], ["r0001"],
    )  # fmt: skip
    b1 = [st for st in p_rp.subtasks if st.agent == "bi"][1]
    assert b1.args["start"] == "2025-01-01" and b1.args.get("filters") == {"Region": ["North"]}


def test_w2_sanitizer_ungrounded_dates_channel_strip_and_partial_step_merge() -> None:
    s_ungr = _san(
        {"intent": "ungrounded", "subtasks": [_rec("r1"), _agg("b1", binds=[_mb("r1")])]},
        "Phiếu r0001 chiếm bao nhiêu % doanh thu cùng kênh?", ["receipt", "bi"], ["r0001"],
    )  # fmt: skip
    bi_fb = [st for st in s_ungr.subtasks if st.agent == "bi"]
    assert len(bi_fb) == 1 and bi_fb[0].tool == "describe_dataset" and bi_fb[0].bindings == ()
    bp_b = [_mb("r1", "prior_calendar_year_bounds")]
    s_bp = _san(
        {"intent": "bad_prior", "subtasks": [_rec("r1"), _agg("b1", binds=bp_b)]},
        "Phiếu r0001 chiếm bao nhiêu % doanh thu tháng phát hành?", ["receipt", "bi"], ["r0001"],
    )  # fmt: skip
    assert [st.tool for st in s_bp.subtasks if st.agent == "bi"] == ["describe_dataset"]
    b_flt = {"Channel": ["Card"], "Region": ["North"]}
    draft_ch = {
        "intent": "strip_ch_merge",
        "subtasks": [_rec("r_a"), _leg("l_a"), _agg("b_a", filters=b_flt, binds=[_mb("r_a")])],
        "rule_steps": [_drs("step_1", _R_EW, {"receipt": "r_a", "legal": "l_a"})],
    }
    p_m = _run(
        "Phiếu r0001 vượt giới hạn ví điện tử không và chiếm bao nhiêu % doanh thu vùng Bắc "
        "đúng phương thức trong tháng phát hành?",
        ["receipt", "legal", "bi"], ["r0001"], _ScriptedLLMClient(_resp(draft_ch)),
    )  # fmt: skip
    bi_m = next(st for st in p_m.subtasks if st.agent == "bi")
    assert bi_m.subtask_id == "b_a" and bi_m.args["filters"] == {"Region": ["North"]}
    assert _btuples(bi_m) == [
        ("period_bounds", "r_a", "issued_date", "month_bounds"),
        ("filters.Channel", "r_a", "payment_method", "to_bi_channel"),
    ]
    assert [s.rule_id for s in p_m.rule_steps] == [_R_EW, _R_RAT] and len(
        {s.step_id for s in p_m.rule_steps}
    ) == 2
    assert dict(p_m.rule_steps[1].inputs) == {"receipt": "r_a", "bi": "b_a"}
    b_w = _agg("b_w", start="2025-01-01", end="2026-01-01", filters={"Region": ["South"]})
    cli_d = _ScriptedLLMClient(_resp({"intent": "d", "subtasks": [b_w]}))
    p_dr = _run("Doanh thu vùng Bắc năm 2025?", ["bi"], (), cli_d)
    assert p_dr.subtasks[0].args["filters"] == {"Region": ["North"]}


def test_w2_2a_compare_periods_and_all_three_ratio_generalization() -> None:
    cmp_cases = (
        ("Doanh thu từ 01/2026 đến 03/2026 thay đổi bao nhiêu?", "2026-01-01", "2026-03-01"),
        ("Doanh thu North biến động từ Q1/2025 sang Q1/2026?", "2025-01-01", "2026-01-01"),
        ("Doanh thu 02/2026 → 01/2026 tăng hay giảm bao nhiêu?", "2026-02-01", "2026-01-01"),
        ("So với 01/2026, doanh thu 02/2026 thay đổi ra sao?", "2026-01-01", "2026-02-01"),
    )
    for q, prev_s, cur_s in cmp_cases:
        t0 = _run(q, ["bi"]).subtasks[0]
        assert t0.tool == "compare_periods"
        assert (t0.args["previous_start"], t0.args["current_start"]) == (prev_s, cur_s)
    p_lst = _run("Cho biết doanh thu tháng 01/2026 và tháng 02/2026.", ["bi"])
    assert [t.tool for t in p_lst.subtasks] == ["aggregate_metric", "aggregate_metric"]
    b1 = _agg("b1", start="2026-01-01", end="2026-02-01")
    b2 = _agg("b2", start="2026-02-01", end="2026-03-01")
    cli_cmp = _ScriptedLLMClient(_resp({"intent": "cmp", "subtasks": [b1, b2]}))
    p_rep = _run("Doanh thu từ 01/2026 đến 02/2026 chênh lệch bao nhiêu?", ["bi"], (), cli_cmp)
    assert [t.tool for t in p_rep.subtasks] == ["compare_periods"]
    a3_agents: list[_c.SpecialistAgentName] = ["receipt", "legal", "bi"]
    a3_pos = (
        "Hóa đơn r0001 quá giới hạn tháng không; so với doanh thu EWallet 01/2026 lấy %.",
        "Phiếu r0001 vượt trần tháng không; đối chiếu doanh thu cùng kênh tháng phát hành tính %.",
    )
    for q in a3_pos:
        assert [s.rule_id for s in _run(q, a3_agents, ["r0001"]).rule_steps] == [_R_EW, _R_RAT]
    b_ew = _agg("b1", start="2026-01-01", end="2026-02-01", filters={"Channel": ["EWallet"]})
    dr_miss = {
        "intent": "a3", "rule_id": _R_EW, "subtasks": [_rec("r1"), _leg("l1"), b_ew],
        "rule_steps": [_drs("s1", _R_EW, {"receipt": "r1", "legal": "l1"})],
    }  # fmt: skip
    p_m2 = _run(
        "Hóa đơn r0001 vượt hạn mức không; so hóa đơn với doanh thu EWallet 01/2026 lấy %?",
        a3_agents, ["r0001"], _ScriptedLLMClient(_resp(dr_miss)),
    )  # fmt: skip
    assert [s.rule_id for s in p_m2.rule_steps] == [_R_EW, _R_RAT]
    a3_neg = (
        "Hóa đơn r0001 vượt hạn mức không; năm 2026 vi phạm L91 phạt tối đa 5% doanh thu?",
        "Hóa đơn r0001 vượt hạn mức không; doanh thu 02/2026 tăng bao nhiêu % so với 01/2026?",
    )
    for qn in a3_neg:
        assert _R_RAT not in [s.rule_id for s in _run(qn, a3_agents, ["r0001"]).rule_steps]
