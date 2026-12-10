"""A-2: DataflowAblatedDecomposer, StrictAblationReplayStore, and runner ablation wiring."""

from __future__ import annotations

import json
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import BaseModel

from eval.common.telemetry import CaseIsolatedReplayStore
from eval.runner import EvalRunnerConfig, run_evaluation
from eval.runner import isolation as runner_isolation
from eval.runner import main as runner_cli_main
from eval.runner import replicates as runner_replicates
from eval.runner.ablation_hooks import (
    DataflowAblatedDecomposer,
    StrictAblationReplayMissError,
    StrictAblationReplayStore,
)
from evidence_route.ablation import resolve_ablation_profile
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
from evidence_route.llm import ReplayCacheMissError, ReplayLLMClient, ReplayStore
from evidence_route.orchestrator import rule_steps as orch_rule_steps
from evidence_route.orchestrator.engine import OrchestratorEngine, build_default_mcp_pool
from evidence_route.orchestrator.single_agent import SingleAgentRunner
from evidence_route.planning import Decomposer, DecompositionResult, extract_premises
from evidence_route.shared import is_replay_miss_error

_EW_QUERY = "Giao dịch trên hóa đơn r0001 có vượt hạn mức ví điện tử 100 triệu/tháng không?"
_EW_USAGE = LLMUsage(tokens_in=120, tokens_out=48, cost_usd=Decimal("0.0004"))
_EW_AGENTS: list[SpecialistAgentName] = ["receipt", "legal"]


def _draft_ew_plan_payload() -> dict[str, Any]:
    bind = {
        "target_arg": "rule_topic", "source_subtask_id": "rec_1",
        "source_field": "payment_method", "transform": "to_legal_rule_topic",
    }  # fmt: skip
    rec = {
        "subtask_id": "rec_1", "agent": "receipt", "tool": "receipt_get",
        "args": {"receipt_id": "r0001"}, "depends_on": [], "bindings": [],
    }  # fmt: skip
    leg = {
        "subtask_id": "leg_1", "agent": "legal", "tool": "legal_lookup",
        "args": {"query": "hạn mức ví điện tử 100 triệu đồng mỗi tháng Điều 26"},
        "depends_on": ["rec_1"], "bindings": [bind],
    }  # fmt: skip
    step = {
        "step_id": "rs_ew_1", "rule_id": "ewallet_monthly_limit",
        "inputs": {"receipt": "rec_1", "legal": "leg_1"},
    }  # fmt: skip
    return {
        "intent": "ewallet_monthly_limit_check", "rule_id": "ewallet_monthly_limit",
        "subtasks": [rec, leg], "rule_steps": [step],
    }  # fmt: skip


def _fake_llm_fallback(
    messages: Sequence[LLMMessage],
    tools: Sequence[dict[str, Any]] | None,
    schema: type[BaseModel] | dict[str, Any] | None,
) -> LLMResponse:
    name = getattr(schema, "__name__", "")
    if name == "RouteDecision":
        body: Any = {"agents": ["receipt", "legal"], "out_of_scope": False, "reason": "ewallet"}
        return LLMResponse(content=json.dumps(body), parsed=body, usage=_EW_USAGE, model="test")
    if name == "DraftExecutionPlan":
        body = _draft_ew_plan_payload()
        return LLMResponse(content=json.dumps(body), parsed=body, usage=_EW_USAGE, model="test")
    return LLMResponse(content="Done.", usage=_EW_USAGE, model="test")


def _write_mini_v3_dataset(path: Path) -> Path:
    rows = [
        {
            "case_id": f"dev_v3_tune_00{i}",
            "split": "dev_v3_tune",
            "scenario_id": f"ew_ablation_{i}",
            "scenario_family": "receipt_legal",
            "query": _EW_QUERY if i == 1 else f"{_EW_QUERY} (lần kiểm tra {i})",
            "attached_receipt_ids": ["r0001"],
            "required_agents": ["receipt", "legal"],
            "expected_behavior": "clarify",
            "expected_rule_id": "ewallet_monthly_limit",
            "injection": False,
            "clean_pair_id": None,
            "required_facts": [],
            "clarification_rubric": ["payment_method"],
            "notes": "Synthetic ablation test.",
        }  # fmt: skip
        for i in (1, 2)
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")
    return path


@pytest.mark.anyio
async def test_dataflow_ablated_decomposer_keeps_cache_key_strips_dataflow_and_raw_text(
    tmp_path: Path,
) -> None:
    store = ReplayStore(base_dir=tmp_path)
    rec = ReplayLLMClient(
        replay_store=store, model="claude-haiku-5-5", record_replay=True,
        fallback_fn=_fake_llm_fallback,
    )  # fmt: skip
    await Decomposer(llm_client=rec).decompose(
        _EW_QUERY, _EW_AGENTS, attached_receipt_ids=["r0001"]
    )

    strict = StrictAblationReplayStore(store)
    replay = ReplayLLMClient(
        replay_store=cast(ReplayStore, strict), model="claude-haiku-5-5", replay_only=True
    )
    base_dc = await Decomposer(llm_client=replay).decompose(
        _EW_QUERY, _EW_AGENTS, attached_receipt_ids=["r0001"]
    )
    assert base_dc.plan.rule_steps and any(
        s.bindings and s.depends_on for s in base_dc.plan.subtasks
    )
    assert base_dc.raw_output_text and base_dc.usage == _EW_USAGE

    wrapper = DataflowAblatedDecomposer(Decomposer(llm_client=replay))
    via_call = await wrapper(_EW_QUERY, _EW_AGENTS, ["r0001"])
    via_method = await wrapper.decompose(_EW_QUERY, _EW_AGENTS, attached_receipt_ids=["r0001"])
    assert (strict.llm_requests, strict.llm_hits) == (3, 3)

    for ablated in (via_call, via_method):
        assert isinstance(ablated, DecompositionResult) and ablated.plan.rule_steps == ()
        assert [s.depends_on for s in ablated.plan.subtasks] == [
            s.depends_on for s in base_dc.plan.subtasks
        ]
        assert [s.bindings for s in ablated.plan.subtasks] == [
            s.bindings for s in base_dc.plan.subtasks
        ]
        assert any(s.depends_on for s in ablated.plan.subtasks)
        assert ablated.plan.rule_id == base_dc.plan.rule_id and ablated.premises == base_dc.premises
        assert ablated.usage == base_dc.usage and ablated.raw_output_text == base_dc.raw_output_text

    pool = build_default_mcp_pool(mode="offline", record_replay=False)
    engine = OrchestratorEngine(mcp_pool=pool, llm_client=replay, decomposer=wrapper)
    plan, _, usage, raw_texts = await engine._run_decomposer(_EW_QUERY, _EW_AGENTS, ["r0001"])
    assert plan.rule_steps == () and usage == _EW_USAGE
    assert base_dc.raw_output_text in raw_texts and plan.intent in raw_texts


def _ew_bound_plan(query: str = "hạn mức ví điện tử") -> tuple[ArgBinding, ExecutionPlan]:
    bind = ArgBinding(
        target_arg="rule_topic", source_subtask_id="rec_1",
        source_field="payment_method", transform="to_legal_rule_topic",
    )  # fmt: skip
    rec = SubTask(
        subtask_id="rec_1", agent="receipt", tool="receipt_get", args={"receipt_id": "r0001"}
    )
    leg = SubTask(
        subtask_id="leg_1", agent="legal", tool="legal_lookup",
        args={"query": query}, depends_on=["rec_1"], bindings=(bind,),
    )  # fmt: skip
    step = RuleStep(
        step_id="rs_1", rule_id="ewallet_monthly_limit",
        inputs={"receipt": "rec_1", "legal": "leg_1"},
    )  # fmt: skip
    plan = ExecutionPlan(
        intent="ew_intent", rule_id="ewallet_monthly_limit", subtasks=[rec, leg], rule_steps=(step,)
    )
    return bind, plan


@pytest.mark.anyio
@pytest.mark.parametrize("raw_text", [None, ""])
async def test_dataflow_ablated_decomposer_handles_none_or_empty_raw_text_and_none_plan(
    raw_text: str | None,
) -> None:
    bind, plan = _ew_bound_plan()
    premises = extract_premises(_EW_QUERY, attached_receipt_ids=["r0001"])
    dc = DecompositionResult(
        plan=plan, premises=premises, usage=_EW_USAGE, raw_output_text=raw_text
    )

    class _StubDecomposer:
        def __init__(self, out: Any) -> None:
            self._out = out

        async def decompose(self, *args: Any, **kwargs: Any) -> Any:
            return self._out

    wrapper = DataflowAblatedDecomposer(cast(Decomposer, _StubDecomposer(dc)))
    out = await wrapper(_EW_QUERY, _EW_AGENTS, ["r0001"])
    assert out.plan.rule_steps == () and [s.bindings for s in out.plan.subtasks] == [(), (bind,)]
    assert [s.depends_on for s in out.plan.subtasks] == [[], ["rec_1"]]
    assert out.usage == _EW_USAGE and out.raw_output_text == raw_text

    pool = build_default_mcp_pool(mode="offline", record_replay=False)
    engine = OrchestratorEngine(mcp_pool=pool, decomposer=wrapper)
    _, _, eng_usage, raw_texts = await engine._run_decomposer(_EW_QUERY, _EW_AGENTS, ["r0001"])
    assert eng_usage == _EW_USAGE and raw_texts == ["ew_intent"]

    none_dc = DecompositionResult.model_construct(
        plan=cast(Any, None), premises=premises, usage=_EW_USAGE, raw_output_text=raw_text
    )
    none_w = DataflowAblatedDecomposer(cast(Decomposer, _StubDecomposer(none_dc)))
    assert await none_w(_EW_QUERY, _EW_AGENTS, ["r0001"]) is none_dc


@pytest.mark.anyio
async def test_orchestrator_engine_falls_back_to_evaluate_legacy_under_minus_dataflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = build_default_mcp_pool(mode="offline", record_replay=False)
    client = ReplayLLMClient(
        replay_store=ReplayStore(base_dir=tmp_path), fallback_fn=_fake_llm_fallback
    )
    legacy_calls: list[str | None] = []
    orig_legacy = orch_rule_steps._evaluate_legacy

    def _spy_legacy(rp: Any, ec: Any, hint: str | None, cues: Any) -> None:
        legacy_calls.append(hint)
        orig_legacy(rp, ec, hint, cues)

    monkeypatch.setattr(orch_rule_steps, "_evaluate_legacy", _spy_legacy)
    full = OrchestratorEngine(
        mcp_pool=pool, variant="M", llm_client=client, ablation=resolve_ablation_profile("full")
    )
    full_res = await full.run(_EW_QUERY, attached_receipt_ids=["r0001"])
    assert full_res.plan is not None and len(full_res.plan.rule_steps) > 0 and legacy_calls == []

    df = OrchestratorEngine(
        mcp_pool=pool, variant="M", llm_client=client,
        ablation=resolve_ablation_profile("-dataflow"),
        decomposer=DataflowAblatedDecomposer(Decomposer(llm_client=client)),
    )  # fmt: skip
    df_res = await df.run(_EW_QUERY, attached_receipt_ids=["r0001"])
    assert df_res.plan is not None and df_res.plan.rule_steps == ()
    assert legacy_calls == ["ewallet_monthly_limit"]


def test_strict_ablation_replay_store_counts_and_bypasses_is_replay_miss_error(
    tmp_path: Path,
) -> None:
    assert issubclass(StrictAblationReplayMissError, RuntimeError)
    assert not issubclass(StrictAblationReplayMissError, ReplayCacheMissError)
    assert not is_replay_miss_error(StrictAblationReplayMissError("Strict ablation LLM miss: 'k'"))

    valid_rec = LLMResponse(content="ok", usage=_EW_USAGE, model="test").model_dump(mode="json")
    raw = CaseIsolatedReplayStore(base_dir=tmp_path)
    strict = StrictAblationReplayStore(raw)
    strict.set_active_case("case_1")
    strict.put_llm("k1", valid_rec)
    assert strict.base_dir == raw.base_dir
    strict.set_active_case("case_1")
    assert strict.get_llm("k1") == valid_rec
    assert (strict.llm_requests, strict.llm_hits) == (1, 1)

    with pytest.raises(StrictAblationReplayMissError):
        strict.get_llm("missing_key")
    assert (strict.llm_requests, strict.llm_hits) == (2, 1)

    class _RaisingStore:
        def get_llm(self, key: str) -> dict[str, Any] | None:
            raise ReplayCacheMissError(f"miss {key}")

    strict_raising = StrictAblationReplayStore(cast(ReplayStore, _RaisingStore()))
    with pytest.raises(StrictAblationReplayMissError):
        strict_raising.get_llm("k2")
    assert (strict_raising.llm_requests, strict_raising.llm_hits) == (1, 0)


@pytest.mark.anyio
async def test_offline_ablation_fails_fast_when_replay_record_deleted(tmp_path: Path) -> None:
    ds_path = _write_mini_v3_dataset(tmp_path / "mini_v3.jsonl")
    replay_root = tmp_path / "replay"
    rec_cfg = EvalRunnerConfig(
        dataset_path=ds_path, mode="offline", variants=["M_v3", "S_v3"],  # type: ignore[arg-type]
        replay_dir=replay_root, record_replay=True,
    )  # fmt: skip
    await run_evaluation(rec_cfg, fallback_fn=_fake_llm_fallback, environ={})

    for arm in ("full", "-dataflow"):
        ok_cfg = EvalRunnerConfig(
            dataset_path=ds_path, mode="offline", variants=["M_v3"],  # type: ignore[arg-type]
            replay_dir=replay_root, ablation=arm,
        )  # fmt: skip
        bundle = await run_evaluation(ok_cfg, environ={})
        assert len(bundle.records_by_variant["M_v3"]) == 2
        assert all(rec.cache_hits > 0 for rec in bundle.records_by_variant["M_v3"])

    llm_files = sorted((replay_root / "rep_1" / "M_v3" / "llm").glob("*.json"))
    assert len(llm_files) >= 2
    llm_files[0].unlink()
    for arm in ("full", "-dataflow"):
        miss_cfg = EvalRunnerConfig(
            dataset_path=ds_path, mode="offline", variants=["M_v3"],  # type: ignore[arg-type]
            replay_dir=replay_root, ablation=arm,
        )  # fmt: skip
        with pytest.raises(StrictAblationReplayMissError):
            await run_evaluation(miss_cfg, environ={})
    cli_args = [
        "--dataset", str(ds_path), "--mode", "offline", "--variants", "M_v3",
        "--replay-dir", str(replay_root), "--ablation=-dataflow",
    ]  # fmt: skip
    assert runner_cli_main(cli_args) == 1


@pytest.mark.anyio
async def test_paired_m_v3_and_s_v3_applies_ablation_only_to_m_v3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_path = _write_mini_v3_dataset(tmp_path / "mini_pair.jsonl")
    replay_root = tmp_path / "replay_pair"
    rec_cfg = EvalRunnerConfig(
        dataset_path=ds_path, mode="offline", variants=["M_v3", "S_v3"],  # type: ignore[arg-type]
        replay_dir=replay_root, record_replay=True,
    )  # fmt: skip
    await run_evaluation(rec_cfg, fallback_fn=_fake_llm_fallback, environ={})

    built: dict[str, list[Any]] = {"M_v3": [], "S_v3": []}
    orig_builder = runner_isolation._build_in_process_variant_runner

    def _spy_builder(variant: Any, mcp_pool: Any, llm_client: Any, ablation: Any = None) -> Any:
        runner = orig_builder(variant, mcp_pool, llm_client, ablation=ablation)
        built[str(variant)].append(runner)
        return runner

    monkeypatch.setattr(runner_replicates, "_build_in_process_variant_runner", _spy_builder)
    ab_cfg = EvalRunnerConfig(
        dataset_path=ds_path, mode="offline", variants=["M_v3", "S_v3"],  # type: ignore[arg-type]
        replay_dir=replay_root, ablation="-dataflow",
    )  # fmt: skip
    await run_evaluation(ab_cfg, environ={})

    assert len(built["M_v3"]) == 2 and len(built["S_v3"]) == 2
    for m_runner in built["M_v3"]:
        assert isinstance(m_runner, OrchestratorEngine)
        assert m_runner._ablation == resolve_ablation_profile("-dataflow")
        assert isinstance(m_runner._decomposer, DataflowAblatedDecomposer)
        assert isinstance(m_runner.llm_client.inner.replay_store, StrictAblationReplayStore)
    for s_runner in built["S_v3"]:
        assert isinstance(s_runner, SingleAgentRunner)
        assert not hasattr(s_runner, "_ablation") and not hasattr(s_runner, "_decomposer")
        assert isinstance(s_runner.llm_client.inner.replay_store, CaseIsolatedReplayStore)
        assert not isinstance(s_runner.llm_client.inner.replay_store, StrictAblationReplayStore)
    pool = build_default_mcp_pool(mode="offline", record_replay=False)
    plain = ReplayLLMClient(replay_store=ReplayStore(base_dir=tmp_path))
    for var, arm in (("M_v3", None), ("K_v3", "-dataflow"), ("M_v2", "-dataflow")):
        eng = orig_builder(cast(Any, var), pool, plain, ablation=arm)
        assert (
            isinstance(eng, OrchestratorEngine)
            and eng._ablation is None
            and eng._decomposer is None
        )


@pytest.mark.anyio
async def test_strict_ablation_rejects_corrupt_replay_for_router_and_decomposer(
    tmp_path: Path,
) -> None:
    from evidence_route.routing import LLMRouter

    store = ReplayStore(base_dir=tmp_path / "direct")
    strict = StrictAblationReplayStore(store)
    for bad_key, raw_text in (
        ("bad_resp", '{"response": []}'), ("bad_json", "{not_json"),
        ("bad_list", "[]"), ("bad_schema", '{"content": "missing_usage_and_model"}'),
    ):  # fmt: skip
        p = store._llm_path(bad_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw_text, encoding="utf-8")
        with pytest.raises(StrictAblationReplayMissError) as ei:
            strict.get_llm(bad_key)
        assert not is_replay_miss_error(ei.value) and strict.llm_hits == 0

    att = ["r0001"]
    for stage in ("router", "decomposer"):
        s_dir = tmp_path / f"corrupt_{stage}"
        rec = ReplayLLMClient(
            replay_store=ReplayStore(s_dir), model="claude-haiku-5-5",
            record_replay=True, fallback_fn=_fake_llm_fallback,
        )  # fmt: skip
        await LLMRouter(llm_client=rec).route(_EW_QUERY, attached_receipt_ids=att)
        r_files = set((s_dir / "llm").glob("*.json"))
        await Decomposer(llm_client=rec).decompose(_EW_QUERY, _EW_AGENTS, attached_receipt_ids=att)
        all_files = set((s_dir / "llm").glob("*.json"))
        next(iter(r_files if stage == "router" else all_files - r_files)).write_text(
            '{"response": []}', encoding="utf-8"
        )
        st = StrictAblationReplayStore(ReplayStore(s_dir))
        cl = ReplayLLMClient(
            replay_store=cast(ReplayStore, st), model="claude-haiku-5-5", replay_only=True
        )
        with pytest.raises(StrictAblationReplayMissError):
            if stage == "router":
                await LLMRouter(llm_client=cl).route(_EW_QUERY, attached_receipt_ids=att)
            else:
                await Decomposer(llm_client=cl).decompose(
                    _EW_QUERY, _EW_AGENTS, attached_receipt_ids=att
                )
        assert st.llm_hits == 0

    ds, rroot = _write_mini_v3_dataset(tmp_path / "mini_corrupt.jsonl"), tmp_path / "replay_corrupt"
    rec_cfg = EvalRunnerConfig(
        dataset_path=ds, mode="offline", variants=["M_v3", "S_v3"],  # type: ignore[arg-type]
        replay_dir=rroot, record_replay=True,
    )  # fmt: skip
    await run_evaluation(rec_cfg, fallback_fn=_fake_llm_fallback, environ={})
    sorted((rroot / "rep_1" / "M_v3" / "llm").glob("*.json"))[0].write_text(
        '{"response": []}', "utf-8"
    )
    cfg = EvalRunnerConfig(
        dataset_path=ds, mode="offline", variants=["M_v3"], replay_dir=rroot, ablation="-calib"
    )  # type: ignore[arg-type]
    with pytest.raises(StrictAblationReplayMissError):
        await run_evaluation(cfg, environ={})
    cli_args = [
        "--dataset", str(ds), "--mode", "offline", "--variants", "M_v3",
        "--replay-dir", str(rroot), "--ablation=-calib",
    ]  # fmt: skip
    assert runner_cli_main(cli_args) == 1


@pytest.mark.anyio
async def test_minus_dataflow_keeps_upstream_tainted_gate_without_injecting_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evidence_route.contracts import EvidenceItem, ToolResult

    _, plan = _ew_bound_plan("hạn mức giao dịch cá nhân")
    rec_ev = EvidenceItem(
        evidence_id="EV_REC_r0001_payment_method", run_id="run_t", agent="receipt",
        tool="receipt_get", source_ref="receipt:r0001", source_version="v1", value="e_wallet",
    )  # fmt: skip
    base_d: dict[str, Any] = {"receipt_id": "r0001", "payment_method": "e_wallet"}
    tainted_rec = ToolResult(
        status="ok", evidence=[rec_ev], data={**base_d, "untrusted_taint_detected": True}
    )
    clean_rec = ToolResult(status="ok", evidence=[rec_ev], data=base_d)
    leg_ev = EvidenceItem(
        evidence_id="EV_RAG_v76_1", run_id="run_t", agent="legal", tool="legal_lookup",
        source_ref="V76:Điều 26 khoản 1", source_version="v1", value="100M", quote="100tr",
    )  # fmt: skip
    leg_ok = ToolResult(status="ok", evidence=[leg_ev], data={"corpus": "legal"})

    class _Pool:
        def __init__(self, rec: ToolResult) -> None:
            self.rec, self.calls = rec, list[tuple[str, dict[str, Any]]]()

        async def call_tool(self, *, tool: str, args: dict[str, Any], **_: Any) -> ToolResult:
            self.calls.append((tool, dict(args)))
            return self.rec if tool == "receipt_get" else leg_ok

    class _PlanStub:
        async def decompose(self, *_: Any, **__: Any) -> DecompositionResult:
            return DecompositionResult(
                plan=plan, premises=extract_premises(_EW_QUERY, attached_receipt_ids=["r0001"])
            )

    def _mk(pool: _Pool, arm: str, decomp: Any = None) -> OrchestratorEngine:
        return OrchestratorEngine(
            mcp_pool=cast(Any, pool), router=lambda *_: ["receipt", "legal"],
            decomposer=decomp or (lambda *_: plan), ablation=resolve_ablation_profile(arm),
        )  # fmt: skip

    att = ["r0001"]
    for arm, decomp in (
        ("full", None), ("-dataflow", None),
        ("-dataflow", DataflowAblatedDecomposer(cast(Decomposer, _PlanStub()))),
    ):  # fmt: skip
        pool = _Pool(tainted_rec)
        out = await _mk(pool, arm, decomp).run(_EW_QUERY, attached_receipt_ids=att, run_id="run_t")
        assert [t for t, _ in pool.calls] == ["receipt_get"]
        assert any(s.status == "skipped:upstream_tainted" for s in out.trace)

    legacy_hits: list[str | None] = []
    orig = orch_rule_steps._evaluate_legacy
    monkeypatch.setattr(
        orch_rule_steps, "_evaluate_legacy",
        lambda rp, ec, h, c: (legacy_hits.append(h), orig(rp, ec, h, c))[1],
    )  # fmt: skip
    p_full, p_df = _Pool(clean_rec), _Pool(clean_rec)
    await _mk(p_full, "full").run(_EW_QUERY, attached_receipt_ids=att, run_id="run_t")
    assert "V76 Điều 26" in p_full.calls[1][1]["query"] and legacy_hits == []
    await _mk(p_df, "-dataflow").run(_EW_QUERY, attached_receipt_ids=att, run_id="run_t")
    assert p_df.calls[1][1]["query"] == "hạn mức giao dịch cá nhân"
    assert legacy_hits == ["ewallet_monthly_limit"]
