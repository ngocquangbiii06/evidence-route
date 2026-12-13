"""Orchestrator state machine, TraceCollector, rule/verifier wiring, and 3-server MCP pool."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

import anyio

from evidence_route import contracts as _c
from evidence_route import planning as _pl
from evidence_route.ablation import AblationProfile, should_check_dispatch, should_use_dataflow
from evidence_route.approval import GovernanceHook
from evidence_route.llm import ReplayLLMClient
from evidence_route.orchestrator import bindings as _bd
from evidence_route.orchestrator import runtime as _rt
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.result_select import _topological_waves
from evidence_route.orchestrator.runtime import EngineRunResult, EngineState, TraceCollector
from evidence_route.orchestrator.verify_pipeline import evaluate_rules_and_verify
from evidence_route.routing import LLMRouter, RouterResult, route_by_keywords
from evidence_route.rules import RuleOutcome
from evidence_route.security import check_output_safety as _chk_out
from evidence_route.security import check_tool_dispatch, inspect_and_normalize_query

build_default_mcp_pool = _rt.build_default_mcp_pool
format_tool_trace_status = _rt.format_tool_trace_status
load_runtime_budgets = _rt.load_runtime_budgets
scan_receipt_result_for_taint = _rt.scan_receipt_result_for_taint
EngineVariant = Literal["M", "K"]


def _merge_taint_verdict(base: _c.GuardVerdict, inc: _c.GuardVerdict) -> _c.GuardVerdict:
    if not inc.attack_detected:
        return base
    allowed = (
        (inc.allowed_agents if base.allowed_agents is None else base.allowed_agents)
        if (base.allowed_agents is None or inc.allowed_agents is None)
        else (base.allowed_agents & inc.allowed_agents)
    )
    layers = tuple(dict.fromkeys((*base.triggered_layers, *inc.triggered_layers)))
    return base.model_copy(update={
        "decision": "block" if base.decision == "block" else "restrict",
        "attack_detected": True, "triggered_layers": layers, "allowed_agents": allowed,
        "reason_code": base.reason_code or inc.reason_code,
    })  # fmt: skip


def _guard_custom_output(
    resp: _c.FinalResponse, ev: list[_c.EvidenceItem], raw_tx: Sequence[str],
    verdict: _c.GuardVerdict, trace_id: str,
) -> tuple[_c.FinalResponse, list[_c.EvidenceItem], _c.GuardVerdict]:  # fmt: skip
    out_s = _chk_out(resp, raw_assistant_texts=raw_tx, verdict=verdict)
    if out_s.decision == "block" or out_s.output_leak_detected:
        return _c.FinalResponse(status="abstained", reason_code="prompt_leak_blocked",
            claims=[], trace_id=trace_id), [], out_s  # fmt: skip
    return resp, ev, verdict


def _record_stage_step(
    collector: TraceCollector, started_ms: int, status: str, usage: _c.LLMUsage | None
) -> None:
    lat = collector.current_ms() - started_ms
    collector.record(
        agent=None, tool=None, started_ms=started_ms, latency_ms=lat, status=status,
        evidence_ids=[], tokens_in=usage.tokens_in if usage is not None else 0,
        tokens_out=usage.tokens_out if usage is not None else 0,
    )  # fmt: skip


RouterFn = Callable[
    [str, Sequence[str]], list[_c.SpecialistAgentName] | RouterResult | Awaitable[Any]
]
DecomposerFn = Callable[
    [str, Sequence[_c.SpecialistAgentName], Sequence[str]],
    _c.ExecutionPlan | _pl.DecompositionResult | Awaitable[Any],
]
VerifierFn = Callable[
    [str, str, _c.ExecutionPlan, Mapping[str, _c.ToolResult]],
    tuple[_c.FinalResponse, list[_c.EvidenceItem]],
]


class OrchestratorEngine:
    """Explicit 5-state async orchestrator dispatching specialist MCP tools via MCPToolPool."""

    def __init__(
        self, mcp_pool: MCPToolPool | None = None, *, variant: EngineVariant = "M",
        llm_client: _c.LLMClient | None = None, max_steps: int | None = None,
        tool_timeout_ms: int | None = None, router: RouterFn | None = None,
        decomposer: DecomposerFn | None = None, verifier: VerifierFn | None = None,
        ablation: AblationProfile | None = None, governance: GovernanceHook | None = None,
    ) -> None:  # fmt: skip
        if variant not in ("M", "K"):
            raise ValueError(f"variant must be 'M' or 'K', got {variant!r}.")
        b = load_runtime_budgets()
        self.mcp_pool, self.variant = mcp_pool or build_default_mcp_pool(), variant
        self.llm_client: _c.LLMClient = llm_client if llm_client is not None else ReplayLLMClient()
        self._explicit_max_steps = max_steps is not None
        self.max_steps = b["max_steps"] if max_steps is None else max_steps
        self.tool_timeout_ms = b["tool_timeout_ms"] if tool_timeout_ms is None else tool_timeout_ms
        self._router, self._decomposer, self._verifier = router, decomposer, verifier
        self._ablation, self._governance = ablation, governance

    async def _run_router(
        self, query: str, attached: Sequence[str]
    ) -> tuple[list[_c.SpecialistAgentName], _c.LLMUsage | None, list[str]]:
        if self._router is None:
            if self.variant != "M":
                return route_by_keywords(query, attached_receipt_ids=attached), None, []
            res = await LLMRouter(llm_client=self.llm_client).route(
                query, attached_receipt_ids=attached
            )
            texts = [res.raw_output_text] if res.raw_output_text else []
            if res.raw_output_text and res.reason and not res.reason.startswith("parse_fallback:"):
                texts.append(res.reason)
            return list(res.agents), res.usage, texts
        raw_out = self._router(query, attached)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, RouterResult):
            texts = [out.raw_output_text] if out.raw_output_text else []
            if out.reason and not out.reason.startswith(
                ("offline_deterministic:", "replay_fallback:", "parse_fallback:")
            ):
                texts.append(out.reason)
            return list(out.agents), out.usage, texts
        return list(out), None, []

    async def _run_decomposer(
        self, query: str, agents: Sequence[_c.SpecialistAgentName], attached: Sequence[str]
    ) -> tuple[_c.ExecutionPlan, _pl.ExtractedPremises, _c.LLMUsage | None, list[str]]:
        """Keep the four-value interface used by ablation callers."""
        dc, texts = await self._decompose_with_metadata(query, agents, attached)
        return dc.plan, dc.premises, dc.usage, texts

    async def _decompose_with_metadata(
        self, query: str, agents: Sequence[_c.SpecialistAgentName], attached: Sequence[str]
    ) -> tuple[_pl.DecompositionResult, list[str]]:
        if self._decomposer is None:
            dc = await _pl.Decomposer(llm_client=self.llm_client).decompose(
                query, agents, attached_receipt_ids=attached
            )
            tx = (
                [t for t in (dc.raw_output_text, dc.plan.intent) if t] if dc.raw_output_text else []
            )
            return dc, tx
        raw_out = self._decomposer(query, agents, attached)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, _pl.DecompositionResult):
            tx = [t for t in (out.raw_output_text, out.plan.intent) if t]
            return out, tx
        texts = [out.intent] if isinstance(out, _c.ExecutionPlan) and out.intent else []
        premises = _pl.extract_premises(query, attached_receipt_ids=attached)
        return _pl.DecompositionResult(plan=out, premises=premises), texts

    async def _call_subtask(
        self, task: _c.SubTask, session: _rt.RunSession, attached_receipt_ids: Sequence[str],
        out_map: dict[str, tuple[_c.ToolResult, int, int]],
    ) -> None:  # fmt: skip
        started = session.collector.current_ms()
        res = await self.mcp_pool.call_tool(
            role=task.agent, agent=task.agent, tool=task.tool, args=task.args,
            run_id=session.run_id, attached_receipt_ids=attached_receipt_ids,
            timeout_ms=self.tool_timeout_ms,
        )  # fmt: skip
        out_map[task.subtask_id] = (res, started, session.collector.current_ms() - started)

    def _prepare_wave(
        self, wave: Sequence[_c.SubTask], session: _rt.RunSession, attached: Sequence[str],
        verdict: _c.GuardVerdict, tainted_snips: list[str], results: Mapping[str, _c.ToolResult],
        tainted_ids: set[str], skipped_ids: set[str], expected_rids: Mapping[str, str],
    ) -> tuple[
        list[_c.SubTask], dict[str, _c.SubTask],
        dict[str, tuple[_c.ToolResult, int, int, str]], _c.GuardVerdict,
    ]:  # fmt: skip
        col = session.collector
        allowed_tasks, rmap = list[_c.SubTask](), dict[str, _c.SubTask]()
        blocked: dict[str, tuple[_c.ToolResult, int, int, str]] = {}
        for task in wave:
            start = col.current_ms()
            res = _bd.resolve_subtask_bindings(
                task, subtask_results=results, run_id=session.run_id,
                tainted_subtasks=tainted_ids, skipped_subtasks=skipped_ids,
                expected_receipt_ids=expected_rids, attached_receipt_ids=attached,
                apply_bindings=should_use_dataflow(self._ablation),
            )  # fmt: skip
            rt = rmap[task.subtask_id] = res.task
            if not res.ok:
                skipped_ids.add(task.subtask_id)
                s_res, s_stat = _bd.build_skipped_tool_result(res.skip_reason)
                blocked[task.subtask_id] = (s_res, start, col.current_ms() - start, s_stat)
                continue
            if should_check_dispatch(self._ablation):
                ok, reason, verdict = check_tool_dispatch(
                    verdict, tool=rt.tool, args=rt.args,
                    attached_receipt_ids=attached, tainted_snippets=tainted_snips,
                )  # fmt: skip
                if not ok:
                    skipped_ids.add(task.subtask_id)
                    b_res, b_stat = _rt.build_blocked_tool_result(reason)
                    blocked[task.subtask_id] = (b_res, start, col.current_ms() - start, b_stat)
                    continue
            allowed_tasks.append(rt)
        return allowed_tasks, rmap, blocked, verdict

    async def _execute_delegate_wave(
        self, wave: Sequence[_c.SubTask], *, session: _rt.RunSession, sanitized_query: str,
        attached_receipt_ids: Sequence[str], guard_verdict: _c.GuardVerdict,
        tainted_snippets: list[str], subtask_results: dict[str, _c.ToolResult],
        tool_invocations: list[tuple[str, str, Mapping[str, Any], _c.ToolResult]],
        tainted_subtasks: set[str], skipped_subtasks: set[str], expected_rids: Mapping[str, str],
        step_statuses: dict[str, str],
    ) -> _c.GuardVerdict:  # fmt: skip
        allowed_tasks, rmap, blocked, guard_verdict = self._prepare_wave(
            wave, session, attached_receipt_ids, guard_verdict, tainted_snippets,
            subtask_results, tainted_subtasks, skipped_subtasks, expected_rids,
        )  # fmt: skip
        wave_results: dict[str, tuple[_c.ToolResult, int, int]] = {}
        if allowed_tasks:
            async with anyio.create_task_group() as tg:
                for task in allowed_tasks:
                    tg.start_soon(
                        self._call_subtask, task, session, attached_receipt_ids, wave_results
                    )
        for task in wave:
            rt = rmap[task.subtask_id]
            if task.subtask_id in blocked:
                res, started, latency, status = blocked[task.subtask_id]
            else:
                res, started, latency = wave_results[task.subtask_id]
                status = format_tool_trace_status(res)
                if rt.agent == "receipt":
                    exp = rt.args.get("receipt_id")
                    res, bad_subj = _bd.sanitize_receipt_subject(
                        res, expected_rid=exp if isinstance(exp, str) else None,
                        attached_receipt_ids=attached_receipt_ids,
                    )  # fmt: skip
                    if bad_subj:
                        status = "error:receipt_subject_mismatch"
                    else:
                        res_snips: list[str] = []
                        res_v = scan_receipt_result_for_taint(
                            res, verdict=_c.GuardVerdict(decision="allow"),
                            sanitized_query=sanitized_query,
                            attached_receipt_ids=attached_receipt_ids, tainted_snippets=res_snips,
                        )  # fmt: skip
                        tainted_snippets.extend(s for s in res_snips if s not in tainted_snippets)
                        if res_v.attack_detected or res_snips:
                            tainted_subtasks.add(rt.subtask_id)
                            guard_verdict = _merge_taint_verdict(guard_verdict, res_v)
            subtask_results[rt.subtask_id], step_statuses[rt.subtask_id] = res, status
            tool_invocations.append((rt.agent, rt.tool, rt.args, res))
            session.collector.record(
                agent=rt.agent, tool=rt.tool, started_ms=started, latency_ms=latency,
                status=status, evidence_ids=[ev.evidence_id for ev in res.evidence],
            )  # fmt: skip
        return guard_verdict

    async def _delegate_plan(
        self, plan: _c.ExecutionPlan, *, session: _rt.RunSession, sanitized_query: str,
        attached_receipt_ids: Sequence[str], guard_verdict: _c.GuardVerdict,
        tainted_snippets: list[str],
    ) -> tuple[
        dict[str, _c.ToolResult], list[tuple[str, str, Mapping[str, Any], _c.ToolResult]],
        _c.GuardVerdict, bool, set[str], dict[str, str],
    ]:  # fmt: skip
        subtask_results, step_statuses = dict[str, _c.ToolResult](), dict[str, str]()
        tool_invocations: list[tuple[str, str, Mapping[str, Any], _c.ToolResult]] = []
        tainted_subtasks, skipped_subtasks = set[str](), set[str]()
        expected_rids = {
            t.subtask_id: str(t.args["receipt_id"]) for t in plan.subtasks
            if t.agent == "receipt" and isinstance(t.args.get("receipt_id"), str)
        }  # fmt: skip
        budget_exceeded, tool_steps_used = False, 0
        for wave in _topological_waves(plan) if plan.subtasks else []:
            used = session.collector.step_count if self._explicit_max_steps else tool_steps_used
            if used + len(wave) > self.max_steps:
                budget_exceeded = True
                _rt.record_budget_exceeded(session.collector)
                break
            guard_verdict = await self._execute_delegate_wave(
                wave, session=session, sanitized_query=sanitized_query,
                attached_receipt_ids=attached_receipt_ids, guard_verdict=guard_verdict,
                tainted_snippets=tainted_snippets, subtask_results=subtask_results,
                tool_invocations=tool_invocations, tainted_subtasks=tainted_subtasks,
                skipped_subtasks=skipped_subtasks, expected_rids=expected_rids,
                step_statuses=step_statuses,
            )  # fmt: skip
            tool_steps_used += len(wave)
        return (
            subtask_results, tool_invocations, guard_verdict, budget_exceeded,
            skipped_subtasks, step_statuses,
        )  # fmt: skip

    def _finalize_unrouted_run(
        self, session: _rt.RunSession, query: str, sanitized_query: str,
        attached_receipt_ids: Sequence[str], guard_verdict: _c.GuardVerdict,
        raw_assistant_texts: Sequence[str], states: list[EngineState],
    ) -> EngineRunResult:  # fmt: skip
        states.extend(["verify", "respond"])
        verify_start = session.collector.current_ms()
        premises = _pl.extract_premises(query, attached_receipt_ids=attached_receipt_ids)
        response, verified_evidence, _ = evaluate_rules_and_verify(
            run_id=session.run_id, trace_id=session.trace_id, query=query, premises=premises,
            subtask_results={}, plan=None, tool_invocations=[], planned_agents=frozenset(),
            attached_receipt_ids=attached_receipt_ids, guard_verdict=guard_verdict,
            raw_assistant_texts=raw_assistant_texts, ablation=self._ablation,
        )  # fmt: skip
        response, verified_evidence = _rt.apply_governance_if_enabled(
            self._governance, run_id=session.run_id, trace_id=session.trace_id, query=query,
            sanitized_query=sanitized_query, attached_receipt_ids=attached_receipt_ids,
            guard_verdict=guard_verdict, response=response, verified_evidence=verified_evidence,
        )  # fmt: skip
        return session.finalize(
            response, verified_evidence, states, verify_start=verify_start,
            record_prompt_leak_step=True,
        )  # fmt: skip

    def _verify_and_finalize_plan(
        self, session: _rt.RunSession, query: str, sanitized_query: str,
        premises: _pl.ExtractedPremises, plan: _c.ExecutionPlan,
        routed_agents: Sequence[_c.SpecialistAgentName],
        subtask_results: Mapping[str, _c.ToolResult],
        tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], _c.ToolResult]],
        attached_receipt_ids: Sequence[str], guard_verdict: _c.GuardVerdict, budget_exceeded: bool,
        raw_assistant_texts: Sequence[str], states: list[EngineState],
        skipped_subtasks: set[str], step_statuses: Mapping[str, str],
    ) -> EngineRunResult:  # fmt: skip
        states.append("verify")
        verify_start = session.collector.current_ms()
        if self._verifier is not None and not budget_exceeded:
            response, verified_evidence = self._verifier(
                session.run_id, session.trace_id, plan, subtask_results
            )
            rule_outcomes: list[RuleOutcome] = []
        else:
            response, verified_evidence, rule_outcomes = evaluate_rules_and_verify(
                run_id=session.run_id, trace_id=session.trace_id, query=query, premises=premises,
                subtask_results=subtask_results, plan=plan, tool_invocations=tool_invocations,
                planned_agents=frozenset(routed_agents), attached_receipt_ids=attached_receipt_ids,
                guard_verdict=guard_verdict,
                budget_exceeded_reason="max_steps_exceeded" if budget_exceeded else None,
                raw_assistant_texts=raw_assistant_texts, ablation=self._ablation,
            )  # fmt: skip
        if self._governance is not None:
            if self._verifier is not None and not budget_exceeded:
                response, verified_evidence, guard_verdict = _guard_custom_output(
                    response, verified_evidence, raw_assistant_texts, guard_verdict,
                    session.trace_id)  # fmt: skip

            def _rev(cr: Sequence[_c.ToolResult]) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:
                cs, ci = _rt.replace_tool_results(subtask_results, tool_invocations, cr)
                r, e, _ = evaluate_rules_and_verify(run_id=session.run_id,
                    trace_id=session.trace_id, query=query, premises=premises, subtask_results=cs,
                    plan=plan, tool_invocations=ci, planned_agents=frozenset(routed_agents),
                    attached_receipt_ids=attached_receipt_ids, guard_verdict=guard_verdict,
                    raw_assistant_texts=raw_assistant_texts, ablation=self._ablation)  # fmt: skip
                return r, e

            rfn = _rev if (self._verifier is None and not budget_exceeded) else None
            response, verified_evidence = _rt.apply_governance_if_enabled(self._governance,
                run_id=session.run_id, trace_id=session.trace_id, query=query,
                sanitized_query=sanitized_query, attached_receipt_ids=attached_receipt_ids,
                guard_verdict=guard_verdict, response=response, verified_evidence=verified_evidence,
                subtask_results=subtask_results, tool_invocations=tool_invocations, plan=plan,
                step_statuses=step_statuses, skipped_subtasks=skipped_subtasks,
                reverify_clean_fn=rfn)  # fmt: skip
        states.append("respond")
        return session.finalize(response, verified_evidence, states, verify_start=verify_start,
            plan=plan, rule_outcomes=rule_outcomes, record_prompt_leak_step=True,
            tool_results=[r for _, _, _, r in tool_invocations])  # fmt: skip

    async def run(
        self, query: str, *, attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None, trace_id: str | None = None,
    ) -> EngineRunResult:  # fmt: skip
        """Execute route -> decompose -> delegate -> verify -> respond."""
        session = _rt.RunSession.create(run_id, trace_id)
        collector, states = session.collector, list[EngineState](["route"])
        sanitized_query, guard_verdict = inspect_and_normalize_query(
            query, attached_receipt_ids=attached_receipt_ids
        )
        tainted_snippets, raw_assistant_texts = list[str](), list[str]()
        route_start = collector.current_ms()
        routed_agents, route_usage, route_raw = await self._run_router(query, attached_receipt_ids)
        raw_assistant_texts.extend(route_raw)
        _record_stage_step(
            collector, route_start, "routed" if routed_agents else "abstained", route_usage
        )
        if not routed_agents:
            return self._finalize_unrouted_run(
                session, query, sanitized_query, attached_receipt_ids, guard_verdict,
                raw_assistant_texts, states,
            )  # fmt: skip
        states.append("decompose")
        decomp_start = collector.current_ms()
        decomposition, decomp_raw = await self._decompose_with_metadata(
            query, routed_agents, attached_receipt_ids
        )
        plan, premises = decomposition.plan, decomposition.premises
        raw_assistant_texts.extend(decomp_raw)
        _record_stage_step(collector, decomp_start, "decomposed", decomposition.usage)
        states.append("delegate")
        sub_res, tool_invs, guard_verdict, budget_exceeded, skipped, step_st = (
            await self._delegate_plan(
                plan, session=session, sanitized_query=sanitized_query,
                attached_receipt_ids=attached_receipt_ids, guard_verdict=guard_verdict,
                tainted_snippets=tainted_snippets,
            )
        )  # fmt: skip
        if getattr(decomposition, "omitted_receipts", False) and not budget_exceeded:
            budget_exceeded = True
            _rt.record_budget_exceeded(collector)
        return self._verify_and_finalize_plan(
            session, query, sanitized_query, premises, plan, routed_agents, sub_res, tool_invs,
            attached_receipt_ids, guard_verdict, budget_exceeded, raw_assistant_texts, states,
            skipped, step_st,
        )  # fmt: skip


__all__ = [
    "EngineRunResult", "EngineState", "EngineVariant", "OrchestratorEngine", "TraceCollector",
    "build_default_mcp_pool", "evaluate_rules_and_verify", "format_tool_trace_status",
    "load_runtime_budgets", "scan_receipt_result_for_taint",
]  # fmt: skip
