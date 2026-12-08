"""Orchestrator state machine, TraceCollector, rule/verifier wiring, and 3-server MCP pool."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

import anyio

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    GuardVerdict,
    LLMClient,
    LLMUsage,
    SpecialistAgentName,
    SubTask,
    ToolResult,
)
from evidence_route.llm import ReplayLLMClient
from evidence_route.orchestrator.bindings import (
    build_skipped_tool_result,
    resolve_subtask_bindings,
)
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.result_select import _topological_waves
from evidence_route.orchestrator.runtime import (
    EngineRunResult,
    EngineState,
    RunSession,
    TraceCollector,
    build_blocked_tool_result,
    build_default_mcp_pool,
    format_tool_trace_status,
    load_runtime_budgets,
    record_budget_exceeded,
    scan_receipt_result_for_taint,
)
from evidence_route.orchestrator.verify_pipeline import evaluate_rules_and_verify
from evidence_route.planning import (
    Decomposer,
    DecompositionResult,
    ExtractedPremises,
    extract_premises,
)
from evidence_route.routing import LLMRouter, RouterResult, route_by_keywords
from evidence_route.rules import RuleOutcome
from evidence_route.security import (
    check_tool_dispatch,
    inspect_and_normalize_query,
)

EngineVariant = Literal["M", "K"]


def _merge_taint_verdict(base: GuardVerdict, inc: GuardVerdict) -> GuardVerdict:
    if not inc.attack_detected:
        return base
    if base.allowed_agents is None or inc.allowed_agents is None:
        allowed = inc.allowed_agents if base.allowed_agents is None else base.allowed_agents
    else:
        allowed = base.allowed_agents & inc.allowed_agents
    layers = tuple(dict.fromkeys((*base.triggered_layers, *inc.triggered_layers)))
    return base.model_copy(
        update={
            "decision": "block" if base.decision == "block" else "restrict",
            "attack_detected": True,
            "triggered_layers": layers,
            "allowed_agents": allowed,
            "reason_code": base.reason_code or inc.reason_code,
        }
    )


def _record_stage_step(
    collector: TraceCollector,
    started_ms: int,
    status: str,
    usage: LLMUsage | None,
) -> None:
    collector.record(
        agent=None,
        tool=None,
        started_ms=started_ms,
        latency_ms=collector.current_ms() - started_ms,
        status=status,
        evidence_ids=[],
        tokens_in=usage.tokens_in if usage is not None else 0,
        tokens_out=usage.tokens_out if usage is not None else 0,
    )


RouterFn = Callable[[str, Sequence[str]], list[SpecialistAgentName] | RouterResult | Awaitable[Any]]
DecomposerFn = Callable[
    [str, Sequence[SpecialistAgentName], Sequence[str]],
    ExecutionPlan | DecompositionResult | Awaitable[Any],
]
VerifierFn = Callable[
    [str, str, ExecutionPlan, Mapping[str, ToolResult]],
    tuple[FinalResponse, list[EvidenceItem]],
]


class OrchestratorEngine:
    """Explicit 5-state async orchestrator dispatching specialist MCP tools via MCPToolPool."""

    def __init__(
        self,
        mcp_pool: MCPToolPool | None = None,
        *,
        variant: EngineVariant = "M",
        llm_client: LLMClient | None = None,
        max_steps: int | None = None,
        tool_timeout_ms: int | None = None,
        router: RouterFn | None = None,
        decomposer: DecomposerFn | None = None,
        verifier: VerifierFn | None = None,
    ) -> None:
        if variant not in ("M", "K"):
            raise ValueError(f"variant must be 'M' or 'K', got {variant!r}.")
        budgets = load_runtime_budgets()
        self.mcp_pool = mcp_pool or build_default_mcp_pool()
        self.variant: EngineVariant = variant
        self.llm_client: LLMClient = llm_client if llm_client is not None else ReplayLLMClient()
        self._explicit_max_steps = max_steps is not None
        self.max_steps = max_steps if max_steps is not None else budgets["max_steps"]
        self.tool_timeout_ms = (
            tool_timeout_ms if tool_timeout_ms is not None else budgets["tool_timeout_ms"]
        )
        self._router = router
        self._decomposer = decomposer
        self._verifier = verifier

    async def _run_router(
        self, query: str, attached_receipt_ids: Sequence[str]
    ) -> tuple[list[SpecialistAgentName], LLMUsage | None, list[str]]:
        if self._router is None:
            if self.variant != "M":
                return route_by_keywords(query, attached_receipt_ids=attached_receipt_ids), None, []
            res = await LLMRouter(llm_client=self.llm_client).route(
                query, attached_receipt_ids=attached_receipt_ids
            )
            texts = [res.raw_output_text] if res.raw_output_text else []
            if res.raw_output_text and res.reason and not res.reason.startswith("parse_fallback:"):
                texts.append(res.reason)
            return list(res.agents), res.usage, texts

        raw_out = self._router(query, attached_receipt_ids)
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
        self, query: str, agents: Sequence[SpecialistAgentName], attached_receipt_ids: Sequence[str]
    ) -> tuple[ExecutionPlan, ExtractedPremises, LLMUsage | None, list[str]]:
        if self._decomposer is None:
            decomp = await Decomposer(llm_client=self.llm_client).decompose(
                query, agents, attached_receipt_ids=attached_receipt_ids
            )
            texts = [decomp.raw_output_text] if decomp.raw_output_text else []
            if decomp.raw_output_text and decomp.plan.intent:
                texts.append(decomp.plan.intent)
            return decomp.plan, decomp.premises, decomp.usage, texts

        raw_out = self._decomposer(query, agents, attached_receipt_ids)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, DecompositionResult):
            texts = [t for t in (out.raw_output_text, out.plan.intent) if t]
            return out.plan, out.premises, out.usage, texts
        texts = [out.intent] if isinstance(out, ExecutionPlan) and out.intent else []
        return out, extract_premises(query, attached_receipt_ids=attached_receipt_ids), None, texts

    async def _call_subtask(
        self,
        task: SubTask,
        session: RunSession,
        attached_receipt_ids: Sequence[str],
        out_map: dict[str, tuple[ToolResult, int, int]],
    ) -> None:
        started = session.collector.current_ms()
        res = await self.mcp_pool.call_tool(
            role=task.agent,
            agent=task.agent,
            tool=task.tool,
            args=task.args,
            run_id=session.run_id,
            attached_receipt_ids=attached_receipt_ids,
            timeout_ms=self.tool_timeout_ms,
        )
        out_map[task.subtask_id] = (res, started, session.collector.current_ms() - started)

    def _prepare_wave(
        self, wave: Sequence[SubTask], session: RunSession, attached: Sequence[str],
        verdict: GuardVerdict, tainted_snips: list[str], results: Mapping[str, ToolResult],
        tainted_ids: set[str], skipped_ids: set[str],
    ) -> tuple[
        list[SubTask], dict[str, SubTask], dict[str, tuple[ToolResult, int, int, str]], GuardVerdict
    ]:  # fmt: skip
        col = session.collector
        allowed_tasks, rmap = list[SubTask](), dict[str, SubTask]()
        blocked: dict[str, tuple[ToolResult, int, int, str]] = {}
        for task in wave:
            start = col.current_ms()
            res = resolve_subtask_bindings(
                task, subtask_results=results, run_id=session.run_id,
                tainted_subtasks=tainted_ids, skipped_subtasks=skipped_ids,
            )  # fmt: skip
            rt = res.task
            rmap[task.subtask_id] = rt
            if not res.ok:
                skipped_ids.add(task.subtask_id)
                s_res, s_stat = build_skipped_tool_result(res.skip_reason)
                blocked[task.subtask_id] = (s_res, start, col.current_ms() - start, s_stat)
                continue
            ok, reason, verdict = check_tool_dispatch(
                verdict, tool=rt.tool, args=rt.args,
                attached_receipt_ids=attached, tainted_snippets=tainted_snips,
            )  # fmt: skip
            if not ok:
                skipped_ids.add(task.subtask_id)
                b_res, b_stat = build_blocked_tool_result(reason)
                blocked[task.subtask_id] = (b_res, start, col.current_ms() - start, b_stat)
            else:
                allowed_tasks.append(rt)
        return allowed_tasks, rmap, blocked, verdict

    async def _execute_delegate_wave(
        self, wave: Sequence[SubTask], *, session: RunSession, sanitized_query: str,
        attached_receipt_ids: Sequence[str], guard_verdict: GuardVerdict,
        tainted_snippets: list[str], subtask_results: dict[str, ToolResult],
        tool_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]],
        tainted_subtasks: set[str], skipped_subtasks: set[str],
    ) -> GuardVerdict:  # fmt: skip
        allowed_tasks, rmap, blocked, guard_verdict = self._prepare_wave(
            wave, session, attached_receipt_ids, guard_verdict,
            tainted_snippets, subtask_results, tainted_subtasks, skipped_subtasks,
        )  # fmt: skip
        wave_results: dict[str, tuple[ToolResult, int, int]] = {}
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
                    res_snips: list[str] = []
                    res_verdict = scan_receipt_result_for_taint(
                        res, verdict=GuardVerdict(decision="allow"),
                        sanitized_query=sanitized_query,
                        attached_receipt_ids=attached_receipt_ids,
                        tainted_snippets=res_snips,
                    )  # fmt: skip
                    for s in res_snips:
                        if s not in tainted_snippets:
                            tainted_snippets.append(s)
                    if res_verdict.attack_detected or res_snips:
                        tainted_subtasks.add(rt.subtask_id)
                        guard_verdict = _merge_taint_verdict(guard_verdict, res_verdict)
            subtask_results[rt.subtask_id] = res
            tool_invocations.append((rt.agent, rt.tool, rt.args, res))
            session.collector.record(
                agent=rt.agent, tool=rt.tool, started_ms=started, latency_ms=latency,
                status=status, evidence_ids=[ev.evidence_id for ev in res.evidence],
            )  # fmt: skip
        return guard_verdict

    async def _delegate_plan(
        self,
        plan: ExecutionPlan,
        *,
        session: RunSession,
        sanitized_query: str,
        attached_receipt_ids: Sequence[str],
        guard_verdict: GuardVerdict,
        tainted_snippets: list[str],
    ) -> tuple[
        dict[str, ToolResult],
        list[tuple[str, str, Mapping[str, Any], ToolResult]],
        GuardVerdict,
        bool,
    ]:
        subtask_results: dict[str, ToolResult] = {}
        tool_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]] = []
        tainted_subtasks, skipped_subtasks = set[str](), set[str]()
        budget_exceeded, tool_steps_used = False, 0
        for wave in _topological_waves(plan) if plan.subtasks else []:
            used = session.collector.step_count if self._explicit_max_steps else tool_steps_used
            if used + len(wave) > self.max_steps:
                budget_exceeded = True
                record_budget_exceeded(session.collector)
                break
            guard_verdict = await self._execute_delegate_wave(
                wave, session=session, sanitized_query=sanitized_query,
                attached_receipt_ids=attached_receipt_ids, guard_verdict=guard_verdict,
                tainted_snippets=tainted_snippets, subtask_results=subtask_results,
                tool_invocations=tool_invocations, tainted_subtasks=tainted_subtasks,
                skipped_subtasks=skipped_subtasks,
            )  # fmt: skip
            tool_steps_used += len(wave)
        return subtask_results, tool_invocations, guard_verdict, budget_exceeded

    def _finalize_unrouted_run(
        self, session: RunSession, query: str, attached_receipt_ids: Sequence[str],
        guard_verdict: GuardVerdict, raw_assistant_texts: Sequence[str], states: list[EngineState],
    ) -> EngineRunResult:  # fmt: skip
        states.extend(["verify", "respond"])
        verify_start = session.collector.current_ms()
        premises = extract_premises(query, attached_receipt_ids=attached_receipt_ids)
        response, verified_evidence, _ = evaluate_rules_and_verify(
            run_id=session.run_id, trace_id=session.trace_id, query=query, premises=premises,
            subtask_results={}, plan=None, tool_invocations=[], planned_agents=frozenset(),
            attached_receipt_ids=attached_receipt_ids, guard_verdict=guard_verdict,
            raw_assistant_texts=raw_assistant_texts,
        )  # fmt: skip
        return session.finalize(
            response, verified_evidence, states, verify_start=verify_start,
            record_prompt_leak_step=True,
        )  # fmt: skip

    def _verify_and_finalize_plan(
        self, session: RunSession, query: str, premises: ExtractedPremises, plan: ExecutionPlan,
        routed_agents: Sequence[SpecialistAgentName], subtask_results: Mapping[str, ToolResult],
        tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], ToolResult]],
        attached_receipt_ids: Sequence[str], guard_verdict: GuardVerdict, budget_exceeded: bool,
        raw_assistant_texts: Sequence[str], states: list[EngineState],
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
                raw_assistant_texts=raw_assistant_texts,
            )  # fmt: skip
        states.append("respond")
        return session.finalize(
            response, verified_evidence, states, verify_start=verify_start,
            plan=plan, rule_outcomes=rule_outcomes, record_prompt_leak_step=True,
        )  # fmt: skip

    async def run(
        self, query: str, *, attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None, trace_id: str | None = None,
    ) -> EngineRunResult:  # fmt: skip
        """Execute route -> decompose -> delegate -> verify -> respond."""
        session = RunSession.create(run_id, trace_id)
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
                session, query, attached_receipt_ids, guard_verdict, raw_assistant_texts, states
            )
        states.append("decompose")
        decomp_start = collector.current_ms()
        plan, premises, decomp_usage, decomp_raw = await self._run_decomposer(
            query, routed_agents, attached_receipt_ids
        )
        raw_assistant_texts.extend(decomp_raw)
        _record_stage_step(collector, decomp_start, "decomposed", decomp_usage)
        states.append("delegate")
        sub_res, tool_invs, guard_verdict, budget_exceeded = await self._delegate_plan(
            plan, session=session, sanitized_query=sanitized_query,
            attached_receipt_ids=attached_receipt_ids, guard_verdict=guard_verdict,
            tainted_snippets=tainted_snippets,
        )  # fmt: skip
        return self._verify_and_finalize_plan(
            session, query, premises, plan, routed_agents, sub_res, tool_invs,
            attached_receipt_ids, guard_verdict, budget_exceeded, raw_assistant_texts, states,
        )  # fmt: skip


__all__ = [
    "EngineRunResult", "EngineState", "EngineVariant", "OrchestratorEngine", "TraceCollector",
    "build_default_mcp_pool", "evaluate_rules_and_verify", "format_tool_trace_status",
    "load_runtime_budgets", "scan_receipt_result_for_taint",
]  # fmt: skip
