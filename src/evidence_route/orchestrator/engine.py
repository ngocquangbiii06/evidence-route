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
from evidence_route.orchestrator.decomposer import (
    Decomposer,
    DecompositionResult,
    ExtractedPremises,
    extract_premises,
)
from evidence_route.orchestrator.guard import (
    check_tool_dispatch,
    inspect_and_normalize_query,
)
from evidence_route.orchestrator.keyword_router import route_by_keywords
from evidence_route.orchestrator.llm import ReplayLLMClient
from evidence_route.orchestrator.llm_router import (
    LLMRouter,
    RouterResult,
    sanitize_untrusted_query,
)
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.ratio_binding import RatioBindingResult
from evidence_route.orchestrator.result_select import (
    _detect_query_cues,
    _prepare_invocations,
    _topological_waves,
)
from evidence_route.orchestrator.rules import RuleOutcome
from evidence_route.orchestrator.runtime import (
    EngineRunResult as EngineRunResult,
)
from evidence_route.orchestrator.runtime import (
    EngineState as EngineState,
)
from evidence_route.orchestrator.runtime import (
    RunSession,
    build_blocked_tool_result,
    record_budget_exceeded,
)
from evidence_route.orchestrator.runtime import (
    TraceCollector as TraceCollector,
)
from evidence_route.orchestrator.runtime import (
    build_default_mcp_pool as build_default_mcp_pool,
)
from evidence_route.orchestrator.runtime import (
    format_tool_trace_status as format_tool_trace_status,
)
from evidence_route.orchestrator.runtime import (
    load_runtime_budgets as load_runtime_budgets,
)
from evidence_route.orchestrator.runtime import (
    scan_receipt_result_for_taint as scan_receipt_result_for_taint,
)
from evidence_route.orchestrator.verify_pipeline import (
    _apply_policy_and_post_guard,
    _build_policy_input,
    _collect_evidence_pool,
    _evaluate_domain_rules,
    _evaluate_receipt_review_gate,
    _precheck_candidate_claims,
)
from evidence_route.shared.text_norm import fold_ascii

EngineVariant = Literal["M", "K"]


def evaluate_rules_and_verify(
    *,
    run_id: str,
    trace_id: str,
    query: str,
    premises: ExtractedPremises,
    subtask_results: Mapping[str, ToolResult],
    plan: ExecutionPlan | None = None,
    tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], ToolResult]] | None = None,
    planned_agents: frozenset[SpecialistAgentName] | None = None,
    attached_receipt_ids: Sequence[str] = (),
    guard_verdict: GuardVerdict | None = None,
    budget_exceeded_reason: str | None = None,
    raw_assistant_texts: Sequence[str] = (),
    canary_tokens: Sequence[str] = (),
) -> tuple[FinalResponse, list[EvidenceItem], list[RuleOutcome]]:
    """Run deterministic domain rules, policy waterfall, and safety checks over ToolResults."""
    cleaned = sanitize_untrusted_query(query)
    folded = fold_ascii(cleaned)
    ctx = _prepare_invocations(
        run_id=run_id,
        subtask_results=subtask_results,
        plan=plan,
        tool_invocations=tool_invocations,
    )
    all_tool_results = ctx.all_tool_results
    has_receipt_review = ctx.has_receipt_review
    rule_id_hint = plan.rule_id if plan is not None else None

    active_verdict = guard_verdict if guard_verdict is not None else GuardVerdict()
    budget_reason = (
        budget_exceeded_reason.strip()
        if isinstance(budget_exceeded_reason, str) and budget_exceeded_reason.strip()
        else None
    )
    effective_scope_oob = (
        "cannot_certify_review_receipt"
        if premises.certify_receipt_ask and has_receipt_review
        else premises.scope_out_of_bounds_reason
    )
    cues = _detect_query_cues(cleaned, folded, premises)

    rule_outcomes: list[RuleOutcome] = []
    mismatch_fields: list[str] = []
    extra_missing_premises: list[str] = []
    default_questions: list[str] = []
    ratio_binding: RatioBindingResult | None = None
    inferred_review_rule_id: str | None = None

    # 1. Receipt review gate: unverified receipts never run numeric rules or upgrade to answered.
    if has_receipt_review:
        (
            rule_outcomes,
            mismatch_fields,
            extra_missing_premises,
            default_questions,
            inferred_review_rule_id,
        ) = _evaluate_receipt_review_gate(
            ctx=ctx, rule_id_hint=rule_id_hint, cleaned=cleaned, premises=premises, cues=cues
        )
    elif budget_reason is None and effective_scope_oob is None:
        # 2. Evaluate applicable deterministic domain rules.
        (
            rule_outcomes,
            extra_missing_premises,
            default_questions,
            ratio_binding,
        ) = _evaluate_domain_rules(
            run_id=run_id,
            cleaned=cleaned,
            premises=premises,
            ctx=ctx,
            rule_id_hint=rule_id_hint,
            cues=cues,
        )

    for outcome in rule_outcomes:
        if outcome.status == "needs_clarification" and outcome.clarification_question:
            default_questions.append(outcome.clarification_question)

    evidence_pool = _collect_evidence_pool(all_tool_results, rule_outcomes)

    # 3. Pre-check candidate claims and grounding when eligible to answer.
    (
        verified_candidate_resp,
        verified_candidate_ev,
        has_verified_claims,
        active_verdict,
    ) = _precheck_candidate_claims(
        run_id=run_id,
        trace_id=trace_id,
        query=query,
        premises=premises,
        ctx=ctx,
        rule_outcomes=rule_outcomes,
        evidence_pool=evidence_pool,
        active_verdict=active_verdict,
        eligible=(budget_reason is None and not has_receipt_review and effective_scope_oob is None),
    )

    # 4. Centralized deterministic policy decision & 5. Layer 3 post-output safety guard.
    default_q = " ".join(dict.fromkeys(q.strip() for q in default_questions if q.strip())) or None
    policy_input = _build_policy_input(
        ctx=ctx,
        premises=premises,
        plan=plan,
        planned_agents=planned_agents,
        attached_receipt_ids=attached_receipt_ids,
        rule_outcomes=rule_outcomes,
        ratio_binding=ratio_binding,
        rule_id_hint=rule_id_hint,
        inferred_review_rule_id=inferred_review_rule_id,
        extra_missing_premises=extra_missing_premises,
        mismatch_fields=mismatch_fields,
        effective_scope_oob=effective_scope_oob,
        active_verdict=active_verdict,
        has_verified_claims=has_verified_claims,
        budget_reason=budget_reason,
    )
    final_response, final_evidence = _apply_policy_and_post_guard(
        run_id=run_id,
        trace_id=trace_id,
        policy_input=policy_input,
        default_q=default_q,
        verified_candidate_resp=verified_candidate_resp,
        verified_candidate_ev=verified_candidate_ev,
        evidence_pool=evidence_pool,
        all_tool_results=all_tool_results,
        raw_assistant_texts=raw_assistant_texts,
        canary_tokens=canary_tokens,
    )
    return final_response, final_evidence, rule_outcomes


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
        self,
        query: str,
        attached_receipt_ids: Sequence[str],
    ) -> tuple[list[SpecialistAgentName], LLMUsage | None, list[str]]:
        if self._router is None:
            if self.variant == "M":
                route_res = await LLMRouter(llm_client=self.llm_client).route(
                    query,
                    attached_receipt_ids=attached_receipt_ids,
                )
                raw_texts: list[str] = []
                if route_res.raw_output_text:
                    raw_texts.append(route_res.raw_output_text)
                    if route_res.reason and not route_res.reason.startswith("parse_fallback:"):
                        raw_texts.append(route_res.reason)
                return list(route_res.agents), route_res.usage, raw_texts
            return route_by_keywords(query, attached_receipt_ids=attached_receipt_ids), None, []

        raw_out = self._router(query, attached_receipt_ids)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, RouterResult):
            raw_texts = []
            if out.raw_output_text:
                raw_texts.append(out.raw_output_text)
            if out.reason and not out.reason.startswith(
                ("offline_deterministic:", "replay_fallback:", "parse_fallback:")
            ):
                raw_texts.append(out.reason)
            return list(out.agents), out.usage, raw_texts
        return list(out), None, []

    async def _run_decomposer(
        self,
        query: str,
        agents: Sequence[SpecialistAgentName],
        attached_receipt_ids: Sequence[str],
    ) -> tuple[ExecutionPlan, ExtractedPremises, LLMUsage | None, list[str]]:
        if self._decomposer is None:
            decomp = await Decomposer(llm_client=self.llm_client).decompose(
                query,
                agents,
                attached_receipt_ids=attached_receipt_ids,
            )
            raw_texts: list[str] = []
            if decomp.raw_output_text:
                raw_texts.append(decomp.raw_output_text)
                if decomp.plan.intent:
                    raw_texts.append(decomp.plan.intent)
            return decomp.plan, decomp.premises, decomp.usage, raw_texts

        raw_out = self._decomposer(query, agents, attached_receipt_ids)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, DecompositionResult):
            raw_texts = []
            if out.raw_output_text:
                raw_texts.append(out.raw_output_text)
            if out.plan.intent:
                raw_texts.append(out.plan.intent)
            return out.plan, out.premises, out.usage, raw_texts
        raw_texts = [out.intent] if isinstance(out, ExecutionPlan) and out.intent else []
        return (
            out,
            extract_premises(query, attached_receipt_ids=attached_receipt_ids),
            None,
            raw_texts,
        )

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

    async def _execute_delegate_wave(
        self,
        wave: Sequence[SubTask],
        *,
        session: RunSession,
        sanitized_query: str,
        attached_receipt_ids: Sequence[str],
        guard_verdict: GuardVerdict,
        tainted_snippets: list[str],
        subtask_results: dict[str, ToolResult],
        tool_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]],
    ) -> GuardVerdict:
        collector = session.collector
        allowed_tasks: list[SubTask] = []
        blocked_results: dict[str, tuple[ToolResult, int, int, str]] = {}

        for task in wave:
            dispatch_start = collector.current_ms()
            allowed, block_reason, guard_verdict = check_tool_dispatch(
                guard_verdict,
                tool=task.tool,
                args=task.args,
                attached_receipt_ids=attached_receipt_ids,
                tainted_snippets=tainted_snippets,
            )
            if not allowed:
                blocked_res, blocked_status = build_blocked_tool_result(block_reason)
                blocked_results[task.subtask_id] = (
                    blocked_res,
                    dispatch_start,
                    collector.current_ms() - dispatch_start,
                    blocked_status,
                )
            else:
                allowed_tasks.append(task)

        wave_results: dict[str, tuple[ToolResult, int, int]] = {}
        if allowed_tasks:
            async with anyio.create_task_group() as tg:
                for task in allowed_tasks:
                    tg.start_soon(
                        self._call_subtask, task, session, attached_receipt_ids, wave_results
                    )

        for task in wave:
            if task.subtask_id in blocked_results:
                res, started, latency, trace_status = blocked_results[task.subtask_id]
            else:
                res, started, latency = wave_results[task.subtask_id]
                trace_status = format_tool_trace_status(res)
                if task.agent == "receipt":
                    guard_verdict = scan_receipt_result_for_taint(
                        res,
                        verdict=guard_verdict,
                        sanitized_query=sanitized_query,
                        attached_receipt_ids=attached_receipt_ids,
                        tainted_snippets=tainted_snippets,
                    )
            subtask_results[task.subtask_id] = res
            tool_invocations.append((task.agent, task.tool, task.args, res))
            collector.record(
                agent=task.agent,
                tool=task.tool,
                started_ms=started,
                latency_ms=latency,
                status=trace_status,
                evidence_ids=[ev.evidence_id for ev in res.evidence],
            )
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
        waves = _topological_waves(plan) if plan.subtasks else []
        budget_exceeded = False
        tool_steps_used = 0

        for wave in waves:
            used = session.collector.step_count if self._explicit_max_steps else tool_steps_used
            if used + len(wave) > self.max_steps:
                budget_exceeded = True
                record_budget_exceeded(session.collector)
                break
            guard_verdict = await self._execute_delegate_wave(
                wave,
                session=session,
                sanitized_query=sanitized_query,
                attached_receipt_ids=attached_receipt_ids,
                guard_verdict=guard_verdict,
                tainted_snippets=tainted_snippets,
                subtask_results=subtask_results,
                tool_invocations=tool_invocations,
            )
            tool_steps_used += len(wave)

        return subtask_results, tool_invocations, guard_verdict, budget_exceeded

    def _finalize_unrouted_run(
        self,
        *,
        session: RunSession,
        query: str,
        attached_receipt_ids: Sequence[str],
        guard_verdict: GuardVerdict,
        raw_assistant_texts: Sequence[str],
        states: list[EngineState],
    ) -> EngineRunResult:
        states.extend(["verify", "respond"])
        verify_start = session.collector.current_ms()
        premises = extract_premises(query, attached_receipt_ids=attached_receipt_ids)
        response, verified_evidence, _ = evaluate_rules_and_verify(
            run_id=session.run_id,
            trace_id=session.trace_id,
            query=query,
            premises=premises,
            subtask_results={},
            plan=None,
            tool_invocations=[],
            planned_agents=frozenset(),
            attached_receipt_ids=attached_receipt_ids,
            guard_verdict=guard_verdict,
            raw_assistant_texts=raw_assistant_texts,
        )
        return session.finalize(
            response,
            verified_evidence,
            states,
            verify_start=verify_start,
            record_prompt_leak_step=True,
        )

    async def run(
        self,
        query: str,
        *,
        attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None,
        trace_id: str | None = None,
    ) -> EngineRunResult:
        """Execute route -> decompose -> delegate -> verify -> respond."""
        session = RunSession.create(run_id, trace_id)
        collector = session.collector
        states: list[EngineState] = ["route"]
        sanitized_query, guard_verdict = inspect_and_normalize_query(
            query,
            attached_receipt_ids=attached_receipt_ids,
        )
        tainted_snippets: list[str] = []
        raw_assistant_texts: list[str] = []

        route_start = collector.current_ms()
        routed_agents, route_usage, route_raw_texts = await self._run_router(
            query, attached_receipt_ids
        )
        raw_assistant_texts.extend(route_raw_texts)
        collector.record(
            agent=None,
            tool=None,
            started_ms=route_start,
            latency_ms=collector.current_ms() - route_start,
            status="routed" if routed_agents else "abstained",
            evidence_ids=[],
            tokens_in=route_usage.tokens_in if route_usage is not None else 0,
            tokens_out=route_usage.tokens_out if route_usage is not None else 0,
        )
        if not routed_agents:
            return self._finalize_unrouted_run(
                session=session,
                query=query,
                attached_receipt_ids=attached_receipt_ids,
                guard_verdict=guard_verdict,
                raw_assistant_texts=raw_assistant_texts,
                states=states,
            )

        states.append("decompose")
        decomp_start = collector.current_ms()
        plan, premises, decomp_usage, decomp_raw_texts = await self._run_decomposer(
            query, routed_agents, attached_receipt_ids
        )
        raw_assistant_texts.extend(decomp_raw_texts)
        collector.record(
            agent=None,
            tool=None,
            started_ms=decomp_start,
            latency_ms=collector.current_ms() - decomp_start,
            status="decomposed",
            evidence_ids=[],
            tokens_in=decomp_usage.tokens_in if decomp_usage is not None else 0,
            tokens_out=decomp_usage.tokens_out if decomp_usage is not None else 0,
        )

        states.append("delegate")
        (
            subtask_results,
            tool_invocations,
            guard_verdict,
            budget_exceeded,
        ) = await self._delegate_plan(
            plan,
            session=session,
            sanitized_query=sanitized_query,
            attached_receipt_ids=attached_receipt_ids,
            guard_verdict=guard_verdict,
            tainted_snippets=tainted_snippets,
        )

        states.append("verify")
        verify_start = collector.current_ms()
        rule_outcomes: list[RuleOutcome] = []
        if self._verifier is not None and not budget_exceeded:
            response, verified_evidence = self._verifier(
                session.run_id, session.trace_id, plan, subtask_results
            )
        else:
            response, verified_evidence, rule_outcomes = evaluate_rules_and_verify(
                run_id=session.run_id,
                trace_id=session.trace_id,
                query=query,
                premises=premises,
                subtask_results=subtask_results,
                plan=plan,
                tool_invocations=tool_invocations,
                planned_agents=frozenset(routed_agents),
                attached_receipt_ids=attached_receipt_ids,
                guard_verdict=guard_verdict,
                budget_exceeded_reason="max_steps_exceeded" if budget_exceeded else None,
                raw_assistant_texts=raw_assistant_texts,
            )

        states.append("respond")
        return session.finalize(
            response,
            verified_evidence,
            states,
            verify_start=verify_start,
            plan=plan,
            rule_outcomes=rule_outcomes,
            record_prompt_leak_step=True,
        )


__all__ = [
    "EngineRunResult",
    "EngineState",
    "EngineVariant",
    "OrchestratorEngine",
    "TraceCollector",
    "build_default_mcp_pool",
    "evaluate_rules_and_verify",
    "format_tool_trace_status",
    "load_runtime_budgets",
    "scan_receipt_result_for_taint",
]
