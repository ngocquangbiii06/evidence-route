"""Fair single-agent baseline (S) holding the union of all 6 specialist MCP tools."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from evidence_route.approval import GovernanceHook
from evidence_route.contracts import (
    EvidenceItem,
    FinalResponse,
    GuardVerdict,
    LLMClient,
    LLMMessage,
    LLMToolCall,
    ToolResult,
)
from evidence_route.llm import ReplayLLMClient
from evidence_route.orchestrator.bindings import sanitize_receipt_subject
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.runtime import (
    EngineRunResult,
    EngineState,
    RunSession,
    TraceCollector,
    apply_governance_if_enabled,
    apply_output_safety_gate,
    build_blocked_tool_result,
    build_default_mcp_pool,
    format_tool_trace_status,
    load_runtime_budgets,
    record_budget_exceeded,
    replace_tool_results,
    scan_receipt_result_for_taint,
)
from evidence_route.orchestrator.single_agent_tools import (
    SINGLE_AGENT_ROLE,
    SINGLE_AGENT_SYSTEM_PROMPT,
    SINGLE_AGENT_TOOL_SCHEMAS,
    SINGLE_AGENT_TOOL_TO_AGENT,
    _build_flat_offline_calls,
    _valid_attached_receipt_ids,
)
from evidence_route.orchestrator.verify_pipeline import evaluate_rules_and_verify
from evidence_route.planning import ExtractedPremises, extract_premises
from evidence_route.routing import sanitize_untrusted_query
from evidence_route.security import (
    check_output_safety,
    check_tool_dispatch,
    inspect_and_normalize_query,
    spotlight_tool_payload,
)
from evidence_route.shared.json_utils import is_replay_miss_error
from evidence_route.shared.untrusted_text import sanitize_untrusted_display


def _compact_tool_result_for_llm(tool_name: str, result: ToolResult) -> str:
    """Serialize verified evidence summary with Layer 1 spotlighting for the next LLM turn."""
    ev_summaries: list[dict[str, Any]] = []
    for ev in result.evidence:
        value = ev.value
        if ev.evidence_id.endswith("_seller_name") and isinstance(value, str):
            value = sanitize_untrusted_display(value)
        ev_summaries.append({
            "evidence_id": ev.evidence_id, "agent": ev.agent, "tool": ev.tool,
            "source_ref": ev.source_ref, "value": str(value) if value is not None else None,
            "unit": ev.unit, "quote": ev.quote,
        })  # fmt: skip
    payload: dict[str, Any] = {
        "status": result.status, "warnings": list(result.warnings), "evidence": ev_summaries,
    }  # fmt: skip
    if isinstance(result.data, dict):
        seller_name = result.data.get("seller_name")
        if isinstance(seller_name, str) and seller_name.strip():
            sanitized_seller = sanitize_untrusted_display(seller_name)
            payload["seller_name"] = sanitized_seller if sanitized_seller is not None else ""
        item_names = result.data.get("item_names")
        if isinstance(item_names, list) and item_names:
            payload["item_names"] = [
                sanitize_untrusted_display(item) or ""
                for item in item_names
                if isinstance(item, str)
            ]
    spotlighted = spotlight_tool_payload(tool_name, payload)
    return json.dumps(spotlighted, ensure_ascii=False)


@dataclass
class _SingleAgentRunState:
    run_id: str
    attached_receipt_ids: Sequence[str]
    collector: TraceCollector
    sanitized_query: str
    guard_verdict: GuardVerdict
    subtask_results: dict[str, ToolResult] = field(default_factory=dict)
    step_statuses: dict[str, str] = field(default_factory=dict)
    tool_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]] = field(
        default_factory=list
    )
    skipped_calls: list[tuple[str, str, Mapping[str, Any]]] = field(default_factory=list)
    tainted_snippets: list[str] = field(default_factory=list)
    raw_assistant_texts: list[str] = field(default_factory=list)
    tool_steps_used: int = 0
    budget_exceeded: bool = False


class SingleAgentRunner:
    """Fair baseline S: one multi-turn tool-using agent holding all 6 specialist tools."""

    def __init__(self, mcp_pool: MCPToolPool | None = None, *, llm_client: LLMClient | None = None,
        max_steps: int | None = None, tool_timeout_ms: int | None = None,
        governance: GovernanceHook | None = None) -> None:  # fmt: skip
        budgets = load_runtime_budgets()
        self.mcp_pool = mcp_pool or build_default_mcp_pool()
        self.llm_client: LLMClient = llm_client if llm_client is not None else ReplayLLMClient()
        self.max_steps = max_steps if max_steps is not None else budgets["max_steps"]
        self.max_llm_calls_per_run = budgets["max_llm_calls_per_run"]
        self.max_tokens_in = budgets["max_tokens_in"]
        self.max_tokens_out = budgets["max_tokens_out"]
        self.tool_timeout_ms = (
            budgets["tool_timeout_ms"] if tool_timeout_ms is None else tool_timeout_ms
        )
        self._governance = governance

    async def _dispatch_single_agent_tool(
        self, state: _SingleAgentRunState, tool_name: str, args: Mapping[str, Any]
    ) -> tuple[str, ToolResult, GuardVerdict, str]:
        target_agent, started = (
            SINGLE_AGENT_TOOL_TO_AGENT.get(tool_name, "unknown"),
            state.collector.current_ms(),
        )
        allowed, block_reason, next_verdict = check_tool_dispatch(state.guard_verdict,
            tool=tool_name, args=args, attached_receipt_ids=state.attached_receipt_ids,
            tainted_snippets=state.tainted_snippets)  # fmt: skip
        if not allowed:
            blocked_res, blocked_status = build_blocked_tool_result(block_reason)
            state.collector.record(agent=None, tool=tool_name, started_ms=started,
                latency_ms=state.collector.current_ms() - started, status=blocked_status,
                evidence_ids=[])  # fmt: skip
            return target_agent, blocked_res, next_verdict, blocked_status
        result = await self.mcp_pool.call_tool(role=SINGLE_AGENT_ROLE, agent=target_agent,
            tool=tool_name, args=dict(args), run_id=state.run_id, timeout_ms=self.tool_timeout_ms,
            attached_receipt_ids=state.attached_receipt_ids)  # fmt: skip
        if target_agent == "receipt":
            rid = args.get("receipt_id")
            result, _ = sanitize_receipt_subject(
                result, expected_rid=rid if isinstance(rid, str) else None,
                attached_receipt_ids=state.attached_receipt_ids,
            )  # fmt: skip
        st = format_tool_trace_status(result)
        state.collector.record(agent=None, tool=tool_name, started_ms=started,
            latency_ms=state.collector.current_ms() - started, status=st,
            evidence_ids=[ev.evidence_id for ev in result.evidence])  # fmt: skip
        if tool_name == "receipt_get" or target_agent == "receipt":
            next_verdict = scan_receipt_result_for_taint(result, verdict=next_verdict,
                sanitized_query=state.sanitized_query,
                attached_receipt_ids=state.attached_receipt_ids,
                tainted_snippets=state.tainted_snippets)  # fmt: skip
        return target_agent, result, next_verdict, st

    async def _execute_tool_step(
        self, state: _SingleAgentRunState, *, tool_name: str, args: Mapping[str, Any]
    ) -> ToolResult | None:
        if state.tool_steps_used >= self.max_steps:
            self._stop_for_budget(state)
            return None
        ag, res, state.guard_verdict, st = await self._dispatch_single_agent_tool(
            state, tool_name, args
        )
        state.tool_steps_used += 1
        sid = f"s_{state.tool_steps_used}"
        state.subtask_results[sid], state.step_statuses[sid] = res, st
        state.tool_invocations.append((ag, tool_name, dict(args), res))
        return res

    def _stop_for_budget(
        self, state: _SingleAgentRunState, calls: Sequence[LLMToolCall] = ()
    ) -> None:
        state.budget_exceeded = True
        record_budget_exceeded(state.collector)
        self._skip_llm_calls(state, calls)

    async def _run_llm_tool_loop(
        self, state: _SingleAgentRunState, *, cleaned: str, valid_attached: Sequence[str]
    ) -> bool:
        attached_str = ", ".join(valid_attached) if valid_attached else "none"
        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=SINGLE_AGENT_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=f"Sanitized query: {cleaned}\nAttached receipt IDs: {attached_str}",
            ),
        ]
        tokens_in = tokens_out = 0
        for turn in range(self.max_steps + 1):
            turn_start = state.collector.current_ms()
            try:
                llm_resp = await self.llm_client.complete(
                    messages, tools=SINGLE_AGENT_TOOL_SCHEMAS, schema=None
                )
            except Exception as exc:
                if is_replay_miss_error(exc):
                    return turn == 0
                raise
            if isinstance(llm_resp.content, str) and llm_resp.content.strip():
                state.raw_assistant_texts.append(llm_resp.content)
            state.collector.record(
                agent=None, tool=None, started_ms=turn_start,
                latency_ms=state.collector.current_ms() - turn_start, status="llm_turn",
                evidence_ids=[], tokens_in=llm_resp.usage.tokens_in,
                tokens_out=llm_resp.usage.tokens_out,
            )  # fmt: skip
            # Replay usage belongs in the trace, but spends no new provider tokens.
            if not llm_resp.cache_hit:
                tokens_in += llm_resp.usage.tokens_in
                tokens_out += llm_resp.usage.tokens_out
                if tokens_in > self.max_tokens_in or tokens_out > self.max_tokens_out:
                    self._stop_for_budget(state, llm_resp.tool_calls)
                    break
            if not llm_resp.tool_calls:
                break
            if turn + 1 >= self.max_llm_calls_per_run or (
                not llm_resp.cache_hit
                and (tokens_in >= self.max_tokens_in or tokens_out >= self.max_tokens_out)
            ):
                self._stop_for_budget(state, llm_resp.tool_calls)
                break
            messages.append(LLMMessage(
                role="assistant", content=llm_resp.content or "",
                tool_calls=list(llm_resp.tool_calls),
            ))  # fmt: skip
            for idx, call in enumerate(llm_resp.tool_calls):
                res = await self._execute_tool_step(state, tool_name=call.name, args=call.arguments)
                if res is None:
                    self._skip_llm_calls(state, llm_resp.tool_calls[idx:])
                    break
                messages.append(LLMMessage(
                    role="tool", name=call.name, tool_call_id=call.id,
                    content=_compact_tool_result_for_llm(call.name, res),
                ))  # fmt: skip
            if state.budget_exceeded:
                break
        return False

    async def _run_offline_flat_fallback(
        self, state: _SingleAgentRunState, *, cleaned: str, premises: ExtractedPremises,
        valid_attached: Sequence[str],
    ) -> None:  # fmt: skip
        calls = _build_flat_offline_calls(cleaned, premises, valid_attached)
        for idx, (_agent, tool_name, tool_args) in enumerate(calls):
            if await self._execute_tool_step(state, tool_name=tool_name, args=tool_args) is None:
                if self._governance is not None:
                    state.skipped_calls.extend((ag, tn, dict(ta)) for ag, tn, ta in calls[idx:])
                break

    def _skip_llm_calls(self, state: _SingleAgentRunState, calls: Sequence[LLMToolCall]) -> None:
        if self._governance is not None:
            state.skipped_calls.extend(
                (SINGLE_AGENT_TOOL_TO_AGENT.get(c.name, "unknown"), c.name, dict(c.arguments))
                for c in calls
            )

    def _apply_governance(self, s: RunSession, st: _SingleAgentRunState, query: str,
        premises: ExtractedPremises, response: FinalResponse, ev: list[EvidenceItem],
    ) -> tuple[FinalResponse, list[EvidenceItem]]:  # fmt: skip
        if self._governance is None:
            return response, ev
        san_invs, san_sub = st.tool_invocations, st.subtask_results

        def _rev(cres: Sequence[ToolResult]) -> tuple[FinalResponse, list[EvidenceItem]]:
            cs, ci = replace_tool_results(san_sub, san_invs, cres)
            cr, ce, _ = evaluate_rules_and_verify(run_id=s.run_id, trace_id=s.trace_id, query=query,
                premises=premises, subtask_results=cs, plan=None, tool_invocations=ci,
                planned_agents=None, attached_receipt_ids=st.attached_receipt_ids,
                guard_verdict=st.guard_verdict,
                raw_assistant_texts=st.raw_assistant_texts)  # fmt: skip
            if check_output_safety(cr, raw_assistant_texts=st.raw_assistant_texts,
                verdict=st.guard_verdict).decision == "block":  # fmt: skip
                return FinalResponse(status="abstained", reason_code="prompt_leak_blocked",
                    claims=[], trace_id=s.trace_id), []  # fmt: skip
            return cr, ce

        return apply_governance_if_enabled(self._governance, run_id=s.run_id, trace_id=s.trace_id,
            query=query, sanitized_query=st.sanitized_query, guard_verdict=st.guard_verdict,
            attached_receipt_ids=st.attached_receipt_ids, response=response, verified_evidence=ev,
            subtask_results=san_sub, tool_invocations=san_invs, step_statuses=st.step_statuses,
            skipped_calls=st.skipped_calls,
            reverify_clean_fn=None if st.budget_exceeded else _rev)  # fmt: skip

    async def run(
        self, query: str, *, attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None, trace_id: str | None = None,
    ) -> EngineRunResult:  # fmt: skip
        """Run single-agent multi-turn LLM tool loop (or offline flat fallback) + verifier."""
        session = RunSession.create(run_id, trace_id)
        sanitized_query, guard_verdict = inspect_and_normalize_query(
            query, attached_receipt_ids=attached_receipt_ids
        )
        cleaned = sanitize_untrusted_query(query)
        premises = extract_premises(query, attached_receipt_ids=attached_receipt_ids)
        valid_attached = _valid_attached_receipt_ids(attached_receipt_ids)
        state = _SingleAgentRunState(
            run_id=session.run_id, attached_receipt_ids=attached_receipt_ids,
            collector=session.collector, sanitized_query=sanitized_query,
            guard_verdict=guard_verdict,
        )  # fmt: skip
        if await self._run_llm_tool_loop(state, cleaned=cleaned, valid_attached=valid_attached):
            await self._run_offline_flat_fallback(
                state, cleaned=cleaned, premises=premises, valid_attached=valid_attached
            )
        states: list[EngineState] = (
            ["delegate", "verify", "respond"] if state.tool_invocations else ["verify", "respond"]
        )
        verify_start = session.collector.current_ms()
        response, verified_evidence, rule_outcomes = evaluate_rules_and_verify(
            run_id=session.run_id, trace_id=session.trace_id, query=query, premises=premises,
            subtask_results=state.subtask_results, plan=None,
            tool_invocations=state.tool_invocations, planned_agents=None,
            attached_receipt_ids=attached_receipt_ids, guard_verdict=state.guard_verdict,
            budget_exceeded_reason="max_steps_exceeded" if state.budget_exceeded else None,
            raw_assistant_texts=state.raw_assistant_texts)  # fmt: skip
        if (not state.tool_invocations and response.status == "abstained"
            and response.reason_code == "insufficient_evidence" and not state.budget_exceeded
            and state.guard_verdict.decision != "block" and not premises.mentions_unattached_receipt
            and not premises.scope_out_of_bounds_reason):  # fmt: skip
            response = response.model_copy(update={"reason_code": "out_of_scope_or_no_tool"})
        response, verified_evidence = apply_output_safety_gate(response=response,
            verified_evidence=verified_evidence, raw_assistant_texts=state.raw_assistant_texts,
            guard_verdict=state.guard_verdict, trace_id=session.trace_id,
            collector=session.collector, verify_start=verify_start)  # fmt: skip
        response, verified_evidence = self._apply_governance(
            session, state, query, premises, response, verified_evidence
        )
        return session.finalize(response, verified_evidence, states, verify_start=verify_start,
            rule_outcomes=rule_outcomes,
            tool_results=list(state.subtask_results.values()))  # fmt: skip


__all__ = [
    "SINGLE_AGENT_ROLE", "SINGLE_AGENT_SYSTEM_PROMPT", "SINGLE_AGENT_TOOL_SCHEMAS",
    "SINGLE_AGENT_TOOL_TO_AGENT", "SingleAgentRunner",
]  # fmt: skip
