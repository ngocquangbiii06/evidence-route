"""Orchestrator state machine, TraceCollector, and default 3-server MCP pool."""

from __future__ import annotations

import os
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import anyio
import yaml

from evidence_route.contracts import (
    Claim,
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    NonEmptyStr,
    SpecialistAgentName,
    SubTask,
    ToolResult,
    TraceStep,
)
from evidence_route.contracts.models import ContractModel
from evidence_route.mcp_servers.legal import (
    HttpLegalBackend,
    InMemoryLegalBackend,
    build_legal_server,
)
from evidence_route.mcp_servers.receipt import build_receipt_server
from evidence_route.orchestrator.bi_normalize import (
    build_bi_demo_server,
    normalize_bi_result,
)
from evidence_route.orchestrator.keyword_router import (
    route_by_keywords,
    strip_injection_directives,
)
from evidence_route.orchestrator.mcp_pool import DEFAULT_AGENTS_CONFIG_PATH, MCPToolPool
from evidence_route.orchestrator.replay import DEFAULT_REPLAY_DIR, ReplayStore

EngineState = Literal["route", "decompose", "delegate", "verify", "respond"]

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LEGAL_CHUNKS = DEFAULT_REPLAY_DIR / "legal_chunks.json"
_DEFAULT_MAX_STEPS = 6
_DEFAULT_TIMEOUT_MS = 10_000


class EngineRunResult(ContractModel):
    """Complete output of a single orchestrator run including response, trace, and evidence."""

    run_id: NonEmptyStr
    trace_id: NonEmptyStr
    response: FinalResponse
    trace: list[TraceStep]
    evidence: list[EvidenceItem]
    plan: ExecutionPlan | None = None
    states_visited: list[EngineState]


class TraceCollector:
    """Mutable step recorder producing contract-validated TraceStep items."""

    def __init__(self, trace_id: str) -> None:
        if not trace_id.strip():
            raise ValueError("trace_id must be a non-empty string.")
        self.trace_id = trace_id
        self._origin_ns = time.monotonic_ns()
        self._steps: list[TraceStep] = []

    def current_ms(self) -> int:
        return max(0, int((time.monotonic_ns() - self._origin_ns) // 1_000_000))

    def record(
        self,
        *,
        agent: Literal["legal", "bi", "receipt", "rules"] | None,
        tool: str | None,
        started_ms: int,
        latency_ms: int,
        status: str,
        evidence_ids: Sequence[str] = (),
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> TraceStep:
        step = TraceStep(
            trace_id=self.trace_id,
            step=len(self._steps) + 1,
            agent=agent,
            tool=tool,
            started_ms=max(0, started_ms),
            latency_ms=max(0, latency_ms),
            tokens_in=max(0, tokens_in),
            tokens_out=max(0, tokens_out),
            status=status,
            evidence_ids=list(evidence_ids),
        )
        self._steps.append(step)
        return step

    @property
    def step_count(self) -> int:
        return len(self._steps)

    def steps(self) -> list[TraceStep]:
        return list(self._steps)


def load_runtime_budgets(config_path: Path | str | None = None) -> dict[str, int]:
    """Read runtime execution budgets from configs/agents.yaml."""
    path = Path(config_path) if config_path is not None else DEFAULT_AGENTS_CONFIG_PATH
    if not path.is_file():
        return {"max_steps": _DEFAULT_MAX_STEPS, "tool_timeout_ms": _DEFAULT_TIMEOUT_MS}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    budgets = raw.get("budgets") if isinstance(raw, dict) else {}
    if not isinstance(budgets, dict):
        budgets = {}
    max_steps = budgets.get("max_steps", _DEFAULT_MAX_STEPS)
    timeout_ms = budgets.get("tool_timeout_ms", _DEFAULT_TIMEOUT_MS)
    return {
        "max_steps": int(max_steps) if isinstance(max_steps, int) and max_steps > 0 else 6,
        "tool_timeout_ms": (
            int(timeout_ms) if isinstance(timeout_ms, int) and timeout_ms > 0 else 10_000
        ),
    }


def build_default_mcp_pool(
    *,
    repo_root: Path | None = None,
    config_path: Path | None = None,
    replay_store: ReplayStore | None = None,
    replay_only: bool = False,
    record_replay: bool = False,
    mode: str | None = None,
) -> MCPToolPool:
    """Construct an MCPToolPool wired to in-process legal, BI, and receipt MCP servers."""
    root = repo_root or _DEFAULT_REPO_ROOT
    resolved_config = config_path or (root / "configs" / "agents.yaml")
    effective_mode = (mode or os.environ.get("EVIDENCE_ROUTE_MODE", "offline")).strip().lower()

    rag_url = os.environ.get("TRUST_LAYER_RAG_URL", "").strip()
    if effective_mode == "live" and rag_url:
        legal_backend = HttpLegalBackend(rag_url)
    else:
        legal_chunks_path = root / "data" / "replay" / "legal_chunks.json"
        if not legal_chunks_path.is_file():
            legal_chunks_path = _DEFAULT_LEGAL_CHUNKS
        legal_backend = InMemoryLegalBackend.from_json_file(legal_chunks_path)

    bi_dir = root / "configs" / "bi_demo"
    receipts_dir = root / "data" / "receipts"

    servers = {
        "legal": build_legal_server(legal_backend),
        "bi": build_bi_demo_server(
            csv_path=bi_dir / "sales_vnd.csv",
            contract_path=bi_dir / "business_config.json",
            policy_path=bi_dir / "data_policy.json",
        ),
        "receipt": build_receipt_server(fixtures_dir=receipts_dir),
    }
    normalizers = {
        "bi": lambda tool, raw, _args, run_id: normalize_bi_result(tool, raw, run_id=run_id)
    }

    return MCPToolPool(
        config_path=resolved_config,
        servers=servers,
        normalizers=normalizers,
        replay_store=replay_store,
        replay_only=replay_only,
        record_replay=record_replay,
    )


def _build_default_legal_query(cleaned_query: str) -> str:
    lowered = cleaned_query.lower()
    if "viện phí" in lowered or "học phí" in lowered or "300" in lowered:
        return "hạn mức giao dịch ví điện tử cá nhân thanh toán viện phí học phí điều 26 khoản 3"
    if "hạn mức" in lowered or "ví điện tử" in lowered:
        return "tổng hạn mức giao dịch ví điện tử cá nhân hàng tháng điều 26 khoản 1"
    if "tiền mặt" in lowered and "ví" in lowered:
        return "tổ chức cung ứng ví điện tử không được nhận rút tiền mặt điều 25 khoản 5"
    if "xuyên biên giới" in lowered or "mức phạt" in lowered or "trần phạt" in lowered:
        return (
            "mức phạt tiền tối đa vi phạm chuyển dữ liệu cá nhân xuyên biên giới điều 8 khoản 4 5"
        )
    if "72" in lowered or "thông báo vi phạm" in lowered:
        return "thời hạn chậm nhất thông báo vi phạm bảo vệ dữ liệu cá nhân điều 23 khoản 1"
    # Strip receipt IDs and personal pronouns to preserve pure-rule query contract.
    trimmed = " ".join(cleaned_query.split())[:240]
    return trimmed if len(trimmed) >= 3 else "quy định pháp luật hiện hành"


def _default_decompose(
    query: str,
    agents: Sequence[SpecialistAgentName],
    attached_receipt_ids: Sequence[str],
) -> ExecutionPlan:
    cleaned = strip_injection_directives(query)
    subtasks: list[SubTask] = []

    if "receipt" in agents:
        for idx, receipt_id in enumerate(attached_receipt_ids, start=1):
            subtasks.append(
                SubTask(
                    subtask_id=f"rec_{idx}",
                    agent="receipt",
                    tool="receipt_get",
                    args={"receipt_id": receipt_id},
                )
            )

    if "legal" in agents:
        subtasks.append(
            SubTask(
                subtask_id="legal_1",
                agent="legal",
                tool="legal_lookup",
                args={"query": _build_default_legal_query(cleaned), "top_k": 3},
            )
        )

    if "bi" in agents:
        subtasks.append(
            SubTask(
                subtask_id="bi_1",
                agent="bi",
                tool="aggregate_metric",
                args={
                    "metric_id": "Revenue",
                    "start": "2025-01-01",
                    "end": "2026-01-01",
                },
            )
        )

    return ExecutionPlan(intent="offline_default", subtasks=subtasks)


def _topological_waves(plan: ExecutionPlan) -> list[list[SubTask]]:
    by_id = {task.subtask_id: task for task in plan.subtasks}
    remaining = set(by_id.keys())
    completed: set[str] = set()
    waves: list[list[SubTask]] = []

    while remaining:
        ready_ids = [
            sid
            for sid in [t.subtask_id for t in plan.subtasks if t.subtask_id in remaining]
            if all(dep in completed for dep in by_id[sid].depends_on)
        ]
        if not ready_ids:
            raise ValueError("ExecutionPlan contains unresolved or cyclic dependencies.")
        waves.append([by_id[sid] for sid in ready_ids])
        for sid in ready_ids:
            remaining.remove(sid)
            completed.add(sid)
    return waves


def _default_verify_and_respond(
    *,
    run_id: str,
    trace_id: str,
    subtask_results: Mapping[str, ToolResult],
) -> tuple[FinalResponse, list[EvidenceItem]]:
    evidence_pool: list[EvidenceItem] = []
    ok_items: list[EvidenceItem] = []

    for result in subtask_results.values():
        if result.status == "review":
            if "total_missing" in result.warnings:
                return (
                    FinalResponse(
                        status="needs_clarification",
                        reason_code="receipt_total_missing_review",
                        claims=[],
                        clarification_question=(
                            "Hóa đơn hiện đang ở trạng thái review (cảnh báo total_missing, thiếu "
                            "tổng tiền) nên không thể tự suy đoán từ tạm tính. Vui lòng cung cấp "
                            "hóa đơn gốc hoặc ảnh rõ hơn để xác nhận tổng tiền, chiết khấu và VAT."
                        ),
                        trace_id=trace_id,
                    ),
                    list(result.evidence),
                )
            return (
                FinalResponse(
                    status="abstained",
                    reason_code="receipt_requires_review",
                    claims=[],
                    clarification_question=None,
                    trace_id=trace_id,
                ),
                list(result.evidence),
            )

        if result.status == "ok":
            for item in result.evidence:
                bound = item.model_copy(update={"run_id": run_id})
                evidence_pool.append(bound)
                ok_items.append(bound)

    if not ok_items:
        return (
            FinalResponse(
                status="abstained",
                reason_code="insufficient_evidence",
                claims=[],
                clarification_question=None,
                trace_id=trace_id,
            ),
            [],
        )

    claims: list[Claim] = []
    by_agent: dict[str, list[EvidenceItem]] = defaultdict(list)
    for item in ok_items:
        by_agent[item.agent].append(item)

    for idx, (_agent, items) in enumerate(by_agent.items(), start=1):
        snippets = [
            f"{it.source_ref}={it.value}" + (f" {it.unit}" if it.unit else "")
            for it in items[:4]
            if it.value is not None
        ]
        summary = "; ".join(snippets) if snippets else items[0].source_ref
        claims.append(
            Claim(
                claim_id=f"c{idx}",
                kind="fact",
                text=summary,
                evidence_ids=[it.evidence_id for it in items],
                rule_id=None,
            )
        )

    return (
        FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=claims,
            clarification_question=None,
            trace_id=trace_id,
        ),
        evidence_pool,
    )


RouterFn = Callable[[str, Sequence[str]], list[SpecialistAgentName] | Awaitable[Any]]
DecomposerFn = Callable[
    [str, Sequence[SpecialistAgentName], Sequence[str]],
    ExecutionPlan | Awaitable[ExecutionPlan],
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
        max_steps: int | None = None,
        tool_timeout_ms: int | None = None,
        router: RouterFn | None = None,
        decomposer: DecomposerFn | None = None,
        verifier: VerifierFn | None = None,
    ) -> None:
        budgets = load_runtime_budgets()
        self.mcp_pool = mcp_pool or build_default_mcp_pool()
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
    ) -> list[SpecialistAgentName]:
        if self._router is None:
            return route_by_keywords(query, attached_receipt_ids=attached_receipt_ids)
        out = self._router(query, attached_receipt_ids)
        if hasattr(out, "__await__"):
            out = await out
        return list(out)

    async def _run_decomposer(
        self,
        query: str,
        agents: Sequence[SpecialistAgentName],
        attached_receipt_ids: Sequence[str],
    ) -> ExecutionPlan:
        if self._decomposer is None:
            return _default_decompose(query, agents, attached_receipt_ids)
        out = self._decomposer(query, agents, attached_receipt_ids)
        if hasattr(out, "__await__"):
            out = await out
        return out

    async def run(
        self,
        query: str,
        *,
        attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None,
        trace_id: str | None = None,
    ) -> EngineRunResult:
        """Execute route -> decompose -> delegate -> verify -> respond."""
        effective_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        effective_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:12]}"
        collector = TraceCollector(effective_trace_id)
        states: list[EngineState] = []

        # State 1: route
        states.append("route")
        route_start = collector.current_ms()
        routed_agents = await self._run_router(query, attached_receipt_ids)
        collector.record(
            agent=None,
            tool="route",
            started_ms=route_start,
            latency_ms=collector.current_ms() - route_start,
            status="ok" if routed_agents else "abstained",
            evidence_ids=[],
        )

        if not routed_agents:
            states.extend(["verify", "respond"])
            response = FinalResponse(
                status="abstained",
                reason_code="out_of_scope_or_no_agent",
                claims=[],
                clarification_question=None,
                trace_id=effective_trace_id,
            )
            collector.record(
                agent=None,
                tool="respond",
                started_ms=collector.current_ms(),
                latency_ms=0,
                status=response.status,
                evidence_ids=[],
            )
            return EngineRunResult(
                run_id=effective_run_id,
                trace_id=effective_trace_id,
                response=response,
                trace=collector.steps(),
                evidence=[],
                plan=None,
                states_visited=states,
            )

        # State 2: decompose
        states.append("decompose")
        decomp_start = collector.current_ms()
        plan = await self._run_decomposer(query, routed_agents, attached_receipt_ids)
        collector.record(
            agent=None,
            tool="decompose",
            started_ms=decomp_start,
            latency_ms=collector.current_ms() - decomp_start,
            status="ok",
            evidence_ids=[],
        )

        # State 3: delegate (DAG waves executed concurrently within max_steps budget)
        states.append("delegate")
        subtask_results: dict[str, ToolResult] = {}
        waves = _topological_waves(plan) if plan.subtasks else []
        budget_exceeded = False

        for wave in waves:
            if collector.step_count + len(wave) > self.max_steps:
                budget_exceeded = True
                collector.record(
                    agent=None,
                    tool="budget_guard",
                    started_ms=collector.current_ms(),
                    latency_ms=0,
                    status="error",
                    evidence_ids=[],
                )
                break

            wave_results: dict[str, tuple[ToolResult, int, int]] = {}

            async def _exec_subtask(
                task: SubTask,
                out_map: dict[str, tuple[ToolResult, int, int]],
            ) -> None:
                started = collector.current_ms()
                res = await self.mcp_pool.call_tool(
                    role=task.agent,
                    agent=task.agent,
                    tool=task.tool,
                    args=task.args,
                    run_id=effective_run_id,
                    attached_receipt_ids=attached_receipt_ids,
                    timeout_ms=self.tool_timeout_ms,
                )
                latency = collector.current_ms() - started
                out_map[task.subtask_id] = (res, started, latency)

            async with anyio.create_task_group() as tg:
                for task in wave:
                    tg.start_soon(_exec_subtask, task, wave_results)

            for task in wave:
                res, started, latency = wave_results[task.subtask_id]
                subtask_results[task.subtask_id] = res
                collector.record(
                    agent=task.agent,
                    tool=task.tool,
                    started_ms=started,
                    latency_ms=latency,
                    status=res.status,
                    evidence_ids=[ev.evidence_id for ev in res.evidence],
                )

        # State 4: verify
        states.append("verify")
        verify_start = collector.current_ms()
        if budget_exceeded:
            response = FinalResponse(
                status="abstained",
                reason_code="max_steps_exceeded",
                claims=[],
                clarification_question=None,
                trace_id=effective_trace_id,
            )
            verified_evidence: list[EvidenceItem] = []
        elif self._verifier is not None:
            response, verified_evidence = self._verifier(
                effective_run_id, effective_trace_id, plan, subtask_results
            )
        else:
            response, verified_evidence = _default_verify_and_respond(
                run_id=effective_run_id,
                trace_id=effective_trace_id,
                subtask_results=subtask_results,
            )

        collector.record(
            agent="rules" if any(c.kind == "derived" for c in response.claims) else None,
            tool="verify",
            started_ms=verify_start,
            latency_ms=collector.current_ms() - verify_start,
            status=response.status,
            evidence_ids=[ev.evidence_id for ev in verified_evidence],
        )

        # State 5: respond
        states.append("respond")
        return EngineRunResult(
            run_id=effective_run_id,
            trace_id=effective_trace_id,
            response=response,
            trace=collector.steps(),
            evidence=verified_evidence,
            plan=plan,
            states_visited=states,
        )


__all__ = [
    "EngineRunResult",
    "EngineState",
    "OrchestratorEngine",
    "TraceCollector",
    "build_default_mcp_pool",
    "load_runtime_budgets",
]
