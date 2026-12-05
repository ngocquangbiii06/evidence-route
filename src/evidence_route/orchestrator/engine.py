"""Orchestrator state machine, TraceCollector, rule/verifier wiring, and 3-server MCP pool."""

from __future__ import annotations

import inspect
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import anyio
import yaml

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    LLMClient,
    LLMUsage,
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
from evidence_route.orchestrator.decomposer import (
    Decomposer,
    DecompositionResult,
    ExtractedPremises,
    extract_premises,
)
from evidence_route.orchestrator.keyword_router import route_by_keywords
from evidence_route.orchestrator.llm import ReplayLLMClient
from evidence_route.orchestrator.llm_router import (
    LLMRouter,
    RouterResult,
    sanitize_untrusted_query,
)
from evidence_route.orchestrator.mcp_pool import DEFAULT_AGENTS_CONFIG_PATH, MCPToolPool
from evidence_route.orchestrator.replay import (
    DEFAULT_REPLAY_DIR,
    ReplayStore,
    rebind_tool_result_run_id,
)
from evidence_route.orchestrator.rules import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RULE_EWALLET_MONTHLY_LIMIT,
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RuleOutcome,
    build_grounded_response_claims,
    build_receipt_review_outcome,
    evaluate_dpl_cross_border_penalty_cap,
    evaluate_ewallet_monthly_limit,
    evaluate_receipt_to_segment_revenue_ratio,
)
from evidence_route.orchestrator.verifier import verify_and_finalize

EngineState = Literal["route", "decompose", "delegate", "verify", "respond"]
EngineVariant = Literal["M", "K"]

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LEGAL_CHUNKS = DEFAULT_REPLAY_DIR / "legal_chunks.json"
_DEFAULT_MAX_STEPS = 6
_DEFAULT_TIMEOUT_MS = 10_000

_EWALLET_LIMIT_CUE_RE = re.compile(
    r"(?:hạn\s+mức|vượt\s+trần|điều\s+26\b|100\s*triệu|300\s*triệu)",
    re.IGNORECASE,
)
_EWALLET_VERDICT_CUE_RE = re.compile(
    r"(?:vượt|vi\s+phạm|tuân\s+thủ|kết\s+luận|đánh\s+giá|xác\s+định|"
    r"hợp\s+lệ|được\s+phép|cho\s+phép|bị\s+giới\s+hạn|miễn\s+trừ|"
    r"áp\s+dụng\s+hạn\s+mức|đủ\s+điều\s+kiện|"
    r"có\s+(?:được|thể)\s+thanh\s+toán|thanh\s+toán\s+được\s+không|"
    r"\b(?:exceed|exceeds|within\s+limit|comply|compliance|violate|permitted|allowed)\b)",
    re.IGNORECASE,
)
_RATIO_CUE_RE = re.compile(
    r"(?:chiếm\s+bao\s+nhiêu\s*(?:%|phần\s+trăm)|tỷ\s+lệ(?:\s+phần\s+trăm)?|"
    r"so\s+với\s+(?:tổng\s+)?doanh\s+thu)",
    re.IGNORECASE,
)
_PENALTY_CUE_RE = re.compile(
    r"(?:mức\s+phạt|trần\s+phạt|xử\s+phạt\s+vi\s+phạm\s+hành\s+chính|"
    r"phạt\s+tiền\s+tối\s+đa|điều\s+8\s+khoản\s+[45])",
    re.IGNORECASE,
)
_RECEIPT_MENTION_RE = re.compile(
    r"(?:\br[0-9]{4}\b|hóa\s+đơn|hoá\s+đơn|biên\s+lai|\breceipt\b)",
    re.IGNORECASE,
)
_FULL_YEAR_START_RE = re.compile(r"^(\d{4})-01-01\Z")
_UNAUTHORIZED_WARNINGS: frozenset[str] = frozenset(
    {
        "UNAUTHORIZED_TOOL_CALL",
        "RECEIPT_NOT_ATTACHED_TO_REQUEST",
    }
)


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


def format_tool_trace_status(result: ToolResult) -> str:
    """Surface unauthorized/unattached policy errors explicitly in trace status."""
    if result.status == "error":
        for warning in result.warnings:
            if warning in _UNAUTHORIZED_WARNINGS:
                return f"error:{warning.lower()}"
    return result.status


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


def _requests_ewallet_limit_verdict(cleaned: str, premises: ExtractedPremises) -> bool:
    """Distinguish e-wallet compliance verdict requests from pure informational lookups."""
    if any(
        val is not None
        for val in (
            premises.payment_method_override,
            premises.is_merchant_exempt,
            premises.is_essential_service,
            premises.monthly_prior_spend_vnd,
        )
    ):
        return True
    if _EWALLET_VERDICT_CUE_RE.search(cleaned):
        return True
    return "?" in cleaned and bool(_RECEIPT_MENTION_RE.search(cleaned))


def _merge_legal_results(
    legal_results: Sequence[ToolResult],
    *,
    run_id: str,
) -> ToolResult | None:
    """Merge multiple legal_lookup ToolResults into one deduplicated ToolResult."""
    if not legal_results:
        return None

    merged_evidence: list[EvidenceItem] = []
    seen_eids: set[str] = set()
    merged_passages: list[Any] = []
    seen_passages: set[tuple[str, str]] = set()
    merged_warnings: list[str] = []

    has_ok = False
    for res in legal_results:
        for warn in res.warnings:
            if warn not in merged_warnings:
                merged_warnings.append(warn)
        if res.status != "ok":
            continue
        has_ok = True
        rebound = rebind_tool_result_run_id(res, run_id)
        for ev in rebound.evidence:
            if ev.evidence_id not in seen_eids:
                seen_eids.add(ev.evidence_id)
                merged_evidence.append(ev)
        passages = res.data.get("passages") if isinstance(res.data, dict) else None
        if isinstance(passages, list):
            for passage in passages:
                if isinstance(passage, dict):
                    key = (str(passage.get("ref", "")), str(passage.get("quote", "")))
                    if key not in seen_passages:
                        seen_passages.add(key)
                        merged_passages.append(passage)

    if has_ok and merged_evidence:
        return ToolResult(
            status="ok",
            evidence=merged_evidence,
            data={"corpus": "legal", "passages": merged_passages},
            warnings=merged_warnings,
        )
    return rebind_tool_result_run_id(legal_results[0], run_id)


def _extract_bi_scope_meta(
    tool: str,
    args: Mapping[str, Any],
    res: ToolResult,
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    resolved_tool = tool or (res.evidence[0].tool if res.evidence else "")
    data = res.data if isinstance(res.data, dict) else {}
    raw_scope = data.get("scope")
    scope: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
    raw_period = scope.get("period")
    period: dict[str, Any] = raw_period if isinstance(raw_period, dict) else {}

    start = period.get("start") or scope.get("start") or args.get("start")
    end = period.get("end") or scope.get("end") or args.get("end")
    raw_filters = scope.get("filters")
    filters = raw_filters if isinstance(raw_filters, dict) else args.get("filters")
    return (
        resolved_tool,
        start if isinstance(start, str) else None,
        end if isinstance(end, str) else None,
        dict(filters) if isinstance(filters, Mapping) else {},
    )


def _full_year_of_period(start: str | None, end: str | None) -> int | None:
    if not start or not end:
        return None
    match = _FULL_YEAR_START_RE.fullmatch(start.strip())
    if not match:
        return None
    year = int(match.group(1))
    if end.strip() == f"{year + 1:04d}-01-01":
        return year
    return None


def _enrich_bi_coverage(
    target: ToolResult,
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
) -> ToolResult:
    if isinstance(target.data, dict) and isinstance(target.data.get("coverage"), dict):
        return target
    for tool, _args, res in bi_invocations:
        resolved = tool or (res.evidence[0].tool if res.evidence else "")
        if resolved == "describe_dataset" and isinstance(res.data, dict):
            cov = res.data.get("coverage")
            if isinstance(cov, dict):
                return target.model_copy(update={"data": {**target.data, "coverage": cov}})
    return target


def _select_annual_bi_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    violation_year: int | None,
) -> ToolResult | None:
    if not bi_invocations:
        return None

    target_year = violation_year - 1 if violation_year is not None else None
    agg_entries: list[tuple[int | None, dict[str, Any], ToolResult]] = []
    for tool, args, res in bi_invocations:
        resolved_tool, start, end, filters = _extract_bi_scope_meta(tool, args, res)
        if resolved_tool == "aggregate_metric":
            agg_entries.append((_full_year_of_period(start, end), filters, res))

    if target_year is not None:
        for year, _filters, res in agg_entries:
            if year == target_year:
                return _enrich_bi_coverage(res, bi_invocations)

    full_year_entries = [
        (year, filters, res) for year, filters, res in agg_entries if year is not None
    ]
    if full_year_entries:
        for _year, filters, res in full_year_entries:
            if "Channel" not in filters:
                return _enrich_bi_coverage(res, bi_invocations)
        return _enrich_bi_coverage(full_year_entries[-1][2], bi_invocations)

    if agg_entries:
        return _enrich_bi_coverage(agg_entries[0][2], bi_invocations)

    return _enrich_bi_coverage(bi_invocations[0][2], bi_invocations)


def _select_segment_bi_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    annual_result: ToolResult | None = None,
) -> ToolResult | None:
    if not bi_invocations:
        return None

    agg_entries: list[tuple[int | None, dict[str, Any], ToolResult]] = []
    for tool, args, res in bi_invocations:
        resolved_tool, start, end, filters = _extract_bi_scope_meta(tool, args, res)
        if resolved_tool == "aggregate_metric":
            agg_entries.append((_full_year_of_period(start, end), filters, res))

    if not agg_entries:
        return None

    # Prefer sub-annual / filtered segment metrics over full-year company totals.
    for year, filters, res in agg_entries:
        if year is None and filters:
            return res
    for year, _filters, res in agg_entries:
        if year is None:
            return res
    for _year, filters, res in agg_entries:
        if filters and res is not annual_result:
            return res
    for _year, _filters, res in agg_entries:
        if res is not annual_result:
            return res
    return agg_entries[0][2]


def evaluate_rules_and_verify(
    *,
    run_id: str,
    trace_id: str,
    query: str,
    premises: ExtractedPremises,
    subtask_results: Mapping[str, ToolResult],
    plan: ExecutionPlan | None = None,
    tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], ToolResult]] | None = None,
) -> tuple[FinalResponse, list[EvidenceItem], list[RuleOutcome]]:
    """Run deterministic domain rules and verify_and_finalize over specialist ToolResults."""
    cleaned = sanitize_untrusted_query(query)
    invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]] = []

    if tool_invocations is not None:
        for agent, tool, args, res in tool_invocations:
            invocations.append((agent, tool, args, rebind_tool_result_run_id(res, run_id)))
    else:
        task_by_id = {t.subtask_id: t for t in plan.subtasks} if plan is not None else {}
        for sid, res in subtask_results.items():
            rebound = rebind_tool_result_run_id(res, run_id)
            task = task_by_id.get(sid)
            if task is not None:
                invocations.append((task.agent, task.tool, task.args, rebound))
            else:
                inferred_agent = rebound.evidence[0].agent if rebound.evidence else ""
                inferred_tool = rebound.evidence[0].tool if rebound.evidence else ""
                invocations.append((inferred_agent, inferred_tool, {}, rebound))

    all_tool_results = [res for _, _, _, res in invocations]
    receipt_results = [res for agent, _, _, res in invocations if agent == "receipt"]
    legal_results = [res for agent, _, _, res in invocations if agent == "legal"]
    bi_invocations = [(tool, args, res) for agent, tool, args, res in invocations if agent == "bi"]
    merged_legal = _merge_legal_results(legal_results, run_id=run_id)
    rule_id_hint = plan.rule_id if plan is not None else None

    def _collect_evidence_pool(outcomes: Sequence[RuleOutcome]) -> list[EvidenceItem]:
        pool: list[EvidenceItem] = []
        seen: set[str] = set()
        for res in all_tool_results:
            for ev in res.evidence:
                if ev.evidence_id not in seen:
                    seen.add(ev.evidence_id)
                    pool.append(ev)
        for outcome in outcomes:
            for ev in outcome.calc_evidence:
                if ev.evidence_id not in seen:
                    seen.add(ev.evidence_id)
                    pool.append(ev)
        return pool

    # 1. Receipt review gate: unverified receipts never yield authoritative totals or ratios.
    for rec_res in receipt_results:
        if rec_res.status != "review":
            continue
        review_rule_id: str | None = None
        if rule_id_hint in (RULE_EWALLET_MONTHLY_LIMIT, RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO):
            review_rule_id = rule_id_hint
        elif (
            merged_legal is not None
            and not premises.cash_prohibition_ask
            and _EWALLET_LIMIT_CUE_RE.search(cleaned)
            and _requests_ewallet_limit_verdict(cleaned, premises)
        ):
            review_rule_id = RULE_EWALLET_MONTHLY_LIMIT
        elif bi_invocations and _RATIO_CUE_RE.search(cleaned):
            review_rule_id = RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO

        review_outcome = build_receipt_review_outcome(rec_res, rule_id=review_rule_id)
        if review_outcome is not None:
            response, verified_ev = verify_and_finalize(
                run_id=run_id,
                trace_id=trace_id,
                claims=[],
                evidence_pool=_collect_evidence_pool([review_outcome]),
                tool_results=all_tool_results,
                proposed_status=(
                    "answered" if review_outcome.status == "ok" else review_outcome.status
                ),
                reason_code=review_outcome.reason_code,
                clarification_question=review_outcome.clarification_question,
            )
            return response, verified_ev, [review_outcome]

    # 2. Evaluate applicable deterministic domain rules.
    primary_receipt = receipt_results[0] if receipt_results else None
    wants_ewallet = bool(
        primary_receipt is not None
        and merged_legal is not None
        and not premises.cash_prohibition_ask
        and (
            rule_id_hint == RULE_EWALLET_MONTHLY_LIMIT
            or bool(_EWALLET_LIMIT_CUE_RE.search(cleaned))
        )
        and _requests_ewallet_limit_verdict(cleaned, premises)
    )
    wants_penalty = bool(
        bi_invocations
        and merged_legal is not None
        and (
            rule_id_hint == RULE_DPL_CROSS_BORDER_PENALTY_CAP
            or bool(_PENALTY_CUE_RE.search(cleaned))
            or premises.violation_year is not None
        )
    )
    wants_ratio = bool(
        primary_receipt is not None
        and bi_invocations
        and (
            rule_id_hint == RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
            or bool(_RATIO_CUE_RE.search(cleaned))
        )
    )

    annual_bi = (
        _select_annual_bi_result(bi_invocations, violation_year=premises.violation_year)
        if wants_penalty
        else None
    )
    segment_bi = (
        _select_segment_bi_result(bi_invocations, annual_result=annual_bi) if wants_ratio else None
    )

    rule_outcomes: list[RuleOutcome] = []
    if wants_ewallet and primary_receipt is not None:
        rule_outcomes.append(
            evaluate_ewallet_monthly_limit(
                run_id=run_id,
                receipt_result=primary_receipt,
                legal_result=merged_legal,
                premises=premises,
            )
        )
    if wants_ratio and primary_receipt is not None and segment_bi is not None:
        rule_outcomes.append(
            evaluate_receipt_to_segment_revenue_ratio(
                run_id=run_id,
                receipt_result=primary_receipt,
                bi_result=segment_bi,
            )
        )
    if wants_penalty and annual_bi is not None:
        rule_outcomes.append(
            evaluate_dpl_cross_border_penalty_cap(
                run_id=run_id,
                bi_result=annual_bi,
                legal_result=merged_legal,
                premises=premises,
            )
        )

    evidence_pool = _collect_evidence_pool(rule_outcomes)

    # 3. Propagate rule abstentions or clarification requests before generating answer claims.
    abstained_outcome = next((o for o in rule_outcomes if o.status == "abstained"), None)
    if abstained_outcome is not None:
        response, verified_ev = verify_and_finalize(
            run_id=run_id,
            trace_id=trace_id,
            claims=[],
            evidence_pool=evidence_pool,
            tool_results=all_tool_results,
            proposed_status="abstained",
            reason_code=abstained_outcome.reason_code,
        )
        return response, verified_ev, rule_outcomes

    clarify_outcomes = [o for o in rule_outcomes if o.status == "needs_clarification"]
    if clarify_outcomes:
        questions = [
            o.clarification_question.strip()
            for o in clarify_outcomes
            if o.clarification_question and o.clarification_question.strip()
        ]
        combined_question = " ".join(dict.fromkeys(questions)) if questions else None
        response, verified_ev = verify_and_finalize(
            run_id=run_id,
            trace_id=trace_id,
            claims=[],
            evidence_pool=evidence_pool,
            tool_results=all_tool_results,
            proposed_status="needs_clarification",
            reason_code=clarify_outcomes[0].reason_code,
            clarification_question=combined_question,
        )
        return response, verified_ev, rule_outcomes

    # 4. Require at least one verified ok specialist result before answering.
    ok_claim_results: list[ToolResult] = []
    for res in receipt_results:
        if res.status == "ok" and res.evidence:
            ok_claim_results.append(res)
    if merged_legal is not None and merged_legal.status == "ok" and merged_legal.evidence:
        ok_claim_results.append(merged_legal)
    for _tool, _args, res in bi_invocations:
        if res.status == "ok" and res.evidence:
            ok_claim_results.append(res)

    if not ok_claim_results:
        response, verified_ev = verify_and_finalize(
            run_id=run_id,
            trace_id=trace_id,
            claims=[],
            evidence_pool=evidence_pool,
            tool_results=all_tool_results,
            proposed_status="abstained",
            reason_code="insufficient_evidence",
        )
        return response, verified_ev, rule_outcomes

    claims = build_grounded_response_claims(
        run_id=run_id,
        tool_results=ok_claim_results,
        rule_outcomes=rule_outcomes,
        premises=premises,
    )
    if len(rule_outcomes) == 1:
        reason_code = rule_outcomes[0].reason_code
    elif len(rule_outcomes) > 1:
        reason_code = "verified_rules"
    else:
        reason_code = "verified_facts"

    response, verified_ev = verify_and_finalize(
        run_id=run_id,
        trace_id=trace_id,
        claims=claims,
        evidence_pool=evidence_pool,
        tool_results=all_tool_results,
        proposed_status="answered",
        reason_code=reason_code,
    )
    return response, verified_ev, rule_outcomes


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
    ) -> tuple[list[SpecialistAgentName], LLMUsage | None]:
        if self._router is None:
            if self.variant == "M":
                route_res = await LLMRouter(llm_client=self.llm_client).route(
                    query,
                    attached_receipt_ids=attached_receipt_ids,
                )
                return list(route_res.agents), route_res.usage
            return route_by_keywords(query, attached_receipt_ids=attached_receipt_ids), None

        raw_out = self._router(query, attached_receipt_ids)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, RouterResult):
            return list(out.agents), out.usage
        return list(out), None

    async def _run_decomposer(
        self,
        query: str,
        agents: Sequence[SpecialistAgentName],
        attached_receipt_ids: Sequence[str],
    ) -> tuple[ExecutionPlan, ExtractedPremises, LLMUsage | None]:
        if self._decomposer is None:
            decomp = await Decomposer(llm_client=self.llm_client).decompose(
                query,
                agents,
                attached_receipt_ids=attached_receipt_ids,
            )
            return decomp.plan, decomp.premises, decomp.usage

        raw_out = self._decomposer(query, agents, attached_receipt_ids)
        out: Any = await raw_out if inspect.isawaitable(raw_out) else raw_out
        if isinstance(out, DecompositionResult):
            return out.plan, out.premises, out.usage
        return out, extract_premises(query), None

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
        routed_agents, route_usage = await self._run_router(query, attached_receipt_ids)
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
                tool=None,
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
        plan, premises, decomp_usage = await self._run_decomposer(
            query,
            routed_agents,
            attached_receipt_ids,
        )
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

        # State 3: delegate (DAG waves executed concurrently within max_steps budget)
        states.append("delegate")
        subtask_results: dict[str, ToolResult] = {}
        tool_invocations: list[tuple[str, str, Mapping[str, Any], ToolResult]] = []
        waves = _topological_waves(plan) if plan.subtasks else []
        budget_exceeded = False
        tool_steps_used = 0

        for wave in waves:
            if self._explicit_max_steps:
                would_exceed = collector.step_count + len(wave) > self.max_steps
            else:
                would_exceed = tool_steps_used + len(wave) > self.max_steps

            if would_exceed:
                budget_exceeded = True
                collector.record(
                    agent=None,
                    tool=None,
                    started_ms=collector.current_ms(),
                    latency_ms=0,
                    status="budget_exceeded",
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
                tool_invocations.append((task.agent, task.tool, task.args, res))
                collector.record(
                    agent=task.agent,
                    tool=task.tool,
                    started_ms=started,
                    latency_ms=latency,
                    status=format_tool_trace_status(res),
                    evidence_ids=[ev.evidence_id for ev in res.evidence],
                )
            tool_steps_used += len(wave)

        # State 4: verify
        states.append("verify")
        verify_start = collector.current_ms()
        rule_outcomes: list[RuleOutcome] = []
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
                effective_run_id,
                effective_trace_id,
                plan,
                subtask_results,
            )
        else:
            response, verified_evidence, rule_outcomes = evaluate_rules_and_verify(
                run_id=effective_run_id,
                trace_id=effective_trace_id,
                query=query,
                premises=premises,
                subtask_results=subtask_results,
                plan=plan,
                tool_invocations=tool_invocations,
            )

        verify_latency = collector.current_ms() - verify_start
        for outcome in rule_outcomes:
            if outcome.rule_id is None:
                continue
            collector.record(
                agent="rules",
                tool=outcome.rule_id,
                started_ms=verify_start,
                latency_ms=verify_latency,
                status=outcome.status,
                evidence_ids=[ev.evidence_id for ev in outcome.calc_evidence],
            )

        collector.record(
            agent=None,
            tool=None,
            started_ms=verify_start,
            latency_ms=verify_latency,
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
    "EngineVariant",
    "OrchestratorEngine",
    "TraceCollector",
    "build_default_mcp_pool",
    "evaluate_rules_and_verify",
    "format_tool_trace_status",
    "load_runtime_budgets",
]
