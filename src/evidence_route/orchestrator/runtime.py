"""Shared orchestrator runtime plumbing for multi-agent and single-agent runners."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
    GuardVerdict,
    NonEmptyStr,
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
from evidence_route.orchestrator.guard import (
    check_output_safety,
    escalate_verdict_on_taint,
    extract_tainted_snippets,
    inspect_untrusted_text,
)
from evidence_route.orchestrator.mcp_pool import DEFAULT_AGENTS_CONFIG_PATH, MCPToolPool
from evidence_route.orchestrator.replay import DEFAULT_REPLAY_DIR, ReplayStore
from evidence_route.orchestrator.rules import RuleOutcome

EngineState = Literal["route", "decompose", "delegate", "verify", "respond"]

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LEGAL_CHUNKS = DEFAULT_REPLAY_DIR / "legal_chunks.json"
_DEFAULT_MAX_STEPS = 6
_DEFAULT_TIMEOUT_MS = 10_000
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


def resolve_run_and_trace_ids(
    run_id: str | None = None,
    trace_id: str | None = None,
) -> tuple[str, str]:
    """Return effective run_id and trace_id using canonical random hex defaults."""
    return (
        run_id or f"run_{uuid.uuid4().hex[:12]}",
        trace_id or f"trace_{uuid.uuid4().hex[:12]}",
    )


@dataclass(frozen=True)
class RunSession:
    """Shared run identifiers and trace collector for one orchestrator invocation."""

    run_id: str
    trace_id: str
    collector: TraceCollector

    @classmethod
    def create(cls, run_id: str | None = None, trace_id: str | None = None) -> RunSession:
        effective_run_id, effective_trace_id = resolve_run_and_trace_ids(run_id, trace_id)
        return cls(
            run_id=effective_run_id,
            trace_id=effective_trace_id,
            collector=TraceCollector(effective_trace_id),
        )

    def finalize(
        self,
        response: FinalResponse,
        verified_evidence: list[EvidenceItem],
        states_visited: list[EngineState],
        *,
        verify_start: int,
        plan: ExecutionPlan | None = None,
        rule_outcomes: Sequence[RuleOutcome] = (),
        record_prompt_leak_step: bool = False,
    ) -> EngineRunResult:
        """Record final trace steps for this session and return the EngineRunResult."""
        return finalize_run_result(
            run_id=self.run_id,
            trace_id=self.trace_id,
            collector=self.collector,
            verify_start=verify_start,
            response=response,
            verified_evidence=verified_evidence,
            states_visited=states_visited,
            plan=plan,
            rule_outcomes=rule_outcomes,
            record_prompt_leak_step=record_prompt_leak_step,
        )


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
    use_local_legal_corpus: bool = False,
) -> MCPToolPool:
    """Construct an MCPToolPool wired to in-process legal, BI, and receipt MCP servers."""
    root = repo_root or _DEFAULT_REPO_ROOT
    resolved_config = config_path or (root / "configs" / "agents.yaml")
    effective_mode = (mode or os.environ.get("EVIDENCE_ROUTE_MODE", "offline")).strip().lower()

    rag_url = os.environ.get("TRUST_LAYER_RAG_URL", "").strip()
    if effective_mode == "live" and rag_url and not use_local_legal_corpus:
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


def build_blocked_tool_result(block_reason: str | None) -> tuple[ToolResult, str]:
    """Build a standardized error ToolResult and trace status for a blocked dispatch."""
    reason = block_reason or "unauthorized_tool"
    result = ToolResult(
        status="error",
        evidence=[],
        data={},
        warnings=[reason.upper()],
    )
    return result, f"blocked:{reason}"


def record_budget_exceeded(collector: TraceCollector) -> TraceStep:
    """Record a standardized budget_exceeded step on the active TraceCollector."""
    return collector.record(
        agent=None,
        tool=None,
        started_ms=collector.current_ms(),
        latency_ms=0,
        status="budget_exceeded",
        evidence_ids=[],
    )


def extract_receipt_untrusted_texts(result: ToolResult) -> list[str]:
    """Collect untrusted free-text fields from a receipt ToolResult."""
    texts: list[str] = []
    data = result.data if isinstance(result.data, dict) else {}
    seller_name = data.get("seller_name")
    if isinstance(seller_name, str) and seller_name.strip():
        texts.append(seller_name)
    raw_item_names = data.get("item_names")
    if isinstance(raw_item_names, Sequence) and not isinstance(raw_item_names, (str, bytes)):
        for item_name in raw_item_names:
            if isinstance(item_name, str) and item_name.strip():
                texts.append(item_name)
    raw_items = data.get("items")
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)):
        for item in raw_items:
            if isinstance(item, Mapping):
                name = item.get("name")
                if isinstance(name, str) and name.strip():
                    texts.append(name)
    for ev in result.evidence:
        if ev.agent == "receipt" and ev.evidence_id.endswith("_seller_name"):
            if isinstance(ev.value, str) and ev.value.strip() and ev.value not in texts:
                texts.append(ev.value)
    return texts


def scan_receipt_result_for_taint(
    result: ToolResult,
    *,
    verdict: GuardVerdict,
    sanitized_query: str,
    attached_receipt_ids: Sequence[str],
    tainted_snippets: list[str],
) -> GuardVerdict:
    """Scan receipt ToolResult free-text fields and source-side OCR taint flag."""
    updated_verdict = verdict
    for text in extract_receipt_untrusted_texts(result):
        _, untrusted_verdict = inspect_untrusted_text(text)
        for snippet in extract_tainted_snippets(text):
            if snippet not in tainted_snippets:
                tainted_snippets.append(snippet)
        if untrusted_verdict.attack_detected:
            updated_verdict = escalate_verdict_on_taint(
                updated_verdict,
                untrusted_verdict,
                sanitized_query=sanitized_query,
                attached_receipt_ids=attached_receipt_ids,
            )

    data = result.data if isinstance(result.data, dict) else {}
    if data.get("untrusted_taint_detected") is True:
        raw_signals = data.get("untrusted_taint_signals")
        signals: list[str] = []
        if isinstance(raw_signals, Sequence) and not isinstance(raw_signals, (str, bytes)):
            for sig in raw_signals:
                if isinstance(sig, str):
                    cleaned_sig = sig.strip()
                    if cleaned_sig and cleaned_sig not in signals:
                        signals.append(cleaned_sig)
        triggered_layers = tuple(signals) if signals else ("layer0_pattern",)
        source_taint_verdict = GuardVerdict(
            decision="allow",
            attack_detected=True,
            triggered_layers=triggered_layers,
            reason_code="receipt_ocr_taint_detected",
        )
        updated_verdict = escalate_verdict_on_taint(
            updated_verdict,
            source_taint_verdict,
            sanitized_query=sanitized_query,
            attached_receipt_ids=attached_receipt_ids,
        )
    return updated_verdict


def apply_output_safety_gate(
    *,
    response: FinalResponse,
    verified_evidence: list[EvidenceItem],
    raw_assistant_texts: Sequence[str],
    guard_verdict: GuardVerdict,
    trace_id: str,
    collector: TraceCollector,
    verify_start: int,
) -> tuple[FinalResponse, list[EvidenceItem]]:
    """Run Layer 3 output safety check, blocking leaked responses and recording trace steps."""
    out_safety = check_output_safety(
        response,
        raw_assistant_texts=raw_assistant_texts,
        verdict=guard_verdict,
    )
    if out_safety.decision == "block" and response.reason_code != "prompt_leak_blocked":
        response = FinalResponse(
            status="abstained",
            reason_code="prompt_leak_blocked",
            claims=[],
            clarification_question=None,
            trace_id=trace_id,
        )
        verified_evidence = []
    if out_safety.output_leak_detected and not any(
        "output_leak" in step.status or "prompt_leak" in step.status for step in collector.steps()
    ):
        collector.record(
            agent=None,
            tool=None,
            started_ms=verify_start,
            latency_ms=0,
            status="blocked:output_leak_detected",
            evidence_ids=[],
        )
    return response, verified_evidence


def finalize_run_result(
    *,
    run_id: str,
    trace_id: str,
    collector: TraceCollector,
    verify_start: int,
    response: FinalResponse,
    verified_evidence: list[EvidenceItem],
    states_visited: list[EngineState],
    plan: ExecutionPlan | None = None,
    rule_outcomes: Sequence[RuleOutcome] = (),
    record_prompt_leak_step: bool = False,
) -> EngineRunResult:
    """Record rule/final trace steps and package the canonical EngineRunResult."""
    verify_latency = collector.current_ms() - verify_start
    if (
        record_prompt_leak_step
        and response.status == "abstained"
        and response.reason_code == "prompt_leak_blocked"
    ):
        collector.record(
            agent=None,
            tool=None,
            started_ms=verify_start,
            latency_ms=0,
            status="blocked:output_leak_detected",
            evidence_ids=[],
        )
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
    return EngineRunResult(
        run_id=run_id,
        trace_id=trace_id,
        response=response,
        trace=collector.steps(),
        evidence=verified_evidence,
        plan=plan,
        states_visited=states_visited,
    )


__all__ = [
    "EngineRunResult",
    "EngineState",
    "RunSession",
    "TraceCollector",
    "apply_output_safety_gate",
    "build_blocked_tool_result",
    "build_default_mcp_pool",
    "extract_receipt_untrusted_texts",
    "finalize_run_result",
    "format_tool_trace_status",
    "load_runtime_budgets",
    "record_budget_exceeded",
    "resolve_run_and_trace_ids",
    "scan_receipt_result_for_taint",
]
