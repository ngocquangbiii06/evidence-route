"""Shared orchestrator runtime plumbing for multi-agent and single-agent runners."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    FinalResponse,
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
from evidence_route.orchestrator.mcp_pool import DEFAULT_AGENTS_CONFIG_PATH, MCPToolPool
from evidence_route.orchestrator.replay import DEFAULT_REPLAY_DIR, ReplayStore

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


__all__ = [
    "EngineRunResult",
    "EngineState",
    "TraceCollector",
    "build_blocked_tool_result",
    "build_default_mcp_pool",
    "format_tool_trace_status",
    "load_runtime_budgets",
    "record_budget_exceeded",
    "resolve_run_and_trace_ids",
]
