"""EvidenceRoute orchestrator core package (engine, single-agent runner, MCP pool, verifier)."""

from __future__ import annotations

from evidence_route.orchestrator.engine import EngineVariant, OrchestratorEngine
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.runtime import (
    EngineRunResult,
    EngineState,
    TraceCollector,
    build_default_mcp_pool,
)
from evidence_route.orchestrator.single_agent import SingleAgentRunner
from evidence_route.orchestrator.verifier import verify_and_finalize
from evidence_route.orchestrator.verify_pipeline import evaluate_rules_and_verify

__all__ = [
    "EngineRunResult",
    "EngineState",
    "EngineVariant",
    "MCPToolPool",
    "OrchestratorEngine",
    "SingleAgentRunner",
    "TraceCollector",
    "build_default_mcp_pool",
    "evaluate_rules_and_verify",
    "verify_and_finalize",
]
