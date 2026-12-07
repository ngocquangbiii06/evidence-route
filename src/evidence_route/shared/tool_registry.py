"""Canonical specialist agent and tool allowlist registry."""

from __future__ import annotations

from evidence_route.contracts import SpecialistAgentName

SPECIALIST_AGENTS: frozenset[str] = frozenset({"legal", "bi", "receipt"})

BI_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "describe_dataset",
        "aggregate_metric",
        "compare_periods",
        "breakdown_change",
    }
)

ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "legal_lookup",
        "describe_dataset",
        "aggregate_metric",
        "compare_periods",
        "breakdown_change",
        "receipt_get",
    }
)

LIVE_OPT_IN_TOOLS: frozenset[str] = frozenset({"receipt_extract_image"})

AGENT_ALLOWED_TOOLS: dict[str, frozenset[str]] = {
    "legal": frozenset({"legal_lookup"}),
    "bi": BI_ALLOWED_TOOLS,
    "receipt": frozenset({"receipt_get"}),
}

TOOL_TO_AGENT: dict[str, SpecialistAgentName] = {
    "legal_lookup": "legal",
    "describe_dataset": "bi",
    "aggregate_metric": "bi",
    "compare_periods": "bi",
    "breakdown_change": "bi",
    "receipt_get": "receipt",
    "receipt_extract_image": "receipt",
}
