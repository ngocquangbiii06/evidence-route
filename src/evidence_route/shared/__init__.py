"""Leaf shared utilities for EvidenceRoute (depends only on stdlib and contracts)."""

from __future__ import annotations

from evidence_route.shared.json_utils import (
    is_replay_miss_error,
    json_default,
    parse_llm_json_model,
    serialize_llm_raw_output,
)
from evidence_route.shared.stdio import configure_utf8_stdio
from evidence_route.shared.text_norm import (
    fold_ascii,
    fold_keep_d_bar,
    normalize_whitespace,
    strip_diacritics_preserve_case,
)
from evidence_route.shared.tool_registry import (
    AGENT_ALLOWED_TOOLS,
    ALLOWED_TOOLS,
    BI_ALLOWED_TOOLS,
    LIVE_OPT_IN_TOOLS,
    SPECIALIST_AGENTS,
    TOOL_TO_AGENT,
)

__all__ = [
    "AGENT_ALLOWED_TOOLS",
    "ALLOWED_TOOLS",
    "BI_ALLOWED_TOOLS",
    "LIVE_OPT_IN_TOOLS",
    "SPECIALIST_AGENTS",
    "TOOL_TO_AGENT",
    "configure_utf8_stdio",
    "fold_ascii",
    "fold_keep_d_bar",
    "is_replay_miss_error",
    "json_default",
    "normalize_whitespace",
    "parse_llm_json_model",
    "serialize_llm_raw_output",
    "strip_diacritics_preserve_case",
]
