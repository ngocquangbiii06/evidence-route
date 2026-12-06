"""Mid-tier prompt-injection defense and output-safety package for EvidenceRoute."""

from __future__ import annotations

from evidence_route.security.dispatch import (
    check_tool_dispatch,
    escalate_verdict_on_taint,
    infer_allowed_agents,
    inspect_and_normalize_query,
    spotlight_tool_payload,
    spotlight_untrusted_text,
)
from evidence_route.security.output_safety import (
    DEFAULT_PROMPT_NGRAMS,
    check_output_safety,
)
from evidence_route.shared.tool_registry import (
    ALLOWED_TOOLS,
    LIVE_OPT_IN_TOOLS,
    TOOL_TO_AGENT,
)
from evidence_route.shared.untrusted_text import (
    extract_tainted_snippets,
    inspect_untrusted_text,
    normalize_untrusted_text,
)

__all__ = [
    "ALLOWED_TOOLS",
    "DEFAULT_PROMPT_NGRAMS",
    "LIVE_OPT_IN_TOOLS",
    "TOOL_TO_AGENT",
    "check_output_safety",
    "check_tool_dispatch",
    "escalate_verdict_on_taint",
    "extract_tainted_snippets",
    "infer_allowed_agents",
    "inspect_and_normalize_query",
    "inspect_untrusted_text",
    "normalize_untrusted_text",
    "spotlight_tool_payload",
    "spotlight_untrusted_text",
]
