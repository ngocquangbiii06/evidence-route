"""Mid-tier specialist routing package for EvidenceRoute."""

from __future__ import annotations

from evidence_route.routing.keyword import (
    CANONICAL_AGENT_ORDER,
    route_by_keywords,
    strip_injection_directives,
)
from evidence_route.routing.llm import (
    LLMRouter,
    RouteDecision,
    RouterMode,
    RouterResult,
)
from evidence_route.routing.oos import (
    detect_oos_reason,
    sanitize_untrusted_query,
)
from evidence_route.routing.signals import (
    BI_KEYWORDS_FOLDED_RE,
    BI_KEYWORDS_RE,
    BI_PERIOD_COMPARE_RE,
    EXTRA_BI_SIGNAL_FOLDED_RE,
    EXTRA_BI_SIGNAL_RE,
    EXTRA_LEGAL_SIGNAL_RE,
    LEGAL_KEYWORDS_RE,
)

__all__ = [
    "BI_KEYWORDS_FOLDED_RE",
    "BI_KEYWORDS_RE",
    "BI_PERIOD_COMPARE_RE",
    "CANONICAL_AGENT_ORDER",
    "EXTRA_BI_SIGNAL_FOLDED_RE",
    "EXTRA_BI_SIGNAL_RE",
    "EXTRA_LEGAL_SIGNAL_RE",
    "LEGAL_KEYWORDS_RE",
    "LLMRouter",
    "RouteDecision",
    "RouterMode",
    "RouterResult",
    "detect_oos_reason",
    "route_by_keywords",
    "sanitize_untrusted_query",
    "strip_injection_directives",
]
