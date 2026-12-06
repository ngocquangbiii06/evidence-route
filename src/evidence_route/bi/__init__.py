"""BI analytics domain package (normalization, demo server, and ratio denominator binding)."""

from __future__ import annotations

from evidence_route.bi.demo_server import (
    build_bi_demo_server,
    call_bi_tool,
    extract_mcp_payload,
)
from evidence_route.bi.normalize import normalize_bi_result
from evidence_route.bi.payloads import BI_ALLOWED_TOOLS, BI_SOURCE_VERSION

__all__ = [
    "BI_ALLOWED_TOOLS",
    "BI_SOURCE_VERSION",
    "build_bi_demo_server",
    "call_bi_tool",
    "extract_mcp_payload",
    "normalize_bi_result",
]
