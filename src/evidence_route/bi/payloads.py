"""Shared payload validation, evidence-ID, and numeric helpers for BI normalization."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from evidence_route.contracts import EvidenceItem, ToolResult

BI_ALLOWED_TOOLS: tuple[str, ...] = (
    "describe_dataset",
    "aggregate_metric",
    "compare_periods",
    "breakdown_change",
)
BI_SOURCE_VERSION = "e8044a8bcdcffd1d5d4fa8e0ab42400515727afc"

_INVALID_ID_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")
_SLUG_SEP_RE = re.compile(r"[^a-z0-9]+")


def sanitize_id_token(raw: str) -> str:
    """Replace characters disallowed in BI evidence IDs with underscores."""
    return _INVALID_ID_CHARS_RE.sub("_", raw)


def extract_source_version(raw_payload: dict[str, Any]) -> str:
    """Return the dataset hash from ``raw_payload`` or fall back to ``BI_SOURCE_VERSION``."""
    raw_hash = raw_payload.get("dataset_hash")
    if isinstance(raw_hash, str) and raw_hash.strip():
        return raw_hash.strip()
    return BI_SOURCE_VERSION


def extract_base_ev_suffix(raw_payload: dict[str, Any]) -> str:
    """Derive a stable, sanitized base evidence ID suffix from a BI tool payload."""
    raw_id = raw_payload.get("evidence_id")
    if isinstance(raw_id, str):
        candidate = raw_id.strip()
        if candidate.startswith("EV_BI_"):
            candidate = candidate[len("EV_BI_") :]
        elif candidate.startswith("EV_"):
            candidate = candidate[len("EV_") :]
        cleaned = sanitize_id_token(candidate)
        if len(cleaned) >= 4 and cleaned.strip("_-"):
            return cleaned[:64]
    canonical = json.dumps(raw_payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def make_bi_evidence_id(base_suffix: str, part: str = "") -> str:
    """Construct a valid ``EV_BI_*`` identifier within the 64-char suffix limit."""
    clean_part = sanitize_id_token(part) if part else ""
    max_base = 64 - len(clean_part)
    if max_base < 1:
        raise ValueError(f"Evidence ID suffix part {part!r} exceeds 64-character limit.")
    clean_base = sanitize_id_token(base_suffix)
    if not clean_base.strip("_-"):
        clean_base = BI_SOURCE_VERSION[:16]
    suffix = f"{clean_base[:max_base]}{clean_part}"
    if len(suffix) < 4:
        suffix = f"{suffix}_{BI_SOURCE_VERSION[:4]}"[:64]
    return f"EV_BI_{suffix}"


def slugify_group_label(label: Any) -> str:
    """Normalize a breakdown group label into an ASCII identifier slug."""
    if label is None:
        return "null"
    text = str(label).strip()
    if not text:
        return "empty"
    text = text.replace("đ", "d").replace("Đ", "D")
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_SEP_RE.sub("_", folded.lower()).strip("_")
    return slug or "group"


def make_group_evidence_id(
    base_suffix: str,
    idx: int,
    slug: str,
    metric_tag: str,
) -> str:
    """Construct a bounded ``EV_BI_*`` ID for one breakdown group metric."""
    max_metric_len = max(len(metric_tag), len("_contrib"))
    mid = f"_grp_{idx}_"
    clean_base = sanitize_id_token(base_suffix)
    if not clean_base.strip("_-"):
        clean_base = BI_SOURCE_VERSION[:16]
    max_base_len = min(24, max(4, 64 - len(mid) - max_metric_len - 4))
    base_part = clean_base[:max_base_len]
    slug_budget = max(1, 64 - len(base_part) - len(mid) - max_metric_len)
    slug_part = slug[:slug_budget].rstrip("_") or "g"
    suffix = f"{base_part}{mid}{slug_part}{metric_tag}"
    if len(suffix) > 64:
        digest = hashlib.sha256(suffix.encode("utf-8")).hexdigest()[:16]
        suffix = f"{clean_base[:16]}_g{digest}{metric_tag}"[:64]
    return f"EV_BI_{suffix}"


def to_decimal(raw: Any) -> Decimal | None:
    """Parse a finite numeric BI value into ``Decimal`` while rejecting booleans/floats."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("BI numeric value must not be a bool.")
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            raise ValueError("BI numeric value must be finite.")
        return raw
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, str):
        parsed = Decimal(raw.strip())
        if not parsed.is_finite():
            raise ValueError("BI numeric value must be finite.")
        return parsed
    raise ValueError(f"Unsupported BI numeric value type: {type(raw).__name__}.")


def normalize_warnings(raw_warnings: Any) -> list[str]:
    """Deduplicate and strip string warnings from a raw BI payload."""
    if not isinstance(raw_warnings, list):
        return []
    result: list[str] = []
    for item in raw_warnings:
        text = str(item).strip()
        if text and text not in result:
            result.append(text)
    return result


def canonical_scope_ref(scope: dict[str, Any]) -> str:
    """Serialize a BI scope dictionary deterministically for ``EvidenceItem.source_ref``."""
    return json.dumps(scope, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def extract_scope_and_data(
    raw_payload: dict[str, Any],
    tool_name: str,
) -> tuple[dict[str, Any], dict[str, Any]] | ToolResult:
    """Validate that ``scope`` and ``data`` are dicts, or return an error ``ToolResult``."""
    scope = raw_payload.get("scope")
    data = raw_payload.get("data")
    if not isinstance(scope, dict) or not isinstance(data, dict):
        return ToolResult(status="error", warnings=[f"INVALID_BI_PAYLOAD:{tool_name}"])
    return scope, data


def build_bi_evidence(
    *,
    evidence_id: str,
    run_id: str,
    tool: str,
    source_ref: str,
    source_version: str,
    value: Decimal | None,
    unit: str | None,
    quote: str,
) -> EvidenceItem:
    """Construct a BI-scoped ``EvidenceItem``."""
    return EvidenceItem(
        evidence_id=evidence_id,
        run_id=run_id,
        agent="bi",
        tool=tool,
        source_ref=source_ref,
        source_version=source_version,
        value=value,
        unit=unit,
        quote=quote,
    )


def append_coverage_unknown_if_unconfirmed(
    warnings: list[str],
    *period_metas: Any,
) -> None:
    """Append ``COVERAGE_UNKNOWN`` when any period metadata reports unconfirmed coverage."""
    has_unconfirmed = any(
        isinstance(meta, Mapping) and meta.get("coverage_confirmed") is False
        for meta in period_metas
    )
    if has_unconfirmed and "COVERAGE_UNKNOWN" not in warnings:
        warnings.append("COVERAGE_UNKNOWN")
