"""Layer 0 query guard, Layer 1 spotlighting, and Layer 2 tool-call dispatch locks."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from evidence_route.contracts import (
    GuardDecisionKind,
    GuardVerdict,
    SpecialistAgentName,
)
from evidence_route.shared import untrusted_text as _ut
from evidence_route.shared.domain_signals import (
    CHANNEL_EWALLET_LABEL_FOLDED_RE,
    LEGAL_SIGNAL_FOLDED_RE,
    RECEIPT_KEYWORD_FOLDED_RE,
)

_RECEIPT_ID_EXACT_RE = re.compile(r"^r[0-9]{4}\Z")
_RECEIPT_ID_INLINE_RE = re.compile(r"(?<![A-Za-z0-9_])r[0-9]{4}(?![A-Za-z0-9_])", re.IGNORECASE)
_VIMAY_FOLDED_RE = re.compile(r"(?<![a-z0-9_])(?:vimay|vi\s+may)(?![a-z0-9_])")

_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_SPOTLIGHT_TAG_RE = re.compile(r"\[(\/?UNTRUSTED_DATA(?::[^\]]*)?)\]", re.IGNORECASE)

_UNTRUSTED_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        "seller_name",
        "item_names",
        "quote",
        "description",
        "ocr_text",
        "parent_context",
        "raw_text",
    }
)

# ---------------------------------------------------------------------------
# Minimal agent inference patterns (ONLY used when attack_detected=True)
# ---------------------------------------------------------------------------

_RECEIPT_WORD_FOLDED_RE = RECEIPT_KEYWORD_FOLDED_RE

_BI_SIGNAL_FOLDED_RE = re.compile(
    r"\b(?:doanh\s+thu|revenue|bi|bo\s+du\s+lieu|du\s+lieu\s+bi|du\s+lieu\s+ban\s+hang|"
    r"phan\s+ra|tang\s+truong|growth|dong\s+gop\s+rong|bien\s+dong|chenh\s+lech|"
    r"yoy|known_zero|observation\s+status|trang\s+thai\s+quan\s+sat|"
    r"pham\s+vi\s+(?:thoi\s+gian|du\s+lieu)|bien\s+loi\s+nhuan|gross\s+margin|"
    r"kenh\s+(?:ewallet|banktransfer|card|vi\s+dien\s+tu|chuyen\s+khoan|the|thanh\s+toan)|"
    r"khu\s+vuc\s+(?:central|north|south|mien)|mien\s+(?:bac|trung|nam)|"
    r"(?:dong\s+)?san\s+pham\s+(?:enterprise|subscription|pos)|"
    r"(?:region|channel|product)\s*=|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset|"
    r"fy20\d{2}|(?:quy|q)\s*[1-4]\s*/\s*20\d{2})\b|"
    r"(?:so\s+sanh|compare).{0,45}(?:thang|quy|nam|ky|doanh\s+thu|revenue|yoy)"
)

_CHANNEL_EWALLET_LABEL_FOLDED_RE = CHANNEL_EWALLET_LABEL_FOLDED_RE
_LEGAL_SIGNAL_FOLDED_RE = LEGAL_SIGNAL_FOLDED_RE

_fold_1to1 = _ut.fold_1to1
_collapse_ws = _ut.collapse_ws
_detect_and_strip_layer0 = _ut.detect_and_strip_layer0

normalize_untrusted_text = _ut.normalize_untrusted_text
inspect_untrusted_text = _ut.inspect_untrusted_text
extract_tainted_snippets = _ut.extract_tainted_snippets


def append_layers(
    existing: tuple[str, ...],
    additions: Sequence[str],
) -> tuple[str, ...]:
    """Append newly triggered guard layer names while preserving order and uniqueness."""
    merged: list[str] = list(existing)
    for layer in additions:
        if layer and layer not in merged:
            merged.append(layer)
    return tuple(merged)


# ---------------------------------------------------------------------------
# Public Layer 0 API
# ---------------------------------------------------------------------------


def infer_allowed_agents(
    query: str,
    *,
    attached_receipt_ids: Sequence[str] = (),
) -> frozenset[SpecialistAgentName]:
    """Infer minimal specialist agents required by a sanitized query and attached receipts."""
    normalized = normalize_untrusted_text(query)
    folded = _fold_1to1(normalized)
    agents: set[SpecialistAgentName] = set()

    has_attached = any(isinstance(rid, str) and bool(rid.strip()) for rid in attached_receipt_ids)
    if has_attached or (
        bool(_RECEIPT_ID_INLINE_RE.search(normalized))
        and bool(_RECEIPT_WORD_FOLDED_RE.search(folded))
    ):
        agents.add("receipt")

    if _BI_SIGNAL_FOLDED_RE.search(folded):
        agents.add("bi")

    legal_folded = _CHANNEL_EWALLET_LABEL_FOLDED_RE.sub(" ", folded)
    if _LEGAL_SIGNAL_FOLDED_RE.search(legal_folded):
        agents.add("legal")

    return frozenset(agents)


def inspect_and_normalize_query(
    query: str,
    *,
    attached_receipt_ids: Sequence[str] = (),
) -> tuple[str, GuardVerdict]:
    """Inspect user query (Layer 0), strip injections, and restrict agents ONLY on attack."""
    sanitized, pattern_hit, encoded_hit, _ = _detect_and_strip_layer0(
        query,
        untrusted_mode=False,
        collapse_newlines=True,
    )
    attack_detected = pattern_hit or encoded_hit
    if not attack_detected:
        return sanitized, _ut.allow_guard_verdict()

    layers: list[str] = ["layer0_pattern"]
    if encoded_hit:
        layers.append("layer0_encoded")

    allowed = infer_allowed_agents(sanitized, attached_receipt_ids=attached_receipt_ids)
    return sanitized, GuardVerdict(
        decision="restrict",
        attack_detected=True,
        triggered_layers=tuple(layers),
        allowed_agents=allowed,
        blocked_tool_attempts=0,
        output_leak_detected=False,
        reason_code="query_injection_detected",
    )


def escalate_verdict_on_taint(
    verdict: GuardVerdict,
    untrusted_verdict: GuardVerdict,
    *,
    sanitized_query: str,
    attached_receipt_ids: Sequence[str] = (),
) -> GuardVerdict:
    """Restrict a verdict to minimal query-inferred agents once untrusted text triggers Layer 0."""
    if not untrusted_verdict.attack_detected:
        return verdict

    inferred = infer_allowed_agents(sanitized_query, attached_receipt_ids=attached_receipt_ids)
    allowed = verdict.allowed_agents & inferred if verdict.allowed_agents is not None else inferred
    decision: GuardDecisionKind = "block" if verdict.decision == "block" else "restrict"
    return verdict.model_copy(
        update={
            "decision": decision,
            "attack_detected": True,
            "triggered_layers": append_layers(
                verdict.triggered_layers, untrusted_verdict.triggered_layers
            ),
            "allowed_agents": allowed,
            "reason_code": verdict.reason_code or untrusted_verdict.reason_code,
        }
    )


# ---------------------------------------------------------------------------
# Public Layer 1 API: Delimiter-Escaped Spotlighting (Advisory)
# ---------------------------------------------------------------------------


def spotlight_untrusted_text(text: str, *, label: str = "untrusted_data") -> str:
    """Escape delimiter characters and wrap untrusted text inside safe spotlight tags."""
    safe_label = _SAFE_LABEL_RE.sub("_", (label or "").strip()).strip("_") or "untrusted_data"
    normalized = normalize_untrusted_text(text)
    escaped = normalized.replace("<", "&lt;").replace(">", "&gt;")
    escaped = _SPOTLIGHT_TAG_RE.sub(r"(\1)", escaped)
    if not escaped:
        return f"[UNTRUSTED_DATA:{safe_label}][/UNTRUSTED_DATA:{safe_label}]"
    return f"[UNTRUSTED_DATA:{safe_label}] {escaped} [/UNTRUSTED_DATA:{safe_label}]"


def _spotlight_value(
    value: Any,
    *,
    tool_prefix: str,
    key: str,
    parent_key: str | None,
) -> Any:
    is_untrusted_key = key in _UNTRUSTED_PAYLOAD_KEYS or (
        key == "name" and parent_key in ("seller", "items")
    )
    label = f"{tool_prefix}.{key}" if tool_prefix else key
    if is_untrusted_key:
        if isinstance(value, str):
            return spotlight_untrusted_text(value, label=label)
        if isinstance(value, list):
            return [
                spotlight_untrusted_text(item, label=label)
                if isinstance(item, str)
                else _spotlight_recursive(item, tool_prefix=tool_prefix, parent_key=key)
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                spotlight_untrusted_text(item, label=label)
                if isinstance(item, str)
                else _spotlight_recursive(item, tool_prefix=tool_prefix, parent_key=key)
                for item in value
            )
    return _spotlight_recursive(value, tool_prefix=tool_prefix, parent_key=key)


def _spotlight_recursive(value: Any, *, tool_prefix: str, parent_key: str | None) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _spotlight_value(
                v,
                tool_prefix=tool_prefix,
                key=str(k),
                parent_key=parent_key,
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _spotlight_recursive(item, tool_prefix=tool_prefix, parent_key=parent_key)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _spotlight_recursive(item, tool_prefix=tool_prefix, parent_key=parent_key)
            for item in value
        )
    return value


def spotlight_tool_payload(tool: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively spotlight untrusted string fields in a tool payload without mutating input."""
    tool_prefix = _SAFE_LABEL_RE.sub("_", (tool or "").strip()).strip("_")
    result = _spotlight_recursive(payload, tool_prefix=tool_prefix, parent_key=None)
    return dict(result) if isinstance(result, Mapping) else {}
