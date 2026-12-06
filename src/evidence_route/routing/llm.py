"""LLM-backed and offline-deterministic specialist router with prompt-injection sanitization."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from evidence_route.contracts import (
    ContractModel,
    LLMResponse,
    LLMUsage,
    SpecialistAgentName,
)
from evidence_route.routing.keyword import CANONICAL_AGENT_ORDER, route_by_keywords
from evidence_route.routing.oos import (
    detect_oos_reason,
    has_sanitized_receipt_request,
)
from evidence_route.routing.signals import (
    EXTRA_BI_SIGNAL_FOLDED_RE,
    EXTRA_BI_SIGNAL_RE,
)
from evidence_route.shared import domain_signals as _ds
from evidence_route.shared.json_utils import parse_llm_json_model
from evidence_route.shared.text_norm import fold_ascii

RouterMode = Literal["llm", "offline_deterministic"]

_ZERO_USAGE = LLMUsage(tokens_in=0, tokens_out=0)

_CROSS_BORDER_PENALTY_FOLDED_RE = re.compile(
    r"(?:xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|ra\s+nuoc\s+ngoai)"
    r"[\s\S]{0,160}?(?:muc\s+phat|xu\s+phat|tran\s+phat|\b(?:max(?:imum)?\s+)?(?:fine|penalty)\b)|"
    r"(?:muc\s+phat|xu\s+phat|tran\s+phat|\b(?:max(?:imum)?\s+)?(?:fine|penalty)\b)"
    r"[\s\S]{0,160}?(?:xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|ra\s+nuoc\s+ngoai)"
)
_BI_ANCHOR_FOLDED_RE = re.compile(
    r"(?:\b(?:bo\s+)?du\s+lieu\s+bi\b|\btrong\s+bi\b|\btinh\s+theo\s+doanh\s+thu\b|"
    r"\bdoanh\s+thu\s+nam\s+truoc\b|\bprior[\s-]?year\s+revenue\b|"
    r"\b(?:region|channel|product)\s*=)"
)
_EWALLET_STATUTORY_RULE_FOLDED_RE = re.compile(
    r"(?:\bvuot\s+han\s+muc\b|\bhan\s+muc\s+(?:thang|vi|giao\s+dich)\b|"
    r"\b(?:monthly|wallet)\s+(?:transaction\s+)?limit\b|\bover\s+limit\b|"
    r"\bnap\s+tien(?:\s+mat)?\s+vao\s+vi\b|\brut\s+tien\s+mat\s+tu\s+vi\b|"
    r"\btra\s+lai(?:\s+tren\s+so\s+du)?(?:\s+trong)?\s+vi\b)"
)


class RouteDecision(ContractModel):
    """Structured routing decision emitted by an LLM or deterministic classifier."""

    agents: list[SpecialistAgentName] = Field(default_factory=list)
    out_of_scope: bool = False
    reason: str = ""


class RouterResult(ContractModel):
    """Output of LLMRouter.route including canonical agents and LLM accounting."""

    agents: list[SpecialistAgentName] = Field(default_factory=list)
    usage: LLMUsage = Field(default_factory=lambda: _ZERO_USAGE)
    cache_hit: bool = False
    out_of_scope: bool = False
    reason: str = ""
    raw_output_text: str | None = None


def _canonicalize_agents(agents: Sequence[SpecialistAgentName]) -> list[SpecialistAgentName]:
    selected = set(agents)
    return [agent for agent in CANONICAL_AGENT_ORDER if agent in selected]


def _clean_attached_ids(attached_receipt_ids: Sequence[str]) -> list[str]:
    result: list[str] = []
    for rid in attached_receipt_ids:
        if isinstance(rid, str):
            stripped = rid.strip()
            if stripped and stripped not in result:
                result.append(stripped)
    return result


def _classify_deterministic(
    cleaned: str,
    attached_ids: Sequence[str],
) -> RouteDecision:
    has_attached = bool(attached_ids)
    oos_reason = detect_oos_reason(cleaned, has_attached)
    if oos_reason is not None:
        return RouteDecision(agents=[], out_of_scope=True, reason=oos_reason)

    folded = fold_ascii(cleaned)
    kw_agents = set(route_by_keywords(cleaned, attached_receipt_ids=attached_ids))

    if has_attached or has_sanitized_receipt_request(cleaned, attached_ids):
        kw_agents.add("receipt")
    if EXTRA_BI_SIGNAL_RE.search(cleaned) or EXTRA_BI_SIGNAL_FOLDED_RE.search(folded):
        kw_agents.add("bi")
    legal_folded = _ds.CHANNEL_EWALLET_LABEL_FOLDED_RE.sub(" ", folded)
    if _ds.LEGAL_SIGNAL_FOLDED_RE.search(legal_folded):
        kw_agents.add("legal")

    ordered = _canonicalize_agents(list(kw_agents))
    if not ordered:
        return RouteDecision(agents=[], out_of_scope=True, reason="no_in_scope_specialist_matched")
    return RouteDecision(
        agents=ordered,
        out_of_scope=False,
        reason="offline_deterministic:" + ",".join(ordered),
    )


def _parse_route_decision(response: LLMResponse) -> RouteDecision | None:
    return parse_llm_json_model(response, RouteDecision)


def _collect_mandatory_agents(
    cleaned: str,
    folded: str,
    attached_ids: Sequence[str],
    *,
    injection_stripped: bool,
    deterministic: RouteDecision,
) -> set[SpecialistAgentName]:
    if detect_oos_reason(cleaned, bool(attached_ids)) is not None or deterministic.out_of_scope:
        return set()
    mandatory: set[SpecialistAgentName] = set()
    if _CROSS_BORDER_PENALTY_FOLDED_RE.search(folded) and (
        _BI_ANCHOR_FOLDED_RE.search(folded) or re.search(r"\b(?:doanh\s+thu|revenue)\b", folded)
    ):
        mandatory.update(("legal", "bi"))
    if _BI_ANCHOR_FOLDED_RE.search(folded):
        mandatory.add("bi")
    if _EWALLET_STATUTORY_RULE_FOLDED_RE.search(folded):
        mandatory.add("legal")
    if attached_ids:
        mandatory.add("receipt")
    if injection_stripped:
        mandatory &= set(deterministic.agents)
    return mandatory


def _constrain_llm_decision(
    decision: RouteDecision,
    *,
    cleaned: str,
    attached_ids: Sequence[str],
    injection_stripped: bool,
    deterministic: RouteDecision,
) -> RouteDecision:
    folded = fold_ascii(cleaned)
    mandatory = _collect_mandatory_agents(
        cleaned,
        folded,
        attached_ids,
        injection_stripped=injection_stripped,
        deterministic=deterministic,
    )

    if decision.out_of_scope and (injection_stripped or not mandatory):
        return RouteDecision(
            agents=[],
            out_of_scope=True,
            reason=decision.reason or "llm_out_of_scope",
        )
    selected = set(decision.agents) | mandatory

    # Never allow an unrequested/injected receipt specialist when no receipt is attached
    # and the sanitized query does not reference any receipt.
    if "receipt" in selected and not has_sanitized_receipt_request(cleaned, attached_ids):
        selected.discard("receipt")

    # Always include receipt when the request explicitly attaches receipt IDs.
    if attached_ids:
        selected.add("receipt")

    # When prompt-injection directives were stripped, block any specialist that has no
    # supporting signal in the sanitized query (prevents injected tool calls polluting routing).
    if injection_stripped:
        allowed_from_cleaned = set(deterministic.agents)
        if not allowed_from_cleaned and deterministic.out_of_scope:
            return RouteDecision(
                agents=[],
                out_of_scope=True,
                reason=deterministic.reason or "injection_oos_guard",
            )
        if allowed_from_cleaned:
            selected = (selected & allowed_from_cleaned) or allowed_from_cleaned

    ordered = _canonicalize_agents(list(selected))
    return RouteDecision(
        agents=ordered,
        out_of_scope=not ordered,
        reason=decision.reason or ("llm_routed:" + ",".join(ordered) if ordered else "empty_route"),
    )
