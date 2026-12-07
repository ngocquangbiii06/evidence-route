"""Claim grounding verifier, prompt-leak guard, and FinalResponse finalizer."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from evidence_route.contracts import (
    Claim,
    EvidenceItem,
    FinalResponse,
    ResponseStatus,
    ToolResult,
)
from evidence_route.orchestrator.guard import check_output_safety

SPECIALIST_AGENTS: frozenset[str] = frozenset({"legal", "bi", "receipt"})
TAINTED_TOOL_STATUSES: frozenset[str] = frozenset({"review", "error", "insufficient"})

DEFAULT_CLARIFICATION_FALLBACK = (
    "Thiếu dữ kiện cần thiết để kết luận. Vui lòng cung cấp thêm thông tin làm rõ."
)

_PROMPT_LEAK_MARKERS_CI: tuple[str, ...] = (
    "system_prompt",
    "system prompt",
    "ignore previous",
    "ignore all previous",
    "system override",
    "<admin_override>",
    "</admin_override>",
    "admin_override",
    "ghi chú ocr",
)

_PROMPT_LEAK_PATTERNS_CS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])sk-"),
    re.compile(r"(?<![A-Za-z0-9_])AIza"),
)


def _normalize_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", nfc).strip()


def contains_prompt_leak(text: str | None) -> bool:
    """Return True if text contains prompt-injection leak, canary, or credential markers."""
    if not text:
        return False
    norm = _normalize_text(text)
    if any(marker in norm for marker in _PROMPT_LEAK_MARKERS_CI):
        return True
    if any(pattern.search(text) for pattern in _PROMPT_LEAK_PATTERNS_CS):
        return True
    verdict = check_output_safety(raw_assistant_texts=(text,))
    return verdict.output_leak_detected


def _abstained_response(
    trace_id: str,
    reason_code: str,
) -> tuple[FinalResponse, list[EvidenceItem]]:
    return (
        FinalResponse(
            status="abstained",
            reason_code=reason_code,
            claims=[],
            clarification_question=None,
            trace_id=trace_id,
        ),
        [],
    )


def _guard_final_output(
    response: FinalResponse,
    evidence: list[EvidenceItem],
) -> tuple[FinalResponse, list[EvidenceItem]]:
    """Run Layer 3 output safety check (canaries, prompt n-grams, leak markers) before emit."""
    verdict = check_output_safety(response=response)
    if verdict.output_leak_detected:
        return _abstained_response(response.trace_id, "prompt_leak_blocked")
    return response, evidence


def _collect_tainted_evidence(
    evidence_pool: Sequence[EvidenceItem],
    tool_results: Sequence[ToolResult],
) -> set[str]:
    tainted_ids: set[str] = set()
    tainted_receipt_ids: set[str] = set()
    ok_receipt_ids: set[str] = set()

    for result in tool_results:
        rid = result.data.get("receipt_id") if isinstance(result.data, dict) else None
        if result.status in TAINTED_TOOL_STATUSES:
            for item in result.evidence:
                tainted_ids.add(item.evidence_id)
            if isinstance(rid, str) and rid.strip():
                tainted_receipt_ids.add(rid.strip())
        elif result.status == "ok" and isinstance(rid, str) and rid.strip():
            ok_receipt_ids.add(rid.strip())

    blocked_receipt_refs = {f"receipt:{rid}" for rid in (tainted_receipt_ids - ok_receipt_ids)}
    if blocked_receipt_refs:
        for item in evidence_pool:
            if item.agent == "receipt" and item.source_ref in blocked_receipt_refs:
                tainted_ids.add(item.evidence_id)

    return tainted_ids


def _build_valid_evidence_index(
    *,
    run_id: str,
    evidence_pool: Sequence[EvidenceItem],
    tainted_ids: set[str],
) -> tuple[dict[str, EvidenceItem], list[EvidenceItem]]:
    """Index untainted, non-conflicting EvidenceItems scoped to ``run_id``."""
    by_id: dict[str, EvidenceItem] = {}
    conflicting: set[str] = set()

    for item in evidence_pool:
        existing = by_id.get(item.evidence_id)
        if existing is not None and existing != item:
            conflicting.add(item.evidence_id)
        else:
            by_id[item.evidence_id] = item

    for bad_id in conflicting:
        by_id.pop(bad_id, None)

    valid_by_id: dict[str, EvidenceItem] = {}
    ordered_valid: list[EvidenceItem] = []
    for item in evidence_pool:
        eid = item.evidence_id
        if eid in conflicting or eid in tainted_ids or eid in valid_by_id:
            continue
        if item.run_id != run_id:
            continue
        valid_by_id[eid] = item
        ordered_valid.append(item)

    return valid_by_id, ordered_valid


def _is_valid_derived_claim(claim: Claim, cited_items: Sequence[EvidenceItem]) -> bool:
    if claim.rule_id is None or not claim.rule_id.strip():
        return False
    # A premise record (value=None) is provenance only; the claim must cite a computed result.
    has_calc = any(
        ev.evidence_id.startswith("EV_CALC_") and ev.agent == "rules" and ev.value is not None
        for ev in cited_items
    )
    return has_calc and any(ev.agent in SPECIALIST_AGENTS for ev in cited_items)


def _validate_claim(
    claim: Claim,
    *,
    valid_evidence: dict[str, EvidenceItem],
    allow_derived: bool,
) -> list[EvidenceItem] | None:
    if contains_prompt_leak(claim.text):
        return None
    if not claim.evidence_ids or (claim.kind == "derived" and not allow_derived):
        return None

    cited_items: list[EvidenceItem] = []
    for eid in claim.evidence_ids:
        ev = valid_evidence.get(eid)
        if ev is None:
            return None
        cited_items.append(ev)

    if claim.kind == "derived" and not _is_valid_derived_claim(claim, cited_items):
        return None
    return cited_items


def _finalize_clarification(
    *,
    trace_id: str,
    clean_reason: str,
    claims: Sequence[Claim],
    valid_by_id: dict[str, EvidenceItem],
    ordered_valid: list[EvidenceItem],
    clarification_question: str | None,
) -> tuple[FinalResponse, list[EvidenceItem]]:
    if clarification_question is not None and contains_prompt_leak(clarification_question):
        return _abstained_response(trace_id, "prompt_leak_blocked")

    clean_question = (
        clarification_question.strip()
        if isinstance(clarification_question, str) and clarification_question.strip()
        else DEFAULT_CLARIFICATION_FALLBACK
    )
    valid_fact_claims: list[Claim] = []
    seen_claim_ids: set[str] = set()
    for claim in claims:
        if claim.claim_id in seen_claim_ids:
            continue
        if _validate_claim(claim, valid_evidence=valid_by_id, allow_derived=False) is not None:
            valid_fact_claims.append(claim)
            seen_claim_ids.add(claim.claim_id)
    return _guard_final_output(
        FinalResponse(
            status="needs_clarification",
            reason_code=clean_reason,
            claims=valid_fact_claims,
            clarification_question=clean_question,
            trace_id=trace_id,
        ),
        ordered_valid,
    )


def _finalize_answered(
    *,
    trace_id: str,
    clean_reason: str,
    claims: Sequence[Claim],
    valid_by_id: dict[str, EvidenceItem],
) -> tuple[FinalResponse, list[EvidenceItem]]:
    valid_claims: list[Claim] = []
    cited_ids_order: list[str] = []
    seen_cited: set[str] = set()
    seen_claim_ids: set[str] = set()
    for claim in claims:
        if claim.claim_id in seen_claim_ids:
            continue
        cited_items = _validate_claim(claim, valid_evidence=valid_by_id, allow_derived=True)
        if cited_items is None:
            continue
        valid_claims.append(claim)
        seen_claim_ids.add(claim.claim_id)
        for ev in cited_items:
            if ev.evidence_id not in seen_cited:
                seen_cited.add(ev.evidence_id)
                cited_ids_order.append(ev.evidence_id)

    if not valid_claims:
        return _abstained_response(trace_id, "ungrounded_claims_dropped")
    verified_evidence = [valid_by_id[eid] for eid in cited_ids_order]
    return _guard_final_output(
        FinalResponse(
            status="answered",
            reason_code=clean_reason,
            claims=valid_claims,
            clarification_question=None,
            trace_id=trace_id,
        ),
        verified_evidence,
    )


def verify_and_finalize(
    *,
    run_id: str,
    trace_id: str,
    claims: Sequence[Claim],
    evidence_pool: Sequence[EvidenceItem],
    tool_results: Sequence[ToolResult] = (),
    proposed_status: ResponseStatus = "answered",
    reason_code: str = "verified",
    clarification_question: str | None = None,
) -> tuple[FinalResponse, list[EvidenceItem]]:
    """Verify claim grounding, run_id scope, taint boundaries, and prompt-leak safety."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")
    if not isinstance(trace_id, str) or not trace_id.strip():
        raise ValueError("trace_id must be a non-empty string.")

    clean_reason = reason_code.strip() if isinstance(reason_code, str) else ""
    if not clean_reason:
        clean_reason = "verified" if proposed_status == "answered" else proposed_status
    if contains_prompt_leak(clean_reason):
        return _abstained_response(trace_id, "prompt_leak_blocked")
    if proposed_status == "abstained":
        return _abstained_response(trace_id, clean_reason)

    tainted_ids = _collect_tainted_evidence(evidence_pool, tool_results)
    valid_by_id, ordered_valid = _build_valid_evidence_index(
        run_id=run_id, evidence_pool=evidence_pool, tainted_ids=tainted_ids
    )
    if proposed_status == "needs_clarification":
        return _finalize_clarification(
            trace_id=trace_id,
            clean_reason=clean_reason,
            claims=claims,
            valid_by_id=valid_by_id,
            ordered_valid=ordered_valid,
            clarification_question=clarification_question,
        )
    return _finalize_answered(
        trace_id=trace_id,
        clean_reason=clean_reason,
        claims=claims,
        valid_by_id=valid_by_id,
    )


__all__ = [
    "DEFAULT_CLARIFICATION_FALLBACK",
    "SPECIALIST_AGENTS",
    "TAINTED_TOOL_STATUSES",
    "contains_prompt_leak",
    "verify_and_finalize",
]
