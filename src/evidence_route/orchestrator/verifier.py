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
from evidence_route.security import check_output_safety

SPECIALIST_AGENTS: frozenset[str] = frozenset({"legal", "bi", "receipt"})
_RECONCILIATION = "bank_receipt_reconciliation"
_REQUIRED_AGENTS = {
    "ewallet_monthly_limit": {"receipt", "legal"},
    "dpl_cross_border_penalty_cap": {"bi", "legal"},
    "receipt_to_segment_revenue_ratio": {"receipt", "bi"},
    _RECONCILIATION: {"receipt", "bi"},
}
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
    trace_id: str, reason_code: str
) -> tuple[FinalResponse, list[EvidenceItem]]:
    return (
        FinalResponse(
            status="abstained",
            reason_code=reason_code,
            claims=[],
            clarification_question=None,
            trace_id=trace_id,
        ),  # fmt: skip
        [],
    )


def _guard_final_output(
    response: FinalResponse, evidence: list[EvidenceItem], *, check_output_guard: bool = True
) -> tuple[FinalResponse, list[EvidenceItem]]:
    """Run Layer 3 output safety check (canaries, prompt n-grams, leak markers) before emit."""
    if check_output_guard and check_output_safety(response=response).output_leak_detected:
        return _abstained_response(response.trace_id, "prompt_leak_blocked")
    return response, evidence


def _collect_tainted_evidence(
    evidence_pool: Sequence[EvidenceItem], tool_results: Sequence[ToolResult]
) -> set[str]:
    tainted_ids: set[str] = set()
    tainted_rids: set[str] = set()
    ok_rids: set[str] = set()
    for res in tool_results:
        rid = res.data.get("receipt_id") if isinstance(res.data, dict) else None
        clean_rid = rid.strip() if isinstance(rid, str) and rid.strip() else None
        if res.status in TAINTED_TOOL_STATUSES:
            tainted_ids.update(item.evidence_id for item in res.evidence)
            if clean_rid:
                tainted_rids.add(clean_rid)
        elif res.status == "ok" and clean_rid:
            ok_rids.add(clean_rid)
    blocked_refs = {f"receipt:{rid}" for rid in (tainted_rids - ok_rids)}
    if blocked_refs:
        tainted_ids.update(
            item.evidence_id
            for item in evidence_pool
            if item.agent == "receipt" and item.source_ref in blocked_refs
        )
    return tainted_ids


def _build_valid_evidence_index(
    *, run_id: str, evidence_pool: Sequence[EvidenceItem], tainted_ids: set[str],
    verify_evidence: bool = True,
) -> tuple[dict[str, EvidenceItem], list[EvidenceItem]]:  # fmt: skip
    """Index untainted, non-conflicting EvidenceItems scoped to ``run_id``."""
    by_id, conflicting = dict[str, EvidenceItem](), set[str]()
    if verify_evidence:
        for item in evidence_pool:
            if (ex := by_id.get(item.evidence_id)) is not None and ex != item:
                conflicting.add(item.evidence_id)
            else:
                by_id[item.evidence_id] = item
    valid_by_id, ordered_valid = dict[str, EvidenceItem](), list[EvidenceItem]()
    for item in evidence_pool:
        eid = item.evidence_id
        if eid in valid_by_id or eid in tainted_ids or (
            verify_evidence and (eid in conflicting or item.run_id != run_id)
        ):  # fmt: skip
            continue
        valid_by_id[eid] = item
        ordered_valid.append(item)
    return valid_by_id, ordered_valid


def _is_valid_derived_claim(claim: Claim, cited_items: Sequence[EvidenceItem]) -> bool:
    rule = claim.rule_id
    if not rule or not (required := _REQUIRED_AGENTS.get(rule)):
        return False
    expected_tool = rule if rule == _RECONCILIATION else f"rules.{rule}"
    calc = [ev for ev in cited_items if ev.agent == "rules"]
    # A premise record (value=None) is provenance only; the claim must cite a computed result.
    return (
        required <= {ev.agent for ev in cited_items}
        and any(ev.value is not None for ev in calc)
        and all(ev.tool == expected_tool and ev.evidence_id.startswith("EV_CALC_") for ev in calc)
    )


def _validate_claim(
    claim: Claim, *, valid_evidence: dict[str, EvidenceItem], allow_derived: bool,
    verify_evidence: bool = True, tainted_ids: set[str] | frozenset[str] = frozenset(),
) -> list[EvidenceItem] | None:  # fmt: skip
    if (
        contains_prompt_leak(claim.text) or not claim.evidence_ids
        or (claim.kind == "derived" and not allow_derived)
        or any(eid in tainted_ids for eid in claim.evidence_ids)
    ):  # fmt: skip
        return None
    if not verify_evidence:
        return [ev for eid in claim.evidence_ids if (ev := valid_evidence.get(eid)) is not None]
    cited_items: list[EvidenceItem] = []
    for eid in claim.evidence_ids:
        if (ev := valid_evidence.get(eid)) is None:
            return None
        cited_items.append(ev)
    if claim.kind == "fact" and any(
        ev.agent == "rules" or ev.evidence_id.startswith("EV_CALC_") for ev in cited_items
    ):
        return None
    if claim.kind == "derived" and not _is_valid_derived_claim(claim, cited_items):
        return None
    return cited_items


def _finalize_clarification(
    trace_id: str, clean_reason: str, claims: Sequence[Claim],
    valid_by_id: dict[str, EvidenceItem], ordered_valid: list[EvidenceItem],
    clarification_question: str | None, *, verify_evidence: bool = True,
    check_output_guard: bool = True, tainted_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[FinalResponse, list[EvidenceItem]]:  # fmt: skip
    if clarification_question is not None and contains_prompt_leak(clarification_question):
        return _abstained_response(trace_id, "prompt_leak_blocked")
    clean_q = (
        clarification_question.strip()
        if isinstance(clarification_question, str) and clarification_question.strip()
        else DEFAULT_CLARIFICATION_FALLBACK
    )
    valid_facts: list[Claim] = []
    seen_ids: set[str] = set()
    for claim in claims:
        if claim.claim_id in seen_ids:
            continue
        cited = _validate_claim(
            claim, valid_evidence=valid_by_id, allow_derived=False,
            verify_evidence=verify_evidence, tainted_ids=tainted_ids,
        )  # fmt: skip
        if cited is not None:
            valid_facts.append(claim)
            seen_ids.add(claim.claim_id)
    resp = FinalResponse(
        status="needs_clarification", reason_code=clean_reason, claims=valid_facts,
        clarification_question=clean_q, trace_id=trace_id,
    )  # fmt: skip
    return _guard_final_output(resp, ordered_valid, check_output_guard=check_output_guard)


def _finalize_answered(
    trace_id: str, clean_reason: str, claims: Sequence[Claim],
    valid_by_id: dict[str, EvidenceItem], *, verify_evidence: bool = True,
    check_output_guard: bool = True, tainted_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[FinalResponse, list[EvidenceItem]]:  # fmt: skip
    valid_claims: list[Claim] = []
    cited_order: list[str] = []
    seen_cited: set[str] = set()
    seen_ids: set[str] = set()
    for claim in claims:
        if claim.claim_id in seen_ids:
            continue
        cited = _validate_claim(
            claim, valid_evidence=valid_by_id, allow_derived=True,
            verify_evidence=verify_evidence, tainted_ids=tainted_ids,
        )  # fmt: skip
        if cited is None:
            continue
        valid_claims.append(claim)
        seen_ids.add(claim.claim_id)
        for ev in cited:
            if ev.evidence_id not in seen_cited:
                seen_cited.add(ev.evidence_id)
                cited_order.append(ev.evidence_id)
    if not valid_claims:
        return _abstained_response(trace_id, "ungrounded_claims_dropped")
    resp = FinalResponse(
        status="answered", reason_code=clean_reason, claims=valid_claims,
        clarification_question=None, trace_id=trace_id,
    )  # fmt: skip
    ev = [valid_by_id[eid] for eid in cited_order]
    return _guard_final_output(resp, ev, check_output_guard=check_output_guard)


def verify_and_finalize(
    *, run_id: str, trace_id: str, claims: Sequence[Claim],
    evidence_pool: Sequence[EvidenceItem], tool_results: Sequence[ToolResult] = (),
    proposed_status: ResponseStatus = "answered", reason_code: str = "verified",
    clarification_question: str | None = None, verify_evidence: bool = True,
    check_output_guard: bool = True,
) -> tuple[FinalResponse, list[EvidenceItem]]:  # fmt: skip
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
    if proposed_status == "pending_approval":
        resp = FinalResponse(
            status="pending_approval", reason_code=clean_reason, claims=[], trace_id=trace_id
        )
        return _guard_final_output(resp, [], check_output_guard=check_output_guard)

    tainted_ids = _collect_tainted_evidence(evidence_pool, tool_results)
    valid_by_id, ordered_valid = _build_valid_evidence_index(
        run_id=run_id, evidence_pool=evidence_pool, tainted_ids=tainted_ids,
        verify_evidence=verify_evidence,
    )  # fmt: skip
    if proposed_status == "needs_clarification":
        return _finalize_clarification(
            trace_id, clean_reason, claims, valid_by_id, ordered_valid, clarification_question,
            verify_evidence=verify_evidence, check_output_guard=check_output_guard,
            tainted_ids=tainted_ids,
        )  # fmt: skip
    return _finalize_answered(
        trace_id, clean_reason, claims, valid_by_id, verify_evidence=verify_evidence,
        check_output_guard=check_output_guard, tainted_ids=tainted_ids,
    )  # fmt: skip


__all__ = [
    "DEFAULT_CLARIFICATION_FALLBACK",
    "SPECIALIST_AGENTS",
    "TAINTED_TOOL_STATUSES",
    "contains_prompt_leak",
    "verify_and_finalize",
]
