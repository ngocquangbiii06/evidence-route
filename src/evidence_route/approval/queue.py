"""Risk evaluation, fail-closed approval queue, and GovernanceCoordinator for v3.3."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Literal

from evidence_route import contracts as _c
from evidence_route.approval import metadata_guard as _mg
from evidence_route.approval import models as _m
from evidence_route.approval.models import ApprovalRequestRecord as _Rec
from evidence_route.audit import models as _am
from evidence_route.shared.untrusted_text import sanitize_untrusted_display

_TIER_OF = {"high_amount_threshold": 1, "low_confidence_review": 2, "reconciliation_mismatch": 2,
    "source_taint_detected": 3, "untrusted_metadata_directive": 3}  # fmt: skip
_NO_APPROVE = "Approval blocked: run does not have a policy-verified answerable claim bundle."


class ApprovalConflictError(ValueError):
    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        super().__init__(message or code)


class ApprovalNotFoundError(LookupError):
    """Raised when an approval_id does not exist in the queue."""


def _to_vnd(raw: object, unit: object, opt: bool) -> Decimal | None:
    u = unit.strip().upper() if isinstance(unit, str) else ""
    if (u != "VND" and (u or not opt)) or raw is None or isinstance(raw, bool | float):
        return None
    try:
        d = raw if isinstance(raw, Decimal) else Decimal(str(raw).strip())
        return d if d.is_finite() else None
    except InvalidOperation:
        return None


def _max_vnd(ctx: _m.GovernanceContext) -> Decimal | None:
    vs = [a for r in ctx.tool_results if isinstance(r.data, Mapping) and (
        a := _to_vnd(r.data.get("total"), r.data.get("currency"), True)) is not None]  # fmt: skip
    for e in (*ctx.verified_evidence, *(ev for r in ctx.tool_results for ev in r.evidence)):
        eid = e.evidence_id
        rec = eid[:7] == "EV_REC_" and len(eid) > 13 and eid[-6:] == "_total"
        if (rec or eid[:8] == "EV_CALC_") and (a := _to_vnd(e.value, e.unit, rec)) is not None:
            vs.append(a if rec else abs(a))
    return max(vs) if vs else None


def evaluate_risk_triggers(ctx: _m.GovernanceContext, policy: _m.ApprovalPolicy,
    flagged: _mg.FlaggedReceiptMetadata) -> tuple[_m.RiskReasonCode, ...]:  # fmt: skip
    fr, gv, p, trs = ctx.final_response, ctx.guard_verdict, policy, ctx.tool_results
    hard = _m.is_hard_abstain_reason(fr.reason_code) or gv.decision == "block"
    if not p.enabled or (fr.status == "abstained" and (hard or gv.output_leak_detected)):
        return ()
    ds = [r.data for r in trs if isinstance(r.data, Mapping)]
    taint = gv.attack_detected or any(d.get("untrusted_taint_detected") is True for d in ds)
    rev = any(r.status == "review" for r in trs) or any(d.get("mismatch_fields") for d in ds)
    amt = _max_vnd(ctx) if fr.status == "answered" else None
    checks: tuple[tuple[bool, _m.RiskReasonCode], ...] = (
        (p.flag_metadata_directives and flagged.has_directives, "untrusted_metadata_directive"),
        (p.flag_source_taint and taint, "source_taint_detected"),
        (p.flag_review_status and rev, "low_confidence_review"),
        (p.flag_reconciliation_mismatch and ctx.reconciliation_status == "amount_mismatch",
            "reconciliation_mismatch"),
        (amt is not None and amt >= p.amount_threshold_vnd, "high_amount_threshold"))  # fmt: skip
    return tuple(code for cond, code in checks if cond)


class InMemoryApprovalQueue:
    def __init__(self) -> None:
        self._lock, self._records = threading.Lock(), dict[str, _Rec]()
        self._tool_calls: dict[str, tuple[_am.AuditToolCall, ...]] = {}

    def enqueue(self, ctx: _m.GovernanceContext, *, risk_reasons: Sequence[_m.RiskReasonCode],
        release_bundle: _m.SanitizedReleaseBundle, flagged_fields: Sequence[str] = (),
    ) -> _Rec:  # fmt: skip
        rs, aid, fr = tuple(risk_reasons), f"apr_{uuid.uuid4().hex[:16]}", ctx.final_response
        lvls: tuple[_m.RiskLevel, ...] = ("low", "medium", "high", "critical")
        rec = _Rec(approval_id=aid, trace_id=ctx.trace_id, run_id=ctx.run_id,
            created_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            risk_level=lvls[max((_TIER_OF.get(r, 1) for r in rs), default=0)], risk_reasons=rs,
            sanitized_query=ctx.sanitized_query, attached_receipt_ids=ctx.attached_receipt_ids,
            flagged_fields=tuple(flagged_fields), original_status=fr.status,
            original_reason_code=fr.reason_code, release_bundle=release_bundle)  # fmt: skip
        with self._lock:
            self._records[aid], self._tool_calls[aid] = rec, ctx.audit_tool_calls
        return rec

    def get_request(self, approval_id: str) -> _Rec | None:
        with self._lock:
            return self._records.get(approval_id)

    def get_release_bundle(self, approval_id: str) -> _m.SanitizedReleaseBundle | None:
        return r.release_bundle if (r := self.get_request(approval_id)) is not None else None

    def list_requests(self, status: _m.ApprovalStatus | None = None) -> list[_Rec]:
        with self._lock:
            return [r for r in self._records.values() if status is None or r.status == status]

    def decide(self, approval_id: str, *,
        decision: _m.ApprovalDecisionKind | Literal["approve", "reject"], reviewer_id: str,
        note: str = "", audit_sink: _am.AuditSink | None = None,
    ) -> tuple[_Rec, _c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
        if decision not in ("approved", "approve", "rejected", "reject") or not reviewer_id.strip():
            raise ValueError("Invalid approval decision or empty reviewer_id.")
        norm: _m.ApprovalDecisionKind = "approved" if decision[:7] == "approve" else "rejected"
        rev, nc = reviewer_id.strip(), (sanitize_untrusted_display(note) or "") if note else ""
        with self._lock:
            if (rec := self._records.get(approval_id)) is None:
                raise ApprovalNotFoundError(approval_id)
            if rec.status != "pending":
                raise ApprovalConflictError("already_decided", f"Already {rec.status}.")
            b = rec.release_bundle
            if norm == "approved" and (not b.approvable or b.release_response is None):
                raise ApprovalConflictError("not_approvable", _NO_APPROVE)
            ev = list(b.release_evidence) if norm == "approved" else []
            resp = (b.release_response if norm == "approved" and b.release_response is not None
                else _c.FinalResponse(status="abstained", reason_code="human_approval_rejected",
                    claims=[], trace_id=rec.trace_id))  # fmt: skip
            upd = rec.model_copy(update={"status": norm, "decision": norm, "reviewer_id": rev,
                "decided_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "reviewer_note_sanitized": nc, "resolved_response": resp,
                "resolved_evidence": tuple(ev)})  # fmt: skip
            if audit_sink is not None:
                ad = _am.AuditApprovalDecision(
                    approval_id=approval_id, decision=norm, reviewer_id=rev, note_sanitized=nc
                )
                audit_sink.append_event(event_kind="approval_decided", trace_id=rec.trace_id,
                    run_id=rec.run_id, query=rec.sanitized_query, policy_status=resp.status,
                    tool_calls=self._tool_calls.get(approval_id, ()), reason_code=resp.reason_code,
                    evidence_ids=[e.evidence_id for e in ev], risk_reasons=rec.risk_reasons,
                    approval_decision=ad)  # fmt: skip
            self._records[approval_id] = upd
            return upd, resp, ev


class GovernanceCoordinator:
    def __init__(self, policy: _m.ApprovalPolicy | None = None,
        queue: InMemoryApprovalQueue | None = None, audit_sink: _am.AuditSink | None = None,
    ) -> None:  # fmt: skip
        self.policy = policy or _m.ApprovalPolicy.standard()
        self.queue, self.audit_sink = queue or InMemoryApprovalQueue(), audit_sink

    def finalize_governance(self, ctx: _m.GovernanceContext,
    ) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
        fl = _mg.inspect_receipt_metadata_directives(ctx.tool_results)
        tr = evaluate_risk_triggers(ctx, self.policy, fl)
        resp = (_c.FinalResponse(status="pending_approval", reason_code=tr[0], claims=[],
            trace_id=ctx.trace_id) if tr else ctx.final_response)  # fmt: skip
        ev, fn = ([] if tr else list(ctx.verified_evidence)), ctx.reverify_clean_fn
        b = _m.SanitizedReleaseBundle(approvable=False)
        if tr and (not fl.has_directives or fn is not None):
            cr, cev = (fn(_mg.strip_flagged_receipt_metadata(ctx.tool_results, fl))
                if fl.has_directives and fn is not None
                else (ctx.final_response, ctx.verified_evidence))  # fmt: skip
            if cr.status == "answered" and cr.claims:
                b = _m.SanitizedReleaseBundle(approvable=True, release_evidence=tuple(cev),
                    release_response=cr.model_copy(update={"reason_code": "human_approved"}),
                )  # fmt: skip
        if self.audit_sink is not None:
            self.audit_sink.append_event(event_kind="approval_queued" if tr else "query_evaluated",
                trace_id=ctx.trace_id, run_id=ctx.run_id, query=ctx.sanitized_query,
                tool_calls=ctx.audit_tool_calls, evidence_ids=[e.evidence_id for e in ev],
                policy_status=resp.status, reason_code=resp.reason_code,
                risk_reasons=tr)  # fmt: skip
        if tr:
            self.queue.enqueue(ctx, risk_reasons=tr, release_bundle=b,
                flagged_fields=fl.flagged_labels)  # fmt: skip
        return resp, ev
