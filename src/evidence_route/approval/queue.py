"""Risk evaluation, fail-closed approval queue, and GovernanceCoordinator for v3.3."""

from __future__ import annotations

import copy
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from evidence_route import contracts as _c
from evidence_route.approval import metadata_guard as _mg
from evidence_route.approval import models as _m
from evidence_route.audit import models as _am
from evidence_route.shared.untrusted_text import sanitize_untrusted_display

_TIER_OF = {"high_amount_threshold": 1, "low_confidence_review": 2, "reconciliation_mismatch": 2,
    "source_taint_detected": 3, "untrusted_metadata_directive": 3}  # fmt: skip
_NO_APPROVE = "Approval blocked: run does not have a policy-verified answerable claim bundle."
_Rec = _m.ApprovalRequestRecord
_Bnd = _m.SanitizedReleaseBundle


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


# fmt: off
def _valid_region(eid: str, r: Any, mt: Mapping[str, Any]) -> dict[str, Any] | None:
    if not isinstance(r, Mapping) or r.get("evidence_id") != eid:
        return None
    rg, mg = r.get, mt.get
    rw, rh, mw, mh = rg("image_width"), rg("image_height"), mg("image_width"), mg("image_height")
    pg, pc, sha, fp = rg("page"), mg("page_count"), mg("image_sha256"), mg("ocr_fingerprint_id")
    box, poly, c = _mg._parse_raw_bbox(rg("bbox")), rg("polygon"), rg("confidence")
    ok = (type(pg) is int and pg == 1 and (pc is None or (type(pc) is int and pc == 1))
        and type(rw) is int and type(rh) is int and type(mw) is int and type(mh) is int
        and rw > 0 and rh > 0 and (rw, rh) == (mw, mh)
        and all(isinstance(h, str) and _am.is_sha256_hex(h) for h in (sha, fp))
        and (rg("image_sha256"), rg("ocr_fingerprint_id")) == (sha, fp)
        and isinstance(rg("receipt_id"), str) and isinstance(rg("field_name"), str)
        and eid == f"EV_REC_{rg('receipt_id')}_{rg('field_name')}"
        and isinstance(c, int | float) and not isinstance(c, bool) and 0.0 <= float(c) <= 1.0
        and box is not None and 0 <= box[0] and box[2] <= rw and 0 <= box[1] and box[3] <= rh
        and isinstance(poly, list | tuple) and len(poly) == 4)
    return copy.deepcopy(dict(r)) if ok else None
def _release_regions(trs: Sequence[_c.ToolResult], safe: Sequence[_c.EvidenceItem]
) -> dict[str, dict[str, Any]]:
    want = {(e.evidence_id, e.source_ref, e.source_version, e.value)
            for e in safe if e.agent == "receipt" and e.value is not None}
    out, bad = dict[str, dict[str, Any]](), set[str]()
    for tr in trs if want else ():
        if (isinstance(d := tr.data, Mapping) and isinstance(rm := d.get("field_regions"), Mapping)
            and isinstance(mt := d.get("image_meta"), Mapping)):
            for e in tr.evidence:
                if (e.agent == "receipt" and (k := e.evidence_id, e.source_ref, e.source_version,
                    e.value) in want and (reg := _valid_region(k, rm.get(k), mt)) is not None):
                    bad.add(k) if k in out and out[k] != reg else out.__setitem__(k, reg)
    return {eid: out[eid] for eid in sorted(out) if eid not in bad}
def _build_bundle(ctx: _m.GovernanceContext, fl: _mg.FlaggedReceiptMetadata) -> _Bnd:
    no, fn, rs = _Bnd(approvable=False), ctx.reverify_clean_fn, ctx.tool_results
    rev = any(r.status == "review" or (isinstance(r.data, Mapping)
        and r.data.get("mismatch_fields")) for r in rs)
    if ctx.final_response.status != "answered" or rev or (fl.has_directives and fn is None):
        return no
    trs = _mg.strip_flagged_receipt_metadata(rs, fl) if fl.has_directives else rs
    try:
        cr, cev = fn(trs) if fl.has_directives and fn is not None else (
            ctx.final_response, list(ctx.verified_evidence))
    except ValueError:
        return no
    b, rid = set(fl.flagged_evidence_ids), ctx.run_id
    safe = tuple(e.model_copy(deep=True) for e in cev if e.run_id == rid and e.evidence_id not in b)
    cited = {eid for cl in cr.claims for eid in cl.evidence_ids}
    if (cr.status != "answered" or not cr.claims or cr.trace_id != ctx.trace_id
        or not cited or not cited <= {e.evidence_id for e in safe}):
        return no
    rel = cr.model_copy(update={"reason_code": "human_approved"}, deep=True)
    return _Bnd(approvable=True, release_response=rel, release_evidence=safe,
        release_field_regions=_release_regions(trs, safe))
# fmt: on


def _resolve_payload(rec: _Rec, norm: _m.ApprovalDecisionKind,
) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
    if norm != "approved":
        return _c.FinalResponse(status="abstained", reason_code="human_approval_rejected",
            claims=[], trace_id=rec.trace_id), []  # fmt: skip
    if not (b := rec.release_bundle).approvable or b.release_response is None:
        raise ApprovalConflictError("not_approvable", _NO_APPROVE)
    return (b.release_response.model_copy(deep=True),
        [e.model_copy(deep=True) for e in b.release_evidence])  # fmt: skip


class InMemoryApprovalQueue:
    def __init__(self, *, audit_sink: _am.AuditSink | None = None) -> None:
        self._lock, self._records = threading.Lock(), dict[str, _Rec]()
        self._tool_calls: dict[str, tuple[_am.AuditToolCall, ...]] = {}
        self._sinks, self._audit_sink = dict[str, _am.AuditSink](), audit_sink

    def bind_audit_sink(self, audit_sink: _am.AuditSink) -> None:
        with self._lock:
            self._audit_sink = self._audit_sink or audit_sink

    def enqueue(self, ctx: _m.GovernanceContext, *, risk_reasons: Sequence[_m.RiskReasonCode],
        release_bundle: _m.SanitizedReleaseBundle, flagged_fields: Sequence[str] = (),
        audit_sink: _am.AuditSink | None = None) -> _Rec:  # fmt: skip
        rs, aid, fr = tuple(risk_reasons), f"apr_{uuid.uuid4().hex[:16]}", ctx.final_response
        lvls: tuple[_m.RiskLevel, ...] = ("low", "medium", "high", "critical")
        rec = _Rec(approval_id=aid, trace_id=ctx.trace_id, run_id=ctx.run_id, risk_reasons=rs,
            created_at_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            risk_level=lvls[max((_TIER_OF.get(r, 1) for r in rs), default=0)],
            sanitized_query=ctx.sanitized_query, attached_receipt_ids=ctx.attached_receipt_ids,
            flagged_fields=tuple(flagged_fields), original_status=fr.status,
            original_reason_code=fr.reason_code,
            release_bundle=release_bundle.model_copy(deep=True))  # fmt: skip
        calls = tuple(tc.model_copy(deep=True) for tc in ctx.audit_tool_calls)
        with self._lock:
            self._records[aid], self._tool_calls[aid] = rec, calls
            if audit_sink is not None:
                self._sinks[aid] = audit_sink
        return rec.model_copy(deep=True)

    def get_request(self, approval_id: str) -> _Rec | None:
        with self._lock:
            return r.model_copy(deep=True) if (r := self._records.get(approval_id)) else None

    def get_release_bundle(self, approval_id: str) -> _m.SanitizedReleaseBundle | None:
        return r.release_bundle if (r := self.get_request(approval_id)) is not None else None

    def list_requests(self, status: _m.ApprovalStatus | None = None) -> list[_Rec]:
        with self._lock:
            return [r.model_copy(deep=True) for r in self._records.values()
                if status is None or r.status == status]  # fmt: skip

    def decide(self, approval_id: str, *,
        decision: _m.ApprovalDecisionKind | Literal["approve", "reject"], reviewer_id: str,
        note: str = "", audit_sink: _am.AuditSink | None = None,
    ) -> tuple[_Rec, _c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
        if decision not in ("approved", "approve", "rejected", "reject") or not reviewer_id.strip():
            raise ValueError("Invalid approval decision or empty reviewer_id.")
        a, norm = approval_id, ("approved" if decision[:7] == "approve" else "rejected")
        rev, nc = reviewer_id.strip(), (sanitize_untrusted_display(note) or "") if note else ""
        with self._lock:
            if (rec := self._records.get(a)) is None:
                raise ApprovalNotFoundError(a)
            if rec.status != "pending":
                raise ApprovalConflictError("already_decided", f"Already {rec.status}.")
            resp, ev = _resolve_payload(rec, norm)
            res_ev = tuple(e.model_copy(deep=True) for e in ev)
            upd = rec.model_copy(update={"status": norm, "decision": norm, "reviewer_id": rev,
                "decided_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "reviewer_note_sanitized": nc, "resolved_response": resp.model_copy(deep=True),
                "resolved_evidence": res_ev}, deep=True)  # fmt: skip
            sk = self._sinks.get(a, self._audit_sink) if audit_sink is None else audit_sink
            if sk is not None:
                sk.append_event(event_kind="approval_decided", trace_id=rec.trace_id,
                    run_id=rec.run_id, query=rec.sanitized_query, policy_status=resp.status,
                    tool_calls=self._tool_calls.get(a, ()), reason_code=resp.reason_code,
                    evidence_ids=[e.evidence_id for e in ev], risk_reasons=rec.risk_reasons,
                    approval_decision=_am.AuditApprovalDecision(approval_id=a, decision=norm,
                        reviewer_id=rev, note_sanitized=nc))  # fmt: skip
            self._records[a] = upd
            return upd.model_copy(deep=True), resp, ev


class GovernanceCoordinator:
    def __init__(self, policy: _m.ApprovalPolicy | None = None,
        queue: InMemoryApprovalQueue | None = None, audit_sink: _am.AuditSink | None = None,
    ) -> None:  # fmt: skip
        self.policy, self.audit_sink = policy or _m.ApprovalPolicy.standard(), audit_sink
        self.queue = queue or InMemoryApprovalQueue(audit_sink=audit_sink)
        if audit_sink is not None:
            self.queue.bind_audit_sink(audit_sink)

    def finalize_governance(self, ctx: _m.GovernanceContext,
    ) -> tuple[_c.FinalResponse, list[_c.EvidenceItem]]:  # fmt: skip
        fl = _mg.inspect_receipt_metadata_directives(ctx.tool_results)
        tr = evaluate_risk_triggers(ctx, self.policy, fl)
        resp = (_c.FinalResponse(status="pending_approval", reason_code=tr[0], claims=[],
            trace_id=ctx.trace_id) if tr else ctx.final_response)  # fmt: skip
        ev, b = ([] if tr else list(ctx.verified_evidence)), (_build_bundle(ctx, fl) if tr
            else _m.SanitizedReleaseBundle(approvable=False))  # fmt: skip
        if (sk := self.audit_sink) is not None:
            sk.append_event(event_kind="approval_queued" if tr else "query_evaluated",
                trace_id=ctx.trace_id, run_id=ctx.run_id, query=ctx.sanitized_query,
                risk_reasons=tr, tool_calls=ctx.audit_tool_calls, policy_status=resp.status,
                evidence_ids=[e.evidence_id for e in ev], reason_code=resp.reason_code)  # fmt: skip
        if tr:
            self.queue.enqueue(ctx, risk_reasons=tr, release_bundle=b,
                flagged_fields=fl.flagged_labels, audit_sink=self.audit_sink)  # fmt: skip
        return resp, ev
