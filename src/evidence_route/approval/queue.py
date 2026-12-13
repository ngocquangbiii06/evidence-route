"""Risk evaluation, fail-closed approval queue, and GovernanceCoordinator for v3.3."""

from __future__ import annotations

import threading
import uuid
from collections import deque
from collections.abc import Callable
from collections.abc import Mapping as _M
from collections.abc import Sequence as _S
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from evidence_route.approval import metadata_guard as _mg
from evidence_route.approval import models as _m
from evidence_route.audit import models as _am
from evidence_route.contracts import EvidenceItem, FinalResponse, ToolResult
from evidence_route.shared.json_utils import exact_decimal_context
from evidence_route.shared.untrusted_text import sanitize_untrusted_display

# fmt: off
_Pt = tuple[int, int]
_Mt = tuple[int, int, str, str]
_Rec = _m.ApprovalRequestRecord
_Bnd = _m.SanitizedReleaseBundle
_Ctx = _m.GovernanceContext
_TIER = {"high_amount_threshold": 1, "low_confidence_review": 2, "reconciliation_mismatch": 2,
    "source_taint_detected": 3, "untrusted_metadata_directive": 3}
_REG_KEYS = frozenset("receipt_id field_name evidence_id page bbox polygon confidence "
    "image_sha256 image_width image_height ocr_fingerprint_id".split())
_OCR_F = frozenset("total subtotal discount vat date payment_method seller_name tax_code".split())
class ApprovalConflictError(ValueError):
    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        super().__init__(message or code)
class ApprovalNotFoundError(LookupError): ...
def _cp(x: Any) -> Any:
    return x.model_copy(deep=True)
def _to_vnd(raw: object, unit: object, opt: bool) -> Decimal | None:
    u = unit.strip().upper() if isinstance(unit, str) else ""
    if (u != "VND" and (u or not opt)) or raw is None or isinstance(raw, bool | float):
        return None
    try:
        d = raw if isinstance(raw, Decimal) else Decimal(str(raw).strip())
        return d if d.is_finite() else None
    except InvalidOperation:
        return None
@exact_decimal_context(38)
def _max_vnd(ctx: _Ctx) -> Decimal | None:
    vs = [a for r in ctx.tool_results if isinstance(r.data, _M)
        and (a := _to_vnd(r.data.get("total"), r.data.get("currency"), True)) is not None]
    evidence = (*ctx.verified_evidence, *(ev for r in ctx.tool_results for ev in r.evidence))
    vs.extend(a if rec else a.copy_abs() for e in evidence
        if ((rec := (k := e.evidence_id)[:7] == "EV_REC_" and len(k) > 13
        and k[-6:] == "_total") or k[:8] == "EV_CALC_")
        and (a := _to_vnd(e.value, e.unit, rec)) is not None)
    return max(vs) if vs else None
def evaluate_risk_triggers(ctx: _Ctx, policy: _m.ApprovalPolicy,
    flagged: _mg.FlaggedReceiptMetadata) -> tuple[_m.RiskReasonCode, ...]:
    fr, gv, p, trs = ctx.final_response, ctx.guard_verdict, policy, ctx.tool_results
    if not p.enabled or (fr.status == "abstained" and (_m.is_hard_abstain_reason(fr.reason_code)
        or gv.decision == "block" or gv.output_leak_detected)):
        return ()
    ds, amt = [r.data for r in trs if isinstance(r.data, _M)], (
        _max_vnd(ctx) if fr.status == "answered" else None)
    tnt = gv.attack_detected or any(d.get("untrusted_taint_detected") is True for d in ds)
    rev = any(r.status == "review" for r in trs) or any(d.get("mismatch_fields") for d in ds)
    cs: tuple[tuple[bool, _m.RiskReasonCode], ...] = (
        (p.flag_metadata_directives and flagged.has_directives, "untrusted_metadata_directive"),
        (p.flag_source_taint and tnt, "source_taint_detected"),
        (p.flag_review_status and rev, "low_confidence_review"),
        (p.flag_reconciliation_mismatch and ctx.reconciliation_status == "amount_mismatch",
            "reconciliation_mismatch"),
        (amt is not None and amt >= p.amount_threshold_vnd, "high_amount_threshold"))
    return tuple(code for cond, code in cs if cond)
def _seg_hit(a: _Pt, b: _Pt, c: _Pt, d: _Pt) -> bool:
    ks = [((w[0] - u[0]) * (p[1] - u[1]) - (w[1] - u[1]) * (p[0] - u[0]), u, w, p)
        for u, w, p in ((a, b, c), (a, b, d), (c, d, a), (c, d, b))]
    return (ks[0][0] * ks[1][0] < 0 and ks[2][0] * ks[3][0] < 0) or any(v == 0
        and min(u[0], w[0]) <= p[0] <= max(u[0], w[0])
        and min(u[1], w[1]) <= p[1] <= max(u[1], w[1]) for v, u, w, p in ks)
def _parse_quad(raw: Any, box: tuple[int, int, int, int]) -> list[list[int]] | None:
    if not (isinstance(raw, list | tuple) and len(raw) == 4 and all(isinstance(p, list | tuple)
        and len(p) == 2 and type(p[0]) is int and type(p[1]) is int for p in raw)):
        return None
    ps: list[_Pt] = [(p[0], p[1]) for p in raw]
    xs, ys = zip(*ps, strict=True)
    a2 = sum(ps[i][0] * ps[(i + 1) % 4][1] - ps[(i + 1) % 4][0] * ps[i][1] for i in range(4))
    return [[*p] for p in ps] if (len(set(ps)) == 4 and (min(xs), min(ys), max(xs), max(ys)) == box
        and a2 > 0 and not _seg_hit(*ps) and not _seg_hit(ps[1], ps[2], ps[3], ps[0])) else None
def _valid_meta(mt: Any) -> _Mt | None:
    g = (mt if isinstance(mt, _M) else {}).get
    w, h, p, s, f = (g("image_width"), g("image_height"), g("page_count"),
        g("image_sha256"), g("ocr_fingerprint_id"))
    return (w, h, s, f) if (type(w) is int and type(h) is int and 16 <= w <= 4096
        and 16 <= h <= 4096 and (p is None or (p, type(p)) == (1, int)) and isinstance(s, str)
        and isinstance(f, str) and _am.is_sha256_hex(s) and _am.is_sha256_hex(f)) else None
def _valid_region(eid: str, r: Any, mt: _Mt, sr: str, sv: str) -> dict[str, Any] | None:
    if not isinstance(r, _M) or set(r.keys()) != _REG_KEYS or r["evidence_id"] != eid:
        return None
    rid, fn, pg, c, w, h = (r["receipt_id"], r["field_name"], r["page"], r["confidence"],
        r["image_width"], r["image_height"])
    box, (vh, sep, vt), fp12 = _mg._parse_raw_bbox(r["bbox"]), sv.partition(":ocr-"), mt[3][:12]
    ok = (box is not None and 0 <= box[0] and box[2] <= mt[0] and 0 <= box[1] and box[3] <= mt[1]
        and (type(w), type(h), type(pg), pg) == (int, int, int, 1) and (w, h, r["image_sha256"],
        r["ocr_fingerprint_id"]) == mt and isinstance(rid, str) and len(rid) == 5 and rid[0] == "r"
        and rid.isascii() and rid[1:].isdigit() and isinstance(fn, str) and fn in _OCR_F
        and eid == f"EV_REC_{rid}_{fn}" and sr == f"receipt:{rid}" and bool(vh)
        and vh == "".join(vh.split()) and sep == ":ocr-" and (vt == fp12 or (vt[:13] == f"{fp12}:"
        and len(vt) > 13)) and type(c) in (int, float) and 0 <= c <= 1)
    return ({**r, "page": 1, "bbox": [*box], "polygon": poly, "confidence": float(c)}
        if ok and box and (poly := _parse_quad(r["polygon"], box)) else None)
def _release_regions(trs: _S[ToolResult], safe: _S[EvidenceItem], rid: str) -> dict[str, Any]:
    want = {(e.evidence_id, e.run_id, e.source_ref, e.source_version, e.value)
        for e in safe if e.agent == "receipt" and e.run_id == rid and e.value is not None}
    out, bad = dict[str, dict[str, Any]](), set[str]()
    for tr in trs if want else ():
        if not (tr.evidence and all(ev.run_id == rid for ev in tr.evidence) and isinstance(
            tr.data, _M) and isinstance(rm := tr.data.get("field_regions"), _M)
            and (mt := _valid_meta(tr.data.get("image_meta")))):
            continue
        for e in tr.evidence:
            if (e.agent == "receipt" and (k := e.evidence_id, e.run_id, e.source_ref,
                e.source_version, e.value) in want and (reg := _valid_region(
                k, rm.get(k), mt, e.source_ref, e.source_version))):
                bad.add(k) if k in out and out[k] != reg else out.__setitem__(k, reg)
    return {eid: out[eid] for eid in sorted(out) if eid not in bad}
def _build_bundle(ctx: _Ctx, fl: _mg.FlaggedReceiptMetadata) -> _Bnd:
    fn, rs, fr = ctx.reverify_clean_fn, ctx.tool_results, ctx.final_response
    if (fr.status != "answered" or (fl.has_directives and fn is None) or any(r.status == "review"
        or (isinstance(r.data, _M) and r.data.get("mismatch_fields")) for r in rs)):
        return _Bnd(approvable=False)
    trs = _mg.strip_flagged_receipt_metadata(rs, fl) if fl.has_directives else rs
    try:
        cr, cev = fn(trs) if fl.has_directives and fn else (fr, list(ctx.verified_evidence))
    except ValueError:
        return _Bnd(approvable=False)
    b, rid = set(fl.flagged_evidence_ids), ctx.run_id
    safe = tuple(_cp(e) for e in cev if e.run_id == rid and e.evidence_id not in b)
    cited = {eid for cl in cr.claims for eid in cl.evidence_ids}
    return (_Bnd(approvable=True, release_response=cr.model_copy(update={"reason_code":
        "human_approved"}, deep=True), release_evidence=safe, release_field_regions=
        _release_regions(trs, safe, rid)) if cr.status == "answered" and cr.claims and cr.trace_id
        == ctx.trace_id and cited and cited <= {e.evidence_id for e in safe}
        else _Bnd(approvable=False))
def _emit(sk: _am.AuditSink | None, kind: _am.AuditEventKind, src: _Rec | _Ctx, calls: _S[Any],
    resp: FinalResponse, ev: _S[EvidenceItem], rr: _S[Any], dec: Any = None) -> None:
    if sk is not None:
        sk.append_event(event_kind=kind, trace_id=src.trace_id, run_id=src.run_id, tool_calls=calls,
            query=src.sanitized_query, policy_status=resp.status, reason_code=resp.reason_code,
            risk_reasons=rr, evidence_ids=[e.evidence_id for e in ev], approval_decision=dec)
class InMemoryApprovalQueue:
    def __init__(self, *, audit_sink: _am.AuditSink | None = None) -> None:
        self._lock, self._records = threading.Lock(), dict[str, _Rec]()
        self._decided: deque[str] = deque(maxlen=2048)
        self._tool_calls: dict[str, tuple[_am.AuditToolCall, ...]] = {}
        self._sinks, self._audit_sink = dict[str, _am.AuditSink](), audit_sink
    def bind_audit_sink(self, audit_sink: _am.AuditSink) -> None:
        with self._lock:
            self._audit_sink = self._audit_sink or audit_sink
    def enqueue(self, ctx: _Ctx, *, risk_reasons: _S[_m.RiskReasonCode], release_bundle: _Bnd,
        flagged_fields: _S[str] = (), audit_sink: _am.AuditSink | None = None,
        variant: str = "M", states_visited: tuple[str, ...] = ("respond",)) -> _Rec:
        rs, aid, fr = tuple(risk_reasons), f"apr_{uuid.uuid4().hex[:16]}", ctx.final_response
        rec = _Rec(approval_id=aid, trace_id=ctx.trace_id, run_id=ctx.run_id, risk_reasons=rs,
            variant=variant, states_visited=states_visited,
            created_at_utc=datetime.now(UTC).isoformat()[:-6] + "Z", original_status=fr.status,
            risk_level=("low", "medium", "high", "critical")[max((_TIER.get(r, 1) for r in rs),
                default=0)], sanitized_query=ctx.sanitized_query,
            attached_receipt_ids=ctx.attached_receipt_ids, flagged_fields=tuple(flagged_fields),
            original_reason_code=fr.reason_code, release_bundle=_cp(release_bundle))
        with self._lock:
            self._records[aid], self._tool_calls[aid] = rec, tuple(map(_cp, ctx.audit_tool_calls))
            if audit_sink is not None:
                self._sinks[aid] = audit_sink
        return _cp(rec)
    def get_request(self, approval_id: str) -> _Rec | None:
        with self._lock:
            return _cp(r) if (r := self._records.get(approval_id)) else None
    def get_release_bundle(self, approval_id: str) -> _Bnd | None:
        return r.release_bundle if (r := self.get_request(approval_id)) is not None else None
    def list_requests(self, status: _m.ApprovalStatus | None = None) -> list[_Rec]:
        with self._lock:
            return [_cp(r) for r in self._records.values() if status is None or r.status == status]
    def decide(self, approval_id: str, *, decision: Literal["approved", "approve", "rejected",
        "reject"], reviewer_id: str, note: str = "", audit_sink: _am.AuditSink | None = None
    ) -> tuple[_Rec, FinalResponse, list[EvidenceItem]]:
        if decision not in ("approved", "approve", "rejected", "reject") or not reviewer_id.strip():
            raise ValueError("Invalid approval decision or empty reviewer_id.")
        a, norm = approval_id, ("approved" if decision[:7] == "approve" else "rejected")
        rev, nc = reviewer_id.strip(), (sanitize_untrusted_display(note) or "") if note else ""
        with self._lock:
            if (rec := self._records.get(a)) is None:
                raise ApprovalNotFoundError(a)
            if rec.status != "pending":
                raise ApprovalConflictError("already_decided", f"Already {rec.status}.")
            b = rec.release_bundle
            if norm == "approved" and (not b.approvable or b.release_response is None):
                raise ApprovalConflictError("not_approvable", "Approval blocked: unverified.")
            resp, ev = ((_cp(b.release_response), [*map(_cp, b.release_evidence)]) if norm
                == "approved" and b.release_response else (FinalResponse(status="abstained",
                reason_code="human_approval_rejected", claims=[], trace_id=rec.trace_id), []))
            upd = rec.model_copy(update={"status": norm, "decision": norm, "reviewer_id": rev,
                "decided_at_utc": datetime.now(UTC).isoformat()[:-6] + "Z", "resolved_response":
                _cp(resp), "reviewer_note_sanitized": nc,
                "resolved_evidence": tuple(map(_cp, ev))}, deep=True)
            sk = self._sinks.get(a, self._audit_sink) if audit_sink is None else audit_sink
            _emit(sk, "approval_decided", rec, self._tool_calls.get(a, ()), resp, ev,
                rec.risk_reasons, _am.AuditApprovalDecision(approval_id=a, decision=norm,
                    reviewer_id=rev, note_sanitized=nc))
            self._records[a] = upd
            self._sinks.pop(a, None)
            self._tool_calls.pop(a, None)
            if len(self._decided) == self._decided.maxlen:
                del self._records[self._decided.popleft()]
            self._decided.append(a)
            return _cp(upd), resp, ev
class GovernanceCoordinator:
    def __init__(self, policy: _m.ApprovalPolicy | None = None, queue: InMemoryApprovalQueue
        | None = None, audit_sink: _am.AuditSink | None = None) -> None:
        self.policy, self.audit_sink = policy or _m.ApprovalPolicy.standard(), audit_sink
        self.queue = queue or InMemoryApprovalQueue(audit_sink=audit_sink)
        if audit_sink is not None:
            self.queue.bind_audit_sink(audit_sink)
    def finalize_governance(self, ctx: _Ctx) -> tuple[FinalResponse, list[EvidenceItem]]:
        resp, ev, publish = self.prepare_governance(ctx)
        if publish:
            publish("M", ("respond",))
        return resp, ev
    def prepare_governance(self, ctx: _Ctx) -> tuple[FinalResponse, list[EvidenceItem],
        Callable[[str, tuple[str, ...]], None] | None]:
        fl = _mg.inspect_receipt_metadata_directives(ctx.tool_results)
        tr = evaluate_risk_triggers(ctx, self.policy, fl)
        resp, ev = (FinalResponse(status="pending_approval", reason_code=tr[0], claims=[],
            trace_id=ctx.trace_id), []) if tr else (ctx.final_response, [*ctx.verified_evidence])
        _emit(self.audit_sink, "approval_queued" if tr else "query_evaluated", ctx,
            ctx.audit_tool_calls, resp, ev, tr)
        if not tr:
            return resp, ev, None
        bundle = _build_bundle(ctx, fl)
        def publish(variant: str, states: tuple[str, ...]) -> None:
            self.queue.enqueue(ctx, risk_reasons=tr, release_bundle=bundle, variant=variant,
                states_visited=states, flagged_fields=fl.flagged_labels, audit_sink=self.audit_sink)
        return resp, ev, publish
# fmt: on
