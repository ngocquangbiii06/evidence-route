"""Deterministic ArgBinding resolution and upstream taint/review gates for DAG waves."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, assert_never

from evidence_route import contracts as _c
from evidence_route.legal.validation import MAX_QUERY_LENGTH, MIN_QUERY_LENGTH
from evidence_route.rules.receipt_ratio import receipt_subject_mismatch, sanitize_receipt_subject
from evidence_route.security import inspect_untrusted_text

_PM_ALIAS = {"ewallet": "e_wallet", "e-wallet": "e_wallet", "banktransfer": "bank_transfer"}
_BI_CH = {"e_wallet": "EWallet", "bank_transfer": "BankTransfer", "card": "Card"}
_LEGAL_TOPIC = {
    "e_wallet": "V76 Điều 26 hạn mức ví điện tử", "bank_transfer": "V76 Điều 26 chuyển khoản",
    "card": "V76 Điều 26 thẻ thanh toán", "cash": "V76 Điều 25 khoản 5 tiền mặt ví điện tử",
    "other": "V76 Điều 26 trung gian thanh toán",
}  # fmt: skip
_CUR_TOPIC, _FX_TOPIC = {"VND": "V76 Điều 26 đồng Việt Nam"}, "V76 quy định ngoại tệ"


@dataclass(frozen=True)
class BindingResolution:
    """Result of resolving upstream gates and ArgBindings for one SubTask."""

    ok: bool
    task: _c.SubTask
    skip_reason: str | None = None
    bound_evidence_ids: tuple[str, ...] = ()


def _untrusted_texts(res: _c.ToolResult) -> list[str]:
    d = res.data if isinstance(res.data, Mapping) else {}
    out = [s for s in (d.get("seller_name"),) if isinstance(s, str) and s.strip()]
    for key in ("item_names", "items", "passages"):
        raw = d.get(key)
        if isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
            for x in raw:
                vals: Sequence[Any] = (
                    (x,) if isinstance(x, str) else
                    (tuple(x.get(k) for k in ("quote", "text", "content", "snippet", "passage"))
                     if key == "passages" else (x.get("name"),))
                    if isinstance(x, Mapping) else ()
                )  # fmt: skip
                out.extend(v for v in vals if isinstance(v, str) and v.strip() and v not in out)
    for ev in res.evidence:
        is_sn = ev.agent == "receipt" and ev.evidence_id.split("_")[-2:] == ["seller", "name"]
        sv = ev.value if is_sn else None
        out.extend(t for t in (sv, ev.quote) if isinstance(t, str) and t.strip() and t not in out)
    return out


def is_result_tainted(
    result: _c.ToolResult, *, scan_text: bool = True, check_source_flag: bool = True
) -> bool:
    """Return True if a ToolResult carries source-side taint or live untrusted injection text."""
    if check_source_flag and isinstance(result.data, Mapping):
        if result.data.get("untrusted_taint_detected") is True:
            return True
    return scan_text and any(
        inspect_untrusted_text(t)[1].attack_detected for t in _untrusted_texts(result)
    )


def build_skipped_tool_result(skip_reason: str | None) -> tuple[_c.ToolResult, str]:
    """Build an insufficient ToolResult and trace status for a binding-skipped SubTask."""
    r = skip_reason or "binding_failed"
    res = _c.ToolResult(
        status="insufficient", evidence=[], data={"skipped_by_binding": True, "skip_reason": r},
        warnings=[f"BINDING_SKIPPED:{r}"],
    )  # fmt: skip
    return res, f"skipped:{r}"


def _parse_iso(raw: Any) -> date | None:
    try:
        return date.fromisoformat(raw.strip()) if isinstance(raw, str) else None
    except ValueError:
        return None


def _rec_field(ev: _c.EvidenceItem) -> str | None:
    p = ev.evidence_id.split("_")
    if ev.agent != "receipt" or len(p) < 4 or p[0] != "EV" or p[1] != "REC":
        return None
    if len(p) >= 5 and p[-2] == "payment" and p[-1] == "method":
        return "payment_method"
    return "date" if (len(p) >= 5 and p[-2] == "issued" and p[-1] == "date") else p[-1]


def _extract_bi_bound(evs: Sequence[_c.EvidenceItem], key: str) -> tuple[bool, Any, str | None]:
    for ev in (e for e in evs if e.agent == "bi"):
        try:
            obj = json.loads(ev.source_ref.split("#", 1)[0].strip())
        except (json.JSONDecodeError, TypeError):
            continue
        p = obj.get("period") if isinstance(obj, Mapping) else None
        per = p if isinstance(p, Mapping) else obj
        if isinstance(per, Mapping) and (d := _parse_iso(per.get(key))) is not None:
            return True, d.isoformat(), ev.evidence_id
    return False, None, None


def _extract_rec_date(evs: Sequence[_c.EvidenceItem], field: str) -> tuple[bool, Any, str | None]:
    for ev in evs:
        if _rec_field(ev) != "date" or not isinstance(ev.value, str):
            continue
        s = ev.value.strip()
        if (d := _parse_iso(s)) is not None:
            return True, (d.year, d.month, d.day), ev.evidence_id
        if field == "issued_month" and len(s) == 7 and s[4] == "-":
            if (dm := _parse_iso(f"{s}-01")) is not None:
                return True, (dm.year, dm.month, 1), ev.evidence_id
        if field == "issued_year" and len(s) == 4 and s.isascii() and s.isdigit():
            return True, (int(s), 1, 1), ev.evidence_id
    return False, None, None


def _extract_rec_scalar(evs: Sequence[_c.EvidenceItem], field: str) -> tuple[bool, Any, str | None]:
    for ev in evs:
        k = _rec_field(ev)
        if field == "payment_method" and k == "payment_method":
            if ev.value is None:
                return True, None, ev.evidence_id
            if isinstance(ev.value, str) and (low := ev.value.strip().lower()):
                return True, _PM_ALIAS.get(low, low), ev.evidence_id
        elif field == "currency":
            raw = ev.value if k == "currency" else (ev.unit if k == "total" else None)
            if isinstance(raw, str) and raw.strip():
                return True, raw.strip().upper(), ev.evidence_id
    return False, None, None


def _extract_source(
    evs: Sequence[_c.EvidenceItem], field: _c.BindingSourceField
) -> tuple[bool, Any, str | None]:
    match field:
        case "issued_date" | "issued_month" | "issued_year":
            return _extract_rec_date(evs, field)
        case "payment_method" | "currency":
            return _extract_rec_scalar(evs, field)
        case "bi_period_start" | "bi_period_end":
            return _extract_bi_bound(evs, "start" if field == "bi_period_start" else "end")
        case _ as unreachable:
            assert_never(unreachable)


def _apply_legal_topic(res: dict[str, Any], b: _c.ArgBinding, raw: Any) -> str | None:
    if b.source_field == "payment_method":
        if raw is None:
            has_q = isinstance(res.get("query"), str) and bool(res["query"].strip())
            return None if (b.target_arg == "rule_topic" and has_q) else "null_payment_method"
        topic = _LEGAL_TOPIC.get(str(raw))
    else:
        c = str(raw)
        ok = len(c) == 3 and c.isascii() and c.isalpha()
        topic = _CUR_TOPIC.get(c, _FX_TOPIC) if ok else None
    if topic is None:
        return "unmappable_legal_topic"
    clean = res["query"].strip() if isinstance(res.get("query"), str) else ""
    merged = (
        topic if (b.target_arg == "query" or not clean)
        else (clean if topic.lower() in clean.lower() else f"{clean} {topic}")
    )  # fmt: skip
    if len(merged) > MAX_QUERY_LENGTH:
        cut = merged[:MAX_QUERY_LENGTH]
        merged = cut.rsplit(" ", 1)[0] if " " in cut else cut
    res["query"] = merged.strip()
    return None


def _apply_binding(res: dict[str, Any], b: _c.ArgBinding, raw: Any) -> str | None:
    t = b.target_arg
    match b.transform:
        case "identity":
            iso = f"{raw[0]:04d}-{raw[1]:02d}-{raw[2]:02d}" if isinstance(raw, tuple) else None
            if (val := iso or (raw if isinstance(raw, str) else None)) is None:
                return "invalid_identity_value"
            res[t] = val
        case "month_bounds" | "year_bounds" | "prior_calendar_year_bounds":
            y, m, _ = raw
            ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
            sy = y - 1 if b.transform == "prior_calendar_year_bounds" else y
            s, e = (
                (f"{y:04d}-{m:02d}-01", f"{ny:04d}-{nm:02d}-01") if b.transform == "month_bounds"
                else (f"{sy:04d}-01-01", f"{sy + 1:04d}-01-01")
            )  # fmt: skip
            if t == "period_bounds":
                res["start"], res["end"] = s, e
            elif t == "start" or t == "end":
                res[t] = s if t == "start" else e
            else:
                return "invalid_bound_target"
        case "to_bi_channel":
            if raw is None or (ch := _BI_CH.get(str(raw))) is None:
                return "null_payment_method" if raw is None else "unmappable_bi_channel"
            flt = dict(res["filters"]) if isinstance(res.get("filters"), Mapping) else {}
            res["filters"] = {**flt, "Channel": [ch]}
        case "to_legal_rule_topic":
            return _apply_legal_topic(res, b, raw)
        case _ as unreachable:
            assert_never(unreachable)
    return None


def _gate_one_upstream(
    sid: str, res: _c.ToolResult, run_id: str, *, has_b: bool, tainted: frozenset[str] | set[str],
    scan_text: bool = True, expected_rid: str | None = None, attached: Sequence[str] = (),
) -> tuple[list[_c.EvidenceItem] | None, str | None]:  # fmt: skip
    d = res.data if isinstance(res.data, Mapping) else {}
    is_rec = (
        expected_rid is not None or d.get("receipt_id") is not None
        or any(e.agent == "receipt" for e in res.evidence)
    )  # fmt: skip
    if d.get("receipt_subject_mismatch") is True or (
        is_rec and receipt_subject_mismatch(
            res, expected_rid=expected_rid, attached_receipt_ids=attached
        )
    ):  # fmt: skip
        return None, "upstream_subject_mismatch"
    mm = d.get("mismatch_fields")
    has_mm = isinstance(mm, Sequence) and not isinstance(mm, str | bytes) and any(
        isinstance(x, str) and x.strip() for x in mm
    )  # fmt: skip
    if res.status == "review" or "review" in (d.get("verification_status"), d.get("review_status")):
        return None, "upstream_review"
    if has_mm or res.status != "ok":
        return None, "upstream_mismatch" if has_mm else f"upstream_{res.status}"
    if has_b and (sid in tainted or is_result_tainted(res, scan_text=scan_text)):
        return None, "upstream_tainted"
    seen, bad = dict[str, _c.EvidenceItem](), set[str]()
    for ev in (e for e in res.evidence if e.run_id == run_id):
        if (p := seen.get(ev.evidence_id)) is not None and p != ev:
            bad.add(ev.evidence_id)
        else:
            seen[ev.evidence_id] = ev
    evs = [ev for eid, ev in seen.items() if eid not in bad]
    return (evs, None) if evs else (None, "missing_upstream_evidence")


def _validate_resolved(task: _c.SubTask, resolved: dict[str, Any]) -> str | None:
    if task.agent == "bi" and task.tool == "aggregate_metric":
        ds, de = _parse_iso(resolved.get("start")), _parse_iso(resolved.get("end"))
        return "missing_bound_period" if (ds is None or de is None) else (
            "invalid_bound_period" if ds >= de else None
        )  # fmt: skip
    if task.agent == "legal" and task.tool == "legal_lookup":
        q = resolved.get("query")
        if not isinstance(q, str) or not (MIN_QUERY_LENGTH <= len(q.strip()) <= MAX_QUERY_LENGTH):
            return "invalid_legal_query"
    return None


def resolve_subtask_bindings(
    task: _c.SubTask, *, subtask_results: Mapping[str, _c.ToolResult], run_id: str,
    tainted_subtasks: frozenset[str] | set[str] = frozenset(),
    skipped_subtasks: frozenset[str] | set[str] = frozenset(), scan_taint_text: bool = True,
    expected_receipt_ids: Mapping[str, str] | None = None,
    attached_receipt_ids: Sequence[str] = (), apply_bindings: bool = True,
) -> BindingResolution:  # fmt: skip
    """Gate upstream status/review/mismatch/taint/subject and resolve ArgBindings."""
    ups = tuple(dict.fromkeys((*task.depends_on, *(b.source_subtask_id for b in task.bindings))))
    if not ups:
        return BindingResolution(True, task)
    scoped, has_b = dict[str, list[_c.EvidenceItem]](), bool(task.bindings)
    exp_map = expected_receipt_ids or {}
    for sid in ups:
        if sid in skipped_subtasks or sid not in subtask_results:
            return BindingResolution(False, task, "upstream_skipped")
        evs, err = _gate_one_upstream(
            sid, subtask_results[sid], run_id, has_b=has_b, tainted=tainted_subtasks,
            scan_text=scan_taint_text, expected_rid=exp_map.get(sid), attached=attached_receipt_ids,
        )  # fmt: skip
        if err is not None or evs is None:
            return BindingResolution(False, task, err)
        scoped[sid] = evs
    if not has_b or not apply_bindings:
        return BindingResolution(True, task)
    resolved: dict[str, Any] = dict(task.args)
    for key in ("period_bounds", "filters.Channel", "rule_topic"):
        resolved.pop(key, None)
    eids, b_err = list[str](), None
    for b in task.bindings:
        found, raw_val, eid = _extract_source(scoped[b.source_subtask_id], b.source_field)
        b_err = (
            "missing_source_evidence" if (not found or eid is None)
            else _apply_binding(resolved, b, raw_val)
        )  # fmt: skip
        if b_err is not None:
            break
        eids.append(eid) if (eid is not None and eid not in eids) else None
    if (post_err := b_err or _validate_resolved(task, resolved)) is not None:
        return BindingResolution(False, task, post_err)
    return BindingResolution(True, task.model_copy(update={"args": resolved}), None, tuple(eids))


__all__ = [
    "BindingResolution", "build_skipped_tool_result", "is_result_tainted",
    "receipt_subject_mismatch", "resolve_subtask_bindings", "sanitize_receipt_subject",
]  # fmt: skip
