"""Pure topological wave scheduling and deterministic legal/BI ToolResult selectors."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from evidence_route import contracts as _c
from evidence_route.bi import extract_ratio_denominator_spec
from evidence_route.orchestrator.bindings import sanitize_receipt_subject
from evidence_route.planning import ExtractedPremises
from evidence_route.shared.text_norm import fold_ascii

_FULL_YEAR_START_RE = re.compile(r"^(\d{4})-01-01\Z")
_EWALLET_LIMIT_CUE_RE = re.compile(
    r"(?:hạn\s+mức|vượt\s+trần|vượt\s+mức\s+tối\s+đa|điều\s+26\b|100\s*triệu|300\s*triệu)",
    re.IGNORECASE,
)
_EWALLET_LIMIT_CUE_FOLDED_RE = re.compile(
    r"(?:han\s+muc|vuot\s+tran|vuot\s+muc\s+toi\s+da|muc\s+toi\s+da\s+cho\s+phep|"
    r"\bover\s+limit\b|\bmonthly\s+limit\b|\bwallet\s+limit\b|"
    r"dieu\s+26\b|100\s*trieu|300\s*trieu)"
)
_EWALLET_VERDICT_CUE_RE = re.compile(
    r"(?:vượt|vi\s+phạm|tuân\s+thủ|kết\s+luận|đánh\s+giá|xác\s+định|"
    r"hợp\s+lệ|được\s+phép|cho\s+phép|bị\s+giới\s+hạn|miễn\s+trừ|"
    r"áp\s+dụng\s+hạn\s+mức|đủ\s+điều\s+kiện|"
    r"có\s+(?:được|thể)\s+thanh\s+toán|thanh\s+toán\s+được\s+không|"
    r"\b(?:exceed|exceeds|over\s+limit|within\s+limit|comply|compliance|violate|permitted|allowed)\b)",
    re.IGNORECASE,
)
_EWALLET_VERDICT_CUE_FOLDED_RE = re.compile(
    r"(?:vuot|vi\s+pham|tuan\s+thu|ket\s+luan|danh\s+gia|xac\s+dinh|"
    r"hop\s+le|duoc\s+phep|cho\s+phep|bi\s+gioi\s+han|mien\s+tru|"
    r"ap\s+dung\s+han\s+muc|du\s+dieu\s+kien|nam\s+trong\s+han\s+muc|"
    r"co\s+(?:duoc|the)\s+thanh\s+toan|thanh\s+toan\s+duoc\s+khong|"
    r"\b(?:exceed|exceeds|over\s+limit|within\s+limit|comply|compliance|violate|permitted|allowed)\b)"
)
_RATIO_CUE_RE = re.compile(
    r"(?:chiếm\s+bao\s+nhiêu\s*(?:%|phần\s+trăm)|"
    r"(?:bằng|tương\s+đương)\s+bao\s+nhiêu\s*(?:%|phần\s+trăm)|"
    r"tỷ\s+(?:lệ|trọng)(?:\s+phần\s+trăm)?|"
    r"so\s+với\s+(?:tổng\s+)?(?:doanh\s+thu|revenue))",
    re.IGNORECASE,
)
_RATIO_CUE_FOLDED_RE = re.compile(
    r"(?:chiem\s+bao\s+nhieu\s*(?:%|phan\s+tram)|"
    r"(?:bang|tuong\s+duong)\s+bao\s+nhieu\s*(?:%|phan\s+tram)|"
    r"t[iy]\s+(?:le|trong)(?:\s+phan\s+tram)?|"
    r"so\s+voi\s+(?:tong\s+)?(?:doanh\s+thu|revenue))"
)
_PENALTY_CUE_RE = re.compile(
    r"(?:mức\s+phạt|trần\s+phạt|xử\s+phạt\s+vi\s+phạm\s+hành\s+chính|"
    r"phạt\s+tiền\s+tối\s+đa|điều\s+8\s+khoản\s+[45]|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b)",
    re.IGNORECASE,
)
_PENALTY_CUE_FOLDED_RE = re.compile(
    r"(?:muc\s+phat|tran\s+phat|xu\s+phat\s+vi\s+pham\s+hanh\s+chinh|"
    r"phat\s+tien\s+toi\s+da|dieu\s+8\s+khoan\s+[45]|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b)"
)
_RECEIPT_MENTION_RE = re.compile(
    r"(?:\br[0-9]{4}\b|hóa\s+đơn|hoá\s+đơn|biên\s+lai|chứng\s+từ|\breceipt\b)",
    re.IGNORECASE,
)
_RECEIPT_MENTION_FOLDED_RE = re.compile(
    r"(?:\br[0-9]{4}\b|hoa\s+don|bien\s+lai|chung\s+tu|\breceipt\b)"
)


@dataclass(frozen=True)
class _QueryCues:
    has_ratio: bool
    has_ewallet: bool
    has_penalty: bool


def _requests_ewallet_limit_verdict(cleaned: str, p: ExtractedPremises) -> bool:
    """Distinguish e-wallet compliance verdict requests from pure informational lookups."""
    if any(
        v is not None for v in (
            p.payment_method_override, p.is_merchant_exempt,
            p.is_essential_service, p.monthly_prior_spend_vnd,
        )
    ):  # fmt: skip
        return True
    folded = fold_ascii(cleaned)
    if _EWALLET_VERDICT_CUE_RE.search(cleaned) or _EWALLET_VERDICT_CUE_FOLDED_RE.search(folded):
        return True
    return "?" in cleaned and bool(
        _RECEIPT_MENTION_RE.search(cleaned) or _RECEIPT_MENTION_FOLDED_RE.search(folded)
    )


def _detect_query_cues(cleaned: str, folded: str, premises: ExtractedPremises) -> _QueryCues:
    rs = extract_ratio_denominator_spec(cleaned)
    has_r = bool(
        _RATIO_CUE_RE.search(cleaned) or _RATIO_CUE_FOLDED_RE.search(folded)
        or (rs and rs.has_ratio_clause)
    )  # fmt: skip
    has_ew = bool(
        _EWALLET_LIMIT_CUE_RE.search(cleaned) or _EWALLET_LIMIT_CUE_FOLDED_RE.search(folded)
    )
    has_p = bool(
        _PENALTY_CUE_RE.search(cleaned) or _PENALTY_CUE_FOLDED_RE.search(folded)
        or premises.violation_year is not None
    )  # fmt: skip
    return _QueryCues(has_ratio=has_r, has_ewallet=has_ew, has_penalty=has_p)


def _topological_waves(plan: _c.ExecutionPlan) -> list[list[_c.SubTask]]:
    by_id = {t.subtask_id: t for t in plan.subtasks}
    rem, done, waves = set(by_id), set[str](), list[list[_c.SubTask]]()
    while rem:
        ready = [
            t.subtask_id for t in plan.subtasks
            if t.subtask_id in rem and all(d in done for d in t.depends_on)
        ]  # fmt: skip
        if not ready:
            raise ValueError("ExecutionPlan contains unresolved or cyclic dependencies.")
        waves.append([by_id[sid] for sid in ready])
        rem.difference_update(ready)
        done.update(ready)
    return waves


def _scope_tool_result_to_run(res: _c.ToolResult, run_id: str) -> _c.ToolResult:
    """Filter a ToolResult's evidence to the active run_id without restamping foreign items."""
    if not res.evidence:
        return res
    scoped = [ev for ev in res.evidence if ev.run_id == run_id]
    if len(scoped) == len(res.evidence):
        return res
    st: _c.ToolStatus = "insufficient" if (not scoped and res.status == "ok") else res.status
    ws = list(dict.fromkeys((*res.warnings, "FOREIGN_RUN_EVIDENCE_STRIPPED")))
    return res.model_copy(
        update={"status": st, "evidence": scoped, "warnings": list(res.warnings) if scoped else ws}
    )


def _append_unique_passages(
    res: _c.ToolResult, merged_passages: list[Any], seen_passages: set[tuple[str, ...]]
) -> None:
    passages = res.data.get("passages") if isinstance(res.data, dict) else None
    for p in passages if isinstance(passages, list) else ():
        key: tuple[str, ...] = (
            tuple(str(p.get(k, "")) for k in ("ref", "quote", "text", "content"))
            if isinstance(p, dict) else ((p,) if isinstance(p, str) else ())
        )  # fmt: skip
        if key and key not in seen_passages:
            seen_passages.add(key)
            merged_passages.append(p)


def _merge_legal_results(
    legal_results: Sequence[_c.ToolResult], *, run_id: str
) -> _c.ToolResult | None:
    """Merge multiple run-scoped legal_lookup ToolResults into one deduplicated ToolResult."""
    if not legal_results:
        return None
    scoped = [_scope_tool_result_to_run(res, run_id) for res in legal_results]
    evs, seen_e, passages, seen_p = (
        list[_c.EvidenceItem](), set[str](), list[Any](), set[tuple[str, ...]](),
    )  # fmt: skip
    warnings, has_ok, tainted = list[str](), False, False
    for res in scoped:
        warnings.extend(w for w in res.warnings if w not in warnings)
        if res.status != "ok":
            continue
        has_ok = True
        tainted |= isinstance(res.data, dict) and res.data.get("untrusted_taint_detected") is True
        for ev in res.evidence:
            if ev.evidence_id not in seen_e:
                seen_e.add(ev.evidence_id)
                evs.append(ev)
            elif ev.quote and (k := (ev.source_ref, ev.quote, "", "")) not in seen_p:
                seen_p.add(k)
                passages.append({"ref": ev.source_ref, "quote": ev.quote})
        _append_unique_passages(res, passages, seen_p)
    if has_ok and evs:
        data: dict[str, Any] = {"corpus": "legal", "passages": passages}
        if tainted:
            data["untrusted_taint_detected"] = True
        return _c.ToolResult(status="ok", evidence=evs, data=data, warnings=warnings)
    return scoped[0]


def _extract_bi_scope_meta(
    tool: str, args: Mapping[str, Any], res: _c.ToolResult
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    resolved = tool or (res.evidence[0].tool if res.evidence else "")
    data = res.data if isinstance(res.data, dict) else {}
    scope: dict[str, Any] = data["scope"] if isinstance(data.get("scope"), dict) else {}
    period: dict[str, Any] = scope["period"] if isinstance(scope.get("period"), dict) else {}
    start = period.get("start") or scope.get("start") or args.get("start")
    end = period.get("end") or scope.get("end") or args.get("end")
    flt = scope["filters"] if isinstance(scope.get("filters"), dict) else args.get("filters")
    return (
        resolved, start if isinstance(start, str) else None, end if isinstance(end, str) else None,
        dict(flt) if isinstance(flt, Mapping) else {},
    )  # fmt: skip


def _full_year_of_period(start: str | None, end: str | None) -> int | None:
    if not start or not end or not (m := _FULL_YEAR_START_RE.fullmatch(start.strip())):
        return None
    y = int(m.group(1))
    return y if end.strip() == f"{y + 1:04d}-01-01" else None


def _enrich_bi_coverage(
    target: _c.ToolResult, bi_invocations: Sequence[tuple[str, Mapping[str, Any], _c.ToolResult]]
) -> _c.ToolResult:
    if isinstance(target.data, dict) and isinstance(target.data.get("coverage"), dict):
        return target
    for tool, _args, res in bi_invocations:
        rt = tool or (res.evidence[0].tool if res.evidence else "")
        if rt == "describe_dataset" and isinstance(res.data, dict):
            if isinstance(cov := res.data.get("coverage"), dict):
                return target.model_copy(update={"data": {**target.data, "coverage": cov}})
    return target


@dataclass(frozen=True)
class _InvocationContext:
    all_tool_results: list[_c.ToolResult]
    receipt_results: list[_c.ToolResult]
    bi_invocations: list[tuple[str, Mapping[str, Any], _c.ToolResult]]
    merged_legal: _c.ToolResult | None
    executed_tool_statuses: dict[_c.SpecialistAgentName, tuple[_c.ToolStatus, ...]]
    has_receipt_review: bool
    scoped_by_id: dict[str, _c.ToolResult]


def _sanitize_rec_entry(
    agent: str, args: Mapping[str, Any], res: _c.ToolResult, attached: Sequence[str]
) -> _c.ToolResult:
    if agent != "receipt":
        return res
    exp = args.get("receipt_id")
    return sanitize_receipt_subject(
        res, expected_rid=exp if isinstance(exp, str) else None, attached_receipt_ids=attached
    )[0]


def _prepare_invocations(
    *, run_id: str, subtask_results: Mapping[str, _c.ToolResult], plan: _c.ExecutionPlan | None,
    tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], _c.ToolResult]] | None,
    attached_receipt_ids: Sequence[str] = (),
) -> _InvocationContext:  # fmt: skip
    tmap = {t.subtask_id: t for t in plan.subtasks} if plan is not None else {}
    att = attached_receipt_ids
    raw = (
        list(tool_invocations) if tool_invocations is not None else [
            (t.agent, t.tool, t.args, r) if (t := tmap.get(sid)) is not None else (
                r.evidence[0].agent if r.evidence else "",
                r.evidence[0].tool if r.evidence else "", {}, r,
            ) for sid, r in subtask_results.items()
        ]
    )  # fmt: skip
    checked = [(a, t, ag, _sanitize_rec_entry(a, ag, r, att)) for a, t, ag, r in raw]
    scoped = [(a, t, ag, _scope_tool_result_to_run(r, run_id)) for a, t, ag, r in checked]
    receipts = [r for a, _, _, r in scoped if a == "receipt"]
    legals = [r for a, _, _, r in scoped if a == "legal"]
    bis = [(t, ag, r) for a, t, ag, r in scoped if a == "bi"]
    buckets: dict[_c.SpecialistAgentName, list[_c.ToolStatus]] = {}
    for agent, _t, _a, res in scoped:
        if agent in ("legal", "bi", "receipt"):
            buckets.setdefault(cast(_c.SpecialistAgentName, agent), []).append(res.status)
    by_id: dict[str, _c.ToolResult] = {}
    for sid, r in subtask_results.items():
        st = tmap.get(sid)
        is_r = st.agent == "receipt" if st else any(e.agent == "receipt" for e in r.evidence)
        cr = _sanitize_rec_entry("receipt" if is_r else "", st.args if st else {}, r, att)
        by_id[sid] = _scope_tool_result_to_run(cr, run_id)
    return _InvocationContext(
        all_tool_results=[r for _, _, _, r in checked], receipt_results=receipts,
        bi_invocations=bis, merged_legal=_merge_legal_results(legals, run_id=run_id),
        executed_tool_statuses={k: tuple(v) for k, v in buckets.items()},
        has_receipt_review=any(r.status == "review" for r in receipts), scoped_by_id=by_id,
    )  # fmt: skip


def _normalize_bi_filters(raw_filters: Mapping[str, Any] | None) -> dict[str, list[str]]:
    if not isinstance(raw_filters, Mapping) or not raw_filters:
        return {}
    out: dict[str, list[str]] = {}
    for rk, rv in raw_filters.items():
        if rk is None or rv is None or not str(rk).strip():
            continue
        its = list(rv) if isinstance(rv, (list, tuple, set, frozenset)) else [rv]
        if vals := sorted({str(x).strip() for x in its if x is not None and str(x).strip()}):
            out[str(rk).strip()] = vals
    return {k: out[k] for k in sorted(out)}


def _resolve_preferred_annual_filters(
    bi_segment_filter: Mapping[str, Sequence[str]] | None, *, has_ratio: bool
) -> dict[str, list[str]] | None:
    if not (norm := _normalize_bi_filters(bi_segment_filter)):
        return None
    return ({"Region": list(norm["Region"])} if "Region" in norm else None) if has_ratio else norm


def _pick_annual_entry(
    entries: Sequence[tuple[int | None, dict[str, list[str]], _c.ToolResult]],
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], _c.ToolResult]],
    *, preferred_filters: dict[str, list[str]] | None, fallback_last: bool = False,
) -> _c.ToolResult:  # fmt: skip
    picked = (
        next((r for _, f, r in entries if f == preferred_filters), None)
        if preferred_filters is not None else None
    ) or next((r for _, f, r in entries if "Channel" not in f), None)  # fmt: skip
    return _enrich_bi_coverage(
        picked or (entries[-1] if fallback_last else entries[0])[2], bi_invocations
    )


def _find_describe_dataset_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], _c.ToolResult]],
) -> _c.ToolResult | None:
    for tool, _args, res in bi_invocations:
        if (tool or (res.evidence[0].tool if res.evidence else "")) == "describe_dataset":
            return _enrich_bi_coverage(res, bi_invocations)
    return None


def _select_annual_bi_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], _c.ToolResult]], *,
    violation_year: int | None, bi_segment_filter: Mapping[str, Sequence[str]] | None = None,
    has_ratio: bool = False,
) -> _c.ToolResult | None:  # fmt: skip
    if not bi_invocations:
        return None
    target_year = violation_year - 1 if violation_year is not None else None
    agg = [
        (_full_year_of_period(s, e), _normalize_bi_filters(f), r)
        for t, a, r in bi_invocations
        for rt, s, e, f in (_extract_bi_scope_meta(t, a, r),) if rt == "aggregate_metric"
    ]  # fmt: skip
    pref = _resolve_preferred_annual_filters(bi_segment_filter, has_ratio=has_ratio)
    if target_year is not None:
        if t_entries := [e for e in agg if e[0] == target_year]:
            return _pick_annual_entry(t_entries, bi_invocations, preferred_filters=pref)
        if (target_year < 2025 or target_year >= 2026) and (
            desc := _find_describe_dataset_result(bi_invocations)
        ):
            return desc
    if fy := [e for e in agg if e[0] is not None]:
        return _pick_annual_entry(fy, bi_invocations, preferred_filters=pref, fallback_last=True)
    return (
        _pick_annual_entry(agg, bi_invocations, preferred_filters=pref) if agg
        else _enrich_bi_coverage(bi_invocations[0][2], bi_invocations)
    )  # fmt: skip


def _select_segment_bi_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], _c.ToolResult]],
    *, annual_result: _c.ToolResult | None = None,
) -> _c.ToolResult | None:  # fmt: skip
    agg = [
        (_full_year_of_period(s, e), f, r) for t, a, r in bi_invocations
        for rt, s, e, f in (_extract_bi_scope_meta(t, a, r),) if rt == "aggregate_metric"
    ]  # fmt: skip
    if not agg:
        return None
    ar = annual_result
    preds = (
        lambda y, f, _r: y is None and bool(f), lambda y, _f, _r: y is None,
        lambda _y, f, r: bool(f) and r is not ar, lambda _y, _f, r: r is not ar,
    )  # fmt: skip
    for pred in preds:
        for y, f, res in agg:
            if pred(y, f, res):
                return res
    return agg[0][2]


__all__ = [
    "_InvocationContext", "_QueryCues", "_detect_query_cues", "_enrich_bi_coverage",
    "_extract_bi_scope_meta", "_full_year_of_period", "_merge_legal_results",
    "_normalize_bi_filters", "_prepare_invocations", "_requests_ewallet_limit_verdict",
    "_scope_tool_result_to_run", "_select_annual_bi_result", "_select_segment_bi_result",
    "_topological_waves",
]  # fmt: skip
