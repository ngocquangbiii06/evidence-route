"""Pure topological wave scheduling and deterministic legal/BI ToolResult selectors."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    SpecialistAgentName,
    SubTask,
    ToolResult,
    ToolStatus,
)
from evidence_route.orchestrator.decomposer import ExtractedPremises
from evidence_route.orchestrator.ratio_binding import extract_ratio_denominator_spec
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


def _requests_ewallet_limit_verdict(cleaned: str, premises: ExtractedPremises) -> bool:
    """Distinguish e-wallet compliance verdict requests from pure informational lookups."""
    if any(
        val is not None
        for val in (
            premises.payment_method_override,
            premises.is_merchant_exempt,
            premises.is_essential_service,
            premises.monthly_prior_spend_vnd,
        )
    ):
        return True
    folded = fold_ascii(cleaned)
    if _EWALLET_VERDICT_CUE_RE.search(cleaned) or _EWALLET_VERDICT_CUE_FOLDED_RE.search(folded):
        return True
    return "?" in cleaned and bool(
        _RECEIPT_MENTION_RE.search(cleaned) or _RECEIPT_MENTION_FOLDED_RE.search(folded)
    )


def _detect_query_cues(cleaned: str, folded: str, premises: ExtractedPremises) -> _QueryCues:
    ratio_spec = extract_ratio_denominator_spec(cleaned)
    return _QueryCues(
        has_ratio=bool(
            _RATIO_CUE_RE.search(cleaned)
            or _RATIO_CUE_FOLDED_RE.search(folded)
            or (ratio_spec is not None and ratio_spec.has_ratio_clause)
        ),
        has_ewallet=bool(
            _EWALLET_LIMIT_CUE_RE.search(cleaned) or _EWALLET_LIMIT_CUE_FOLDED_RE.search(folded)
        ),
        has_penalty=bool(
            _PENALTY_CUE_RE.search(cleaned)
            or _PENALTY_CUE_FOLDED_RE.search(folded)
            or premises.violation_year is not None
        ),
    )


def _topological_waves(plan: ExecutionPlan) -> list[list[SubTask]]:
    by_id = {task.subtask_id: task for task in plan.subtasks}
    remaining = set(by_id.keys())
    completed: set[str] = set()
    waves: list[list[SubTask]] = []

    while remaining:
        ready_ids = [
            sid
            for sid in [t.subtask_id for t in plan.subtasks if t.subtask_id in remaining]
            if all(dep in completed for dep in by_id[sid].depends_on)
        ]
        if not ready_ids:
            raise ValueError("ExecutionPlan contains unresolved or cyclic dependencies.")
        waves.append([by_id[sid] for sid in ready_ids])
        for sid in ready_ids:
            remaining.remove(sid)
            completed.add(sid)
    return waves


def _scope_tool_result_to_run(res: ToolResult, run_id: str) -> ToolResult:
    """Filter a ToolResult's evidence to the active run_id without restamping foreign items."""
    if not res.evidence:
        return res
    scoped_evidence = [ev for ev in res.evidence if ev.run_id == run_id]
    if len(scoped_evidence) == len(res.evidence):
        return res
    next_status: ToolStatus = (
        "insufficient" if (not scoped_evidence and res.status == "ok") else res.status
    )
    return res.model_copy(update={"status": next_status, "evidence": scoped_evidence})


def _append_unique_passages(
    res: ToolResult,
    merged_passages: list[Any],
    seen_passages: set[tuple[str, str]],
) -> None:
    passages = res.data.get("passages") if isinstance(res.data, dict) else None
    if not isinstance(passages, list):
        return
    for passage in passages:
        if isinstance(passage, dict):
            key = (str(passage.get("ref", "")), str(passage.get("quote", "")))
            if key not in seen_passages:
                seen_passages.add(key)
                merged_passages.append(passage)


def _merge_legal_results(
    legal_results: Sequence[ToolResult],
    *,
    run_id: str,
) -> ToolResult | None:
    """Merge multiple run-scoped legal_lookup ToolResults into one deduplicated ToolResult."""
    if not legal_results:
        return None

    scoped_results = [_scope_tool_result_to_run(res, run_id) for res in legal_results]
    merged_evidence: list[EvidenceItem] = []
    seen_eids: set[str] = set()
    merged_passages: list[Any] = []
    seen_passages: set[tuple[str, str]] = set()
    merged_warnings: list[str] = []

    has_ok = False
    for res in scoped_results:
        for warn in res.warnings:
            if warn not in merged_warnings:
                merged_warnings.append(warn)
        if res.status != "ok":
            continue
        has_ok = True
        for ev in res.evidence:
            if ev.evidence_id not in seen_eids:
                seen_eids.add(ev.evidence_id)
                merged_evidence.append(ev)
        _append_unique_passages(res, merged_passages, seen_passages)

    if has_ok and merged_evidence:
        return ToolResult(
            status="ok",
            evidence=merged_evidence,
            data={"corpus": "legal", "passages": merged_passages},
            warnings=merged_warnings,
        )
    return scoped_results[0]


def _extract_bi_scope_meta(
    tool: str,
    args: Mapping[str, Any],
    res: ToolResult,
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    resolved_tool = tool or (res.evidence[0].tool if res.evidence else "")
    data = res.data if isinstance(res.data, dict) else {}
    raw_scope = data.get("scope")
    scope: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
    raw_period = scope.get("period")
    period: dict[str, Any] = raw_period if isinstance(raw_period, dict) else {}

    start = period.get("start") or scope.get("start") or args.get("start")
    end = period.get("end") or scope.get("end") or args.get("end")
    raw_filters = scope.get("filters")
    filters = raw_filters if isinstance(raw_filters, dict) else args.get("filters")
    return (
        resolved_tool,
        start if isinstance(start, str) else None,
        end if isinstance(end, str) else None,
        dict(filters) if isinstance(filters, Mapping) else {},
    )


def _full_year_of_period(start: str | None, end: str | None) -> int | None:
    if not start or not end:
        return None
    match = _FULL_YEAR_START_RE.fullmatch(start.strip())
    if not match:
        return None
    year = int(match.group(1))
    if end.strip() == f"{year + 1:04d}-01-01":
        return year
    return None


def _enrich_bi_coverage(
    target: ToolResult,
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
) -> ToolResult:
    if isinstance(target.data, dict) and isinstance(target.data.get("coverage"), dict):
        return target
    for tool, _args, res in bi_invocations:
        resolved = tool or (res.evidence[0].tool if res.evidence else "")
        if resolved == "describe_dataset" and isinstance(res.data, dict):
            cov = res.data.get("coverage")
            if isinstance(cov, dict):
                return target.model_copy(update={"data": {**target.data, "coverage": cov}})
    return target


@dataclass(frozen=True)
class _InvocationContext:
    all_tool_results: list[ToolResult]
    receipt_results: list[ToolResult]
    bi_invocations: list[tuple[str, Mapping[str, Any], ToolResult]]
    merged_legal: ToolResult | None
    executed_tool_statuses: dict[SpecialistAgentName, tuple[ToolStatus, ...]]
    has_receipt_review: bool


def _prepare_invocations(
    *,
    run_id: str,
    subtask_results: Mapping[str, ToolResult],
    plan: ExecutionPlan | None,
    tool_invocations: Sequence[tuple[str, str, Mapping[str, Any], ToolResult]] | None,
) -> _InvocationContext:
    raw: list[tuple[str, str, Mapping[str, Any], ToolResult]] = []
    if tool_invocations is not None:
        raw.extend(tool_invocations)
    else:
        task_by_id = {t.subtask_id: t for t in plan.subtasks} if plan is not None else {}
        for sid, res in subtask_results.items():
            task = task_by_id.get(sid)
            if task is not None:
                raw.append((task.agent, task.tool, task.args, res))
            else:
                agent = res.evidence[0].agent if res.evidence else ""
                tool = res.evidence[0].tool if res.evidence else ""
                raw.append((agent, tool, {}, res))

    scoped = [(a, t, args, _scope_tool_result_to_run(r, run_id)) for a, t, args, r in raw]
    receipt_results = [r for a, _, _, r in scoped if a == "receipt"]
    legal_results = [r for a, _, _, r in scoped if a == "legal"]
    bi_invocations = [(t, args, r) for a, t, args, r in scoped if a == "bi"]
    buckets: dict[SpecialistAgentName, list[ToolStatus]] = {}
    for agent, _t, _a, res in scoped:
        if agent in ("legal", "bi", "receipt"):
            buckets.setdefault(cast(SpecialistAgentName, agent), []).append(res.status)
    return _InvocationContext(
        all_tool_results=[r for _, _, _, r in raw],
        receipt_results=receipt_results,
        bi_invocations=bi_invocations,
        merged_legal=_merge_legal_results(legal_results, run_id=run_id),
        executed_tool_statuses={k: tuple(v) for k, v in buckets.items()},
        has_receipt_review=any(r.status == "review" for r in receipt_results),
    )


def _normalize_bi_filters(raw_filters: Mapping[str, Any] | None) -> dict[str, list[str]]:
    if not isinstance(raw_filters, Mapping) or not raw_filters:
        return {}
    normalized: dict[str, list[str]] = {}
    for raw_key, raw_val in raw_filters.items():
        if raw_key is None or raw_val is None or not str(raw_key).strip():
            continue
        items: list[Any] = (
            list(raw_val) if isinstance(raw_val, (list, tuple, set, frozenset)) else [raw_val]
        )
        vals = sorted({str(x).strip() for x in items if x is not None and str(x).strip()})
        if vals:
            normalized[str(raw_key).strip()] = vals
    return {k: normalized[k] for k in sorted(normalized)}


def _resolve_preferred_annual_filters(
    bi_segment_filter: Mapping[str, Sequence[str]] | None,
    *,
    has_ratio: bool,
) -> dict[str, list[str]] | None:
    if not bi_segment_filter:
        return None
    norm_seg = _normalize_bi_filters(bi_segment_filter)
    if not has_ratio:
        return norm_seg or None
    return {"Region": list(norm_seg["Region"])} if "Region" in norm_seg else None


def _pick_annual_entry(
    entries: Sequence[tuple[int | None, dict[str, list[str]], ToolResult]],
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    preferred_filters: dict[str, list[str]] | None,
    fallback_last: bool = False,
) -> ToolResult:
    if preferred_filters is not None:
        for _y, filters, res in entries:
            if filters == preferred_filters:
                return _enrich_bi_coverage(res, bi_invocations)
    for _y, filters, res in entries:
        if "Channel" not in filters:
            return _enrich_bi_coverage(res, bi_invocations)
    return _enrich_bi_coverage((entries[-1] if fallback_last else entries[0])[2], bi_invocations)


def _find_describe_dataset_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
) -> ToolResult | None:
    for tool, _args, res in bi_invocations:
        resolved = tool or (res.evidence[0].tool if res.evidence else "")
        if resolved == "describe_dataset":
            return _enrich_bi_coverage(res, bi_invocations)
    return None


def _select_annual_bi_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    violation_year: int | None,
    bi_segment_filter: Mapping[str, Sequence[str]] | None = None,
    has_ratio: bool = False,
) -> ToolResult | None:
    if not bi_invocations:
        return None
    target_year = violation_year - 1 if violation_year is not None else None
    agg_entries: list[tuple[int | None, dict[str, list[str]], ToolResult]] = []
    for tool, args, res in bi_invocations:
        resolved_tool, start, end, filters = _extract_bi_scope_meta(tool, args, res)
        if resolved_tool == "aggregate_metric":
            agg_entries.append(
                (_full_year_of_period(start, end), _normalize_bi_filters(filters), res)
            )
    pref = _resolve_preferred_annual_filters(bi_segment_filter, has_ratio=has_ratio)
    if target_year is not None:
        target_entries = [e for e in agg_entries if e[0] == target_year]
        if target_entries:
            return _pick_annual_entry(target_entries, bi_invocations, preferred_filters=pref)
        if target_year < 2025 or target_year >= 2026:
            described = _find_describe_dataset_result(bi_invocations)
            if described is not None:
                return described
    full_year = [e for e in agg_entries if e[0] is not None]
    if full_year:
        return _pick_annual_entry(
            full_year, bi_invocations, preferred_filters=pref, fallback_last=True
        )
    if agg_entries:
        return _pick_annual_entry(agg_entries, bi_invocations, preferred_filters=pref)
    return _enrich_bi_coverage(bi_invocations[0][2], bi_invocations)


def _select_segment_bi_result(
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    annual_result: ToolResult | None = None,
) -> ToolResult | None:
    if not bi_invocations:
        return None
    agg_entries: list[tuple[int | None, dict[str, Any], ToolResult]] = []
    for tool, args, res in bi_invocations:
        resolved_tool, start, end, filters = _extract_bi_scope_meta(tool, args, res)
        if resolved_tool == "aggregate_metric":
            agg_entries.append((_full_year_of_period(start, end), filters, res))
    if not agg_entries:
        return None
    predicates = (
        lambda y, f, _r: y is None and bool(f),
        lambda y, _f, _r: y is None,
        lambda _y, f, r: bool(f) and r is not annual_result,
        lambda _y, _f, r: r is not annual_result,
    )
    for predicate in predicates:
        for year, filters, res in agg_entries:
            if predicate(year, filters, res):
                return res
    return agg_entries[0][2]


__all__ = [
    "_InvocationContext",
    "_QueryCues",
    "_detect_query_cues",
    "_enrich_bi_coverage",
    "_extract_bi_scope_meta",
    "_full_year_of_period",
    "_merge_legal_results",
    "_normalize_bi_filters",
    "_prepare_invocations",
    "_requests_ewallet_limit_verdict",
    "_scope_tool_result_to_run",
    "_select_annual_bi_result",
    "_select_segment_bi_result",
    "_topological_waves",
]
