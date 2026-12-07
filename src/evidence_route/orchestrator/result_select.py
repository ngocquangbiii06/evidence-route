"""Pure topological wave scheduling and deterministic legal/BI ToolResult selectors."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from evidence_route.contracts import (
    EvidenceItem,
    ExecutionPlan,
    SubTask,
    ToolResult,
    ToolStatus,
)

_FULL_YEAR_START_RE = re.compile(r"^(\d{4})-01-01\Z")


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


def _normalize_bi_filters(raw_filters: Mapping[str, Any] | None) -> dict[str, list[str]]:
    if not isinstance(raw_filters, Mapping) or not raw_filters:
        return {}
    normalized: dict[str, list[str]] = {}
    for raw_key, raw_val in raw_filters.items():
        if raw_key is None or raw_val is None:
            continue
        key = str(raw_key).strip()
        if not key:
            continue
        if isinstance(raw_val, str):
            items: list[Any] = [raw_val]
        elif isinstance(raw_val, (list, tuple, set, frozenset)):
            items = list(raw_val)
        else:
            items = [raw_val]
        vals = sorted(
            {str(item).strip() for item in items if item is not None and str(item).strip()}
        )
        if vals:
            normalized[key] = vals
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
    if "Region" in norm_seg:
        return {"Region": list(norm_seg["Region"])}
    return None


def _pick_annual_entry(
    entries: Sequence[tuple[int | None, dict[str, list[str]], ToolResult]],
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    preferred_filters: dict[str, list[str]] | None,
    fallback_last: bool = False,
) -> ToolResult:
    if preferred_filters is not None:
        for _year, filters, res in entries:
            if filters == preferred_filters:
                return _enrich_bi_coverage(res, bi_invocations)
    for _year, filters, res in entries:
        if "Channel" not in filters:
            return _enrich_bi_coverage(res, bi_invocations)
    chosen = entries[-1][2] if fallback_last else entries[0][2]
    return _enrich_bi_coverage(chosen, bi_invocations)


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

    preferred_filters = _resolve_preferred_annual_filters(bi_segment_filter, has_ratio=has_ratio)
    if target_year is not None:
        target_entries = [entry for entry in agg_entries if entry[0] == target_year]
        if target_entries:
            return _pick_annual_entry(
                target_entries, bi_invocations, preferred_filters=preferred_filters
            )
        if target_year < 2025 or target_year >= 2026:
            described = _find_describe_dataset_result(bi_invocations)
            if described is not None:
                return described

    full_year_entries = [entry for entry in agg_entries if entry[0] is not None]
    if full_year_entries:
        return _pick_annual_entry(
            full_year_entries,
            bi_invocations,
            preferred_filters=preferred_filters,
            fallback_last=True,
        )
    if agg_entries:
        return _pick_annual_entry(agg_entries, bi_invocations, preferred_filters=preferred_filters)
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

    # Prefer sub-annual / filtered segment metrics over full-year company totals.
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
    "_enrich_bi_coverage",
    "_extract_bi_scope_meta",
    "_full_year_of_period",
    "_merge_legal_results",
    "_normalize_bi_filters",
    "_scope_tool_result_to_run",
    "_select_annual_bi_result",
    "_select_segment_bi_result",
    "_topological_waves",
]
