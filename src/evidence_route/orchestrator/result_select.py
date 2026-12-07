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


__all__ = [
    "_enrich_bi_coverage",
    "_extract_bi_scope_meta",
    "_full_year_of_period",
    "_merge_legal_results",
    "_normalize_bi_filters",
    "_scope_tool_result_to_run",
    "_topological_waves",
]
