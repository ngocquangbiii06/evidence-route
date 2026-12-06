"""LLM ExecutionPlan draft parsing, BI argument canonicalization, and DAG sanitization."""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from evidence_route.contracts import ExecutionPlan, LLMResponse, SpecialistAgentName, SubTask
from evidence_route.legal.query import build_legal_subqueries
from evidence_route.legal.validation import (
    MAX_QUERY_LENGTH,
    MAX_TOP_K,
    MIN_QUERY_LENGTH,
    is_personal_case_query,
)
from evidence_route.planning.models import (
    _ISO_DATE_RE,
    _PENALTY_CUE_RE,
    _RECEIPT_ID_INLINE_RE,
    _VALID_BI_DIMENSIONS,
    _VALID_BI_VALUES,
    BIDimension,
    ExtractedPremises,
    _rewrite_generic_legal_query,
    _valid_attached_receipt_ids,
)
from evidence_route.shared.json_utils import parse_llm_json_model
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.tool_registry import BI_ALLOWED_TOOLS

_BI_ALLOWED_TOOLS = BI_ALLOWED_TOOLS
_VALID_RULE_IDS: frozenset[str] = frozenset(
    {
        "ewallet_monthly_limit",
        "dpl_cross_border_penalty_cap",
        "receipt_to_segment_revenue_ratio",
    }
)

_BI_ARG_KEYS: dict[str, frozenset[str]] = {
    "aggregate_metric": frozenset({"metric_id", "start", "end", "filters"}),
    "compare_periods": frozenset(
        {"metric_id", "previous_start", "previous_end", "current_start", "current_end", "filters"}
    ),
    "breakdown_change": frozenset(
        {
            "metric_id",
            "dimension",
            "previous_start",
            "previous_end",
            "current_start",
            "current_end",
            "filters",
        }
    ),
}

_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)
_VI_UNACCENTED_STATUTORY_RE = re.compile(
    r"\b(?:vi\s+dien\s+tu|han\s+muc|du\s+lieu\s+ca\s+nhan|trung\s+gian\s+thanh\s+toan|"
    r"muc\s+phat|xu\s+phat|vi\s+pham|quy\s+dinh|xuyen\s+bien\s+gioi|danh\s+gia\s+tac\s+dong|"
    r"giay\s+phep|ngan\s+hang|thanh\s+toan|nap\s+tien|rut\s+tien|tra\s+lai|so\s+du|"
    r"doanh\s+nghiep|ho\s+kinh\s+doanh|hieu\s+luc|chuyen\s+tiep|dieu\s+\d+|khoan\s+\d+|"
    r"thong\s+tu|nghi\s+dinh|luat\s+bao\s+ve|\bv76\b|\bl91\b)\b"
)
_EN_PROSE_WORD_RE = re.compile(
    r"\b(?:the|for|of|with|from|under|whether|through|between|within|without|into|"
    r"rules?|regulations?|regulatory|statutory|monthly|maximum|minimum|administrative|"
    r"unlawful|transfer|personal|payments?|providers?|intermediary|accounts?|balances?|"
    r"amounts?|individual|users?|acceptors?|customers?|obligations?|exemptions?)\b",
    re.IGNORECASE,
)


def _parse_plan_draft(response: LLMResponse) -> ExecutionPlan | None:
    return parse_llm_json_model(response, ExecutionPlan)


def _canonical_bi_filter(dim_key: Any, raw_vals: Any) -> tuple[BIDimension, list[str]] | None:
    dim = _VALID_BI_DIMENSIONS.get(str(dim_key).strip().lower())
    if dim is None:
        return None
    values = raw_vals if isinstance(raw_vals, list) else [raw_vals]
    canonical: list[str] = []
    for value in values:
        mapped = (
            _VALID_BI_VALUES[dim].get(value.strip().lower()) if isinstance(value, str) else None
        )
        if mapped is None:
            return None
        if mapped not in canonical:
            canonical.append(mapped)
    return (dim, canonical) if canonical else None


def _merge_bi_filter(filters: dict[str, list[str]], dim_key: Any, raw_vals: Any) -> bool:
    parsed = _canonical_bi_filter(dim_key, raw_vals)
    if parsed is None:
        return False
    dim, values = parsed
    if dim in filters and set(filters[dim]) != set(values):
        return False
    filters.setdefault(dim, values)
    return True


def _set_consistent_bi_arg(out: dict[str, Any], name: str, value: Any) -> bool:
    if name in out and out[name] != value:
        return False
    out[name] = value
    return True


def _apply_bi_arg_entry(
    out: dict[str, Any],
    filters: dict[str, list[str]],
    allowed: frozenset[str],
    key: str,
    value: Any,
) -> bool:
    name = key[: -len("_date")] if key.endswith("_date") and key[:-5] in allowed else key
    if name == "filters":
        if value is None:
            return True
        return isinstance(value, dict) and all(
            _merge_bi_filter(filters, fk, fv) for fk, fv in value.items()
        )
    if name == "metric_id" and isinstance(value, str) and value.strip().lower() == "revenue":
        ok = _set_consistent_bi_arg(out, name, "Revenue")
    elif name == "dimension" and isinstance(value, str):
        ok = _set_consistent_bi_arg(
            out, name, _VALID_BI_DIMENSIONS.get(value.strip().lower(), value)
        )
    elif name in allowed:
        ok = _set_consistent_bi_arg(out, name, value)
    elif str(key).strip().lower() in _VALID_BI_DIMENSIONS:
        ok = _merge_bi_filter(filters, key, value)
    else:
        ok = False
    return ok


def _canonicalize_bi_args(tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """Map LLM spellings onto the BI tool contract; None when any key cannot be mapped.

    A filter written outside ``filters`` or with lowercase keys / scalar values is kept as a
    filter, never dropped, so a plan cannot silently widen the segment it computes over. Two
    spellings of one argument must agree, otherwise the subtask is rejected.
    """
    if tool == "describe_dataset":
        # Zero-argument tool: a scoped call means the planner wanted a metric, not metadata.
        return {} if all(key == "metric_id" for key in args) else None
    allowed = _BI_ARG_KEYS.get(tool)
    if allowed is None:
        return None
    out: dict[str, Any] = {}
    filters: dict[str, list[str]] = {}
    for key, value in args.items():
        if not _apply_bi_arg_entry(out, filters, allowed, key, value):
            return None
    if filters:
        out["filters"] = filters
    return out


def _is_valid_bi_filters(filters: Any) -> bool:
    if filters is None:
        return True
    if not isinstance(filters, dict):
        return False
    for dim_key, dim_vals in filters.items():
        if dim_key not in _VALID_BI_VALUES or not isinstance(dim_vals, list) or not dim_vals:
            return False
        allowed = set(_VALID_BI_VALUES[dim_key].values())
        if not all(isinstance(v, str) and v in allowed for v in dim_vals):
            return False
    return True


def _has_iso_dates(args: dict[str, Any], keys: tuple[str, ...]) -> bool:
    return all(isinstance(args.get(k), str) and bool(_ISO_DATE_RE.fullmatch(args[k])) for k in keys)


def _is_valid_bi_args(tool: str, args: dict[str, Any]) -> bool:
    if tool == "describe_dataset":
        return True
    if args.get("metric_id") != "Revenue" or not _is_valid_bi_filters(args.get("filters")):
        return False
    if tool == "aggregate_metric":
        return _has_iso_dates(args, ("start", "end"))
    if tool in ("compare_periods", "breakdown_change"):
        dates_ok = _has_iso_dates(
            args, ("previous_start", "previous_end", "current_start", "current_end")
        )
        return dates_ok and (
            tool != "breakdown_change" or args.get("dimension") in _VALID_BI_VALUES
        )
    return False


def _alloc_unique_subtask_id(raw_id: str, used_ids: set[str]) -> str:
    base = raw_id.strip() or "task"
    candidate = base
    suffix = 1
    while candidate in used_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _dag_can_reach(adj: dict[str, list[str]], start: str, target: str) -> bool:
    if start == target:
        return True
    visited: set[str] = {start}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in adj.get(node, ()):
            if nxt == target:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def _is_english_only_legal_query(query_text: str) -> bool:
    if _VI_DIACRITIC_RE.search(unicodedata.normalize("NFC", query_text)):
        return False
    if _VI_UNACCENTED_STATUTORY_RE.search(fold_ascii(query_text)):
        return False
    return len(_EN_PROSE_WORD_RE.findall(query_text)) >= 2


@dataclass
class _DraftSanitizeState:
    used_ids: set[str] = field(default_factory=set)
    id_map: dict[str, str] = field(default_factory=dict)
    rejected_agents: set[str] = field(default_factory=set)
    legal_count: int = 0

    def keep(
        self,
        task: SubTask,
        *,
        agent: SpecialistAgentName,
        tool: str,
        args: dict[str, Any],
    ) -> tuple[SubTask, list[str]]:
        sid = _alloc_unique_subtask_id(task.subtask_id, self.used_ids)
        self.id_map.setdefault(task.subtask_id, sid)
        return SubTask(subtask_id=sid, agent=agent, tool=tool, args=args), list(task.depends_on)


def _sanitize_draft_subtask(
    task: SubTask,
    state: _DraftSanitizeState,
    *,
    cleaned: str,
    attached_valid: set[str],
    explicit_ids: set[str],
) -> tuple[SubTask, list[str]] | None:
    if task.agent == "receipt":
        rid = task.args.get("receipt_id")
        if (
            task.tool != "receipt_get"
            or not isinstance(rid, str)
            or rid not in attached_valid
            or (explicit_ids and rid.lower() not in explicit_ids)
        ):
            return None
        return state.keep(task, agent="receipt", tool="receipt_get", args={"receipt_id": rid})
    if task.agent == "legal":
        return _sanitize_legal_subtask(task, state, cleaned=cleaned)
    if task.agent == "bi":
        canonical = (
            _canonicalize_bi_args(task.tool, task.args) if task.tool in _BI_ALLOWED_TOOLS else None
        )
        if canonical is None or not _is_valid_bi_args(task.tool, canonical):
            state.rejected_agents.add("bi")
            return None
        return state.keep(task, agent="bi", tool=task.tool, args=canonical)
    return None


def _sanitize_legal_subtask(
    task: SubTask,
    state: _DraftSanitizeState,
    *,
    cleaned: str,
) -> tuple[SubTask, list[str]] | None:
    if task.tool != "legal_lookup" or state.legal_count >= 3:
        return None
    raw_q = task.args.get("query")
    q_text = raw_q.strip() if isinstance(raw_q, str) else ""
    if _is_english_only_legal_query(q_text) and not _is_english_only_legal_query(cleaned):
        state.rejected_agents.add("legal")
        return None
    if not (MIN_QUERY_LENGTH <= len(q_text) <= MAX_QUERY_LENGTH) or is_personal_case_query(q_text):
        rewritten = build_legal_subqueries(
            q_text or cleaned, max_queries=1, remaining_step_budget=1
        )
        q_text = rewritten[0] if rewritten else _rewrite_generic_legal_query(q_text or cleaned)
    state.legal_count += 1
    return state.keep(
        task, agent="legal", tool="legal_lookup", args={"query": q_text, "top_k": MAX_TOP_K}
    )


def _rebuild_acyclic_depends_on(
    kept_entries: list[tuple[SubTask, list[str]]],
    id_map: dict[str, str],
) -> list[SubTask]:
    kept_ids = {st.subtask_id for st, _ in kept_entries}
    adj: dict[str, list[str]] = {sid: [] for sid in kept_ids}
    sanitized_tasks: list[SubTask] = []
    for st, raw_deps in kept_entries:
        valid_deps: list[str] = []
        for raw_dep in raw_deps:
            mapped_dep = id_map.get(raw_dep)
            if (
                mapped_dep is None
                or mapped_dep not in kept_ids
                or mapped_dep == st.subtask_id
                or mapped_dep in valid_deps
                or _dag_can_reach(adj, st.subtask_id, mapped_dep)
            ):
                continue
            adj[mapped_dep].append(st.subtask_id)
            valid_deps.append(mapped_dep)
        sanitized_tasks.append(
            st.model_copy(update={"depends_on": valid_deps}) if valid_deps else st
        )
    return sanitized_tasks


def _fill_missing_agent_coverage(
    sanitized_tasks: list[SubTask],
    fallback: ExecutionPlan,
    state: _DraftSanitizeState,
) -> None:
    present_agents = {t.agent for t in sanitized_tasks}
    for fb_task in fallback.subtasks:
        if len(sanitized_tasks) >= 8:
            break
        if fb_task.agent in present_agents and fb_task.agent not in state.rejected_agents:
            continue
        if fb_task.agent == "legal" and sum(1 for t in sanitized_tasks if t.agent == "legal") >= 3:
            continue
        if any(t.tool == fb_task.tool and t.args == fb_task.args for t in sanitized_tasks):
            continue
        subtask_id = _alloc_unique_subtask_id(fb_task.subtask_id, state.used_ids)
        sanitized_tasks.append(fb_task.model_copy(update={"subtask_id": subtask_id}))


def _restore_prior_year_dpl_bi(
    sanitized_tasks: list[SubTask],
    fallback: ExecutionPlan,
    *,
    cleaned: str,
    allowed_agents: set[SpecialistAgentName],
    premises: ExtractedPremises,
    used_ids: set[str],
) -> None:
    if not (
        "bi" in allowed_agents
        and "legal" in allowed_agents
        and premises.violation_year is not None
        and "violation_year" not in premises.missing_premise_keys
        and _PENALTY_CUE_RE.search(fold_ascii(cleaned))
    ):
        return
    prior_year = premises.violation_year - 1
    prior_start, prior_end = f"{prior_year:04d}-01-01", f"{premises.violation_year:04d}-01-01"
    if any(
        t.agent == "bi"
        and t.tool == "aggregate_metric"
        and t.args.get("start") == prior_start
        and t.args.get("end") == prior_end
        for t in sanitized_tasks
    ):
        return
    for fb_task in fallback.subtasks:
        if len(sanitized_tasks) >= 8:
            break
        if fb_task.agent != "bi":
            continue
        is_prior_agg = (
            fb_task.tool == "aggregate_metric"
            and fb_task.args.get("start") == prior_start
            and fb_task.args.get("end") == prior_end
        )
        is_coverage_desc = fb_task.tool == "describe_dataset" and (
            prior_year < 2025 or prior_year >= 2026
        )
        if not (is_prior_agg or is_coverage_desc):
            continue
        if any(t.tool == fb_task.tool and t.args == fb_task.args for t in sanitized_tasks):
            continue
        subtask_id = _alloc_unique_subtask_id(fb_task.subtask_id, used_ids)
        sanitized_tasks.append(fb_task.model_copy(update={"subtask_id": subtask_id}))


def _sanitize_llm_plan(
    draft: ExecutionPlan,
    *,
    cleaned: str,
    agents: Sequence[SpecialistAgentName],
    attached_receipt_ids: Sequence[str],
    premises: ExtractedPremises,
    fallback: ExecutionPlan,
) -> ExecutionPlan:
    allowed_agents = set(agents)
    attached_valid = set(_valid_attached_receipt_ids(attached_receipt_ids))
    explicit_ids = {rid.lower() for rid in _RECEIPT_ID_INLINE_RE.findall(cleaned)}
    state = _DraftSanitizeState()

    kept_entries: list[tuple[SubTask, list[str]]] = []
    for task in draft.subtasks:
        if task.agent not in allowed_agents:
            continue
        entry = _sanitize_draft_subtask(
            task,
            state,
            cleaned=cleaned,
            attached_valid=attached_valid,
            explicit_ids=explicit_ids,
        )
        if entry is not None:
            kept_entries.append(entry)

    sanitized_tasks = _rebuild_acyclic_depends_on(kept_entries, state.id_map)
    _fill_missing_agent_coverage(sanitized_tasks, fallback, state)
    _restore_prior_year_dpl_bi(
        sanitized_tasks,
        fallback,
        cleaned=cleaned,
        allowed_agents=allowed_agents,
        premises=premises,
        used_ids=state.used_ids,
    )
    rule_id = draft.rule_id if draft.rule_id in _VALID_RULE_IDS else fallback.rule_id
    return ExecutionPlan(
        intent=draft.intent or fallback.intent,
        subtasks=sanitized_tasks,
        rule_id=rule_id,
    )
