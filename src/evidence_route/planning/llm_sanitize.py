"""LLM ExecutionPlan draft parsing, BI argument canonicalization, and DAG sanitization."""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, get_args

from pydantic import ValidationError

from evidence_route.contracts import ArgBinding, ExecutionPlan, LLMResponse, RuleStep, SubTask
from evidence_route.contracts import SpecialistAgentName as _AgentName
from evidence_route.contracts.dataflow import AGENT_SOURCE_FIELDS, AGENT_TARGET_ARGS, KnownRuleId
from evidence_route.legal import validation as _lv
from evidence_route.legal.query import build_legal_subqueries
from evidence_route.planning import models as _pm
from evidence_route.shared.json_utils import parse_llm_json_model
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.tool_registry import BI_ALLOWED_TOOLS

_VALID_RULE_IDS: frozenset[str] = frozenset(get_args(KnownRuleId))
_CMP_KEYS = frozenset(
    {"metric_id", "previous_start", "previous_end", "current_start", "current_end", "filters"}
)
_BI_ARG_KEYS: dict[str, frozenset[str]] = {
    "aggregate_metric": frozenset({"metric_id", "start", "end", "filters"}),
    "compare_periods": _CMP_KEYS,
    "breakdown_change": _CMP_KEYS | {"dimension"},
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


def _parse_plan_draft(response: LLMResponse) -> _pm.DraftExecutionPlan | None:
    if isinstance(response.parsed, ExecutionPlan):
        return _pm.DraftExecutionPlan.model_validate(response.parsed.model_dump(mode="json"))
    d = parse_llm_json_model(response, _pm.DraftExecutionPlan)
    return d if d and (d.intent.strip() or d.subtasks or d.rule_steps or d.rule_id) else None


def _merge_bi_filter(filters: dict[str, list[str]], dim_key: Any, raw_vals: Any) -> bool:
    if (dim := _pm._VALID_BI_DIMENSIONS.get(str(dim_key).strip().lower())) is None:
        return False
    vals: list[str] = []
    for v in raw_vals if isinstance(raw_vals, list) else [raw_vals]:
        m = _pm._VALID_BI_VALUES[dim].get(v.strip().lower()) if isinstance(v, str) else None
        if m is None:
            return False
        if m not in vals:
            vals.append(m)
    if not vals or (dim in filters and set(filters[dim]) != set(vals)):
        return False
    filters.setdefault(dim, vals)
    return True


def _apply_bi_arg(
    out: dict[str, Any], flt: dict[str, list[str]], allowed: frozenset[str], key: str, val: Any
) -> bool:
    name = key[:-5] if key.endswith("_date") and key[:-5] in allowed else key
    if name == "filters":
        ok_d = isinstance(val, dict) and all(_merge_bi_filter(flt, k, v) for k, v in val.items())
        return val is None or ok_d
    if name in allowed:
        if name == "metric_id" and isinstance(val, str) and val.strip().lower() == "revenue":
            val = "Revenue"
        elif name == "dimension" and isinstance(val, str):
            val = _pm._VALID_BI_DIMENSIONS.get(val.strip().lower(), val)
        if name in out and out[name] != val:
            return False
        out[name] = val
        return True
    return str(key).strip().lower() in _pm._VALID_BI_DIMENSIONS and _merge_bi_filter(flt, key, val)


def _canonicalize_bi_args(tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
    if tool == "describe_dataset":
        return {} if all(k == "metric_id" for k in args) else None
    if (allowed := _BI_ARG_KEYS.get(tool)) is None:
        return None
    out, flt = dict[str, Any](), dict[str, list[str]]()
    if not all(_apply_bi_arg(out, flt, allowed, k, v) for k, v in args.items()):
        return None
    if flt:
        out["filters"] = flt
    return out


def _has_iso_dates(args: dict[str, Any], keys: tuple[str, ...]) -> bool:
    return all(
        isinstance(args.get(k), str) and bool(_pm._ISO_DATE_RE.fullmatch(args[k])) for k in keys
    )


def _date_bound(bs: Sequence[_pm.DraftArgBinding | ArgBinding], key: str) -> bool:
    return any(b.target_arg == key or b.target_arg == "period_bounds" for b in bs)


def _is_valid_bi_args(
    tool: str, args: dict[str, Any], bs: Sequence[_pm.DraftArgBinding | ArgBinding] = ()
) -> bool:
    if tool == "describe_dataset":
        return True
    flt = args.get("filters")
    if args.get("metric_id") != "Revenue" or (flt is not None and not isinstance(flt, dict)):
        return False
    for k, vs in (flt or {}).items():
        ok_vals = set(_pm._VALID_BI_VALUES.get(k, {}).values())
        if not (ok_vals and isinstance(vs, list) and vs and set(vs) <= ok_vals):
            return False
    if tool == "aggregate_metric":
        return (_date_bound(bs, "start") or _has_iso_dates(args, ("start",))) and (
            _date_bound(bs, "end") or _has_iso_dates(args, ("end",))
        )
    if tool in ("compare_periods", "breakdown_change"):
        dates_ok = _has_iso_dates(
            args, ("previous_start", "previous_end", "current_start", "current_end")
        )
        return dates_ok and (
            tool != "breakdown_change" or args.get("dimension") in _pm._VALID_BI_VALUES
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


_KeptDraft = tuple[SubTask, list[str], list[_pm.DraftArgBinding | ArgBinding]]


def _resolve_id(raw: Any, id_map: dict[str, str]) -> str | None:
    return (id_map.get(raw) or id_map.get(raw.strip())) if isinstance(raw, str) else None


@dataclass
class _DraftSanitizeState:
    cleaned: str
    allowed_agents: set[_AgentName]
    attached_valid: set[str]
    explicit_ids: set[str]
    premises: _pm.ExtractedPremises
    used_ids: set[str] = field(default_factory=set)
    id_map: dict[str, str] = field(default_factory=dict)
    fb_map: dict[str, str] = field(default_factory=dict)
    rejected_agents: set[str] = field(default_factory=set)
    legal_count: int = 0

    def keep(
        self, task: _pm.DraftSubTask | SubTask, agent: _AgentName, tool: str, args: dict[str, Any]
    ) -> _KeptDraft:
        sid = _alloc_unique_subtask_id(task.subtask_id, self.used_ids)
        self.id_map.setdefault(task.subtask_id, sid)
        if s := task.subtask_id.strip():
            self.id_map.setdefault(s, sid)
        st = SubTask(subtask_id=sid, agent=agent, tool=tool, args=args)
        return st, list(task.depends_on), list(task.bindings)

    def append_if_new(self, tasks: list[SubTask], fb_task: SubTask) -> None:
        m, ids = self.fb_map, {t.subtask_id for t in tasks}
        deps = [m.get(d, d) for d in fb_task.depends_on]
        binds = tuple(
            b.model_copy(
                update={"source_subtask_id": m.get(b.source_subtask_id, b.source_subtask_id)}
            )
            for b in fb_task.bindings
        )
        same = any(
            (t.tool, t.args, t.bindings) == (fb_task.tool, fb_task.args, binds) for t in tasks
        )
        if same or any(d not in ids for d in deps):
            return
        sid = _alloc_unique_subtask_id(fb_task.subtask_id, self.used_ids)
        m[fb_task.subtask_id] = sid
        up = {"subtask_id": sid, "depends_on": deps, "bindings": binds}
        tasks.append(fb_task.model_copy(update=up))


def _sanitize_draft_subtask(
    task: _pm.DraftSubTask | SubTask, state: _DraftSanitizeState
) -> _KeptDraft | None:
    if task.agent == "receipt":
        rid = task.args.get("receipt_id")
        bad = (
            task.tool != "receipt_get"
            or not isinstance(rid, str)
            or rid not in state.attached_valid
            or bool(state.explicit_ids and rid.lower() not in state.explicit_ids)
        )
        return None if bad else state.keep(task, "receipt", "receipt_get", {"receipt_id": rid})
    if task.agent == "legal":
        return _sanitize_legal_subtask(task, state)
    if task.agent == "bi":
        canonical = (
            _canonicalize_bi_args(task.tool, task.args) if task.tool in BI_ALLOWED_TOOLS else None
        )
        if canonical is not None and task.tool == "aggregate_metric" and task.bindings:
            for k in ("start", "end"):
                if _date_bound(task.bindings, k) and not _has_iso_dates(canonical, (k,)):
                    canonical.pop(k, None)
        if canonical is None or not _is_valid_bi_args(task.tool, canonical, task.bindings):
            state.rejected_agents.add("bi")
            return None
        return state.keep(task, "bi", task.tool, canonical)
    return None


def _sanitize_legal_subtask(
    task: _pm.DraftSubTask | SubTask, state: _DraftSanitizeState
) -> _KeptDraft | None:
    if task.tool != "legal_lookup" or state.legal_count >= 3:
        return None
    raw_q = task.args.get("query")
    q_text = raw_q.strip() if isinstance(raw_q, str) else ""
    if _is_english_only_legal_query(q_text) and not _is_english_only_legal_query(state.cleaned):
        state.rejected_agents.add("legal")
        return None
    bad_len = not (_lv.MIN_QUERY_LENGTH <= len(q_text) <= _lv.MAX_QUERY_LENGTH)
    if bad_len or _lv.is_personal_case_query(q_text):
        rewritten = build_legal_subqueries(
            q_text or state.cleaned, max_queries=1, remaining_step_budget=1
        )
        q_text = (
            rewritten[0] if rewritten else _pm._rewrite_generic_legal_query(q_text or state.cleaned)
        )
    state.legal_count += 1
    return state.keep(task, "legal", "legal_lookup", {"query": q_text, "top_k": _lv.MAX_TOP_K})


def _sanitize_bindings(
    st: SubTask, raw_binds: Sequence[_pm.DraftArgBinding | ArgBinding], by_id: dict[str, SubTask],
    id_map: dict[str, str], adj: dict[str, list[str]], deps: list[str],
) -> tuple[ArgBinding, ...]:  # fmt: skip
    out, seen, has_b, has_se = list[ArgBinding](), set[str](), False, False
    for rb in raw_binds:
        src = _resolve_id(rb.source_subtask_id, id_map)
        if not src or src not in by_id or src == st.subtask_id:
            continue
        try:
            b = ArgBinding.model_validate({**rb.model_dump(), "source_subtask_id": src})
        except ValidationError:
            continue
        is_b, is_se = b.target_arg == "period_bounds", b.target_arg in ("start", "end")
        if (
            st.tool == "describe_dataset"
            or (st.agent == "bi" and (is_b or is_se) and st.tool != "aggregate_metric")
            or b.source_field not in AGENT_SOURCE_FIELDS[by_id[src].agent]
            or b.target_arg not in AGENT_TARGET_ARGS[st.agent] or b.target_arg in seen
            or (is_b and has_se) or (is_se and has_b)
        ):  # fmt: skip
            continue
        if src not in deps:
            if _dag_can_reach(adj, st.subtask_id, src):
                continue
            adj[src].append(st.subtask_id)
            deps.append(src)
        seen.add(b.target_arg)
        has_b, has_se = has_b or is_b, has_se or is_se
        out.append(b)
    return tuple(out)


def _rebuild_acyclic_depends_on(kept: list[_KeptDraft], id_map: dict[str, str]) -> list[SubTask]:
    by_id = {st.subtask_id: st for st, _, _ in kept}
    adj: dict[str, list[str]] = {sid: [] for sid in by_id}
    tasks: list[SubTask] = []
    for st, raw_deps, raw_binds in kept:
        deps: list[str] = []
        for raw_dep in raw_deps:
            dep = _resolve_id(raw_dep, id_map)
            if dep and dep in by_id and dep != st.subtask_id and dep not in deps:
                if not _dag_can_reach(adj, st.subtask_id, dep):
                    adj[dep].append(st.subtask_id)
                    deps.append(dep)
        binds = _sanitize_bindings(st, raw_binds, by_id, id_map, adj, deps)
        upd = {"depends_on": deps, "bindings": binds}
        tasks.append(st.model_copy(update=upd) if (deps or binds) else st)
    return tasks


def _fill_missing_agent_coverage(
    sanitized_tasks: list[SubTask], fallback: ExecutionPlan, state: _DraftSanitizeState
) -> None:
    present_agents = {t.agent for t in sanitized_tasks}
    for fb_task in fallback.subtasks:
        if len(sanitized_tasks) >= 8:
            break
        if fb_task.agent in present_agents and fb_task.agent not in state.rejected_agents:
            continue
        if fb_task.agent == "legal" and sum(1 for t in sanitized_tasks if t.agent == "legal") >= 3:
            continue
        state.append_if_new(sanitized_tasks, fb_task)


def _restore_prior_year_dpl_bi(
    sanitized_tasks: list[SubTask], fallback: ExecutionPlan, state: _DraftSanitizeState
) -> None:
    vy = state.premises.violation_year
    if not (
        "bi" in state.allowed_agents and "legal" in state.allowed_agents and vy is not None
        and "violation_year" not in state.premises.missing_premise_keys
        and _pm._PENALTY_CUE_RE.search(fold_ascii(state.cleaned))
    ):  # fmt: skip
        return
    py = vy - 1
    ps, pe = f"{py:04d}-01-01", f"{vy:04d}-01-01"
    if any(
        t.agent == "bi" and t.tool == "aggregate_metric"
        and t.args.get("start") == ps and t.args.get("end") == pe
        for t in sanitized_tasks
    ):  # fmt: skip
        return
    for fb in fallback.subtasks:
        if len(sanitized_tasks) >= 8:
            break
        if fb.agent != "bi":
            continue
        is_pa = fb.tool == "aggregate_metric" and fb.args.get("start") == ps
        if (is_pa and fb.args.get("end") == pe) or (
            fb.tool == "describe_dataset" and not (2025 <= py < 2026)
        ):
            state.append_if_new(sanitized_tasks, fb)


_REQUIRED_RULE_SLOTS: dict[str, frozenset[str]] = {
    "ewallet_monthly_limit": frozenset({"receipt"}),
    "dpl_cross_border_penalty_cap": frozenset({"bi"}),
    "receipt_to_segment_revenue_ratio": frozenset({"receipt", "bi"}),
}


def _sanitize_rule_steps(
    raw_steps: Sequence[_pm.DraftRuleStep | RuleStep], by_id: dict[str, SubTask],
    id_map: dict[str, str],
) -> tuple[RuleStep, ...]:  # fmt: skip
    out, used, seen = list[RuleStep](), set[str](), set[tuple[str, tuple[tuple[str, str], ...]]]()
    for idx, rs in enumerate(raw_steps, 1):
        inp = {sl: r for sl, s in rs.inputs.items() if (r := _resolve_id(s, id_map)) in by_id and r}
        if len(inp) != len(rs.inputs) or any(by_id[s].agent != sl for sl, s in inp.items()):
            continue
        sid = _alloc_unique_subtask_id(rs.step_id or f"step_{idx}", used)
        try:
            step = RuleStep.model_validate({"step_id": sid, "rule_id": rs.rule_id, "inputs": inp})
        except ValidationError:
            continue
        if not (_REQUIRED_RULE_SLOTS.get(step.rule_id, frozenset()) <= step.inputs.keys()):
            continue
        key = (step.rule_id, tuple(sorted(step.inputs.items())))
        if len(_pm._subtask_receipt_lineage(step.inputs.values(), by_id)) <= 1 and key not in seen:
            seen.add(key)
            out.append(step)
    return tuple(out)


def _drop_ids(tasks: list[SubTask], drop: set[str]) -> list[SubTask]:
    out: list[SubTask] = []
    for t in tasks:
        if t.subtask_id not in drop:
            deps = [d for d in t.depends_on if d not in drop]
            binds = tuple(b for b in t.bindings if b.source_subtask_id not in drop)
            out.append(t.model_copy(update={"depends_on": deps, "bindings": binds}))
    return out


def _sanitize_llm_plan(
    draft: _pm.DraftExecutionPlan | ExecutionPlan, *, cleaned: str,
    agents: Sequence[_AgentName], attached_receipt_ids: Sequence[str],
    premises: _pm.ExtractedPremises, fallback: ExecutionPlan,
) -> ExecutionPlan:  # fmt: skip
    state = _DraftSanitizeState(
        cleaned=cleaned, allowed_agents=set(agents),
        attached_valid=set(_pm._valid_attached_receipt_ids(attached_receipt_ids)),
        explicit_ids={rid.lower() for rid in _pm._RECEIPT_ID_INLINE_RE.findall(cleaned)},
        premises=premises,
    )  # fmt: skip
    kept = [
        e for t in draft.subtasks
        if t.agent in state.allowed_agents and (e := _sanitize_draft_subtask(t, state))
    ]  # fmt: skip
    tasks = _rebuild_acyclic_depends_on(kept, state.id_map)
    while drop := {
        t.subtask_id for t in tasks
        if t.agent == "bi" and not _is_valid_bi_args(t.tool, t.args, t.bindings)
    }:  # fmt: skip
        state.rejected_agents.add("bi")
        tasks = _drop_ids(tasks, drop)
    rec = {t.args["receipt_id"]: t.subtask_id for t in tasks if t.agent == "receipt"}
    state.fb_map = {
        f.subtask_id: rec.get(f.args.get("receipt_id", ""), f.subtask_id) for f in fallback.subtasks
    }
    _fill_missing_agent_coverage(tasks, fallback, state)
    _restore_prior_year_dpl_bi(tasks, fallback, state)
    by_id = {st.subtask_id: st for st in tasks}
    steps = _sanitize_rule_steps(draft.rule_steps, by_id, state.id_map)
    if not steps and fallback.rule_steps:
        fb_s = _sanitize_rule_steps(fallback.rule_steps, by_id, state.fb_map)
        hit = [s for s in fb_s if s.rule_id == draft.rule_id]
        steps = (
            tuple(hit + [s for s in fb_s if s.rule_id != draft.rule_id])
            if draft.rule_id in _VALID_RULE_IDS and hit
            else (() if draft.rule_id in _VALID_RULE_IDS else fb_s)
        )
    rid = draft.rule_id if draft.rule_id in _VALID_RULE_IDS else fallback.rule_id
    return ExecutionPlan(
        intent=draft.intent.strip() or fallback.intent, subtasks=tasks,
        rule_id=steps[0].rule_id if steps else rid, rule_steps=steps,
    )  # fmt: skip
