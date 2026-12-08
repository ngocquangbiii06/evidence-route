"""LLM ExecutionPlan draft parsing, BI argument canonicalization, and DAG sanitization."""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

import evidence_route.contracts as _c
import evidence_route.contracts.dataflow as _df
from evidence_route.legal import validation as _lv
from evidence_route.legal.query import build_legal_subqueries
from evidence_route.planning import bi_plan as _bp
from evidence_route.planning import models as _pm
from evidence_route.shared.json_utils import parse_llm_json_model
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.tool_registry import BI_ALLOWED_TOOLS

_CMP_KEYS = frozenset({
    "metric_id", "previous_start", "previous_end", "current_start", "current_end", "filters",
})  # fmt: skip
_BI_ARG_KEYS: dict[str, frozenset[str]] = {
    "aggregate_metric": frozenset({"metric_id", "start", "end", "filters"}),
    "compare_periods": _CMP_KEYS, "breakdown_change": _CMP_KEYS | {"dimension"},
}  # fmt: skip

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


def _parse_plan_draft(response: _c.LLMResponse) -> _pm.DraftExecutionPlan | None:
    if isinstance(response.parsed, _c.ExecutionPlan):
        return _pm.DraftExecutionPlan.model_validate(response.parsed.model_dump(mode="json"))
    d = parse_llm_json_model(response, _pm.DraftExecutionPlan)
    return d if d and (d.intent.strip() or d.subtasks or d.rule_steps or d.rule_id) else None


def _merge_bi_filter(filters: dict[str, list[str]], dim_key: Any, raw_vals: Any) -> bool:
    if (dim := _pm._VALID_BI_DIMENSIONS.get(str(dim_key).strip().lower())) is None:
        return False
    vals, vmap = list[str](), _pm._VALID_BI_VALUES[dim]
    for v in raw_vals if isinstance(raw_vals, list) else [raw_vals]:
        if not isinstance(v, str) or (m := vmap.get(v.strip().lower())) is None:
            return False
        vals.append(m) if m not in vals else None
    if not vals or (dim in filters and set(filters[dim]) != set(vals)):
        return False
    return bool(filters.setdefault(dim, vals))


def _apply_bi_arg(
    out: dict[str, Any], flt: dict[str, list[str]], allowed: frozenset[str], key: str, val: Any
) -> bool:
    name = key[:-5] if key.endswith("_date") and key[:-5] in allowed else key
    if name == "filters":
        ok = isinstance(val, dict) and all(_merge_bi_filter(flt, k, v) for k, v in val.items())
        return val is None or ok
    if name not in allowed:
        k_low = str(key).strip().lower()
        return k_low in _pm._VALID_BI_DIMENSIONS and _merge_bi_filter(flt, key, val)
    if name == "metric_id" and isinstance(val, str) and val.strip().lower() == "revenue":
        val = "Revenue"
    elif name == "dimension" and isinstance(val, str):
        val = _pm._VALID_BI_DIMENSIONS.get(val.strip().lower(), val)
    if name in out and out[name] != val:
        return False
    out[name] = val
    return True


def _canonicalize_bi_args(tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
    if tool == "describe_dataset":
        return {} if all(k == "metric_id" for k in args) else None
    if (allowed := _BI_ARG_KEYS.get(tool)) is None:
        return None
    out, flt = dict[str, Any](), dict[str, list[str]]()
    ok = all(_apply_bi_arg(out, flt, allowed, k, v) for k, v in args.items())
    return ({**out, "filters": flt} if flt else out) if ok else None


def _has_iso_dates(args: dict[str, Any], keys: tuple[str, ...]) -> bool:
    r = _pm._ISO_DATE_RE
    return all(isinstance(args.get(k), str) and bool(r.fullmatch(args[k])) for k in keys)


def _date_bound(bs: Sequence[_pm.DraftArgBinding | _c.ArgBinding], key: str) -> bool:
    return any(b.target_arg == key or b.target_arg == "period_bounds" for b in bs)


def _is_valid_bi_args(
    tool: str, args: dict[str, Any], bs: Sequence[_pm.DraftArgBinding | _c.ArgBinding] = ()
) -> bool:
    if tool == "describe_dataset":
        return True
    flt = args.get("filters")
    if args.get("metric_id") != "Revenue" or (flt is not None and not isinstance(flt, dict)):
        return False
    for k, vs in (flt or {}).items():
        ok_v = set(_pm._VALID_BI_VALUES.get(k, {}).values())
        if not (ok_v and isinstance(vs, list) and vs and set(vs) <= ok_v):
            return False
    if tool == "aggregate_metric":
        return all(_date_bound(bs, k) or _has_iso_dates(args, (k,)) for k in ("start", "end"))
    ks = ("previous_start", "previous_end", "current_start", "current_end")
    return tool in ("compare_periods", "breakdown_change") and _has_iso_dates(args, ks) and (
        tool != "breakdown_change" or args.get("dimension") in _pm._VALID_BI_VALUES
    )  # fmt: skip


def _alloc_unique_subtask_id(raw_id: str, used_ids: set[str]) -> str:
    base, cand, n = (raw_id.strip() or "task"), (raw_id.strip() or "task"), 1
    while cand in used_ids:
        cand, n = f"{base}_{n}", n + 1
    used_ids.add(cand)
    return cand


def _dag_can_reach(adj: dict[str, list[str]], start: str, target: str) -> bool:
    if start == target:
        return True
    seen, q = {start}, deque([start])
    while q:
        for nxt in adj.get(q.popleft(), ()):
            if nxt == target:
                return True
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return False


def _is_english_only_legal_query(q: str) -> bool:
    return (
        not _VI_DIACRITIC_RE.search(unicodedata.normalize("NFC", q))
        and not _VI_UNACCENTED_STATUTORY_RE.search(fold_ascii(q))
        and len(_EN_PROSE_WORD_RE.findall(q)) >= 2
    )


_KeptDraft = tuple[_c.SubTask, list[str], list[_pm.DraftArgBinding | _c.ArgBinding]]


def _resolve_id(raw: Any, id_map: dict[str, str]) -> str | None:
    return (id_map.get(raw) or id_map.get(raw.strip())) if isinstance(raw, str) else None


@dataclass
class _DraftSanitizeState:
    cleaned: str
    allowed_agents: set[_c.SpecialistAgentName]
    attached_valid: set[str]
    explicit_ids: set[str]
    premises: _pm.ExtractedPremises
    used_ids: set[str] = field(default_factory=set)
    id_map: dict[str, str] = field(default_factory=dict)
    fb_map: dict[str, str] = field(default_factory=dict)
    rejected_agents: set[str] = field(default_factory=set)
    legal_count: int = 0

    def keep(
        self, task: _pm.DraftSubTask | _c.SubTask, agent: _c.SpecialistAgentName,
        tool: str, args: dict[str, Any],
    ) -> _KeptDraft:  # fmt: skip
        sid = _alloc_unique_subtask_id(task.subtask_id, self.used_ids)
        self.id_map.setdefault(task.subtask_id, sid)
        if s := task.subtask_id.strip():
            self.id_map.setdefault(s, sid)
        st = _c.SubTask(subtask_id=sid, agent=agent, tool=tool, args=args)
        return st, list(task.depends_on), list(task.bindings)

    def append_if_new(self, tasks: list[_c.SubTask], fb: _c.SubTask) -> None:
        m, ids = self.fb_map, {t.subtask_id for t in tasks}
        deps = [m.get(d, d) for d in fb.depends_on]
        binds = tuple(
            b.model_copy(update={"source_subtask_id": m.get(s, s)})
            for b in fb.bindings for s in (b.source_subtask_id,)
        )  # fmt: skip
        same = any((t.tool, t.args, t.bindings) == (fb.tool, fb.args, binds) for t in tasks)
        if same or any(d not in ids for d in deps):
            return
        sid = _alloc_unique_subtask_id(fb.subtask_id, self.used_ids)
        m[fb.subtask_id] = sid
        upd = {"subtask_id": sid, "depends_on": deps, "bindings": binds}
        tasks.append(fb.model_copy(update=upd))


def _sanitize_draft_subtask(
    task: _pm.DraftSubTask | _c.SubTask, state: _DraftSanitizeState
) -> _KeptDraft | None:
    if task.agent == "receipt":
        rid = task.args.get("receipt_id")
        bad = (
            task.tool != "receipt_get" or not isinstance(rid, str)
            or rid not in state.attached_valid
            or bool(state.explicit_ids and rid.lower() not in state.explicit_ids)
        )  # fmt: skip
        return None if bad else state.keep(task, "receipt", "receipt_get", {"receipt_id": rid})
    if task.agent == "legal":
        return _sanitize_legal_subtask(task, state)
    if task.agent != "bi":
        return None
    can = _canonicalize_bi_args(task.tool, task.args) if task.tool in BI_ALLOWED_TOOLS else None
    if can is not None and task.tool == "aggregate_metric" and task.bindings:
        for k in ("start", "end"):
            if _date_bound(task.bindings, k) and not _has_iso_dates(can, (k,)):
                can.pop(k, None)
    if can is None or not _is_valid_bi_args(task.tool, can, task.bindings):
        state.rejected_agents.add("bi")
        return None
    return state.keep(task, "bi", task.tool, can)


def _sanitize_legal_subtask(
    task: _pm.DraftSubTask | _c.SubTask, state: _DraftSanitizeState
) -> _KeptDraft | None:
    if task.tool != "legal_lookup" or state.legal_count >= 3:
        return None
    raw_q = task.args.get("query")
    qt = raw_q.strip() if isinstance(raw_q, str) else ""
    if _is_english_only_legal_query(qt) and not _is_english_only_legal_query(state.cleaned):
        state.rejected_agents.add("legal")
        return None
    bad_l = not (_lv.MIN_QUERY_LENGTH <= len(qt) <= _lv.MAX_QUERY_LENGTH)
    if bad_l or _lv.is_personal_case_query(qt):
        rw = build_legal_subqueries(qt or state.cleaned, max_queries=1, remaining_step_budget=1)
        qt = rw[0] if rw else _pm._rewrite_generic_legal_query(qt or state.cleaned)
    state.legal_count += 1
    return state.keep(task, "legal", "legal_lookup", {"query": qt, "top_k": _lv.MAX_TOP_K})


def _sanitize_bindings(
    st: _c.SubTask, raw_binds: Sequence[_pm.DraftArgBinding | _c.ArgBinding],
    by_id: dict[str, _c.SubTask], id_map: dict[str, str], adj: dict[str, list[str]],
    deps: list[str],
) -> tuple[_c.ArgBinding, ...]:  # fmt: skip
    out, seen, has_b, has_se = list[_c.ArgBinding](), set[str](), False, False
    for rb in raw_binds:
        src = _resolve_id(rb.source_subtask_id, id_map)
        if not src or src not in by_id or src == st.subtask_id:
            continue
        try:
            b = _c.ArgBinding.model_validate({**rb.model_dump(), "source_subtask_id": src})
        except ValidationError:
            continue
        is_b, is_se = b.target_arg == "period_bounds", b.target_arg in ("start", "end")
        if (
            st.tool == "describe_dataset"
            or (st.agent == "bi" and (is_b or is_se) and st.tool != "aggregate_metric")
            or b.source_field not in _df.AGENT_SOURCE_FIELDS[by_id[src].agent]
            or b.target_arg not in _df.AGENT_TARGET_ARGS[st.agent] or b.target_arg in seen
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


def _rebuild_acyclic_depends_on(kept: list[_KeptDraft], id_map: dict[str, str]) -> list[_c.SubTask]:
    by_id = {st.subtask_id: st for st, _, _ in kept}
    adj, tasks = {sid: list[str]() for sid in by_id}, list[_c.SubTask]()
    for st, raw_deps, raw_binds in kept:
        deps, sid = list[str](), st.subtask_id
        for rd in raw_deps:
            d = _resolve_id(rd, id_map)
            if d in by_id and d != sid and d not in deps and not _dag_can_reach(adj, sid, d):
                adj[d].append(sid)
                deps.append(d)
        binds = _sanitize_bindings(st, raw_binds, by_id, id_map, adj, deps)
        tasks.append(
            st.model_copy(update={"depends_on": deps, "bindings": binds}) if (deps or binds) else st
        )
    return tasks


def _fill_missing_agent_coverage(
    tasks: list[_c.SubTask], fallback: _c.ExecutionPlan, state: _DraftSanitizeState
) -> None:
    present = {t.agent for t in tasks}
    for fb in fallback.subtasks:
        if len(tasks) >= 8:
            break
        if (fb.agent in present and fb.agent not in state.rejected_agents) or (
            fb.agent == "legal" and sum(1 for t in tasks if t.agent == "legal") >= 3
        ):
            continue
        state.append_if_new(tasks, fb)


def _restore_prior_year_dpl_bi(
    tasks: list[_c.SubTask], fallback: _c.ExecutionPlan, state: _DraftSanitizeState
) -> None:
    vy = state.premises.violation_year
    if not (
        "bi" in state.allowed_agents and "legal" in state.allowed_agents and vy is not None
        and "violation_year" not in state.premises.missing_premise_keys
        and _pm._PENALTY_CUE_RE.search(fold_ascii(state.cleaned))
    ):  # fmt: skip
        return
    py, ps, pe = vy - 1, f"{vy - 1:04d}-01-01", f"{vy:04d}-01-01"
    if any(
        t.agent == "bi" and t.tool == "aggregate_metric"
        and (t.args.get("start"), t.args.get("end")) == (ps, pe) for t in tasks
    ):  # fmt: skip
        return
    for fb in (f for f in fallback.subtasks if f.agent == "bi"):
        if len(tasks) >= 8:
            break
        sp = (fb.args.get("start"), fb.args.get("end"))
        is_agg = fb.tool == "aggregate_metric" and sp == (ps, pe)
        if is_agg or (fb.tool == "describe_dataset" and not (2025 <= py < 2026)):
            state.append_if_new(tasks, fb)


_REQUIRED_RULE_SLOTS: dict[str, frozenset[str]] = {
    "ewallet_monthly_limit": frozenset({"receipt"}),
    "dpl_cross_border_penalty_cap": frozenset({"bi"}),
    "receipt_to_segment_revenue_ratio": frozenset({"receipt", "bi"}),
}


def _sanitize_rule_steps(
    raw_steps: Sequence[_pm.DraftRuleStep | _c.RuleStep], by_id: dict[str, _c.SubTask],
    id_map: dict[str, str], allowed_rules: frozenset[str] | None = None,
) -> tuple[_c.RuleStep, ...]:  # fmt: skip
    out, used, seen = list[_c.RuleStep](), set[str](), set[Any]()
    for idx, rs in enumerate(raw_steps, 1):
        inp = {sl: r for sl, s in rs.inputs.items() if (r := _resolve_id(s, id_map)) in by_id and r}
        if len(inp) != len(rs.inputs) or any(by_id[s].agent != sl for sl, s in inp.items()):
            continue
        sid = _alloc_unique_subtask_id(rs.step_id or f"step_{idx}", used)
        try:
            d = {"step_id": sid, "rule_id": rs.rule_id, "inputs": inp}
            step = _c.RuleStep.model_validate(d)
        except ValidationError:
            continue
        if (
            (allowed_rules is not None and step.rule_id not in allowed_rules)
            or not (_REQUIRED_RULE_SLOTS.get(step.rule_id, frozenset()) <= step.inputs.keys())
        ):  # fmt: skip
            continue
        key = (step.rule_id, tuple(sorted(step.inputs.items())))
        if len(_pm._subtask_receipt_lineage(step.inputs.values(), by_id)) <= 1 and key not in seen:
            seen.add(key)
            out.append(step)
    return tuple(out)


def _attach_missing_ch_binds(
    tasks: list[_c.SubTask], fb_bis: Sequence[_c.SubTask], cleaned: str
) -> list[_c.SubTask]:
    rs = _bp.extract_ratio_denominator_spec(cleaned)
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or cleaned
    fb_ch = [f for f in fb_bis if f.tool == "aggregate_metric" and _bp._has_ch_bind(f)]
    if not (
        fb_ch and rs and rs.has_ratio_clause
        and _bp._explicit_same_ch(fold_ascii(r_txt), rs.filters)
    ):  # fmt: skip
        return tasks
    recs = [t.subtask_id for t in tasks if t.agent == "receipt"]
    by_id, out = {t.subtask_id: t for t in tasks}, list[_c.SubTask]()
    adj = {s: [x.subtask_id for x in tasks if s in x.depends_on] for s in by_id}
    for t in tasks:
        if t.agent == "bi" and t.tool == "aggregate_metric" and not _bp._has_ch_bind(t):
            db, sp = _bp._has_db(t), (t.args.get("start"), t.args.get("end"))
            if any(_bp._same_bi_slot(f, db, sp) for f in fb_ch):
                lin = sorted(_pm._subtask_receipt_lineage((t.subtask_id,), by_id))
                src = lin[0] if len(lin) == 1 else (recs[0] if len(recs) == 1 else None)
                if src and not _dag_can_reach(adj, t.subtask_id, src):
                    b = _bp._b("filters.Channel", src, "payment_method", "to_bi_channel")
                    deps = list(dict.fromkeys((*t.depends_on, src)))
                    adj[src].append(t.subtask_id)
                    t = t.model_copy(update={"depends_on": deps, "bindings": (*t.bindings, b)})
        out.append(t)
    return out


def _sanitize_llm_plan(
    draft: _pm.DraftExecutionPlan | _c.ExecutionPlan, *, cleaned: str,
    agents: Sequence[_c.SpecialistAgentName], attached_receipt_ids: Sequence[str],
    premises: _pm.ExtractedPremises, fallback: _c.ExecutionPlan,
) -> _c.ExecutionPlan:  # fmt: skip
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
    fb_bis = [f for f in fallback.subtasks if f.agent == "bi"]
    tasks = _rebuild_acyclic_depends_on(kept, state.id_map)
    tasks = _attach_missing_ch_binds(tasks, fb_bis, cleaned)
    while drop := {
        t.subtask_id for t in tasks if t.agent == "bi" and (
            not _is_valid_bi_args(t.tool, t.args, t.bindings)
            or _bp._bi_drifted(t, fb_bis, cleaned, premises)
        )
    }:  # fmt: skip
        state.rejected_agents.add("bi")
        tasks = [
            t.model_copy(update={
                "depends_on": [d for d in t.depends_on if d not in drop],
                "bindings": tuple(b for b in t.bindings if b.source_subtask_id not in drop),
            }) for t in tasks if t.subtask_id not in drop
        ]  # fmt: skip
    rec = {t.args["receipt_id"]: t.subtask_id for t in tasks if t.agent == "receipt"}
    state.fb_map = {
        f.subtask_id: rec.get(f.args.get("receipt_id", ""), f.subtask_id) for f in fallback.subtasks
    }
    _fill_missing_agent_coverage(tasks, fallback, state)
    _restore_prior_year_dpl_bi(tasks, fallback, state)
    by_id = {st.subtask_id: st for st in tasks}
    allowed = frozenset(_bp._select_rule_ids(cleaned, agents, premises))
    steps = _sanitize_rule_steps(draft.rule_steps, by_id, state.id_map, allowed)
    fb_s = _sanitize_rule_steps(fallback.rule_steps, by_id, state.fb_map, allowed)
    if not steps and fb_s:
        hit = [s for s in fb_s if s.rule_id == draft.rule_id]
        steps = (
            tuple(hit + [s for s in fb_s if s.rule_id != draft.rule_id])
            if draft.rule_id in allowed and hit else (() if draft.rule_id in allowed else fb_s)
        )  # fmt: skip
    elif steps and fb_s and "bi" in state.rejected_agents:
        have = {(s.rule_id, s.inputs.get("receipt")) for s in steps}
        steps = (*steps, *(s for s in fb_s if (s.rule_id, s.inputs.get("receipt")) not in have))
    rid = (
        draft.rule_id if draft.rule_id in allowed
        else (fallback.rule_id if fallback.rule_id in allowed else None)
    )  # fmt: skip
    return _c.ExecutionPlan(
        intent=draft.intent.strip() or fallback.intent, subtasks=tasks,
        rule_id=steps[0].rule_id if steps else rid, rule_steps=steps,
    )  # fmt: skip
