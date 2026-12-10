"""LLM ExecutionPlan draft parsing, BI argument canonicalization, and DAG sanitization."""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Sequence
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

_CMP_KEYS = frozenset(
    "metric_id previous_start previous_end current_start current_end filters".split()
)
_BI_ARG_KEYS: dict[str, frozenset[str]] = {
    "aggregate_metric": frozenset({"metric_id", "start", "end", "filters"}),
    "compare_periods": _CMP_KEYS, "breakdown_change": _CMP_KEYS | {"dimension"},
}  # fmt: skip
_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]", re.IGNORECASE
)
_VI_UNACCENTED_STATUTORY_RE = re.compile(
    r"\b(?:vi\s+dien\s+tu|han\s+muc|du\s+lieu\s+ca\s+nhan|trung\s+gian\s+thanh\s+toan|muc\s+phat|xu"
    r"\s+phat|vi\s+pham|quy\s+dinh|xuyen\s+bien\s+gioi|danh\s+gia\s+tac\s+dong|giay\s+phep|ngan\s+h"
    r"ang|thanh\s+toan|nap\s+tien|rut\s+tien|tra\s+lai|so\s+du|doanh\s+nghiep|ho\s+kinh\s+doanh|hie"
    r"u\s+luc|chuyen\s+tiep|dieu\s+\d+|khoan\s+\d+|thong\s+tu|nghi\s+dinh|luat\s+bao\s+ve|\bv76\b|"
    r"\bl91\b)\b"
)
_EN_PROSE_WORD_RE = re.compile(
    r"\b(?:the|for|of|with|from|under|whether|through|between|within|without|into|rules?|regulation"
    r"s?|regulatory|statutory|monthly|maximum|minimum|administrative|unlawful|transfer|personal|pay"
    r"ments?|providers?|intermediary|accounts?|balances?|"
    r"amounts?|individual|users?|acceptors?|customers?|obligations?|exemptions?)\b",
    re.IGNORECASE,
)
_REQUIRED_RULE_SLOTS: dict[str, frozenset[str]] = {
    "ewallet_monthly_limit": frozenset({"receipt"}),
    "dpl_cross_border_penalty_cap": frozenset({"bi"}),
    "receipt_to_segment_revenue_ratio": frozenset({"receipt", "bi"}),
}
_KeptDraft = tuple[_c.SubTask, list[str], list[_pm.DraftArgBinding | _c.ArgBinding]]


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
    same = dim not in filters or set(filters[dim]) == set(vals)
    return bool(vals and same and filters.setdefault(dim, vals))


def _apply_bi_arg(
    out: dict[str, Any], flt: dict[str, list[str]], allowed: frozenset[str], key: str, val: Any
) -> bool:
    name = key[:-5] if key.endswith("_date") and key[:-5] in allowed else key
    if name == "filters":
        ok = isinstance(val, dict) and all(_merge_bi_filter(flt, k, v) for k, v in val.items())
        return val is None or ok
    if name not in allowed:
        k = str(key).strip().lower()
        return k in _pm._VALID_BI_DIMENSIONS and _merge_bi_filter(flt, key, val)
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
    if not (allowed := _BI_ARG_KEYS.get(tool)):
        return None
    out, flt = dict[str, Any](), dict[str, list[str]]()
    ok = all(_apply_bi_arg(out, flt, allowed, k, v) for k, v in args.items())
    return ({**out, "filters": flt} if flt else out) if ok else None


def _has_iso_dates(args: dict[str, Any], keys: tuple[str, ...]) -> bool:
    r = _pm._ISO_DATE_RE
    return all(isinstance(args.get(k), str) and bool(r.fullmatch(args[k])) for k in keys)


def _has_dt_bind(bs: Sequence[_pm.DraftArgBinding | _c.ArgBinding], key: str) -> bool:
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
        return all(_has_dt_bind(bs, x) or _has_iso_dates(args, (x,)) for x in ("start", "end"))
    ks = ("previous_start", "previous_end", "current_start", "current_end")
    ok_dim = tool != "breakdown_change" or args.get("dimension") in _pm._VALID_BI_VALUES
    return tool in _bp._CMP_TOOLS and _has_iso_dates(args, ks) and ok_dim


def _alloc_unique_subtask_id(raw_id: str, used_ids: set[str]) -> str:
    base, cand, n = (raw_id.strip() or "task"), (raw_id.strip() or "task"), 1
    while cand in used_ids:
        cand, n = f"{base}_{n}", n + 1
    used_ids.add(cand)
    return cand


def _dag_can_reach(adj: dict[str, list[str]], start: str, target: str) -> bool:
    seen, q = {start}, deque([start])
    while q:
        if (cur := q.popleft()) == target:
            return True
        nxt = [n for n in adj.get(cur, ()) if n not in seen]
        seen.update(nxt)
        q.extend(nxt)
    return False


def _resolve_id(raw: Any, id_map: dict[str, str]) -> str | None:
    return (id_map.get(raw) or id_map.get(raw.strip())) if isinstance(raw, str) else None


class _DraftSanitizeState:
    def __init__(
        self, cleaned: str, agents: Sequence[_c.SpecialistAgentName],
        attached: Sequence[str], premises: _pm.ExtractedPremises,
    ) -> None:  # fmt: skip
        self.cleaned, self.allowed_agents, self.premises = cleaned, set(agents), premises
        self.attached_valid = set(_pm._valid_attached_receipt_ids(attached))
        self.explicit_ids = {rid.lower() for rid in _pm._RECEIPT_ID_INLINE_RE.findall(cleaned)}
        self.used_ids, self.rejected_agents, self.legal_count = set[str](), set[str](), 0
        self.id_map, self.fb_map = dict[str, str](), dict[str, str]()

    @staticmethod
    def _is_en_legal(q: str) -> bool:
        vi = _VI_DIACRITIC_RE.search(unicodedata.normalize("NFC", q))
        st = _VI_UNACCENTED_STATUTORY_RE.search(fold_ascii(q))
        return not vi and not st and len(_EN_PROSE_WORD_RE.findall(q)) >= 2

    def keep(
        self, task: _pm.DraftSubTask | _c.SubTask, agent: _c.SpecialistAgentName,
        tool: str, args: dict[str, Any],
    ) -> _KeptDraft:  # fmt: skip
        sid = _alloc_unique_subtask_id(task.subtask_id, self.used_ids)
        self.id_map.setdefault(task.subtask_id, sid)
        self.id_map.setdefault(task.subtask_id.strip(), sid) if task.subtask_id.strip() else None
        st = _c.SubTask(subtask_id=sid, agent=agent, tool=tool, args=args)
        return st, list(task.depends_on), list(task.bindings)

    def append_if_new(self, tasks: list[_c.SubTask], fb: _c.SubTask) -> None:
        m, ids = self.fb_map, {t.subtask_id for t in tasks}
        deps = [m.get(d, d) for d in fb.depends_on]
        binds = tuple(
            b.model_copy(update={"source_subtask_id": m.get(s, s)})
            for b in fb.bindings for s in (b.source_subtask_id,)
        )  # fmt: skip
        key = (fb.tool, fb.args, binds)
        if any(d not in ids for d in deps) or any(
            (t.tool, t.args, t.bindings) == key for t in tasks
        ):
            return
        sid = m[fb.subtask_id] = _alloc_unique_subtask_id(fb.subtask_id, self.used_ids)
        upd = {"subtask_id": sid, "depends_on": deps, "bindings": binds}
        tasks.append(fb.model_copy(update=upd))

    def sanitize_legal(self, task: _pm.DraftSubTask | _c.SubTask) -> _KeptDraft | None:
        if task.tool != "legal_lookup" or self.legal_count >= 3:
            return None
        qt = raw_q.strip() if isinstance(raw_q := task.args.get("query"), str) else ""
        if self._is_en_legal(qt) and not self._is_en_legal(self.cleaned):
            self.rejected_agents.add("legal")
            return None
        bad_l = not (_lv.MIN_QUERY_LENGTH <= len(qt) <= _lv.MAX_QUERY_LENGTH)
        if bad_l or _lv.is_personal_case_query(qt):
            rw = build_legal_subqueries(qt or self.cleaned, max_queries=1, remaining_step_budget=1)
            qt = rw[0] if rw else _pm._rewrite_generic_legal_query(qt or self.cleaned)
        self.legal_count += 1
        return self.keep(task, "legal", "legal_lookup", {"query": qt, "top_k": _lv.MAX_TOP_K})

    def sanitize_subtask(self, task: _pm.DraftSubTask | _c.SubTask) -> _KeptDraft | None:
        if task.agent == "receipt":
            rid = task.args.get("receipt_id")
            bad = (
                task.tool != "receipt_get" or not isinstance(rid, str)
                or rid not in self.attached_valid
                or bool(self.explicit_ids and rid.lower() not in self.explicit_ids)
            )  # fmt: skip
            return None if bad else self.keep(task, "receipt", "receipt_get", {"receipt_id": rid})
        if task.agent == "legal":
            return self.sanitize_legal(task)
        if task.agent != "bi":
            return None
        can = _canonicalize_bi_args(task.tool, task.args) if task.tool in BI_ALLOWED_TOOLS else None
        if can is not None and task.tool == "aggregate_metric" and task.bindings:
            for x in ("start", "end"):
                if not _has_iso_dates(can, (x,)) and _has_dt_bind(task.bindings, x):
                    can.pop(x, None)
        if can is None or not _is_valid_bi_args(task.tool, can, task.bindings):
            self.rejected_agents.add("bi")
            return None
        return self.keep(task, "bi", task.tool, can)

    def fill_coverage(self, tasks: list[_c.SubTask], fallback: _c.ExecutionPlan) -> None:
        present = {t.agent for t in tasks}
        for fb in fallback.subtasks:
            dup = fb.agent in present and fb.agent not in self.rejected_agents
            leg_full = fb.agent == "legal" and sum(t.agent == "legal" for t in tasks) >= 3
            if len(tasks) < 8 and not (dup or leg_full):
                self.append_if_new(tasks, fb)

    def restore_prior_dpl_bi(self, tasks: list[_c.SubTask], fallback: _c.ExecutionPlan) -> None:
        vy = self.premises.violation_year
        if not (
            "bi" in self.allowed_agents and "legal" in self.allowed_agents and vy is not None
            and "violation_year" not in self.premises.missing_premise_keys
            and _pm._PENALTY_CUE_RE.search(fold_ascii(self.cleaned))
        ):  # fmt: skip
            return
        py, sp = vy - 1, (f"{vy - 1:04d}-01-01", f"{vy:04d}-01-01")
        if any(
            t.agent == "bi" and t.tool == "aggregate_metric"
            and (t.args.get("start"), t.args.get("end")) == sp for t in tasks
        ):  # fmt: skip
            return
        for fb in (f for f in fallback.subtasks if f.agent == "bi" and len(tasks) < 8):
            f_sp = (fb.args.get("start"), fb.args.get("end"))
            if (fb.tool == "aggregate_metric" and f_sp == sp) or (
                fb.tool == "describe_dataset" and py != 2025
            ):
                self.append_if_new(tasks, fb)

    def sanitize_bindings(
        self, st: _c.SubTask, raw_binds: Sequence[_pm.DraftArgBinding | _c.ArgBinding],
        by_id: dict[str, _c.SubTask], adj: dict[str, list[str]], deps: list[str], r_txt: str,
    ) -> tuple[_c.ArgBinding, ...]:  # fmt: skip
        out, seen, has_b, has_se = list[_c.ArgBinding](), set[str](), False, False
        for rb in raw_binds:
            src = _resolve_id(rb.source_subtask_id, self.id_map)
            if not src or src not in by_id or src == st.subtask_id:
                continue
            try:
                b = _c.ArgBinding.model_validate({**rb.model_dump(), "source_subtask_id": src})
            except ValidationError:
                continue
            is_b, is_se = b.target_arg == "period_bounds", b.target_arg in ("start", "end")
            if st.agent == "bi" and (is_b or is_se) and by_id[src].agent == "receipt":
                want_tr = (
                    _pm.receipt_relative_period_transform(self.cleaned, allow_prior_year=True)
                    if b.transform == "prior_calendar_year_bounds"
                    else _pm.receipt_relative_period_transform(r_txt)
                )
                if want_tr != b.transform:
                    continue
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

    def rebuild_dag(self, kept: list[_KeptDraft]) -> list[_c.SubTask]:
        rs = _bp.extract_ratio_denominator_spec(self.cleaned)
        r_txt = (rs.ratio_clause_text if rs and rs.has_ratio_clause else None) or self.cleaned
        by_id = {st.subtask_id: st for st, _, _ in kept}
        adj, tasks = {sid: list[str]() for sid in by_id}, list[_c.SubTask]()
        for st, raw_deps, raw_binds in kept:
            deps, sid = list[str](), st.subtask_id
            for rd in raw_deps:
                d = _resolve_id(rd, self.id_map)
                if d in by_id and d != sid and d not in deps and not _dag_can_reach(adj, sid, d):
                    adj[d].append(sid)
                    deps.append(d)
            binds = self.sanitize_bindings(st, raw_binds, by_id, adj, deps, r_txt)
            upd = {"depends_on": deps, "bindings": binds}
            tasks.append(st.model_copy(update=upd) if (deps or binds) else st)
        return tasks

    @staticmethod
    def _bi_bind_profile(t: _c.SubTask, rm: dict[str, str]) -> Any:
        if any(b.source_subtask_id not in t.depends_on for b in t.bindings):
            return None
        if (dp := _pm._date_bind_profile(t, rm)) is not None:
            return ("d", dp)
        ch = [b.source_subtask_id for b in t.bindings if b.target_arg == "filters.Channel"]
        rid = rm.get(ch[0]) if len(ch) == 1 else None
        return ("c", rid, t.args.get("start"), t.args.get("end")) if rid else None

    def restore_bound_bi(
        self, tasks: list[_c.SubTask], fb_bis: Sequence[_c.SubTask], rmaps: tuple[Any, Any]
    ) -> None:
        have = {p for t in tasks if t.agent == "bi" and (p := self._bi_bind_profile(t, rmaps[0]))}
        for fb in (f for f in fb_bis if len(tasks) < 8):
            if (p := self._bi_bind_profile(fb, rmaps[1])) and p not in have:
                self.append_if_new(tasks, fb)
                have.add(p)

    def step_fb_map(
        self, fb_tasks: Sequence[_c.SubTask], tasks: Sequence[_c.SubTask]
    ) -> dict[str, str]:
        sm, ids = dict(self.fb_map), {t.subtask_id for t in tasks}
        legs = [t.subtask_id for t in tasks if t.agent == "legal"]
        bis = [t for t in tasks if t.agent == "bi"]
        for f in (x for x in fb_tasks if sm.get(x.subtask_id) not in ids):
            if f.agent == "legal" and legs:
                sm[f.subtask_id] = legs[0]
            elif f.agent == "bi" and bis:
                db, sp = _pm._has_db(f), (f.args.get("start"), f.args.get("end"))
                m = next((t.subtask_id for t in bis if _pm._same_bi_slot(t, db, sp)), None)
                if m := m or (bis[0].subtask_id if len(bis) == 1 else None):
                    sm[f.subtask_id] = m
        return sm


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


def _merge_rule_steps(
    steps: Sequence[_c.RuleStep], extra: Sequence[_c.RuleStep]
) -> tuple[_c.RuleStep, ...]:
    have, used = {(s.rule_id, s.inputs.get("receipt")) for s in steps}, {s.step_id for s in steps}
    return (*steps, *(
        s.model_copy(update={"step_id": _alloc_unique_subtask_id(s.step_id, used)})
        for s in extra if (s.rule_id, s.inputs.get("receipt")) not in have
    ))  # fmt: skip


def _attach_missing_ch_binds(
    tasks: list[_c.SubTask], fb_bis: Sequence[_c.SubTask], cleaned: str
) -> list[_c.SubTask]:
    rs = _bp.extract_ratio_denominator_spec(cleaned)
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or cleaned
    fb_aggs = [f for f in fb_bis if f.tool == "aggregate_metric"]
    exp_ch = _bp._explicit_same_ch(fold_ascii(r_txt), rs.filters if rs else None)
    has_rat = _bp._has_ratio_cue(cleaned, fold_ascii(cleaned), rs)
    recs = [t.subtask_id for t in tasks if t.agent == "receipt"]
    by_id, out = {t.subtask_id: t for t in tasks}, list[_c.SubTask]()
    adj = {s: [x.subtask_id for x in tasks if s in x.depends_on] for s in by_id}
    for t in tasks:
        if t.agent == "bi" and t.tool == "aggregate_metric":
            db, sp = _pm._has_db(t), (t.args.get("start"), t.args.get("end"))
            no_ch = not (isinstance(flt := t.args.get("filters"), dict) and "Channel" in flt)
            slot_fb = [f for f in fb_aggs if _pm._same_bi_slot(f, db, sp)]
            need = bool(slot_fb) and all(_pm._has_ch_bind(f) for f in slot_fb)
            if need and (exp_ch or (no_ch and (has_rat or not db))) and not _pm._has_ch_bind(t):
                lin = sorted(_pm._subtask_receipt_lineage((t.subtask_id,), by_id))
                src = lin[0] if len(lin) == 1 else (recs[0] if len(recs) == 1 else None)
                if src and not _dag_can_reach(adj, t.subtask_id, src):
                    b = _bp._b("filters.Channel", src, "payment_method", "to_bi_channel")
                    adj[src].append(t.subtask_id)
                    deps = list(dict.fromkeys((*t.depends_on, src)))
                    t = t.model_copy(update={"depends_on": deps, "bindings": (*t.bindings, b)})
            if _pm._has_ch_bind(t) and isinstance(flt, dict) and "Channel" in flt:
                nf = {k: list(v) for k, v in flt.items() if k != "Channel"}
                na = {k: v for k, v in t.args.items() if k != "filters"}
                t = t.model_copy(update={"args": {**na, "filters": nf} if nf else na})
        out.append(t)
    return out


def _sanitize_llm_plan(
    draft: _pm.DraftExecutionPlan | _c.ExecutionPlan, *, cleaned: str,
    agents: Sequence[_c.SpecialistAgentName], attached_receipt_ids: Sequence[str],
    premises: _pm.ExtractedPremises, fallback: _c.ExecutionPlan,
) -> _c.ExecutionPlan:  # fmt: skip
    state = _DraftSanitizeState(cleaned, agents, attached_receipt_ids, premises)
    kept = [
        e for t in draft.subtasks
        if t.agent in state.allowed_agents and (e := state.sanitize_subtask(t))
    ]  # fmt: skip
    fb_st = fallback.subtasks
    fb_bis = [f for f in fb_st if f.agent == "bi"]
    fb_rec = {f.subtask_id: str(f.args["receipt_id"]) for f in fb_st if f.agent == "receipt"}
    tasks = _attach_missing_ch_binds(state.rebuild_dag(kept), fb_bis, cleaned)
    rm = {t.subtask_id: str(t.args["receipt_id"]) for t in tasks if t.agent == "receipt"}
    dctx = (cleaned, premises, rm, fb_rec)

    def prune(t: _c.SubTask, drop: set[str]) -> _c.SubTask:
        deps = [d for d in t.depends_on if d not in drop]
        binds = tuple(b for b in t.bindings if b.source_subtask_id not in drop)
        return t.model_copy(update={"depends_on": deps, "bindings": binds})

    while drop := {
        t.subtask_id
        for t in tasks
        if t.agent == "bi"
        and (not _is_valid_bi_args(t.tool, t.args, t.bindings) or _bp._bi_drifted(t, fb_bis, dctx))
    }:
        state.rejected_agents.add("bi")
        tasks = [prune(t, drop) for t in tasks if t.subtask_id not in drop]
    rec = {rid: sid for sid, rid in rm.items()}
    state.fb_map = {s: rec.get(fb_rec.get(s, ""), s) for f in fb_st for s in (f.subtask_id,)}
    state.fill_coverage(tasks, fallback)
    state.restore_bound_bi(tasks, fb_bis, (rm, fb_rec))
    state.restore_prior_dpl_bi(tasks, fallback)
    if (
        "bi" in state.allowed_agents and "bi" in state.rejected_agents
        and len(tasks) < 8 and not any(t.agent == "bi" for t in tasks)
    ):  # fmt: skip
        sid = _alloc_unique_subtask_id("bi_1", state.used_ids)
        tasks.append(_c.SubTask(subtask_id=sid, agent="bi", tool="describe_dataset", args={}))
    by_id = {st.subtask_id: st for st in tasks}
    allowed = frozenset(_bp._select_rule_ids(cleaned, agents, premises))
    steps = _sanitize_rule_steps(draft.rule_steps, by_id, state.id_map, allowed)
    sm = state.step_fb_map(fb_st, tasks)
    fb_s = _sanitize_rule_steps(fallback.rule_steps, by_id, sm, allowed)
    if not steps and fb_s:
        hit = [s for s in fb_s if s.rule_id == draft.rule_id]
        steps = (
            tuple(hit + [s for s in fb_s if s.rule_id != draft.rule_id])
            if draft.rule_id in allowed and hit else (() if draft.rule_id in allowed else fb_s)
        )  # fmt: skip
    elif steps and fb_s:
        steps = _merge_rule_steps(steps, fb_s)
    rid = draft.rule_id if draft.rule_id in allowed else fallback.rule_id
    return _c.ExecutionPlan(
        intent=draft.intent.strip() or fallback.intent, subtasks=tasks,
        rule_id=steps[0].rule_id if steps else (rid if rid in allowed else None), rule_steps=steps,
    )  # fmt: skip
