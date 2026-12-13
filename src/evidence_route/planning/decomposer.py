"""Deterministic ExecutionPlan construction, rule selection, and Decomposer entrypoint."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any, cast

import evidence_route.contracts as _c
from evidence_route.bi import extract_ratio_denominator_spec
from evidence_route.legal.query import build_legal_subqueries
from evidence_route.planning import llm_sanitize as _ls
from evidence_route.planning import models as _pm
from evidence_route.planning.bi_plan import _build_bi_subtasks, _select_rule_ids
from evidence_route.planning.premises import extract_premises
from evidence_route.shared.json_utils import is_replay_miss_error, serialize_llm_raw_output
from evidence_route.shared.text_norm import fold_ascii

_DECOMPOSER_SYSTEM_PROMPT = (
    "You are the EvidenceRoute query decomposer. Convert the sanitized query and authorized "
    "specialist agents into a DraftExecutionPlan(intent, subtasks, rule_id, rule_steps).\nStrict "
    "rules:\n- Emit subtasks ONLY for agents listed in authorized_agents.\n- receipt: "
    "tool='receipt_get', args={'receipt_id': rid} ONLY for attached_receipt_ids.\n- legal: "
    "tool='legal_lookup', args={'query': <pure statutory rule query 3..300 chars in Vietnamese "
    "V76/L91 statutory terms, NO receipt IDs, NO personal pronouns>, 'top_k': 5}. Split multi-topic"
    " questions into up to 3 focused queries.\n- bi: exact args only; ISO 'YYYY-MM-DD' half-open "
    "[start, end).\n  describe_dataset: {}; aggregate_metric: {'metric_id':'Revenue','start':...,"
    "'end':...,'filters':{...}};\n  compare_periods: {'metric_id':'Revenue','previous_start':...,"
    "'previous_end':...,'current_start':...,'current_end':...,'filters':{...}};\n  "
    "breakdown_change: compare_periods args + 'dimension':'Region'|'Channel'|'Product'.\n  "
    "'filters' (optional): Region(North,Central,South), Channel(EWallet,BankTransfer,Card), "
    "Product(Enterprise,Subscription,POS).\n- Never compute dates/ratios/limits/fines. When "
    "bi/legal needs receipt issued_date or payment_method, omit unknown dates and emit "
    "depends_on=[rec_id] + bindings(target_arg='period_bounds'|'filters.Channel'|'rule_topic', "
    "source_subtask_id=rec_id, source_field='issued_date'|'payment_method', transform="
    "'month_bounds'|'year_bounds'|'prior_calendar_year_bounds'|'to_bi_channel'|"
    "'to_legal_rule_topic').\n- For dpl_cross_border_penalty_cap in year Y, ALWAYS include "
    "prior-year bi aggregate_metric [Y-1-01-01, Y-01-01) (or prior_calendar_year_bounds binding)."
    "\n- Emit rule_steps=[RuleStep(step_id, rule_id, inputs={slot: subtask_id})] per rule without "
    "mixing two receipts; set rule_id=rule_steps[0].rule_id or null: 'ewallet_monthly_limit', "
    "'dpl_cross_border_penalty_cap', 'receipt_to_segment_revenue_ratio'."
)


def _ratio_bi(r: str, bis: Sequence[_c.SubTask], bid: Any, sp: Any, psp: Any) -> _c.SubTask | None:
    ok = [s for s in bis if not any(b.transform == "prior_calendar_year_bounds" for b in s.bindings)
          and _pm._subtask_receipt_lineage((r, s.subtask_id), bid) <= {r}]  # fmt: skip
    aggs = [s for s in ok if s.tool == "aggregate_metric"]
    return (next((s for s in ok if r in s.depends_on), None)
        or next((s for s in aggs if (s.args.get("start"), s.args.get("end")) == sp), None)
        or next((s for s in aggs if (s.args.get("start"), s.args.get("end")) != psp), None)
        or (aggs[0] if aggs else (ok[0] if ok else None)))  # fmt: skip


def _rule_pairs(rid: _c.KnownRuleId, bid: Any, sp: Any, psp: Any) -> list[dict[Any, str]]:
    rs = [s.subtask_id for s in bid.values() if s.agent == "receipt"]
    legs = [s.subtask_id for s in bid.values() if s.agent == "legal"]
    bis, lin = [s for s in bid.values() if s.agent == "bi"], _pm._subtask_receipt_lineage
    if rid == "ewallet_monthly_limit":
        return [{"receipt": r, "legal": x} for r in rs
                if (x := next((y for y in legs if len(lin((r, y), bid)) <= 1), None))]  # fmt: skip
    if rid == "dpl_cross_border_penalty_cap":
        aggs = [s for s in bis if s.tool == "aggregate_metric"]
        pbis = ([s for s in bis if any(b.transform == "prior_calendar_year_bounds"
            for b in s.bindings)] or [s for s in aggs if (s.args.get("start"), s.args.get("end"))
            == psp] or aggs[-1:] or bis[:1])  # fmt: skip
        return [{"bi": s, "legal": x} for s in (b.subtask_id for b in pbis)
                if (x := next((y for y in legs if len(lin((s, y), bid)) <= 1), None))]  # fmt: skip
    return [{"receipt": r, "bi": b.subtask_id} for r in rs
            if (b := _ratio_bi(r, bis, bid, sp, psp))]  # fmt: skip


def _build_rule_steps(
    rids: Sequence[_c.KnownRuleId], tasks: Sequence[_c.SubTask],
    premises: _pm.ExtractedPremises, cleaned: str,
) -> tuple[_c.RuleStep, ...]:  # fmt: skip
    if not rids or not tasks:
        return ()
    by_id, hr = {s.subtask_id: s for s in tasks}, any(s.agent == "receipt" for s in tasks)
    rs = extract_ratio_denominator_spec(cleaned) if hr else None
    sp = (rs.period_start, rs.period_end) if rs and rs.has_explicit_period else None
    vy = premises.violation_year
    psp = (f"{vy - 1:04d}-01-01", f"{vy:04d}-01-01") if vy is not None else None
    out, seen = list[_c.RuleStep](), set[tuple[str, tuple[tuple[str, str], ...]]]()
    for rid in rids:
        for inp in _rule_pairs(rid, by_id, sp, psp):
            key = (rid, tuple(sorted(inp.items())))
            if key not in seen and len(_pm._subtask_receipt_lineage(inp.values(), by_id)) <= 1:
                seen.add(key)
                out.append(_c.RuleStep(step_id=f"step_{len(out) + 1}", rule_id=rid, inputs=inp))
    return tuple(out)


def _build_legal_subtasks(cleaned: str, *, budget: int) -> list[_c.SubTask]:
    if budget <= 0:
        return []
    qs = list(build_legal_subqueries(cleaned, max_queries=3, remaining_step_budget=budget))
    ts = [t.strip(_pm._TOK_STRIP) for t in fold_ascii(cleaned).split() if t.strip(_pm._TOK_STRIP)]
    dpia = "L91 lập lưu trữ gửi hồ sơ đánh giá tác động xử lý dữ liệu cá nhân kể từ ngày đầu tiên"
    hd = any(ts[i : i + 6] == "danh gia tac dong xu ly".split() for i in range(len(ts) - 5))
    hx = any(ts[i : i + 3] == ["xuyen", "bien", "gioi"] for i in range(len(ts) - 2))
    if hd and hx and len(qs) < min(3, budget) and all(q != dpia for q in qs):
        qs.append(dpia)
    st, qs = _c.SubTask, qs or [_pm._rewrite_generic_legal_query(cleaned)]
    return [st(subtask_id=f"legal_{i}", agent="legal", tool="legal_lookup",
               args={"query": q, "top_k": 5}) for i, q in enumerate(qs, 1)]  # fmt: skip


def _build_deterministic_plan(
    cleaned: str, agents: Sequence[_c.SpecialistAgentName],
    attached_receipt_ids: Sequence[str], premises: _pm.ExtractedPremises,
) -> tuple[_c.ExecutionPlan, bool, list[str]]:  # fmt: skip
    aset, att, st = set(agents), _pm._valid_attached_receipt_ids(attached_receipt_ids), _c.SubTask
    hr, hb, hl = "receipt" in aset, "bi" in aset, "legal" in aset
    exp = {rid.lower() for rid in _pm._RECEIPT_ID_INLINE_RE.findall(cleaned)}
    rcap, requested = max(1, 8 - hb - hl), ([r for r in att if r.lower() in exp] if exp else att)
    tgts, omitted = requested[:rcap], hr and len(requested) > rcap
    recs = [st(subtask_id=f"rec_{i}", agent="receipt", tool="receipt_get", args={"receipt_id": r})
            for i, r in enumerate(tgts, 1)] if hr else []  # fmt: skip
    bis = _build_bi_subtasks(cleaned, premises, has_receipt=hr, has_legal=hl,
        receipt_subtask_ids=[t.subtask_id for t in recs]) if hb else []  # fmt: skip
    bis = bis[: max(1, 8 - len(recs) - 1)] if hl and bis else bis
    legs = _build_legal_subtasks(cleaned, budget=max(0, 8 - len(recs) - len(bis))) if hl else []
    rids = _select_rule_ids(cleaned, agents, premises)
    dpl = _pm._PENALTY_CUE_RE.search(fold_ascii(cleaned)) and "ewallet_monthly_limit" not in rids
    if len(recs) == 1 and legs and premises.payment_method_override is None and not dpl:
        tb = _c.ArgBinding(target_arg="rule_topic", source_subtask_id=(rid0 := recs[0].subtask_id),
            source_field="payment_method", transform="to_legal_rule_topic")  # fmt: skip
        legs[0] = legs[0].model_copy(update={"depends_on": [rid0], "bindings": (tb,)})
    subtasks = [*recs, *legs, *bis][:8]
    steps = _build_rule_steps(rids, subtasks, premises, cleaned)
    rid = steps[0].rule_id if steps else (rids[0] if rids else None)
    intent = premises.scenario_hint or "_".join(agents) or "empty_plan"
    plan = _c.ExecutionPlan(intent=intent, subtasks=subtasks, rule_id=rid, rule_steps=steps)
    return plan, omitted, requested


def _append_recs(tasks: list[Any], cls: Any, req: Sequence[str], have: set[str], cap: int) -> None:
    used = {t.subtask_id for t in tasks}
    for rid in [r for r in req if r not in have][: max(0, cap)]:
        sid, a = _ls._alloc_unique_subtask_id(f"rec_{len(have) + 1}", used), {"receipt_id": rid}
        tasks.append(cls(subtask_id=sid, agent="receipt", tool="receipt_get", args=a))
        have.add(rid)


def _trefs(ts: Sequence[Any], st: Sequence[Any] = ()) -> set[str]:
    return ({s for r in st for s in r.inputs.values()} | {d for t in ts for d in t.depends_on}
            | {b.source_subtask_id for t in ts for b in t.bindings})  # fmt: skip


def _trim_subtasks(tasks: Sequence[Any], cap: int, extra_refs: set[str]) -> list[Any]:
    ts = list(tasks)
    while len(ts) > max(0, cap):
        cnt, refs = Counter(t.agent for t in ts), extra_refs | _trefs(ts)
        pool = [i for i, t in enumerate(ts) if cnt[t.agent] > 1] or list(range(len(ts)))
        ts.pop(max(pool, key=lambda i: (ts[i].subtask_id not in refs, cnt[ts[i].agent], i)))
    return ts


def _keep_draft(
    ds: Sequence[_pm.DraftSubTask], aset: set[str], rset: set[str], refs: set[str],
) -> list[_pm.DraftSubTask]:  # fmt: skip
    kept, seen, n_leg = list[_pm.DraftSubTask](), set[str](), 0
    for t in (x for x in ds if x.agent in aset):
        if t.agent == "receipt":
            rid = t.args.get("receipt_id") if t.tool == "receipt_get" else None
            if isinstance(rid, str) and rid in rset and (rid not in seen or t.subtask_id in refs):
                seen.add(rid)
                kept.append(t)
        elif t.agent != "legal" or (t.tool == "legal_lookup" and (n_leg := n_leg + 1) <= 3):
            kept.append(t)
    return kept


def _prepare_llm_draft_receipts(
    draft: _pm.DraftExecutionPlan, agents: Sequence[_c.SpecialistAgentName], req: Sequence[str],
) -> _pm.DraftExecutionPlan:  # fmt: skip
    ds, need = draft.subtasks, {a for a in agents if a != "receipt" or req}
    kept = _keep_draft(ds, set(agents), set(req), refs := _trefs(ds, draft.rule_steps))
    kept = _trim_subtasks(kept, 8 - len(need - {t.agent for t in kept}), refs)
    if "receipt" in need:
        have = {str(t.args["receipt_id"]) for t in kept if t.agent == "receipt"}
        miss_nr = len((need - {"receipt"}) - {t.agent for t in kept})
        _append_recs(kept, _pm.DraftSubTask, req, have, 8 - len(kept) - miss_nr)
    return draft.model_copy(update={"subtasks": kept})


def _sync_plan_subtasks(plan: _c.ExecutionPlan, ts: list[_c.SubTask]) -> _c.ExecutionPlan:
    ids = {t.subtask_id for t in ts}
    clean = [t if (ds := [d for d in t.depends_on if d in ids]) == t.depends_on and len(
        bs := tuple(b for b in t.bindings if b.source_subtask_id in ids)) == len(t.bindings)
        else t.model_copy(update={"depends_on": ds, "bindings": bs}) for t in ts]  # fmt: skip
    rs = tuple(s for s in plan.rule_steps if set(s.inputs.values()) <= ids)
    rid = plan.rule_id if (not rs or any(s.rule_id == plan.rule_id for s in rs)) else rs[0].rule_id
    return plan.model_copy(update={"subtasks": clean, "rule_id": rid, "rule_steps": rs})


def _reconcile_plan_receipts(
    plan: _c.ExecutionPlan, agents: Sequence[_c.SpecialistAgentName], req: Sequence[str],
) -> tuple[_c.ExecutionPlan, bool]:  # fmt: skip
    need, ts = {a for a in agents if a != "receipt" or bool(req)}, list(plan.subtasks)
    if len(ts) > (cap := 8 - len(need - {t.agent for t in ts})):
        ts = _trim_subtasks(ts, cap, _trefs((), plan.rule_steps))
    have = {r for t in ts if t.agent == "receipt"
            and isinstance(r := t.args.get("receipt_id"), str)}  # fmt: skip
    if "receipt" in need:
        miss_o = len((need - {"receipt"}) - {t.agent for t in ts})
        _append_recs(ts, _c.SubTask, req, have, 8 - len(ts) - miss_o)
    plan = _sync_plan_subtasks(plan, ts) if ts != list(plan.subtasks) else plan
    return plan, ("receipt" in need and any(rid not in have for rid in req))


class Decomposer:
    """Decomposes sanitized queries into validated ExecutionPlan DAGs and ExtractedPremises."""

    def __init__(self, llm_client: _c.LLMClient | None = None) -> None:
        self.llm_client = llm_client

    async def decompose(
        self, query: str, agents: Sequence[_c.SpecialistAgentName],
        *, attached_receipt_ids: Sequence[str] = (), llm_client: _c.LLMClient | None = None,
    ) -> _pm.DecompositionResult:  # fmt: skip
        dr, cleaned = _pm.DecompositionResult, _pm._sanitize_untrusted_query(query)
        pm = extract_premises(query, attached_receipt_ids=attached_receipt_ids)
        det, om, req = _build_deterministic_plan(cleaned, agents, attached_receipt_ids, pm)
        client = llm_client if llm_client is not None else self.llm_client
        if client is None or not agents:
            return dr(plan=det, premises=pm, usage=None, omitted_receipts=om)
        att = ", ".join(_pm._valid_attached_receipt_ids(attached_receipt_ids)) or "none"
        m, u = _c.LLMMessage, f"Sanitized query: {cleaned}\nAuthorized agents: {', '.join(agents)}"
        msgs = [m(role="system", content=_DECOMPOSER_SYSTEM_PROMPT),
                m(role="user", content=f"{u}\nAttached receipt IDs: {att}")]  # fmt: skip
        try:
            resp = await client.complete(msgs, tools=None, schema=_pm.DraftExecutionPlan)
        except Exception as exc:
            if is_replay_miss_error(exc):
                return dr(plan=det, premises=pm, usage=None, omitted_receipts=om)
            raise
        raw, draft, usg = serialize_llm_raw_output(resp), _ls._parse_plan_draft(resp), resp.usage
        if draft is None:
            return dr(plan=det, premises=pm, usage=usg, raw_output_text=raw, omitted_receipts=om)
        draft = _prepare_llm_draft_receipts(draft, agents, req)
        plan = _ls._sanitize_llm_plan(draft, cleaned=cleaned, agents=agents,
            attached_receipt_ids=attached_receipt_ids, premises=pm, fallback=det)  # fmt: skip
        plan, om = _reconcile_plan_receipts(plan, agents, req)
        if allowed_r := _select_rule_ids(cleaned, agents, pm):
            pr = plan.rule_id
            pref: list[_c.KnownRuleId] = ([cast(_c.KnownRuleId, pr), *(r for r in allowed_r
                if r != pr)] if pr in allowed_r else list(allowed_r))  # fmt: skip
            ex = _build_rule_steps(pref, plan.subtasks, pm, cleaned)
            if len(steps := _ls._merge_rule_steps(plan.rule_steps, ex)) > len(plan.rule_steps):
                plan = plan.model_copy(update={"rule_id": steps[0].rule_id, "rule_steps": steps})
        return dr(plan=plan, premises=pm, usage=usg, raw_output_text=raw, omitted_receipts=om)


__all__ = ["Decomposer"]
