"""Deterministic ExecutionPlan construction, rule selection, and Decomposer entrypoint."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast, get_args

from evidence_route.bi import extract_ratio_denominator_spec
from evidence_route.contracts import (
    ArgBinding,
    ExecutionPlan,
    KnownRuleId,
    LLMClient,
    LLMMessage,
    RuleInputSlot,
    RuleStep,
    SpecialistAgentName,
    SubTask,
)
from evidence_route.legal.query import build_legal_subqueries
from evidence_route.planning import models as _pm
from evidence_route.planning.bi_plan import _build_bi_subtasks
from evidence_route.planning.llm_sanitize import _parse_plan_draft, _sanitize_llm_plan
from evidence_route.planning.premises import extract_premises
from evidence_route.shared.json_utils import is_replay_miss_error, serialize_llm_raw_output
from evidence_route.shared.text_norm import fold_ascii

_KNOWN_RULES: frozenset[str] = frozenset(get_args(KnownRuleId))

_DECOMPOSER_SYSTEM_PROMPT = (
    "You are the EvidenceRoute query decomposer. Convert the sanitized query and authorized "
    "specialist agents into a DraftExecutionPlan(intent, subtasks, rule_id, rule_steps).\n"
    "Strict rules:\n"
    "- Emit subtasks ONLY for agents listed in authorized_agents.\n"
    "- receipt: tool='receipt_get', args={'receipt_id': rid} ONLY for attached_receipt_ids.\n"
    "- legal: tool='legal_lookup', args={'query': <pure statutory rule query 3..300 chars in "
    "Vietnamese V76/L91 statutory terms, NO receipt IDs, NO personal pronouns>, 'top_k': 5}. "
    "Split multi-topic questions into up to 3 focused queries.\n"
    "- bi: exact args only; ISO 'YYYY-MM-DD' half-open [start, end).\n"
    "  describe_dataset: {}; aggregate_metric: {'metric_id':'Revenue','start':...,'end':...,"
    "'filters':{...}};\n"
    "  compare_periods: {'metric_id':'Revenue','previous_start':...,'previous_end':...,"
    "'current_start':...,'current_end':...,'filters':{...}};\n"
    "  breakdown_change: compare_periods args + 'dimension':'Region'|'Channel'|'Product'.\n"
    "  'filters' (optional): Region(North,Central,South), Channel(EWallet,BankTransfer,Card), "
    "Product(Enterprise,Subscription,POS).\n"
    "- Never compute dates/ratios/limits/fines. When bi/legal needs receipt issued_date or "
    "payment_method, omit unknown dates and emit depends_on=[rec_id] + bindings(target_arg="
    "'period_bounds'|'filters.Channel'|'rule_topic', source_subtask_id=rec_id, source_field="
    "'issued_date'|'payment_method', transform='month_bounds'|'year_bounds'|"
    "'prior_calendar_year_bounds'|'to_bi_channel'|'to_legal_rule_topic').\n"
    "- For dpl_cross_border_penalty_cap in year Y, ALWAYS include prior-year bi "
    "aggregate_metric [Y-1-01-01, Y-01-01) (or prior_calendar_year_bounds binding).\n"
    "- Emit rule_steps=[RuleStep(step_id, rule_id, inputs={slot: subtask_id})] per rule "
    "without mixing two receipts; set rule_id=rule_steps[0].rule_id or null: "
    "'ewallet_monthly_limit', 'dpl_cross_border_penalty_cap', "
    "'receipt_to_segment_revenue_ratio'."
)


def _select_rule_ids(
    cleaned: str, agents: Sequence[SpecialistAgentName], premises: _pm.ExtractedPremises
) -> list[KnownRuleId]:
    folded, aset, rules = fold_ascii(cleaned), set(agents), list[KnownRuleId]()
    if "receipt" in aset and "legal" in aset and not premises.cash_prohibition_ask:
        if _pm._EWALLET_LIMIT_CUE_RE.search(folded):
            rules.append("ewallet_monthly_limit")
    if "bi" in aset and "legal" in aset:
        if _pm._PENALTY_CUE_RE.search(folded) or premises.violation_year is not None:
            rules.append("dpl_cross_border_penalty_cap")
    if "receipt" in aset and "bi" in aset:
        rs = extract_ratio_denominator_spec(cleaned)
        if (rs is not None and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded):
            rules.append("receipt_to_segment_revenue_ratio")
    return rules


def _select_rule_id(
    cleaned: str, agents: Sequence[SpecialistAgentName], premises: _pm.ExtractedPremises
) -> KnownRuleId | None:
    rules = _select_rule_ids(cleaned, agents, premises)
    return rules[0] if rules else None


def _is_prior(s: SubTask) -> bool:
    return any(b.transform == "prior_calendar_year_bounds" for b in s.bindings)


def _ratio_bi(
    r: str, bis: Sequence[SubTask], by_id: dict[str, SubTask], sp: Any, psp: Any
) -> SubTask | None:
    ok = [
        s
        for s in bis
        if not _is_prior(s) and _pm._subtask_receipt_lineage((r, s.subtask_id), by_id) <= {r}
    ]
    aggs = [s for s in ok if s.tool == "aggregate_metric"]
    return (
        next((s for s in ok if r in s.depends_on), None)
        or next((s for s in aggs if (s.args.get("start"), s.args.get("end")) == sp), None)
        or next((s for s in aggs if (s.args.get("start"), s.args.get("end")) != psp), None)
        or (aggs[0] if aggs else (ok[0] if ok else None))
    )


def _rule_pairs(
    rid: KnownRuleId, by_id: dict[str, SubTask], sp: Any, psp: Any
) -> list[dict[RuleInputSlot, str]]:
    recs = [s.subtask_id for s in by_id.values() if s.agent == "receipt"]
    legs = [s.subtask_id for s in by_id.values() if s.agent == "legal"]
    bis = [s for s in by_id.values() if s.agent == "bi"]
    lin = _pm._subtask_receipt_lineage
    if rid == "ewallet_monthly_limit":
        return [
            {"receipt": r, "legal": lid}
            for r in recs
            if (lid := next((x for x in legs if len(lin((r, x), by_id)) <= 1), None))
        ]
    if rid == "dpl_cross_border_penalty_cap":
        aggs = [s for s in bis if s.tool == "aggregate_metric"]
        pbis = (
            [s for s in bis if _is_prior(s)]
            or [s for s in aggs if (s.args.get("start"), s.args.get("end")) == psp]
            or (aggs[-1:] or bis[:1])
        )
        return [
            {"bi": b.subtask_id, "legal": lid}
            for b in pbis
            if (lid := next((x for x in legs if len(lin((b.subtask_id, x), by_id)) <= 1), None))
        ]
    return [
        {"receipt": r, "bi": b.subtask_id} for r in recs if (b := _ratio_bi(r, bis, by_id, sp, psp))
    ]


def _build_rule_steps(
    rids: Sequence[KnownRuleId],
    tasks: Sequence[SubTask],
    premises: _pm.ExtractedPremises,
    cleaned: str,
) -> tuple[RuleStep, ...]:
    if not rids or not tasks:
        return ()
    by_id = {s.subtask_id: s for s in tasks}
    rs = (
        extract_ratio_denominator_spec(cleaned)
        if any(s.agent == "receipt" for s in tasks)
        else None
    )
    sp = (
        (rs.period_start, rs.period_end)
        if rs and rs.has_explicit_period and rs.period_start and rs.period_end
        else None
    )
    vy = premises.violation_year
    psp = (f"{vy - 1:04d}-01-01", f"{vy:04d}-01-01") if vy is not None else None
    out, seen = list[RuleStep](), set[tuple[str, tuple[tuple[str, str], ...]]]()
    for rid in rids:
        for inp in _rule_pairs(rid, by_id, sp, psp):
            key = (rid, tuple(sorted(inp.items())))
            if key not in seen and len(_pm._subtask_receipt_lineage(inp.values(), by_id)) <= 1:
                seen.add(key)
                out.append(RuleStep(step_id=f"step_{len(out) + 1}", rule_id=rid, inputs=inp))
    return tuple(out)


def _build_receipt_subtasks(
    cleaned: str, attached_receipt_ids: Sequence[str], agent_set: set[SpecialistAgentName]
) -> list[SubTask]:
    attached = _pm._valid_attached_receipt_ids(attached_receipt_ids)
    explicit = [rid.lower() for rid in _pm._RECEIPT_ID_INLINE_RE.findall(cleaned)]
    targets = [r for r in attached if r.lower() in explicit] if explicit else attached
    cap = max(1, 8 - ("bi" in agent_set) - ("legal" in agent_set))
    return [
        SubTask(subtask_id=f"rec_{i}", agent="receipt", tool="receipt_get", args={"receipt_id": r})
        for i, r in enumerate(targets[:cap], 1)
    ]


def _build_legal_subtasks(cleaned: str, *, budget: int) -> list[SubTask]:
    if budget <= 0:
        return []
    qs = list(build_legal_subqueries(cleaned, max_queries=3, remaining_step_budget=budget))
    folded = fold_ascii(cleaned)
    if (
        "danh gia tac dong xu ly" in folded
        and "xuyen bien gioi" in folded
        and len(qs) < min(3, budget)
    ):
        dpia = (
            "L91 lập lưu trữ gửi hồ sơ đánh giá tác động xử lý dữ liệu cá nhân kể từ ngày đầu tiên"
        )
        if dpia not in qs:
            qs.append(dpia)
    if not qs:
        qs = [_pm._rewrite_generic_legal_query(cleaned)]
    return [
        SubTask(
            subtask_id=f"legal_{i}",
            agent="legal",
            tool="legal_lookup",
            args={"query": q, "top_k": 5},
        )
        for i, q in enumerate(qs, 1)
    ]


def _build_deterministic_plan(
    cleaned: str,
    agents: Sequence[SpecialistAgentName],
    attached_receipt_ids: Sequence[str],
    premises: _pm.ExtractedPremises,
) -> ExecutionPlan:
    aset = set(agents)
    recs = _build_receipt_subtasks(cleaned, attached_receipt_ids, aset) if "receipt" in aset else []
    bis: list[SubTask] = []
    if "bi" in aset:
        bis = _build_bi_subtasks(
            cleaned,
            premises,
            has_receipt="receipt" in aset,
            has_legal="legal" in aset,
            receipt_subtask_ids=[t.subtask_id for t in recs],
        )
        if "legal" in aset and bis:
            bis = bis[: max(1, 8 - len(recs) - 1)]
    rem = max(0, 8 - len(recs) - len(bis))
    legs = _build_legal_subtasks(cleaned, budget=rem) if "legal" in aset else []
    folded = fold_ascii(cleaned)
    dpl_only = bool(
        _pm._PENALTY_CUE_RE.search(folded) and not _pm._EWALLET_LIMIT_CUE_RE.search(folded)
    )
    if len(recs) == 1 and legs and premises.payment_method_override is None and not dpl_only:
        rid0 = recs[0].subtask_id
        tb = ArgBinding(
            target_arg="rule_topic",
            source_subtask_id=rid0,
            source_field="payment_method",
            transform="to_legal_rule_topic",
        )
        legs[0] = legs[0].model_copy(update={"depends_on": [rid0], "bindings": (tb,)})
    subtasks = [*recs, *legs, *bis][:8]
    rids = _select_rule_ids(cleaned, agents, premises)
    steps = _build_rule_steps(rids, subtasks, premises, cleaned)
    rule_id = steps[0].rule_id if steps else (rids[0] if rids else None)
    intent = premises.scenario_hint or ("_".join(agents) if agents else "empty_plan")
    return ExecutionPlan(intent=intent, subtasks=subtasks, rule_id=rule_id, rule_steps=steps)


class Decomposer:
    """Decomposes sanitized queries into validated ExecutionPlan DAGs and ExtractedPremises."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    async def decompose(
        self,
        query: str,
        agents: Sequence[SpecialistAgentName],
        *,
        attached_receipt_ids: Sequence[str] = (),
        llm_client: LLMClient | None = None,
    ) -> _pm.DecompositionResult:
        """Build an ExecutionPlan DAG and ExtractedPremises from the sanitized query."""
        cleaned = _pm._sanitize_untrusted_query(query)
        premises = extract_premises(query, attached_receipt_ids=attached_receipt_ids)
        det = _build_deterministic_plan(cleaned, agents, attached_receipt_ids, premises)
        client = llm_client if llm_client is not None else self.llm_client
        if client is None or not agents:
            return _pm.DecompositionResult(plan=det, premises=premises, usage=None)
        att = ", ".join(_pm._valid_attached_receipt_ids(attached_receipt_ids)) or "none"
        user = (
            f"Sanitized query: {cleaned}\n"
            f"Authorized agents: {', '.join(agents)}\nAttached receipt IDs: {att}"
        )
        msgs = [
            LLMMessage(role="system", content=_DECOMPOSER_SYSTEM_PROMPT),
            LLMMessage(role="user", content=user),
        ]
        try:
            resp = await client.complete(msgs, tools=None, schema=_pm.DraftExecutionPlan)
        except Exception as exc:
            if is_replay_miss_error(exc):
                return _pm.DecompositionResult(plan=det, premises=premises, usage=None)
            raise
        raw = serialize_llm_raw_output(resp)
        draft = _parse_plan_draft(resp)
        if draft is None:
            return _pm.DecompositionResult(
                plan=det, premises=premises, usage=resp.usage, raw_output_text=raw
            )
        plan = _sanitize_llm_plan(
            draft,
            cleaned=cleaned,
            agents=agents,
            attached_receipt_ids=attached_receipt_ids,
            premises=premises,
            fallback=det,
        )
        if not plan.rule_steps and plan.rule_id in _KNOWN_RULES:
            pref: list[KnownRuleId] = [cast(KnownRuleId, plan.rule_id)]
            pref.extend(r for r in _select_rule_ids(cleaned, agents, premises) if r != pref[0])
            if steps := _build_rule_steps(pref, plan.subtasks, premises, cleaned):
                plan = plan.model_copy(update={"rule_id": steps[0].rule_id, "rule_steps": steps})
        return _pm.DecompositionResult(
            plan=plan, premises=premises, usage=resp.usage, raw_output_text=raw
        )


__all__ = ["Decomposer"]
