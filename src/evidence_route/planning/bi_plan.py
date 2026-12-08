"""Deterministic BI subtask planning (aggregates, comparisons, breakdowns, ratios)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import evidence_route.contracts as _c
from evidence_route.bi import RatioDenominatorSpec, extract_ratio_denominator_spec
from evidence_route.bi.ratio_patterns import WHOLE_COMPANY_RE as _BI_WHOLE_COMPANY_RE
from evidence_route.planning import models as _pm
from evidence_route.planning import periods as _pp
from evidence_route.planning.models import BIDimension, ExtractedPremises
from evidence_route.shared.text_norm import fold_ascii

_WHOLE_COMPANY_RE = re.compile(r"(?:toan\s+cong\s+ty|toan\s+doanh\s+nghiep|\bwhole\s+company\b)")
_NEG_PAREN_EXCLUSION_RE = re.compile(
    r"\([^)]*\b(?:(?:chu\s+)?khong\s+(?:phai|tinh|lay|dung)|not\s+(?:the\s+)?(?:full|whole))\b[^)]*\)"
)
_CH_REF_P = frozenset({
    ("cung", "kenh"), ("dung", "kenh"), ("chinh", "kenh"), ("kenh", "thanh"),
    ("kenh", "cua"), ("kenh", "tuong"), ("cung", "phuong"), ("chinh", "phuong"),
    ("same", "channel"), ("matching", "channel"),
})  # fmt: skip


def _select_rule_ids(
    cleaned: str, agents: Sequence[_c.SpecialistAgentName], premises: ExtractedPremises
) -> list[_c.KnownRuleId]:
    folded, aset, rules = fold_ascii(cleaned), set(agents), list[_c.KnownRuleId]()
    if (
        "receipt" in aset and "legal" in aset and not premises.cash_prohibition_ask
        and _pm._EWALLET_LIMIT_CUE_RE.search(folded)
    ):  # fmt: skip
        rules.append("ewallet_monthly_limit")
    if "bi" in aset and "legal" in aset and (
        _pm._PENALTY_CUE_RE.search(folded) or premises.violation_year is not None
    ):  # fmt: skip
        rules.append("dpl_cross_border_penalty_cap")
    if "receipt" in aset and "bi" in aset:
        rs = extract_ratio_denominator_spec(cleaned)
        if (rs is not None and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded):
            rules.append("receipt_to_segment_revenue_ratio")
    return rules


def _b(t: Any, s: str, f: Any, tr: _c.BindingTransform) -> _c.ArgBinding:
    return _c.ArgBinding(target_arg=t, source_subtask_id=s, source_field=f, transform=tr)


def _ch_pairs(folded: str, flt: dict[str, list[str]] | None) -> set[tuple[str, str]] | None:
    if (flt and "Channel" in flt) or _WHOLE_COMPANY_RE.search(folded):
        return None
    toks = [t.strip(_pm._TOK_STRIP) for t in folded.split() if t.strip(_pm._TOK_STRIP)]
    pairs = set(zip(toks, toks[1:], strict=False))
    bad = ("moi", "kenh") in pairs or ("tat", "ca") in pairs or ("all", "channels") in pairs
    return None if bad else pairs


def _explicit_same_ch(folded: str, flt: dict[str, list[str]] | None) -> bool:
    return (pairs := _ch_pairs(folded, flt)) is not None and bool(pairs & _CH_REF_P)


def _needs_ch(folded: str, flt: dict[str, list[str]] | None) -> bool:
    pairs = _ch_pairs(folded, flt)
    return pairs is not None and (
        bool(pairs & _CH_REF_P) or (not flt and not _BI_WHOLE_COMPANY_RE.search(folded))
    )


def _agg_dedupe_key(args: dict[str, Any], binds: Sequence[_c.ArgBinding] = ()) -> Any:
    f = args.get("filters")
    fk = tuple((k, tuple(v)) for k, v in sorted(f.items())) if isinstance(f, dict) and f else ()
    bk = tuple((x.target_arg, x.source_subtask_id, x.source_field, x.transform) for x in binds)
    return str(args.get("start", "")), str(args.get("end", "")), fk, bk


def _clauses_to_aggs(
    clauses: Sequence[str], premises: ExtractedPremises, *,
    exclude: set[tuple[str, str]] | None = None, distinct: bool = False,
    require_metric: bool = False, skip_cmp: bool = False,
) -> list[dict[str, Any]]:  # fmt: skip
    exc, out = exclude or set(), list[dict[str, Any]]()
    for cl in clauses:
        if (require_metric and not _pm._BI_METRIC_WORD_RE.search(cl)) or (
            skip_cmp and (_pm._BREAKDOWN_CUE_RE.search(cl) or _pm._COMPARE_CUE_RE.search(cl))
        ):
            continue
        raw_ps = _pp._extract_periods(cl)
        if not (ps := _pp._distinct_period_spans(raw_ps) if distinct else raw_ps):
            continue
        flt = _pp._extract_bi_segment_filter(cl)
        if flt is None and not _WHOLE_COMPANY_RE.search(cl) and premises.bi_segment_filter:
            flt = dict(premises.bi_segment_filter)
        out.extend(
            _revenue_agg_args(s.start, s.end, flt, sort_filters=True)
            for s in ps if (s.start, s.end) not in exc
        )  # fmt: skip
    return out


def _extract_extra_revenue_aggregates(
    cleaned: str, premises: ExtractedPremises, *, ratio_clause_text: str | None
) -> list[dict[str, Any]]:
    text = cleaned
    if ratio_clause_text and (idx := cleaned.find(ratio_clause_text)) != -1:
        text = cleaned[:idx] + " ; " + cleaned[idx + len(ratio_clause_text) :]
    stripped = _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(text))
    clauses = [c.strip() for c in re.split(r"[;?!\n]+", stripped) if c.strip()]
    return _clauses_to_aggs(clauses, premises, require_metric=True)


def _split_bi_clauses(cleaned: str) -> list[str]:
    raw = re.split(
        r"[;?!\n]+|(?<!\bvs)(?<!\d)\.\s+|\(\s*\d{1,2}\s*\)|"
        r",\s*(?:va|dong\s+thoi|ngoai\s+ra|sau\s+do)\b",
        _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(cleaned)),
    )
    return [part.strip(" ,;:.") for part in raw if part.strip(" ,;:.")]


def _select_clause_comparison_periods(
    cleaned: str, periods: Sequence[_pp._PeriodSpan], *, cue_pattern: re.Pattern[str]
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if len(_pp._distinct_period_spans(periods)) > 2:
        for clause in _split_bi_clauses(cleaned):
            if cue_pattern.search(clause):
                if comp := _pp._select_comparison_periods(clause, _pp._extract_periods(clause)):
                    return comp
    return _pp._select_comparison_periods(cleaned, periods)


def _revenue_agg_args(
    start: str | None = None, end: str | None = None,
    filters: dict[str, list[str]] | None = None, *, sort_filters: bool = False,
) -> dict[str, Any]:  # fmt: skip
    args: dict[str, Any] = {"metric_id": "Revenue"}
    if start is not None and end is not None:
        args["start"], args["end"] = start, end
    if filters:
        args["filters"] = (
            {k: list(v) for k, v in sorted(filters.items())} if sort_filters else dict(filters)
        )
    return args


@dataclass
class _BIPlanBuilder:
    cleaned: str
    folded: str
    premises: ExtractedPremises
    periods: Sequence[_pp._PeriodSpan]
    distinct_periods: Sequence[_pp._PeriodSpan]
    wants_describe: bool
    receipt_subtask_ids: tuple[str, ...] = ()
    subtasks: list[_c.SubTask] = field(default_factory=list)
    _seen_agg_keys: set[Any] = field(default_factory=set)

    def add_describe(self) -> None:
        self.add_tool("describe_dataset", {})

    def add_tool(
        self, tool: str, args: dict[str, Any],
        d: Sequence[str] = (), b: tuple[_c.ArgBinding, ...] = (),
    ) -> None:  # fmt: skip
        sid = f"bi_{len(self.subtasks) + 1}"
        self.subtasks.append(_c.SubTask(
            subtask_id=sid, agent="bi", tool=tool, args=args, depends_on=list(d), bindings=b,
        ))  # fmt: skip

    def add_agg(
        self, args: dict[str, Any], d: Sequence[str] = (), b: tuple[_c.ArgBinding, ...] = ()
    ) -> None:
        if (key := _agg_dedupe_key(args, b)) not in self._seen_agg_keys:
            self._seen_agg_keys.add(key)
            self.add_tool("aggregate_metric", args, d, b)

    def add_agg_span(self, s: str, e: str, flt: Any = None, *, sf: bool = False) -> None:
        self.add_agg(_revenue_agg_args(s, e, flt, sort_filters=sf))

    def add_rec_aggs(
        self, period: _c.BindingTransform | None = None, span: tuple[str, str] | None = None,
        flt: dict[str, list[str]] | None = None, ch: bool = False, sf: bool = False,
    ) -> None:  # fmt: skip
        base = _revenue_agg_args(*(span or (None, None)), flt, sort_filters=sf)
        for rid in self.receipt_subtask_ids:
            bs = [*([_b("period_bounds", rid, "issued_date", period)] if period else [])]
            if ch:
                bs.append(_b("filters.Channel", rid, "payment_method", "to_bi_channel"))
            self.add_agg(dict(base), [rid] if bs else (), tuple(bs))


def _add_ratio_target(
    b: _BIPlanBuilder, rs: RatioDenominatorSpec | None, *, fallback_mq: bool
) -> None:
    span, flt, sf = None, b.premises.bi_segment_filter, False
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or b.cleaned
    r_fold = fold_ascii(r_txt)
    if rs is not None and rs.has_explicit_period and rs.period_start and rs.period_end:
        span, flt, sf = (rs.period_start, rs.period_end), rs.filters, True
    elif fallback_mq:
        mq = [p for p in b.periods if p.granularity in ("month", "quarter", "range")]
        span = (mq[0].start, mq[0].end) if mq else None
    if span is not None:
        if b.receipt_subtask_ids and _needs_ch(r_fold, flt):
            b.add_rec_aggs(span=span, flt=flt, ch=True, sf=sf)
        else:
            b.add_agg_span(span[0], span[1], flt, sf=sf)
    elif b.receipt_subtask_ids and (
        rel := _pm.receipt_relative_period_transform(r_txt, allow_prior_year=False)
    ):
        rf = rs.filters if (rs and rs.has_ratio_clause) else flt
        b.add_rec_aggs(rel, flt=rf, ch=_needs_ch(r_fold, rf), sf=True)
    else:
        b.add_describe()


def _add_penalty_year(
    b: _BIPlanBuilder, flt: dict[str, list[str]] | None, fallback_2025: bool
) -> None:
    rel = _pm.receipt_relative_period_transform(b.cleaned, allow_prior_year=True)
    if b.premises.violation_year is not None:
        y = b.premises.violation_year - 1
    elif fallback_2025 and (ys := [p for p in b.periods if p.granularity == "year"]):
        y = int(ys[0].start[:4])
    elif b.receipt_subtask_ids and rel == "prior_calendar_year_bounds":
        b.add_rec_aggs("prior_calendar_year_bounds", flt=flt)
        return b.add_describe() if b.wants_describe else None
    elif fallback_2025:
        y = 2025
    else:
        return b.add_describe()
    b.add_agg_span(f"{y:04d}-01-01", f"{y + 1:04d}-01-01", flt)
    if b.wants_describe or y >= 2026 or y < 2025:
        b.add_describe()


def _append_ratio_and_penalty_bi(b: _BIPlanBuilder, rs: RatioDenominatorSpec | None) -> None:
    _add_ratio_target(b, rs, fallback_mq=True)
    seg = b.premises.bi_segment_filter
    wc = _WHOLE_COMPANY_RE.search(b.folded) or _BI_WHOLE_COMPANY_RE.search(b.folded)
    yf = {"Region": list(seg["Region"])} if (not wc and seg and "Region" in seg) else None
    _add_penalty_year(b, yf, fallback_2025=False)


def _try_append_comparison_bi(b: _BIPlanBuilder, *, breakdown_dim: BIDimension | None) -> bool:
    cue = _pm._BREAKDOWN_CUE_RE if breakdown_dim is not None else _pm._COMPARE_CUE_RE
    if (comp := _select_clause_comparison_periods(b.cleaned, b.periods, cue_pattern=cue)) is None:
        return False
    (ps, pe), (cs, ce) = comp
    args: dict[str, Any] = {
        "metric_id": "Revenue", "previous_start": ps, "previous_end": pe,
        "current_start": cs, "current_end": ce,
    }  # fmt: skip
    if breakdown_dim is not None:
        args["dimension"] = breakdown_dim
    if (seg := b.premises.bi_segment_filter) and (
        flt := {k: list(v) for k, v in seg.items() if k != breakdown_dim}
    ):
        args["filters"] = flt
    b.add_tool("breakdown_change" if breakdown_dim is not None else "compare_periods", args)
    if len(b.distinct_periods) > 2:
        cap = 5 if b.wants_describe else 6
        for extra in _clauses_to_aggs(
            _split_bi_clauses(b.cleaned), b.premises, exclude={(ps, pe), (cs, ce)},
            distinct=True, skip_cmp=True,
        ):  # fmt: skip
            if len(b.subtasks) < cap:
                b.add_agg(extra)
    if b.wants_describe:
        b.add_describe()
    return True


def _append_ratio_only_bi(b: _BIPlanBuilder, rs: RatioDenominatorSpec | None) -> None:
    ct = rs.ratio_clause_text if rs is not None else None
    for extra in _extract_extra_revenue_aggregates(b.cleaned, b.premises, ratio_clause_text=ct):
        b.add_agg(extra)
    _add_ratio_target(b, rs, fallback_mq=False)
    if b.wants_describe:
        b.add_describe()


def _append_standard_agg_bi(b: _BIPlanBuilder) -> None:
    cap, flt = 5 if b.wants_describe else 6, b.premises.bi_segment_filter
    if len(b.distinct_periods) >= 2:
        seen: set[tuple[str, str]] = set()
        for ca in _clauses_to_aggs(_split_bi_clauses(b.cleaned), b.premises, distinct=True):
            if len(b.subtasks) < cap:
                b.add_agg(ca)
                seen.add((str(ca["start"]), str(ca["end"])))
        for s in b.distinct_periods:
            if len(b.subtasks) < cap and (s.start, s.end) not in seen:
                b.add_agg_span(s.start, s.end, flt)
    elif b.distinct_periods:
        b.add_agg_span(b.distinct_periods[0].start, b.distinct_periods[0].end, flt)
    elif b.receipt_subtask_ids:
        if rel := _pm.receipt_relative_period_transform(b.cleaned, allow_prior_year=True):
            b.add_rec_aggs(rel, flt=flt, ch=_needs_ch(b.folded, flt))
        else:
            b.add_describe()
    else:
        b.add_agg_span("2025-01-01", "2026-01-01", flt)
    if b.wants_describe:
        b.add_describe()


def _has_bi_metric_query(b: _BIPlanBuilder) -> bool:
    if b.periods or b.premises.bi_segment_filter or _pm._BI_METRIC_WORD_RE.search(b.folded):
        return True
    toks = [t.strip(_pm._TOK_STRIP) for t in b.folded.split() if t.strip(_pm._TOK_STRIP)]
    return ("bao", "nhieu", "vnd") in set(zip(toks, toks[1:], toks[2:], strict=False))


def _build_bi_subtasks(
    cleaned: str, premises: ExtractedPremises, *, has_receipt: bool, has_legal: bool,
    receipt_subtask_ids: Sequence[str] = (),
) -> list[_c.SubTask]:  # fmt: skip
    folded, has_rec = fold_ascii(cleaned), bool(receipt_subtask_ids)
    ks = premises.missing_premise_keys
    has_pen = bool(
        has_legal and (_pm._PENALTY_CUE_RE.search(folded) or premises.violation_year is not None)
    )
    if (
        premises.scope_out_of_bounds_reason == "unsupported_bi_metric" or "bi_period_year" in ks
        or (not (has_pen and has_rec) and "bi_comparison_periods" in ks)
    ):  # fmt: skip
        return [_c.SubTask(subtask_id="bi_1", agent="bi", tool="describe_dataset", args={})]
    ps = _pp._extract_periods(cleaned)
    b = _BIPlanBuilder(
        cleaned, folded, premises, ps, _pp._distinct_period_spans(ps),
        bool(_pm._DESCRIBE_CUE_RE.search(folded)), tuple(receipt_subtask_ids),
    )  # fmt: skip
    dim = _pp._detect_breakdown_dimension(cleaned)
    rs = extract_ratio_denominator_spec(cleaned) if has_receipt else None
    has_r = bool(has_receipt and ((rs and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded)))
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or cleaned
    rel_r = has_rec and bool(_pm.receipt_relative_period_transform(r_txt, allow_prior_year=False))
    rel_t = _pm.receipt_relative_period_transform(cleaned, allow_prior_year=True)
    miss_rp = has_r and rs is not None and not rs.has_explicit_period and not rel_r
    miss_vy = has_pen and "violation_year" in ks and not (
        has_rec and rel_t == "prior_calendar_year_bounds"
    )  # fmt: skip
    exp_rs = bool(rs and rs.has_explicit_period and rs.period_start and rs.period_end)
    if (miss_rp and not has_pen) or (miss_vy and not has_r):
        b.add_describe()
    elif has_r and has_pen:
        _append_ratio_and_penalty_bi(b, rs)
    elif has_pen:
        _add_penalty_year(b, b.premises.bi_segment_filter, fallback_2025=True)
    elif (dim is not None and _try_append_comparison_bi(b, breakdown_dim=dim)) or (
        not has_r and _pm._COMPARE_CUE_RE.search(folded)
        and _try_append_comparison_bi(b, breakdown_dim=None)
    ):  # fmt: skip
        pass
    elif has_r and (exp_rs or rel_r):
        _append_ratio_only_bi(b, rs)
    elif b.wants_describe and not _has_bi_metric_query(b):
        b.add_describe()
    else:
        _append_standard_agg_bi(b)
    return b.subtasks


def _nf(flt: Any) -> dict[str, list[str]]:
    return {k: sorted(v) for k, v in flt.items()} if isinstance(flt, dict) else {}


def _has_db(t: _c.SubTask) -> bool:
    return any(
        b.target_arg in ("start", "end") or b.target_arg == "period_bounds" for b in t.bindings
    )


def _bi_period_drifted(
    t: _c.SubTask, fb_bis: Sequence[_c.SubTask], fb_aggs: Sequence[_c.SubTask],
    rs: RatioDenominatorSpec | None, cleaned: str, premises: ExtractedPremises,
) -> bool:  # fmt: skip
    spans = {(p.start, p.end) for p in _pp._extract_periods(cleaned)}
    if rs and rs.has_explicit_period and rs.period_start and rs.period_end:
        spans.add((rs.period_start, rs.period_end))
    if (vy := premises.violation_year) is not None:
        spans.add((f"{vy - 1:04d}-01-01", f"{vy:04d}-01-01"))
    spans.update((a["start"], a["end"]) for f in fb_aggs if "start" in (a := f.args) and "end" in a)
    span = (t.args.get("start"), t.args.get("end"))
    if _has_db(t):
        exp_p = bool(rs and rs.has_explicit_period)
        return exp_p and bool(fb_aggs) and all(not _has_db(f) for f in fb_aggs)
    if fb_bis:
        return (bool(spans) and span not in spans) or (not spans and not fb_aggs)
    return bool(rs and rs.has_explicit_period and span != (rs.period_start, rs.period_end))


def _has_ch_bind(t: _c.SubTask) -> bool:
    return any(b.target_arg == "filters.Channel" for b in t.bindings)


def _same_bi_slot(f: _c.SubTask, db: bool, sp: tuple[Any, Any]) -> bool:
    return _has_db(f) == db and (db or (f.args.get("start"), f.args.get("end")) == sp)


def _bi_filter_drifted(
    t: _c.SubTask, fb_aggs: Sequence[_c.SubTask],
    rs: RatioDenominatorSpec | None, premises: ExtractedPremises, cleaned: str,
) -> bool:  # fmt: skip
    t_flt, b_ch, allowed = _nf(t.args.get("filters")), _has_ch_bind(t), dict[str, set[str]]()
    for src in (
        premises.bi_segment_filter or {}, rs.filters if rs else {},
        *(f.args.get("filters") or {} for f in fb_aggs),
    ):  # fmt: skip
        for dim, vs in src.items():
            allowed.setdefault(dim, set()).update(vs)
    for d, vs in t_flt.items():
        if not (d == "Channel" and b_ch) and not (set(vs) <= allowed.get(d, set())):
            return True
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or cleaned
    want_ch = bool(rs and rs.has_ratio_clause and _explicit_same_ch(fold_ascii(r_txt), rs.filters))
    if fb_aggs:
        db, sp = _has_db(t), (t.args.get("start"), t.args.get("end"))
        mfb = [f for f in fb_aggs if _same_bi_slot(f, db, sp)]
        return not any(
            (not b_ch or _has_ch_bind(f)) and (not (want_ch and _has_ch_bind(f)) or b_ch)
            and all(t_flt.get(d) == vs for d, vs in _nf(f.args.get("filters")).items())
            for f in (mfb or fb_aggs)
        )  # fmt: skip
    raw_exp = rs.filters if (rs and rs.has_ratio_clause and rs.filters) else None
    exp = _nf(raw_exp if raw_exp is not None else premises.bi_segment_filter)
    return any(t_flt.get(d) != vs for d, vs in exp.items()) or (want_ch and not b_ch)


def _bi_drifted(t: _c.SubTask, fb_bis: Sequence[_c.SubTask], q: str, p: ExtractedPremises) -> bool:
    if t.tool != "aggregate_metric":
        return False
    rs = extract_ratio_denominator_spec(q)
    aggs = [f for f in fb_bis if f.tool == "aggregate_metric"]
    return _bi_period_drifted(t, fb_bis, aggs, rs, q, p) or _bi_filter_drifted(t, aggs, rs, p, q)
