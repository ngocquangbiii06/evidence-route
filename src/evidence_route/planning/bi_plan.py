"""Deterministic BI subtask planning (aggregates, comparisons, breakdowns, ratios)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from evidence_route.bi import RatioDenominatorSpec, extract_ratio_denominator_spec
from evidence_route.bi.ratio_patterns import WHOLE_COMPANY_RE as _BI_WHOLE_COMPANY_RE
from evidence_route.contracts import ArgBinding, BindingTransform, SubTask
from evidence_route.planning import models as _pm
from evidence_route.planning import periods as _pp
from evidence_route.planning.models import BIDimension, ExtractedPremises
from evidence_route.shared.text_norm import fold_ascii

_WHOLE_COMPANY_RE = re.compile(r"(?:toan\s+cong\s+ty|toan\s+doanh\s+nghiep|\bwhole\s+company\b)")
_NEG_PAREN_EXCLUSION_RE = re.compile(
    r"\([^)]*\b(?:(?:chu\s+)?khong\s+(?:phai|tinh|lay|dung)|not\s+(?:the\s+)?(?:full|whole))\b[^)]*\)"
)


def _b(t: Any, s: str, f: Any, tr: BindingTransform) -> ArgBinding:
    return ArgBinding(target_arg=t, source_subtask_id=s, source_field=f, transform=tr)


def _needs_ch(folded: str, flt: dict[str, list[str]] | None) -> bool:
    return not flt and not (_WHOLE_COMPANY_RE.search(folded) or _BI_WHOLE_COMPANY_RE.search(folded))


def _agg_dedupe_key(args: dict[str, Any], binds: Sequence[ArgBinding] = ()) -> Any:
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
        ps = _pp._distinct_period_spans(raw_ps) if distinct else raw_ps
        if not ps:
            continue
        flt = _pp._extract_bi_segment_filter(cl)
        if flt is None and not _WHOLE_COMPANY_RE.search(cl) and premises.bi_segment_filter:
            flt = dict(premises.bi_segment_filter)
        out.extend(
            _revenue_agg_args(s.start, s.end, flt, sort_filters=True)
            for s in ps
            if (s.start, s.end) not in exc
        )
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
    without_exclusions = _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(cleaned))
    raw = re.split(
        r"[;?!\n]+|(?<!\bvs)(?<!\d)\.\s+|\(\s*\d{1,2}\s*\)|"
        r",\s*(?:va|dong\s+thoi|ngoai\s+ra|sau\s+do)\b",
        without_exclusions,
    )
    return [part.strip(" ,;:.") for part in raw if part.strip(" ,;:.")]


def _extract_clause_agg_requests(
    cleaned: str, premises: ExtractedPremises, *,
    exclude_bounds: set[tuple[str, str]] | None = None, skip_compare_clauses: bool = False,
) -> list[dict[str, Any]]:  # fmt: skip
    return _clauses_to_aggs(
        _split_bi_clauses(cleaned), premises, exclude=exclude_bounds or set(),
        distinct=True, skip_cmp=skip_compare_clauses,
    )  # fmt: skip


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
    subtasks: list[SubTask] = field(default_factory=list)
    _seen_agg_keys: set[Any] = field(default_factory=set)

    def add_describe(self) -> None:
        self.add_tool("describe_dataset", {})

    def add_tool(
        self, tool: str, args: dict[str, Any], d: Sequence[str] = (), b: tuple[ArgBinding, ...] = ()
    ) -> None:
        sid = f"bi_{len(self.subtasks) + 1}"
        st = SubTask(
            subtask_id=sid, agent="bi", tool=tool, args=args, depends_on=list(d), bindings=b
        )
        self.subtasks.append(st)

    def add_agg(
        self, args: dict[str, Any], d: Sequence[str] = (), b: tuple[ArgBinding, ...] = ()
    ) -> None:
        if (key := _agg_dedupe_key(args, b)) not in self._seen_agg_keys:
            self._seen_agg_keys.add(key)
            self.add_tool("aggregate_metric", args, d, b)

    def add_agg_span(
        self, s: str, e: str, flt: dict[str, list[str]] | None = None, *, sort_filters: bool = False
    ) -> None:
        self.add_agg(_revenue_agg_args(s, e, flt, sort_filters=sort_filters))

    def add_rec_aggs(
        self, period: BindingTransform | None = None, span: tuple[str, str] | None = None,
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
    if _has_explicit_ratio_spec(rs) and rs is not None:
        assert rs.period_start is not None and rs.period_end is not None
        span, flt, sf = (rs.period_start, rs.period_end), rs.filters, True
    elif fallback_mq:
        mq = [p for p in b.periods if p.granularity in ("month", "quarter", "range")]
        span = (mq[0].start, mq[0].end) if mq else None
    if span is not None:
        if b.receipt_subtask_ids and _needs_ch(b.folded, flt):
            b.add_rec_aggs(span=span, flt=flt, ch=True, sf=sf)
        else:
            b.add_agg_span(span[0], span[1], flt, sort_filters=sf)
        return
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or b.cleaned
    rel = _pm.receipt_relative_period_transform(r_txt, allow_prior_year=False)
    if b.receipt_subtask_ids and rel is not None:
        rf = rs.filters if (rs and rs.has_ratio_clause) else flt
        b.add_rec_aggs(rel, flt=rf, ch=_needs_ch(b.folded, rf), sf=True)
    else:
        b.add_describe()


def _add_penalty_year(
    b: _BIPlanBuilder, flt: dict[str, list[str]] | None, fallback_2025: bool
) -> None:
    if b.premises.violation_year is not None:
        y = b.premises.violation_year - 1
    elif fallback_2025 and (ys := [p for p in b.periods if p.granularity == "year"]):
        y = int(ys[0].start[:4])
    elif (
        b.receipt_subtask_ids
        and _pm.receipt_relative_period_transform(b.cleaned, allow_prior_year=True)
        == "prior_calendar_year_bounds"
    ):
        b.add_rec_aggs("prior_calendar_year_bounds", flt=flt)
        if b.wants_describe:
            b.add_describe()
        return
    elif fallback_2025:
        y = 2025
    else:
        b.add_describe()
        return
    b.add_agg_span(f"{y:04d}-01-01", f"{y + 1:04d}-01-01", flt)
    if b.wants_describe or y >= 2026 or y < 2025:
        b.add_describe()


def _append_ratio_and_penalty_bi(b: _BIPlanBuilder, rs: RatioDenominatorSpec | None) -> None:
    _add_ratio_target(b, rs, fallback_mq=True)
    seg = b.premises.bi_segment_filter
    wc = _WHOLE_COMPANY_RE.search(b.folded) or _BI_WHOLE_COMPANY_RE.search(b.folded)
    yf = {"Region": list(seg["Region"])} if (not wc and seg and "Region" in seg) else None
    _add_penalty_year(b, yf, fallback_2025=False)


def _append_penalty_only_bi(builder: _BIPlanBuilder) -> None:
    _add_penalty_year(builder, builder.premises.bi_segment_filter, fallback_2025=True)


def _try_append_comparison_bi(
    builder: _BIPlanBuilder, *, breakdown_dim: BIDimension | None
) -> bool:
    cue = _pm._BREAKDOWN_CUE_RE if breakdown_dim is not None else _pm._COMPARE_CUE_RE
    comp = _select_clause_comparison_periods(builder.cleaned, builder.periods, cue_pattern=cue)
    if comp is None:
        return False
    (ps, pe), (cs, ce) = comp
    args: dict[str, Any] = {
        "metric_id": "Revenue", "previous_start": ps, "previous_end": pe,
        "current_start": cs, "current_end": ce,
    }  # fmt: skip
    if breakdown_dim is not None:
        args["dimension"] = breakdown_dim
    if seg := builder.premises.bi_segment_filter:
        if flt := {k: list(v) for k, v in seg.items() if k != breakdown_dim}:
            args["filters"] = flt
    builder.add_tool("breakdown_change" if breakdown_dim is not None else "compare_periods", args)
    if len(builder.distinct_periods) > 2:
        cap = 5 if builder.wants_describe else 6
        for extra in _extract_clause_agg_requests(
            builder.cleaned, builder.premises,
            exclude_bounds={(ps, pe), (cs, ce)}, skip_compare_clauses=True,
        ):  # fmt: skip
            if len(builder.subtasks) >= cap:
                break
            builder.add_agg(extra)
    if builder.wants_describe:
        builder.add_describe()
    return True


def _append_ratio_only_bi(builder: _BIPlanBuilder, ratio_spec: RatioDenominatorSpec | None) -> None:
    ct = ratio_spec.ratio_clause_text if ratio_spec is not None else None
    for extra in _extract_extra_revenue_aggregates(
        builder.cleaned, builder.premises, ratio_clause_text=ct
    ):
        builder.add_agg(extra)
    _add_ratio_target(builder, ratio_spec, fallback_mq=False)
    if builder.wants_describe:
        builder.add_describe()


def _append_standard_agg_bi(builder: _BIPlanBuilder) -> None:
    max_agg = 5 if builder.wants_describe else 6
    if len(builder.distinct_periods) >= 2:
        seen: set[tuple[str, str]] = set()
        for c_args in _extract_clause_agg_requests(builder.cleaned, builder.premises):
            if len(builder.subtasks) >= max_agg:
                break
            builder.add_agg(c_args)
            seen.add((str(c_args["start"]), str(c_args["end"])))
        for span in builder.distinct_periods:
            if len(builder.subtasks) >= max_agg:
                break
            if (span.start, span.end) not in seen:
                builder.add_agg_span(span.start, span.end, builder.premises.bi_segment_filter)
    elif builder.distinct_periods:
        p0 = builder.distinct_periods[0]
        builder.add_agg_span(p0.start, p0.end, builder.premises.bi_segment_filter)
    elif builder.receipt_subtask_ids:
        rel = _pm.receipt_relative_period_transform(builder.cleaned, allow_prior_year=True)
        if rel is not None:
            flt = builder.premises.bi_segment_filter
            builder.add_rec_aggs(rel, flt=flt, ch=_needs_ch(builder.folded, flt))
        else:
            builder.add_describe()
    else:
        builder.add_agg_span("2025-01-01", "2026-01-01", builder.premises.bi_segment_filter)
    if builder.wants_describe:
        builder.add_describe()


def _has_early_bi_describe(p: ExtractedPremises, *, allow_rec_pen: bool = False) -> bool:
    ks = p.missing_premise_keys
    return (
        p.scope_out_of_bounds_reason == "unsupported_bi_metric"
        or "bi_period_year" in ks
        or (not allow_rec_pen and "bi_comparison_periods" in ks)
    )


def _has_explicit_ratio_spec(rs: RatioDenominatorSpec | None) -> bool:
    return bool(rs and rs.has_explicit_period and rs.period_start and rs.period_end)


def _has_bi_metric_query(b: _BIPlanBuilder) -> bool:
    if b.periods or b.premises.bi_segment_filter or _pm._BI_METRIC_WORD_RE.search(b.folded):
        return True
    toks = [t.strip(_pm._TOK_STRIP) for t in b.folded.split() if t.strip(_pm._TOK_STRIP)]
    return ("bao", "nhieu", "vnd") in set(zip(toks, toks[1:], toks[2:], strict=False))


def _build_bi_subtasks(
    cleaned: str, premises: ExtractedPremises, *, has_receipt: bool, has_legal: bool,
    receipt_subtask_ids: Sequence[str] = (),
) -> list[SubTask]:  # fmt: skip
    folded = fold_ascii(cleaned)
    has_pen = bool(
        has_legal and (_pm._PENALTY_CUE_RE.search(folded) or premises.violation_year is not None)
    )
    has_rec = bool(receipt_subtask_ids)
    if _has_early_bi_describe(premises, allow_rec_pen=has_pen and has_rec):
        return [SubTask(subtask_id="bi_1", agent="bi", tool="describe_dataset", args={})]
    ps = _pp._extract_periods(cleaned)
    b = _BIPlanBuilder(
        cleaned, folded, premises, ps, _pp._distinct_period_spans(ps),
        bool(_pm._DESCRIBE_CUE_RE.search(folded)), tuple(receipt_subtask_ids),
    )  # fmt: skip
    dim = _pp._detect_breakdown_dimension(cleaned)
    rs = extract_ratio_denominator_spec(cleaned) if has_receipt else None
    has_r = bool(has_receipt and ((rs and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded)))
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or cleaned
    rel_r = (
        has_rec and _pm.receipt_relative_period_transform(r_txt, allow_prior_year=False) is not None
    )
    rel_p = (
        has_rec
        and _pm.receipt_relative_period_transform(cleaned, allow_prior_year=True)
        == "prior_calendar_year_bounds"
    )
    miss_rp = has_r and rs is not None and not rs.has_explicit_period and not rel_r
    miss_vy = has_pen and "violation_year" in premises.missing_premise_keys and not rel_p
    if (miss_rp and not has_pen) or (miss_vy and not has_r):
        b.add_describe()
    elif has_r and has_pen:
        _append_ratio_and_penalty_bi(b, rs)
    elif has_pen:
        _append_penalty_only_bi(b)
    elif dim is not None and _try_append_comparison_bi(b, breakdown_dim=dim):
        pass
    elif (
        not has_r and _pm._COMPARE_CUE_RE.search(folded)
        and _try_append_comparison_bi(b, breakdown_dim=None)
    ):  # fmt: skip
        pass
    elif has_r and (_has_explicit_ratio_spec(rs) or rel_r):
        _append_ratio_only_bi(b, rs)
    elif b.wants_describe and not _has_bi_metric_query(b):
        b.add_describe()
    else:
        _append_standard_agg_bi(b)
    return b.subtasks
