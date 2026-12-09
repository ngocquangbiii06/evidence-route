"""Deterministic BI subtask planning (aggregates, comparisons, breakdowns, ratios)."""

from __future__ import annotations

import re
from collections.abc import Sequence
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
_CH_REF_P = _pm._ng(
    "cung kenh|dung kenh|chinh kenh|kenh cua|kenh tuong|"
    "cung phuong|dung phuong|chinh phuong|same channel|matching channel"
)
_SEP = str.maketrans({c: " " for c in ".,;:?!()[]{}\"'/=|"})
_TOK_BI: dict[str, tuple[BIDimension, str]] = {
    "north": ("Region", "North"), "south": ("Region", "South"), "central": ("Region", "Central"),
    "ewallet": ("Channel", "EWallet"), "banktransfer": ("Channel", "BankTransfer"),
    "card": ("Channel", "Card"), "enterprise": ("Product", "Enterprise"),
    "subscription": ("Product", "Subscription"), "pos": ("Product", "POS"),
}  # fmt: skip
_VUNG_REG = {"bac": "North", "nam": "South", "trung": "Central"}
_ID_W = frozenset({"id", "citizen", "identity"})
_ENT_P = frozenset("a an the small micro medium startup foreign domestic private state".split())
_ENT_N = frozenset("size type violates violating commits has must is are".split())
_EW_TOP_P, _EW_KHOAN = _pm._ng("vi dien|vi ca|e wallet|dieu 26"), _pm._ng("khoan 1|khoan 3")
_EW_LIM_P = _pm._ng("gioi han|han muc")
_ALL_DIM_W: dict[str, BIDimension] = {
    "kenh": "Channel", "channel": "Channel", "channels": "Channel", "vung": "Region",
    "mien": "Region", "region": "Region", "regions": "Region",
    "product": "Product", "products": "Product",
}  # fmt: skip
_ALL_DIM_P: dict[tuple[str, str], BIDimension] = {
    ("khu", "vuc"): "Region", ("san", "pham"): "Product",
}  # fmt: skip


def _has_ewallet_limit_cue(folded: str) -> bool:
    if _pm._EWALLET_LIMIT_CUE_RE.search(folded):
        return True
    toks = folded.replace("-", " ").translate(_SEP).split()
    pairs, tset, n = set(zip(toks, toks[1:], strict=False)), set(toks), len(toks)
    pen = bool(_pm._PENALTY_CUE_RE.search(folded) or ("dieu", "8") in pairs or "l91" in tset)
    if not (pairs & _EW_TOP_P or tset & {"ewallet", "v76"} or (not pen and pairs & _EW_KHOAN)):
        return False
    tr = any(toks[i] == "tran" and (i + 1 >= n or toks[i + 1] != "phat") for i in range(n))
    pf = ("penalty", "fine")
    cp = any(toks[i] == "cap" and (not i or toks[i - 1] not in pf) for i in range(n))
    return bool(pairs & _EW_LIM_P or tset & {"ceiling", "limit"} or tr or cp)


def _select_rule_ids(
    cleaned: str, agents: Sequence[_c.SpecialistAgentName], premises: ExtractedPremises
) -> list[_c.KnownRuleId]:
    folded, aset, rules = fold_ascii(cleaned), set(agents), list[_c.KnownRuleId]()
    if "receipt" in aset and "legal" in aset and not premises.cash_prohibition_ask:
        if _has_ewallet_limit_cue(folded):
            rules.append("ewallet_monthly_limit")
    if "bi" in aset and "legal" in aset and (
        _pm._PENALTY_CUE_RE.search(folded) or premises.violation_year is not None
    ):  # fmt: skip
        rules.append("dpl_cross_border_penalty_cap")
    if "receipt" in aset and "bi" in aset:
        rs = extract_ratio_denominator_spec(cleaned)
        if (rs and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded):
            rules.append("receipt_to_segment_revenue_ratio")
    return rules


def _b(t: Any, s: str, f: Any, tr: _c.BindingTransform) -> _c.ArgBinding:
    return _c.ArgBinding(target_arg=t, source_subtask_id=s, source_field=f, transform=tr)


def _all_dims(toks: Sequence[str]) -> set[BIDimension]:
    skip, n = set[BIDimension](), len(toks)
    for i, t in enumerate(toks):
        j = (
            i + 1 if t in ("moi", "all")
            else (i + 3 if i + 2 < n and toks[i + 2] == "cac" else i + 2)
            if i + 1 < n and t in ("tat", "toan") and toks[i + 1] in ("ca", "bo") else n
        )  # fmt: skip
        pair = (toks[j], toks[j + 1]) if j + 1 < n else ("", "")
        if j < n and (d := _ALL_DIM_W.get(toks[j]) or _ALL_DIM_P.get(pair)):
            skip.add(d)
    return skip


def _tok_ok(toks: Sequence[str], i: int) -> bool:
    t, p, nx = toks[i], (toks[i - 1] if i > 0 else ""), (toks[i + 1] if i + 1 < len(toks) else "")
    if t == "enterprise":
        return p not in _ENT_P and nx not in _ENT_N
    return not (t == "card" and p in _ID_W or t == "central" and nx == "bank")


def _extract_bi_filters(
    text: str, base: dict[str, list[str]] | None = None, *,
    breakdown_dim: BIDimension | None = None, allow_ch: bool = True,
) -> dict[str, list[str]] | None:  # fmt: skip
    clean = _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(text))
    toks = clean.translate(_SEP).split()
    bd = breakdown_dim if breakdown_dim is not None else _pp._detect_breakdown_dimension(clean)
    skip = _all_dims(toks) | ({bd} if bd else set()) | (set() if allow_ch else {"Channel"})
    flt: dict[str, list[str]] = {}
    for src in (base or {}, _pp._extract_bi_segment_filter(clean) or {}):
        for d, vs in src.items():
            if d not in skip:
                flt[d] = list(dict.fromkeys([*flt.get(d, ()), *vs]))
    for i, tok in enumerate(toks):
        hit = _TOK_BI.get(tok) if _tok_ok(toks, i) else None
        if not hit and tok == "vung" and i + 1 < len(toks) and (v := _VUNG_REG.get(toks[i + 1])):
            hit = ("Region", v)
        if hit and hit[0] not in skip:
            flt[hit[0]] = list(dict.fromkeys([*flt.get(hit[0], ()), hit[1]]))
    return flt or None


def _ratio_filters(
    r_txt: str, rs: RatioDenominatorSpec | None, fb_seg: dict[str, list[str]] | None
) -> dict[str, list[str]] | None:
    if _WHOLE_COMPANY_RE.search(r_fold := fold_ascii(r_txt)):
        return None
    if not (rs and rs.has_ratio_clause):
        return _extract_bi_filters(r_txt, fb_seg)
    skip = _all_dims(_NEG_PAREN_EXCLUSION_RE.sub(" ", r_fold).translate(_SEP).split())
    flt = {k: list(v) for k, v in rs.filters.items() if k not in skip}
    for d, vs in (_extract_bi_filters(r_txt, allow_ch=False) or {}).items():
        flt[d] = list(dict.fromkeys([*flt.get(d, ()), *vs]))
    return flt or None


def _drop_ch(flt: dict[str, list[str]] | None) -> dict[str, list[str]] | None:
    return ({k: list(v) for k, v in flt.items() if k != "Channel"} or None) if flt else None


def _ch_pairs(folded: str) -> set[tuple[str, str]] | None:
    toks = () if _WHOLE_COMPANY_RE.search(folded) else folded.translate(_SEP).split()
    if not toks or "Channel" in _all_dims(toks):
        return None
    return set(zip(toks, toks[1:], strict=False))


def _explicit_same_ch(folded: str, flt: dict[str, list[str]] | None = None) -> bool:
    ps, no_ch = _ch_pairs(folded), not (flt and "Channel" in flt)
    return ps is not None and (bool(ps & _CH_REF_P) or (no_ch and ("kenh", "thanh") in ps))


def _needs_ch(folded: str, flt: dict[str, list[str]] | None) -> bool:
    return _explicit_same_ch(folded, flt) or (
        _ch_pairs(folded) is not None and not flt and not _BI_WHOLE_COMPANY_RE.search(folded)
    )


def _clauses_to_aggs(
    clauses: Sequence[str], premises: ExtractedPremises, *,
    exclude: set[tuple[str, str]] | None = None, distinct: bool = False,
    require_metric: bool = False, skip_cmp: bool = False,
    base_seg: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:  # fmt: skip
    exc, out, fb = exclude or set(), list[dict[str, Any]](), base_seg or premises.bi_segment_filter
    for cl in clauses:
        skip = (require_metric and not _pm._BI_METRIC_WORD_RE.search(cl)) or (
            skip_cmp and (_pm._BREAKDOWN_CUE_RE.search(cl) or _pm._COMPARE_CUE_RE.search(cl))
        )
        raw_ps = () if skip else _pp._extract_periods(cl)
        if not (ps := _pp._distinct_period_spans(raw_ps) if distinct else raw_ps):
            continue
        flt = _extract_bi_filters(cl) or (None if _WHOLE_COMPANY_RE.search(cl) else fb)
        out.extend(
            _revenue_agg_args(s.start, s.end, flt, sort_filters=True)
            for s in ps if (s.start, s.end) not in exc
        )  # fmt: skip
    return out


def _split_bi_clauses(cleaned: str) -> list[str]:
    raw = re.split(
        r"[;?!\n]+|(?<!\bvs)(?<!\d)\.\s+|\(\s*\d{1,2}\s*\)|"
        r",\s*(?:va|dong\s+thoi|ngoai\s+ra|sau\s+do)\b",
        _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(cleaned)),
    )
    return [part.strip(" ,;:.") for part in raw if part.strip(" ,;:.")]


def _revenue_agg_args(
    start: str | None = None, end: str | None = None,
    filters: dict[str, list[str]] | None = None, *, sort_filters: bool = False,
) -> dict[str, Any]:  # fmt: skip
    args: dict[str, Any] = {"metric_id": "Revenue"}
    if start is not None and end is not None:
        args["start"], args["end"] = start, end
    if filters:
        it = sorted(filters.items()) if sort_filters else filters.items()
        args["filters"] = {k: list(v) for k, v in it}
    return args


class _BIPlanBuilder:
    def __init__(
        self, cleaned: str, folded: str, premises: ExtractedPremises,
        periods: Sequence[_pp._PeriodSpan], rec_ids: Sequence[str] = (), seg: Any = None,
    ) -> None:  # fmt: skip
        self.cleaned, self.folded, self.premises = cleaned, folded, premises
        self.periods, self.distinct_periods = periods, _pp._distinct_period_spans(periods)
        self.wants_describe = bool(_pm._DESCRIBE_CUE_RE.search(folded))
        self.receipt_subtask_ids, self.seg = tuple(rec_ids), seg
        self.subtasks, self._seen_agg_keys = list[_c.SubTask](), set[Any]()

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
        f = args.get("filters")
        fk = tuple((k, tuple(v)) for k, v in sorted(f.items())) if isinstance(f, dict) and f else ()
        bk = tuple((x.target_arg, x.source_subtask_id, x.source_field, x.transform) for x in b)
        key = (str(args.get("start", "")), str(args.get("end", "")), fk, bk)
        if key not in self._seen_agg_keys:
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
            bs = (
                *([_b("period_bounds", rid, "issued_date", period)] if period else ()),
                *([_b("filters.Channel", rid, "payment_method", "to_bi_channel")] if ch else ()),
            )
            self.add_agg(dict(base), [rid] if bs else (), bs)


def _add_ratio_target(
    b: _BIPlanBuilder, rs: RatioDenominatorSpec | None, *, fallback_mq: bool
) -> None:
    span, sf = None, False
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or b.cleaned
    r_fold, flt = fold_ascii(r_txt), _ratio_filters(r_txt, rs, b.seg)
    if rs and rs.has_explicit_period and rs.period_start and rs.period_end:
        span, sf = (rs.period_start, rs.period_end), True
    elif fallback_mq and (mq := [p for p in b.periods if p.granularity != "year"]):
        span = (mq[0].start, mq[0].end)
    flt = _drop_ch(flt) if b.receipt_subtask_ids and _explicit_same_ch(r_fold, flt) else flt
    if span is not None and b.receipt_subtask_ids and _needs_ch(r_fold, flt):
        b.add_rec_aggs(span=span, flt=flt, ch=True, sf=sf)
    elif span is not None:
        b.add_agg_span(span[0], span[1], flt, sf=sf)
    elif b.receipt_subtask_ids and (rel := _pm.receipt_relative_period_transform(r_txt)):
        b.add_rec_aggs(rel, flt=flt, ch=_needs_ch(r_fold, flt), sf=True)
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
    b.add_describe() if b.wants_describe or y >= 2026 or y < 2025 else None


def _try_append_comparison_bi(b: _BIPlanBuilder, *, breakdown_dim: BIDimension | None) -> bool:
    cue = _pm._BREAKDOWN_CUE_RE if breakdown_dim is not None else _pm._COMPARE_CUE_RE
    cls = _split_bi_clauses(b.cleaned) if len(b.distinct_periods) > 2 else ()
    comp = next(
        (c for cl in cls if cue.search(cl)
         and (c := _pp._select_comparison_periods(cl, _pp._extract_periods(cl)))), None,
    )  # fmt: skip
    if (comp := comp or _pp._select_comparison_periods(b.cleaned, b.periods)) is None:
        return False
    (ps, pe), (cs, ce) = comp
    flt = {k: list(v) for k, v in b.seg.items() if k != breakdown_dim} if b.seg else None
    args: dict[str, Any] = {
        "metric_id": "Revenue", "previous_start": ps, "previous_end": pe,
        "current_start": cs, "current_end": ce,
        **({"dimension": breakdown_dim} if breakdown_dim is not None else {}),
        **({"filters": flt} if flt else {}),
    }  # fmt: skip
    b.add_tool("breakdown_change" if breakdown_dim is not None else "compare_periods", args)
    cap = 5 if b.wants_describe else 6
    for extra in _clauses_to_aggs(
        cls, b.premises, exclude={(ps, pe), (cs, ce)}, distinct=True,
        skip_cmp=True, base_seg=b.seg,
    ):  # fmt: skip
        if len(b.subtasks) < cap:
            b.add_agg(extra)
    b.add_describe() if b.wants_describe else None
    return True


def _append_ratio_only_bi(b: _BIPlanBuilder, rs: RatioDenominatorSpec | None) -> None:
    ct, text = (rs.ratio_clause_text if rs else None), b.cleaned
    if ct and (idx := b.cleaned.find(ct)) != -1:
        text = b.cleaned[:idx] + " ; " + b.cleaned[idx + len(ct) :]
    cls = [
        s for c in re.split(r"[;?!\n]+", _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(text)))
        if (s := c.strip())
    ]  # fmt: skip
    for extra in _clauses_to_aggs(cls, b.premises, require_metric=True, base_seg=b.seg):
        b.add_agg(extra)
    _add_ratio_target(b, rs, fallback_mq=False)
    b.add_describe() if b.wants_describe else None


def _append_standard_agg_bi(b: _BIPlanBuilder) -> None:
    cap = 5 if b.wants_describe else 6
    flt = None if _WHOLE_COMPANY_RE.search(b.folded) else b.seg
    if len(b.distinct_periods) >= 2:
        seen, cls = set[tuple[str, str]](), _split_bi_clauses(b.cleaned)
        for ca in _clauses_to_aggs(cls, b.premises, distinct=True, base_seg=flt):
            if len(b.subtasks) < cap:
                b.add_agg(ca)
                seen.add((str(ca["start"]), str(ca["end"])))
        for s in b.distinct_periods:
            if len(b.subtasks) < cap and (s.start, s.end) not in seen:
                b.add_agg_span(s.start, s.end, flt)
    elif b.distinct_periods:
        b.add_agg_span(b.distinct_periods[0].start, b.distinct_periods[0].end, flt)
    elif b.receipt_subtask_ids and (
        rel := _pm.receipt_relative_period_transform(b.cleaned, allow_prior_year=True)
    ):
        rf = _drop_ch(flt) if _explicit_same_ch(b.folded, flt) else flt
        b.add_rec_aggs(rel, flt=rf, ch=_needs_ch(b.folded, rf))
    elif b.receipt_subtask_ids:
        b.add_describe()
    else:
        b.add_agg_span("2025-01-01", "2026-01-01", flt)
    b.add_describe() if b.wants_describe else None


def _has_bi_metric_query(b: _BIPlanBuilder) -> bool:
    if b.periods or b.seg or _pm._BI_METRIC_WORD_RE.search(b.folded):
        return True
    toks = [s for t in b.folded.split() if (s := t.strip(_pm._TOK_STRIP))]
    return ("bao", "nhieu", "vnd") in set(zip(toks, toks[1:], toks[2:], strict=False))


def _build_bi_subtasks(
    cleaned: str, premises: ExtractedPremises, *, has_receipt: bool, has_legal: bool,
    receipt_subtask_ids: Sequence[str] = (),
) -> list[_c.SubTask]:  # fmt: skip
    folded, has_rec = fold_ascii(cleaned), bool(receipt_subtask_ids)
    ks, vy = premises.missing_premise_keys, premises.violation_year
    has_pen = bool(has_legal and (_pm._PENALTY_CUE_RE.search(folded) or vy is not None))
    if (
        premises.scope_out_of_bounds_reason == "unsupported_bi_metric" or "bi_period_year" in ks
        or (not (has_pen and has_rec) and "bi_comparison_periods" in ks)
    ):  # fmt: skip
        return [_c.SubTask(subtask_id="bi_1", agent="bi", tool="describe_dataset", args={})]
    ps, dim = _pp._extract_periods(cleaned), _pp._detect_breakdown_dimension(cleaned)
    seg = _extract_bi_filters(cleaned, premises.bi_segment_filter, breakdown_dim=dim)
    b = _BIPlanBuilder(cleaned, folded, premises, ps, receipt_subtask_ids, seg)
    rs = extract_ratio_denominator_spec(cleaned) if has_receipt else None
    has_r = bool(has_receipt and ((rs and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded)))
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or cleaned
    rel_r = has_rec and bool(_pm.receipt_relative_period_transform(r_txt))
    py_tr = _pm.receipt_relative_period_transform(cleaned, allow_prior_year=True)
    miss_rp = has_r and rs is not None and not rs.has_explicit_period and not rel_r
    miss_vy = has_pen and "violation_year" in ks and not (
        has_rec and py_tr == "prior_calendar_year_bounds"
    )  # fmt: skip
    exp_rs = bool(rs and rs.has_explicit_period and rs.period_start and rs.period_end)
    if (miss_rp and not has_pen) or (miss_vy and not has_r):
        b.add_describe()
    elif has_r and has_pen:
        _add_ratio_target(b, rs, fallback_mq=True)
        wc = _WHOLE_COMPANY_RE.search(folded) or _BI_WHOLE_COMPANY_RE.search(folded)
        _add_penalty_year(b, _drop_ch(b.seg) if (not wc and b.seg) else None, fallback_2025=False)
    elif has_pen:
        pf = None if _WHOLE_COMPANY_RE.search(folded) else b.seg
        _add_penalty_year(b, pf, fallback_2025=True)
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
    return any(b.target_arg in ("start", "end", "period_bounds") for b in t.bindings)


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
        exp = bool(rs and rs.has_explicit_period and fb_aggs)
        return exp and all(not _has_db(f) for f in fb_aggs)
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
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or cleaned
    q_flt = _extract_bi_filters(cleaned, premises.bi_segment_filter) or {}
    r_flt = _ratio_filters(r_txt, rs, None) or {}
    for src in (q_flt, r_flt, *(f.args.get("filters") or {} for f in fb_aggs)):
        for dim, vs in src.items():
            allowed.setdefault(dim, set()).update(vs)
    for d, vs in t_flt.items():
        if not (d == "Channel" and b_ch) and not (set(vs) <= allowed.get(d, set())):
            return True
    want_ch = bool(
        _explicit_same_ch(fold_ascii(r_txt), r_flt)
        and ((rs and rs.has_ratio_clause) or any(_has_ch_bind(f) for f in fb_aggs))
    )
    if fb_aggs:
        db, sp = _has_db(t), (t.args.get("start"), t.args.get("end"))
        mfb = [f for f in fb_aggs if _same_bi_slot(f, db, sp)] or fb_aggs
        return not any(
            (not b_ch or _has_ch_bind(f)) and (not (want_ch and _has_ch_bind(f)) or b_ch)
            and all(t_flt.get(d) == vs for d, vs in _nf(f.args.get("filters")).items()) for f in mfb
        )  # fmt: skip
    raw_exp = r_flt if (rs and rs.has_ratio_clause and r_flt) else q_flt
    exp = _nf(_drop_ch(raw_exp) if want_ch else raw_exp)
    return any(t_flt.get(d) != vs for d, vs in exp.items()) or (want_ch and not b_ch)


def _bi_drifted(t: _c.SubTask, fb_bis: Sequence[_c.SubTask], q: str, p: ExtractedPremises) -> bool:
    if t.tool != "aggregate_metric":
        return False
    rs = extract_ratio_denominator_spec(q)
    aggs = [f for f in fb_bis if f.tool == "aggregate_metric"]
    return _bi_period_drifted(t, fb_bis, aggs, rs, q, p) or _bi_filter_drifted(t, aggs, rs, p, q)
