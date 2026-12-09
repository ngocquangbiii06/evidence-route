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
from evidence_route.planning import premise_patterns as _pat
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
_ID_W, _FROM_T, _PHIEU_W = _pat._w("id citizen identity"), _pat._w("tu from"), _pat._w("phieu")
_TO_T, _PEN_CAP_PRE = _pat._w("den toi sang to"), _pat._w("penalty fine")
_ENT_P = _pat._w("a an the small micro medium startup foreign domestic private state")
_ENT_N = _pat._w("size type violates violating commits has must is are")
_EW_TOP_P, _EW_KHOAN = _pm._ng("vi dien|vi ca|e wallet|dieu 26"), _pm._ng("khoan 1|khoan 3")
_EW_LIM_P, _CMP_TOOLS = _pm._ng("gioi han|han muc"), ("compare_periods", "breakdown_change")
_BI_CLAUSE_SPLIT_RE = re.compile(
    r"[;?!\n]+|(?<!\bvs)(?<!\d)\.\s+|\(\s*\d{1,2}\s*\)|,\s*(?:va|dong\s+thoi|ngoai\s+ra|sau\s+do)\b"
)
_SEMI_SPLIT_RE = re.compile(r"[;?!\n]+")
_ALL_DIM_W: dict[str, BIDimension] = {
    "kenh": "Channel", "channel": "Channel", "channels": "Channel", "vung": "Region",
    "mien": "Region", "region": "Region", "regions": "Region",
    "product": "Product", "products": "Product",
}  # fmt: skip
_ALL_DIM_P: dict[tuple[str, str], BIDimension] = {
    ("khu", "vuc"): "Region", ("san", "pham"): "Product",
}  # fmt: skip


def _has_ewallet_limit_cue(folded: str) -> bool:
    if _pm._EWALLET_LIMIT_CUE_RE.search(folded) or _pat.has_exceed_limit_cue(folded):
        return True
    toks = folded.replace("-", " ").translate(_SEP).split()
    pairs, tset, n = set(zip(toks, toks[1:], strict=False)), set(toks), len(toks)
    pen = bool(_pm._PENALTY_CUE_RE.search(folded) or ("dieu", "8") in pairs or "l91" in tset)
    if not (pairs & _EW_TOP_P or tset & {"ewallet", "v76"} or (not pen and pairs & _EW_KHOAN)):
        return False
    tr = any(toks[i] == "tran" and (i + 1 >= n or toks[i + 1] != "phat") for i in range(n))
    cp = any(toks[i] == "cap" and (not i or toks[i - 1] not in _PEN_CAP_PRE) for i in range(n))
    return bool(pairs & _EW_LIM_P or tset & {"ceiling", "limit"} or tr or cp)


def _has_compare_cue(folded: str) -> bool:
    return bool(_pm._COMPARE_CUE_RE.search(folded) or _pat.has_compare_change_cue(folded))


def _is_bi_growth_clause(cl: str) -> bool:
    if len(_pp._distinct_period_spans(_pp._extract_periods(cl))) < 2 or not _has_compare_cue(cl):
        return False
    rec_re = _pat._RECEIPT_MENTION_FOLDED_RE.search(cl) or _pm._RECEIPT_ID_INLINE_RE.search(cl)
    return not (rec_re or (set(cl.translate(_SEP).split()) & _PHIEU_W))


def _has_ratio_cue(cleaned: str, folded: str, rs: RatioDenominatorSpec | None) -> bool:
    if (rs and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded):
        return True
    cls = _split_bi_clauses(cleaned)
    return any(_pat.has_ratio_pct_ask(cl) and not _is_bi_growth_clause(cl) for cl in cls) or (
        _pat.has_ratio_pct_ask(folded) and not any(_is_bi_growth_clause(cl) for cl in cls)
    )


def _select_rule_ids(
    cleaned: str, agents: Sequence[_c.SpecialistAgentName], premises: ExtractedPremises
) -> list[_c.KnownRuleId]:
    f, aset, rules = fold_ascii(cleaned), set(agents), list[_c.KnownRuleId]()
    if {"receipt", "legal"} <= aset and not premises.cash_prohibition_ask:
        rules.append("ewallet_monthly_limit") if _has_ewallet_limit_cue(f) else None
    if {"bi", "legal"} <= aset and (_pm._PENALTY_CUE_RE.search(f) or premises.violation_year):
        rules.append("dpl_cross_border_penalty_cap")
    if {"receipt", "bi"} <= aset and _has_ratio_cue(
        cleaned, f, extract_ratio_denominator_spec(cleaned)
    ):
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
        skip.add(d) if j < n and (d := _ALL_DIM_W.get(toks[j]) or _ALL_DIM_P.get(pair)) else None
    return skip


def _extract_bi_filters(
    text: str, base: Any = None, *, breakdown_dim: BIDimension | None = None, allow_ch: bool = True
) -> dict[str, list[str]] | None:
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
        p, nx = (toks[i - 1] if i > 0 else ""), (toks[i + 1] if i + 1 < len(toks) else "")
        ok = (
            (p not in _ENT_P and nx not in _ENT_N) if tok == "enterprise"
            else not (tok == "card" and p in _ID_W or tok == "central" and nx == "bank")
        )  # fmt: skip
        hit = _TOK_BI.get(tok) if ok else None
        if not hit and tok == "vung" and (v := _VUNG_REG.get(nx)):
            hit = ("Region", v)
        if hit and hit[0] not in skip:
            flt[hit[0]] = list(dict.fromkeys([*flt.get(hit[0], ()), hit[1]]))
    return flt or None


def _ratio_filters(r_txt: str, rs: RatioDenominatorSpec | None, fb_seg: Any) -> Any:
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
    ts = () if _WHOLE_COMPANY_RE.search(folded) else folded.translate(_SEP).split()
    return None if not ts or "Channel" in _all_dims(ts) else set(zip(ts, ts[1:], strict=False))


def _explicit_same_ch(folded: str, flt: dict[str, list[str]] | None = None) -> bool:
    ps, no_ch = _ch_pairs(folded), not (flt and "Channel" in flt)
    return ps is not None and (bool(ps & _CH_REF_P) or (no_ch and ("kenh", "thanh") in ps))


def _needs_ch(folded: str, flt: dict[str, list[str]] | None) -> bool:
    return _explicit_same_ch(folded, flt) or (
        _ch_pairs(folded) is not None and not flt and not _BI_WHOLE_COMPANY_RE.search(folded)
    )


def _clauses_to_aggs(
    clauses: Sequence[str], premises: ExtractedPremises, *, exclude: Any = None,
    distinct: bool = False, require_metric: bool = False, skip_cmp: bool = False,
    base_seg: Any = None,
) -> list[dict[str, Any]]:  # fmt: skip
    exc, out, fb = exclude or set(), list[dict[str, Any]](), base_seg or premises.bi_segment_filter
    for cl in clauses:
        skip = (require_metric and not _pm._BI_METRIC_WORD_RE.search(cl)) or (
            skip_cmp and (_pm._BREAKDOWN_CUE_RE.search(cl) or _has_compare_cue(cl))
        )
        raw_ps = () if skip else _pp._extract_periods(cl)
        if not (ps := _pp._distinct_period_spans(raw_ps) if distinct else raw_ps):
            continue
        flt = _extract_bi_filters(cl) or (None if _WHOLE_COMPANY_RE.search(cl) else fb)
        out += [_rev_args(s.start, s.end, flt, True) for s in ps if (s.start, s.end) not in exc]
    return out


def _split_bi_clauses(cleaned: str) -> list[str]:
    clean = _NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(cleaned))
    return [p for r in _BI_CLAUSE_SPLIT_RE.split(clean) if (p := r.strip(" ,;:."))]


def _rev_args(s: Any = None, e: Any = None, flt: Any = None, sf: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"metric_id": "Revenue"}
    if s is not None and e is not None:
        out["start"], out["end"] = s, e
    if flt:
        out["filters"] = {k: list(v) for k, v in (sorted(flt.items()) if sf else flt.items())}
    return out


class _BIPlanBuilder:
    def __init__(
        self, cleaned: str, folded: str, premises: ExtractedPremises,
        periods: Sequence[_pp._PeriodSpan], rec_ids: Sequence[str] = (), seg: Any = None,
    ) -> None:  # fmt: skip
        self.cleaned, self.folded, self.premises = cleaned, folded, premises
        self.periods, self.distinct_periods = periods, _pp._distinct_period_spans(periods)
        self.wants_describe = bool(_pm._DESCRIBE_CUE_RE.search(folded))
        self.receipt_subtask_ids, self.seg = tuple(rec_ids), seg
        self.subtasks, self._seen = list[_c.SubTask](), set[Any]()

    def add_tool(self, tool: str, args: dict[str, Any], d: Any = (), b: Any = ()) -> None:
        st, sid = _c.SubTask, f"bi_{len(self.subtasks) + 1}"
        self.subtasks.append(
            st(subtask_id=sid, agent="bi", tool=tool, args=args, depends_on=list(d), bindings=b)
        )

    def add_agg(self, args: dict[str, Any], d: Any = (), b: Any = ()) -> None:
        f = args.get("filters")
        fk = tuple((k, tuple(v)) for k, v in sorted(f.items())) if isinstance(f, dict) and f else ()
        bk = tuple((x.target_arg, x.source_subtask_id, x.source_field, x.transform) for x in b)
        key = (str(args.get("start", "")), str(args.get("end", "")), fk, bk)
        if key not in self._seen:
            self._seen.add(key)
            self.add_tool("aggregate_metric", args, d, b)

    def add_rec(
        self, p: Any = None, sp: Any = None, f: Any = None, ch: bool = False, sf: bool = False
    ) -> None:
        base = _rev_args(sp[0], sp[1], f, sf) if sp else _rev_args(flt=f, sf=sf)
        for rid in self.receipt_subtask_ids:
            bs = (
                *([_b("period_bounds", rid, "issued_date", p)] if p else ()),
                *([_b("filters.Channel", rid, "payment_method", "to_bi_channel")] if ch else ()),
            )
            self.add_agg(dict(base), [rid] if bs else (), bs)

    def add_ratio_target(self, rs: Any, *, fallback_mq: bool) -> None:
        span, sf, recs = None, False, self.receipt_subtask_ids
        r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or self.cleaned
        r_fold, flt = fold_ascii(r_txt), _ratio_filters(r_txt, rs, self.seg)
        if rs and rs.has_explicit_period and rs.period_start and rs.period_end:
            span, sf = (rs.period_start, rs.period_end), True
        elif fallback_mq and (mq := [p for p in self.periods if p.granularity != "year"]):
            span = (mq[0].start, mq[0].end)
        elif not (rs and rs.has_ratio_clause) and self.distinct_periods:
            span = (self.distinct_periods[0].start, self.distinct_periods[0].end)
        flt = _drop_ch(flt) if recs and _explicit_same_ch(r_fold, flt) else flt
        if span is not None and recs and _needs_ch(r_fold, flt):
            self.add_rec(sp=span, f=flt, ch=True, sf=sf)
        elif span is not None:
            self.add_agg(_rev_args(span[0], span[1], flt, sf))
        elif recs and (rel := _pm.receipt_relative_period_transform(r_txt)):
            self.add_rec(rel, f=flt, ch=_needs_ch(r_fold, flt), sf=True)
        else:
            self.add_tool("describe_dataset", {})

    def add_penalty_year(self, flt: Any, fallback_2025: bool) -> None:
        rel = _pm.receipt_relative_period_transform(self.cleaned, allow_prior_year=True)
        ys = [p for p in self.periods if p.granularity == "year"] if fallback_2025 else []
        if (vy := self.premises.violation_year) is not None:
            y = vy - 1
        elif ys:
            y = int(ys[0].start[:4])
        elif self.receipt_subtask_ids and rel == "prior_calendar_year_bounds":
            self.add_rec("prior_calendar_year_bounds", f=flt)
            return self.add_tool("describe_dataset", {}) if self.wants_describe else None
        elif fallback_2025:
            y = 2025
        else:
            return self.add_tool("describe_dataset", {})
        self.add_agg(_rev_args(f"{y:04d}-01-01", f"{y + 1:04d}-01-01", flt))
        self.add_tool("describe_dataset", {}) if self.wants_describe or y != 2025 else None

    def try_comparison(self, *, breakdown_dim: BIDimension | None) -> bool:
        cls = _split_bi_clauses(self.cleaned) if len(self.distinct_periods) > 2 else ()
        hit = _pm._BREAKDOWN_CUE_RE.search if breakdown_dim is not None else _has_compare_cue
        comp = next(
            (c for cl in cls if hit(cl) and (c := _pick_cmp_periods(cl, _pp._extract_periods(cl)))),
            None,
        ) or _pick_cmp_periods(self.cleaned, self.periods)
        if comp is None:
            return False
        (ps, pe), (cs, ce) = comp
        flt = {k: list(v) for k, v in self.seg.items() if k != breakdown_dim} if self.seg else None
        args: dict[str, Any] = {
            "metric_id": "Revenue", "previous_start": ps, "previous_end": pe,
            "current_start": cs, "current_end": ce,
            **({"dimension": breakdown_dim} if breakdown_dim is not None else {}),
            **({"filters": flt} if flt else {}),
        }  # fmt: skip
        self.add_tool("breakdown_change" if breakdown_dim is not None else "compare_periods", args)
        cap = 5 if self.wants_describe else 6
        for ex in _clauses_to_aggs(
            cls, self.premises, exclude={(ps, pe), (cs, ce)}, distinct=True,
            skip_cmp=True, base_seg=self.seg,
        ):  # fmt: skip
            self.add_agg(ex) if len(self.subtasks) < cap else None
        self.add_tool("describe_dataset", {}) if self.wants_describe else None
        return True

    def add_ratio_only(self, rs: RatioDenominatorSpec | None) -> None:
        ct, txt = (rs.ratio_clause_text if rs else None), self.cleaned
        if ct or len(self.distinct_periods) > 1:
            txt = f"{txt[:i]} ; {txt[i + len(ct) :]}" if ct and (i := txt.find(ct)) != -1 else txt
            cls = [
                s for c in _SEMI_SPLIT_RE.split(_NEG_PAREN_EXCLUSION_RE.sub(" ", fold_ascii(txt)))
                if (s := c.strip())
            ]  # fmt: skip
            for ex in _clauses_to_aggs(cls, self.premises, require_metric=True, base_seg=self.seg):
                self.add_agg(ex)
        self.add_ratio_target(rs, fallback_mq=False)
        self.add_tool("describe_dataset", {}) if self.wants_describe else None

    def add_standard_agg(self) -> None:
        cap = 5 if self.wants_describe else 6
        flt = None if _WHOLE_COMPANY_RE.search(self.folded) else self.seg
        if len(self.distinct_periods) >= 2:
            seen, cls = set[tuple[str, str]](), _split_bi_clauses(self.cleaned)
            for ca in _clauses_to_aggs(cls, self.premises, distinct=True, base_seg=flt):
                if len(self.subtasks) < cap:
                    self.add_agg(ca)
                    seen.add((str(ca["start"]), str(ca["end"])))
            for s in self.distinct_periods:
                if len(self.subtasks) < cap and (s.start, s.end) not in seen:
                    self.add_agg(_rev_args(s.start, s.end, flt))
        elif self.distinct_periods:
            sp = self.distinct_periods[0]
            self.add_agg(_rev_args(sp.start, sp.end, flt))
        elif self.receipt_subtask_ids and (
            rel := _pm.receipt_relative_period_transform(self.cleaned, allow_prior_year=True)
        ):
            rf = _drop_ch(flt) if _explicit_same_ch(self.folded, flt) else flt
            self.add_rec(rel, f=rf, ch=_needs_ch(self.folded, rf))
        elif self.receipt_subtask_ids:
            self.add_tool("describe_dataset", {})
        else:
            self.add_agg(_rev_args("2025-01-01", "2026-01-01", flt))
        self.add_tool("describe_dataset", {}) if self.wants_describe else None


def _pick_cmp_periods(text: str, periods: Sequence[_pp._PeriodSpan]) -> Any:
    if len(dist := _pp._distinct_period_spans(periods)) < 2:
        return None
    a, b, folded = dist[0], dist[1], fold_ascii(text)
    vs_m = _pp._VS_DIRECTION_RE.search(folded)
    if vs_m is not None and vs_m.end() <= a.pos:
        return (a.start, a.end), (b.start, b.end)
    if vs_m is None:
        pre, mid = folded[: a.pos].translate(_SEP).split(), folded[a.pos : b.pos]
        mt, arr = mid.translate(_SEP).split(), ("->" in mid or chr(8594) in text)
        if (pre and pre[-1] in _FROM_T) or arr or (mt and mt[-1] in _TO_T):
            return (a.start, a.end), (b.start, b.end)
    return _pp._select_comparison_periods(text, periods)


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
    has_r = bool(has_receipt and _has_ratio_cue(cleaned, folded, rs))
    r_txt = (rs.ratio_clause_text if rs else None) or cleaned
    rel_r = has_rec and bool(_pm.receipt_relative_period_transform(r_txt))
    py_tr = _pm.receipt_relative_period_transform(cleaned, allow_prior_year=True)
    py_ok = has_rec and py_tr == "prior_calendar_year_bounds"
    exp_rs = bool(rs and rs.has_explicit_period and rs.period_start and rs.period_end)
    exp_p = exp_rs or (not (rs and rs.has_ratio_clause) and bool(b.distinct_periods))
    if (has_r and rs is not None and not exp_p and not rel_r and not has_pen) or (
        has_pen and "violation_year" in ks and not py_ok and not has_r
    ):
        b.add_tool("describe_dataset", {})
    elif has_r and has_pen:
        b.add_ratio_target(rs, fallback_mq=True)
        wc = _WHOLE_COMPANY_RE.search(folded) or _BI_WHOLE_COMPANY_RE.search(folded)
        b.add_penalty_year(_drop_ch(b.seg) if (not wc and b.seg) else None, False)
    elif has_pen:
        b.add_penalty_year(None if _WHOLE_COMPANY_RE.search(folded) else b.seg, True)
    elif (dim is not None and b.try_comparison(breakdown_dim=dim)) or (
        not has_r and len(b.distinct_periods) >= 2 and _has_compare_cue(folded)
        and b.try_comparison(breakdown_dim=None)
    ):  # fmt: skip
        pass
    elif has_r and (exp_p or rel_r):
        b.add_ratio_only(rs)
    elif b.wants_describe and not (
        b.periods or b.seg or _pm._BI_METRIC_WORD_RE.search(folded)
        or ("bao", "nhieu", "vnd") in zip(
            (ts := folded.translate(_SEP).split()), ts[1:], ts[2:], strict=False
        )
    ):  # fmt: skip
        b.add_tool("describe_dataset", {})
    else:
        b.add_standard_agg()
    return b.subtasks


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
    agg_s = {(a["start"], a["end"]) for f in fb_aggs if "start" in (a := f.args) and "end" in a}
    spans.update(agg_s)
    span = (t.args.get("start"), t.args.get("end"))
    cmp_s = {
        (a[k1], a[k2]) for f in fb_bis if f.tool in _CMP_TOOLS for a in (f.args,)
        for k1, k2 in (("previous_start", "previous_end"), ("current_start", "current_end"))
        if k1 in a and k2 in a
    }  # fmt: skip
    if _has_db(t):
        exp = bool(rs and rs.has_explicit_period and fb_aggs)
        return exp and all(not _has_db(f) for f in fb_aggs)
    if fb_bis:
        bad = span in (cmp_s - agg_s) or (bool(spans) and span not in spans)
        return bad or (not spans and not fb_aggs)
    return bool(rs and rs.has_explicit_period and span != (rs.period_start, rs.period_end))


def _has_ch_bind(t: _c.SubTask) -> bool:
    return any(b.target_arg == "filters.Channel" for b in t.bindings)


def _same_bi_slot(f: _c.SubTask, db: bool, sp: tuple[Any, Any]) -> bool:
    return _has_db(f) == db and (db or (f.args.get("start"), f.args.get("end")) == sp)


def _bi_filter_drifted(
    t: _c.SubTask, fb_aggs: Sequence[_c.SubTask],
    rs: RatioDenominatorSpec | None, premises: ExtractedPremises, cleaned: str,
) -> bool:  # fmt: skip
    def nf(flt: Any) -> dict[str, list[str]]:
        return {k: sorted(v) for k, v in flt.items()} if isinstance(flt, dict) else {}

    t_flt, b_ch, allowed = nf(t.args.get("filters")), _has_ch_bind(t), dict[str, set[str]]()
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or cleaned
    q_flt = _extract_bi_filters(cleaned, premises.bi_segment_filter) or {}
    r_flt = _ratio_filters(r_txt, rs, None) or {}
    for src in (q_flt, r_flt, *(f.args.get("filters") or {} for f in fb_aggs)):
        for dim, vs in src.items():
            allowed.setdefault(dim, set()).update(vs)
    for d, vs in t_flt.items():
        if not (d == "Channel" and b_ch) and not (set(vs) <= allowed.get(d, set())):
            return True
    want_ch = _explicit_same_ch(fold_ascii(r_txt), r_flt) and bool(
        (rs and rs.has_ratio_clause) or any(_has_ch_bind(f) for f in fb_aggs)
    )
    if fb_aggs:
        db, sp = _has_db(t), (t.args.get("start"), t.args.get("end"))
        mfb = [f for f in fb_aggs if _same_bi_slot(f, db, sp)] or fb_aggs
        return not any(
            (not b_ch or _has_ch_bind(f)) and (not (want_ch and _has_ch_bind(f)) or b_ch)
            and all(t_flt.get(d) == vs for d, vs in nf(f.args.get("filters")).items()) for f in mfb
        )  # fmt: skip
    raw = r_flt if (rs and rs.has_ratio_clause and r_flt) else q_flt
    exp = nf(_drop_ch(raw) if want_ch else raw)
    return any(t_flt.get(d) != vs for d, vs in exp.items()) or (want_ch and not b_ch)


def _bi_drifted(t: _c.SubTask, fb_bis: Sequence[_c.SubTask], q: str, p: ExtractedPremises) -> bool:
    if t.tool != "aggregate_metric":
        return False
    rs = extract_ratio_denominator_spec(q)
    aggs = [f for f in fb_bis if f.tool == "aggregate_metric"]
    return _bi_period_drifted(t, fb_bis, aggs, rs, q, p) or _bi_filter_drifted(t, aggs, rs, p, q)
