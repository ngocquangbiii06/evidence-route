"""Deterministic factual premise extraction from sanitized user queries."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from evidence_route.bi import RatioDenominatorSpec, extract_ratio_denominator_spec
from evidence_route.planning import models as _pm
from evidence_route.planning import periods as _per
from evidence_route.planning import premise_patterns as _pp
from evidence_route.planning.models import ExtractedPremises, PaymentMethod
from evidence_route.planning.premise_requirements import _parse_vnd_amount
from evidence_route.routing import detect_oos_reason
from evidence_route.shared import domain_signals as _ds
from evidence_route.shared.text_norm import fold_ascii

_PREV_SEG_NON_VIOLATION_RE = re.compile(
    r"\b(?:doanh\s+thu|revenue|r[0-9]{4}|hoa\s+don|bien\s+lai|da\s+chi|prior\s+spend)\b"
)


def _pairs(spec: str) -> frozenset[tuple[str, str]]:
    ws = spec.split()
    return frozenset((ws[i], ws[i + 1]) for i in range(0, len(ws), 2))


_CAP_PAIR_CUES = _pairs("han muc gioi han muc toi quy dinh")
_PAY_ACT_TOKS, _COND_TOKS = _pp._w("thanh tra dung mua"), _pp._w("neu if assuming")
_COND_PAIRS, _UNCERTAIN_TOKS = _pairs("gia su truong hop"), _pp._w("lieu whether unsure")
_UNCERTAIN_PAIRS = _pairs(
    "chua ro khong ro chua chac khong chac khong biet not sure co phai phai chang"
)
_POST_Q_PAIRS = _pairs(
    "thi sao hay khong hay chua hoac khong or not phai khong dung khong khong nhi chua nhi hay sao"
)
_Q_TAIL_TOKS, _K3_NEG_STOP = _pp._w("a u ha sao nhi chu"), _pp._w("nhung song tuy da")
_K3_GRANT_PAIRS, _K3_NEG_TOKS = _pairs("khoan 3 tran bo muc bo bo sung"), _pp._w("khong chua chang")
_K3_DENY_TOKS, _K3_GRANT_VERBS = _pp._w("khong chua"), _pp._w("ap huong duoc mo")
_K3_CHO_NEXT = _pp._w("phep huong ap nhom")
_BI_META_TOKS = _pp._w("phu chieu cot schema coverage record row csv moc")
_BI_META_PAIRS = _pairs("giai doan pham vi mo ta cau truc")
_BAD_TREN, _DEIC3 = _pp._w("vi cong mang he ung nen app kenh tai"), _pp._w("nay do kia")
_DEIC5, _CAT_PRE = _pp._w("nay do kia vua tiep"), _pp._w("nhom loai dang muc")
_PHIEU_MOD, _DOC_P = _pp._w("thu chi"), _pairs("hoa don bien lai chung tu")
_GD_P, _TT_P, _KACT = _pairs("giao dich"), _pairs("thanh toan"), _pairs("thanh toan chuyen tien")
_OPEN_PUNCT_SPACE = str.maketrans({ch: " " for ch in "([\"'\u201c\u2018"})


def _toks(text: str) -> list[str]:
    return [t.strip(_pm._TOK_STRIP) for t in text.split() if t.strip(_pm._TOK_STRIP)]


def _clause_slice(folded: str, pos: int) -> str:
    return folded[max(folded.rfind(ch, 0, pos) for ch in ".;?!\n") + 1 : pos]


def _has_tp(ts: Sequence[str], toks: frozenset[str], pairs: frozenset[tuple[str, str]]) -> bool:
    return bool((set(ts) & toks) or (set(zip(ts, ts[1:], strict=False)) & pairs))


def _is_q_tail(tail: Sequence[str], is_q: bool) -> bool:
    if not tail:
        return is_q
    if is_q and (tail[-1] in _Q_TAIL_TOKS or tail[0] in ("hay", "hoac", "or")):
        return True
    ps = set(zip(tail, tail[1:], strict=False))
    return (len(tail) == 1 and tail[0] in _K3_DENY_TOKS) or bool(ps & _POST_Q_PAIRS)


def _has_asserted(folded: str, rx: re.Pattern[str]) -> bool:
    for m in rx.finditer(folded):
        pre = _clause_slice(folded, m.start())
        pre_cl = pre[pre.rfind(",") + 1 :] if "," in pre else pre
        c_hit = _has_tp(_toks(pre), _COND_TOKS, _COND_PAIRS)
        if c_hit or _has_tp(_toks(pre_cl), _UNCERTAIN_TOKS, _UNCERTAIN_PAIRS):
            continue
        after = folded[m.end() :]
        bound = _pp._CLAUSE_BOUNDARY_RE.search(after)
        tail = _toks(after[: bound.start()] if bound else after)
        if _is_q_tail(tail, bool(bound and bound.group() == "?")):
            continue
        if bound and bound.group() == ",":
            b2 = _pp._CLAUSE_BOUNDARY_RE.search(a2 := after[bound.end() :])
            t2 = _toks(a2[: b2.start()] if b2 else a2)
            if t2 and len(t2) <= 3 and _is_q_tail(t2, bool(b2 and b2.group() == "?")):
                continue
        mt = _toks(folded[m.start() : m.end()])
        if not (tail and mt and mt[0] == "co" and tail[-1] in _K3_DENY_TOKS and "co" not in tail):
            return True
    return False


def _is_rule_ref_method(folded: str, match: re.Match[str]) -> bool:
    ts = _toks(_clause_slice(folded, match.start()))[-7:]
    n = len(ts)
    idx = [
        i for i, t in enumerate(ts)
        if t == "tran" or (i + 1 < n and (t, ts[i + 1]) in _CAP_PAIR_CUES)
    ]  # fmt: skip
    return bool(idx) and not (set(ts[idx[-1] + 1 :]) & _PAY_ACT_TOKS)


def _extract_k3_cap_grant(folded: str) -> bool | None:
    sents = folded.replace("?", "?\n").replace(".", "\n").replace("!", "\n").replace(";", "\n")
    for seg in sents.splitlines():
        if _has_tp(_toks(seg), _COND_TOKS, _COND_PAIRS):
            continue
        for cl in seg.split(","):
            ts = _toks(cl)
            ps = set(zip(ts, ts[1:], strict=False))
            bad = not ts or "?" in cl or _has_tp(ts, _UNCERTAIN_TOKS, _UNCERTAIN_PAIRS)
            if bad or ts[-1] in _K3_DENY_TOKS or not (ps & _K3_GRANT_PAIRS) or (ps & _POST_Q_PAIRS):
                continue
            v_idx = [
                i
                for i, t in enumerate(ts)
                if (t == "cap" and (not i or ts[i - 1] != "cung"))
                or t in _K3_GRANT_VERBS
                or (t == "cho" and i + 1 < len(ts) and ts[i + 1] in _K3_CHO_NEXT)
            ]

            neg = ("tu", "choi") in ps or any(
                bool(
                    set(w[max((j + 1 for j, x in enumerate(w) if x in _K3_NEG_STOP), default=0) :])
                    & _K3_NEG_TOKS
                )
                for i in v_idx
                for w in (ts[max(0, i - 8) : i],)
            )
            if neg and ("nhom" in ts or ("bo", "sung") in ps or ("tran", "bo") in ps):
                return False
            if not neg and v_idx and "nhom" in ts:
                return True
    return None


def _is_uncertain_method_mention(folded: str, match: re.Match[str]) -> bool:
    before, after = folded[: match.start()], folded[match.end() :]
    bounds = list(_pp._CLAUSE_BOUNDARY_RE.finditer(before))
    cb = before[bounds[-1].end() :] if bounds else before
    u_re, q_re = _pp._METHOD_UNCERTAIN_BEFORE_RE, _pp._METHOD_QUESTIONED_AFTER_RE
    if u_re.search(cb) or q_re.match(after):
        return True
    if not _pp._METHOD_SOFT_UNCERTAIN_BEFORE_RE.search(cb):
        return False
    end = _pp._CLAUSE_BOUNDARY_RE.search(after)
    tail = after[: end.start()] if end else after
    return not ((end and end.group() == "?") or _pp._QUESTION_TAIL_RE.search(tail))


def _extract_payment_method(cleaned: str) -> PaymentMethod | None:
    f = fold_ascii(cleaned)
    cands: tuple[tuple[re.Pattern[str], PaymentMethod], ...] = (
        (_pp._PAYMENT_CASH_RE, "cash"), (_pp._PAYMENT_EWALLET_RE, "e_wallet"),
        (_pp._PAYMENT_BANK_TRANSFER_RE, "bank_transfer"), (_pp._PAYMENT_CARD_RE, "card"),
    )  # fmt: skip
    if any(_is_uncertain_method_mention(f, m) for pat, _ in cands for m in pat.finditer(f)):
        return None
    if _pp._PAYMENT_CASH_RE.search(f) and not _pp._CASH_NEGATED_RE.search(f):
        return "cash"
    for pat, md in cands[1:]:
        if any(not _is_rule_ref_method(f, m) for m in pat.finditer(f)):
            return md
    return "card" if _pp._PAYMENT_CARD_ACCENTED_RE.search(cleaned) else None


def _extract_merchant_exempt(cleaned: str) -> bool | None:
    f = fold_ascii(cleaned)
    if _has_asserted(f, _pp._MERCHANT_NOT_EXEMPT_RE):
        return False
    return True if _has_asserted(f, _pp._MERCHANT_EXEMPT_RE) else None


def _extract_essential_service(cleaned: str) -> bool | None:
    f = fold_ascii(cleaned)
    if (k3 := _extract_k3_cap_grant(f)) is False or _has_asserted(f, _pp._NOT_ESSENTIAL_RE):
        return False
    if _has_asserted(f, _pp._ESSENTIAL_SERVICE_RE) or k3 is True:
        return True
    return False if _has_asserted(f, _pp._COMMERCIAL_GOODS_RE) else None


def _extract_monthly_prior_spend(cleaned: str) -> Decimal | None:
    f, fs = (x := fold_ascii(cleaned)), x.translate(_OPEN_PUNCT_SPACE)
    for m in _pp._PRIOR_SPEND_AMOUNT_RE.finditer(fs):
        pt = _toks(f[m.start() : m.start("num")])
        bad = "tran" in pt or any(len(t) == 5 and t[0] == "r" and t[1:].isdigit() for t in pt)
        if not bad and not (set(zip(pt, pt[1:], strict=False)) & _pairs("han muc muc toi")):
            if (parsed := _parse_vnd_amount(m.group("num"), m.group("unit"))) is not None:
                i = m.start("num") - 1
                pre = i <= 0 or fs[i - 1].isspace() or f[i - 1] in ":=,"
                return -parsed if (i >= 0 and f[i] in ("-", "−") and pre) else parsed
    return Decimal("0") if _pp._ZERO_PRIOR_SPEND_RE.search(f) else None


def _extract_violation_year(cleaned: str) -> int | None:
    def fy(m: re.Match[str] | None) -> int | None:
        return None if m is None else next((int(g) for g in m.groups() if g is not None), None)

    m1 = _pm._LEGAL_CITE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), fold_ascii(cleaned))
    masked = _pp._REVENUE_YEAR_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), m1)
    for pat in (_pp._VIOLATION_YEAR_AFTER_RE, _pp._VIOLATION_YEAR_BEFORE_RE):
        if (y := fy(pat.search(masked))) is not None:
            return y
    yr = _pp._VIOLATION_TIME_YEAR_RE
    s_m = masked.replace("?", "\n").replace(".", "\n").replace("!", "\n").replace(";", "\n")
    segs = [s.strip() for s in s_m.splitlines() if s.strip()]
    for i, seg in enumerate(segs):
        if not _pp._VIOLATION_TRIGGER_RE.search(seg):
            continue
        prev = segs[i - 1] if i > 0 and not _PREV_SEG_NON_VIOLATION_RE.search(segs[i - 1]) else ""
        if (y := fy(yr.search(seg)) or (fy(yr.search(prev)) if prev else None)) is not None:
            return y
    return None


def _infer_scenario_hint(f: str, cash_ask: bool, vy: int | None, rs: Any, has_rec: bool) -> str:
    has_lim = bool(_pm._EWALLET_LIMIT_CUE_RE.search(f) or _pp.has_exceed_limit_cue(f))
    has_pen = bool(_pm._PENALTY_CUE_RE.search(f)) or vy is not None
    has_rat = bool(
        (rs and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(f)
        or (has_rec and _pp.has_ratio_pct_ask(f))
    )  # fmt: skip
    rules = (
        (cash_ask, "ewallet_cash_prohibition"),
        (has_lim and (has_rat or has_pen), "all_three_compliance_audit"),
        (has_lim, "ewallet_monthly_limit"), (has_pen, "dpl_cross_border_penalty_cap"),
        (has_rat, "receipt_to_segment_revenue_ratio"),
        (_pm._BREAKDOWN_CUE_RE.search(f), "bi_breakdown_change"),
        (_pm._COMPARE_CUE_RE.search(f), "bi_compare_periods"),
        (_pm._DESCRIBE_CUE_RE.search(f), "bi_describe_dataset"),
    )  # fmt: skip
    return next((h for ok, h in rules if ok), "")


def _extract_unattached_receipt_flags(cleaned: str, f: str, att_ids: Any) -> tuple[bool, bool]:
    if att_ids is None:
        return False, False
    att = {rid.lower() for rid in _pm._valid_attached_receipt_ids(att_ids)}
    if ids := [rid.lower() for rid in _pm._RECEIPT_ID_INLINE_RE.findall(cleaned)]:
        return any(rid not in att for rid in ids), False
    return (True, True) if not att and _pp.has_generic_my_receipt(f) else (False, False)


class _Ctx:
    def __init__(
        self, cleaned: str, folded: str, b: tuple[bool, ...], vy: int | None,
        periods: Sequence[_per._PeriodSpan], rs: RatioDenominatorSpec | None, keys: list[str],
    ) -> None:  # fmt: skip
        self.cleaned, self.folded, self.vy, self.periods = cleaned, folded, vy, periods
        self.rs, self.keys = rs, keys
        self.dpl, self.pen, self.bi_m, self.dpl_rev, self.seg = b[0], b[1], b[2], b[3], b[4]
        self.rec, self.att, self.gen, self.cash = b[5], b[6], b[7], b[8]

    def add(self, key: str) -> None:
        self.keys.append(key) if key not in self.keys else None


def _extract_dpl_uses_company_revenue(cleaned: str, f: str, has_bi: bool, seg: Any) -> bool:
    bi_tok = any(t.strip(_pm._TOK_STRIP) == "BI" for t in cleaned.split())
    if bi_tok or _pp._BI_CONTEXT_FOR_COST_RE.search(f) or seg:
        return True
    if not (has_bi and _pp._SPECIFIC_DPL_SUBJECT_RE.search(f)):
        return False
    ts = _toks(f)
    n, ps = len(ts), set(zip(ts, ts[1:], strict=False))
    if any(ts[i : i + 4] == ["khong", "co", "doanh", "thu"] for i in range(n - 3)):
        return False
    if set(zip(ts, ts[1:], ts[2:], strict=False)) & {
        ("cua", "cong", "ty"), ("cua", "doanh", "nghiep"), ("cong", "ty", "toi"),
        ("cong", "ty", "chung"), ("doanh", "nghiep", "toi"), ("doanh", "nghiep", "chung"),
    }:  # fmt: skip
        return True
    floor = any(ts[i] in ("3", "03", "ba") and ts[i + 1] in ("ty", "ti") for i in range(n - 1))
    rq = bool(ps & _pairs("khi nao ap dung quy dinh")) or any(
        ts[i : i + 4] == ["bao", "nhieu", "phan", "tram"] for i in range(n - 3)
    )
    return not (floor or rq)


def _has_specific_tx_ref(folded: str) -> bool:
    ts = _toks(folded)

    def ok(idx: int, deic: frozenset[str] = _DEIC3) -> bool:
        if idx >= len(ts) or (ts[idx] not in deic and ts[idx] != "tren"):
            return False
        nx = ts[idx + 1] if idx + 1 < len(ts) else ""
        return ts[idx] in deic or not nx or (not nx[0].isdigit() and nx not in _BAD_TREN)

    for i, t in enumerate(ts):
        p, nx = (ts[i - 1] if i > 0 else ""), (ts[i + 1] if i + 1 < len(ts) else "")
        k2 = (nx, ts[i + 2]) if i + 2 < len(ts) else ("", "")
        if (
            ((t, nx) in _GD_P and p not in _CAT_PRE and ok(i + 2, _DEIC5))
            or ((t, nx) in _DOC_P and ok(i + 2))
            or (
                t == "phieu"
                and (ok(i + 1) or (nx in _PHIEU_MOD and ok(i + 2)) or (k2 in _TT_P and ok(i + 3)))
            )
            or (
                t == "khoan" and p != "dieu" and not p.isdigit()
                and (nx in _DEIC3 or (nx == "chi" and ok(i + 2)) or (k2 in _KACT and ok(i + 3)))
            )
        ):  # fmt: skip
            return True
    return False


def _collect_bi_missing_premises(ctx: _Ctx) -> None:
    f, rs, ts = ctx.folded, ctx.rs, _toks(ctx.folded)
    is_r = any(
        ts[i : i + 3] == ["bao", "nhieu", "dong"]
        and ((i > 0 and ts[i - 1] == "co") or (i + 3 < len(ts) and ts[i + 3] == "du"))
        for i in range(len(ts) - 2)
    )
    d_re = _pm._DESCRIBE_CUE_RE.search(f)
    has_desc = bool(d_re) and (is_r or _has_tp(ts, _BI_META_TOKS, _BI_META_PAIRS))
    bdim, dp = (
        _per._detect_breakdown_dimension(ctx.cleaned),
        {(p.start, p.end) for p in ctx.periods},
    )
    r_hit = (rs and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(f) or _pp.has_ratio_pct_ask(f)
    is_rat, rel_p = ctx.rec and bool(r_hit), bool(_pp._RELATIVE_PERIOD_RE.search(f))
    oos = (_ds.CAUSAL_OOS_FOLDED_RE, _ds.FORECAST_OOS_FOLDED_RE, _ds.TAX_OOS_FOLDED_RE)
    leg_f = _ds.CHANNEL_EWALLET_LABEL_FOLDED_RE.sub(" ", f)
    chg_oos = any(r.search(f) for r in oos) or bool(_ds.LEGAL_SIGNAL_FOLDED_RE.search(leg_f))
    cmp_h = _pm._COMPARE_CUE_RE.search(f) or bdim or (_pp.has_compare_change_cue(f) and not chg_oos)
    cmp_p = bool(cmp_h)
    if ctx.bi_m and not ctx.periods:
        bare = bool(_pp._BARE_MONTH_NUM_RE.search(f) or _pp._BARE_QUARTER_NUM_RE.search(f))
        if bare or not (has_desc or ctx.dpl or ctx.rec or rel_p or cmp_p):
            ctx.add("bi_period_year")
    dpl_pen = ctx.dpl and ctx.pen
    if ctx.bi_m and len(dp) < 2 and (
        (rel_p and not (dpl_pen and ctx.vy is not None)) or (cmp_p and not is_rat and not dpl_pen)
    ):  # fmt: skip
        ctx.add("bi_comparison_periods")
    r_txt = (rs.ratio_clause_text if rs and rs.ratio_clause_text else None) or ctx.cleaned
    if (
        is_rat and not (rs and rs.has_explicit_period)
        and not (not (rs and rs.has_ratio_clause) and ctx.periods)
        and not _pm.has_receipt_relative_period(r_txt)
    ):  # fmt: skip
        ctx.add("bi_denominator_period")


_V76_LA, _V76_LS = _pp._V76_LICENSE_TIME_ASK_RE, _pp._V76_LICENSE_SPECIFIC_STAGE_RE
_LEGAL_PAIR_GATES = (
    (_pp._NOTICE_DEADLINE_ASK_RE, _pp._SPECIFIC_NOTICE_CONTEXT_RE, "legal_notice_obligation"),
    (_V76_LA, _V76_LS, "v76_license_procedure_type"),
)


def _collect_legal_missing_premises(ctx: _Ctx, pm: Any, m_ex: Any, prior: Any, ess: Any) -> None:
    f = ctx.folded
    if (
        ctx.dpl and ctx.pen and ctx.dpl_rev
        and ctx.vy is None and not any(p.granularity == "year" for p in ctx.periods)
    ):  # fmt: skip
        ctx.add("violation_year")
        ctx.add("entity_scope") if not ctx.seg else None
    for ask, excl, key in _LEGAL_PAIR_GATES:
        ctx.add(key) if ask.search(f) and not excl.search(f) else None
    if (
        ctx.dpl and _pp._GENERIC_DPL_MAX_FINE_ASK_RE.search(f)
        and not ctx.dpl_rev and not _pp._SPECIFIC_DPL_VIOLATION_RE.search(f)
    ):  # fmt: skip
        ctx.add("dpl_violation_type")
        ctx.add("dpl_violator_entity_type") if not _pp._SPECIFIC_DPL_SUBJECT_RE.search(f) else None
    sz, cl = _pp._SPECIFIC_ENTERPRISE_SIZE_RE, _pp._CLOUD_OR_XB_DPIA_RE
    if _pp._DPIA_EXEMPT_ASK_RE.search(f) and not (sz.search(f) or cl.search(f)):
        ctx.add("enterprise_size_type")
        ctx.add("sensitive_or_large_scale_data_activity")
    if (ctx.dpl or "dieu 24" in f) and _pp._CHILD_CONSENT_ASK_RE.search(f):
        ctx.add("l91_child_age") if not _pp._CHILD_AGE_OR_GENERAL_EXCLUSION_RE.search(f) else None
    ew_ok = not (ctx.att or ctx.gen or ctx.cash or ctx.dpl) and (pm is None or pm == "e_wallet")
    if ew_ok and m_ex is not True and _has_specific_tx_ref(f) and _pp.has_exceed_limit_cue(f):
        ctx.add("is_merchant_exempt") if m_ex is None else None
        ctx.add("monthly_prior_spend_vnd") if (prior is None or prior < 0) else None
        cap = Decimal("100000000") if ess is False else Decimal("300000000")
        ctx.add("unattached_generic_receipt") if (prior is None or prior <= cap) else None


def extract_premises(
    query: str, attached_receipt_ids: Sequence[str] | None = None
) -> ExtractedPremises:
    if not (cleaned := _pm._sanitize_untrusted_query(query)):
        return ExtractedPremises()
    f, nfc = fold_ascii(cleaned), unicodedata.normalize("NFC", cleaned)
    cash_ask, vy = bool(_pp._CASH_PROHIBITION_RE.search(f)), _extract_violation_year(cleaned)
    periods, rs = _per._extract_periods(cleaned), extract_ratio_denominator_spec(cleaned)
    bi_seg, bm0 = _per._extract_bi_segment_filter(cleaned), bool(_pm._BI_METRIC_WORD_RE.search(f))
    val_att = attached_receipt_ids and _pm._valid_attached_receipt_ids(attached_receipt_ids)
    cost = _pp._UNSUPPORTED_BI_COST_RE.search(f) and _pp._BI_CONTEXT_FOR_COST_RE.search(f)
    oob = _pp._UNSUPPORTED_BI_METRIC_RE.search(f) or (cost and not _pp._TAX_OR_RECEIPT_RE.search(f))
    tax_oob = detect_oos_reason(cleaned, True, attached_receipt_ids=val_att) if val_att else None
    scope_oob = "unsupported_bi_metric" if oob else tax_oob
    certify = bool(_pp._CERTIFY_RECEIPT_RE.search(f) or _pp._CERTIFY_RECEIPT_NFC_RE.search(nfc))
    m_unatt, gen_unatt = _extract_unattached_receipt_flags(cleaned, f, attached_receipt_ids)
    has_att = bool(val_att or _pm._RECEIPT_ID_INLINE_RE.search(cleaned))
    has_rec = has_att or bool(_pp._RECEIPT_MENTION_FOLDED_RE.search(f))
    dpl_rev = _extract_dpl_uses_company_revenue(cleaned, f, bm0, bi_seg)
    pm, m_ex = _extract_payment_method(cleaned), _extract_merchant_exempt(cleaned)
    ess, prior = _extract_essential_service(cleaned), _extract_monthly_prior_spend(cleaned)
    keys: list[str] = ["unattached_generic_receipt"] if gen_unatt else []
    if scope_oob is None:
        ts = _toks(f)
        ps, tr = set(zip(ts, ts[1:], strict=False)), set(zip(ts, ts[1:], ts[2:], strict=False))
        bi_m = bm0 or bool((ps & {("doanh", "so")}) or (tr & {("tien", "ban", "hang")}))
        pen = bool(_pm._PENALTY_CUE_RE.search(f) or (ps & {("phat", "toi"), ("tien", "phat")}))
        bits = (
            bool(_pp._DPL_DOMAIN_RE.search(f)), pen, bi_m, dpl_rev, bool(bi_seg),
            has_rec, has_att, gen_unatt, cash_ask,
        )  # fmt: skip
        ctx = _Ctx(cleaned, f, bits, vy, periods, rs, keys)
        _collect_bi_missing_premises(ctx)
        _collect_legal_missing_premises(ctx, pm, m_ex, prior, ess)
    return ExtractedPremises(
        payment_method_override=pm, is_merchant_exempt=m_ex,
        is_essential_service=ess, monthly_prior_spend_vnd=prior,
        violation_year=vy, cash_prohibition_ask=cash_ask, bi_segment_filter=bi_seg,
        scenario_hint=_infer_scenario_hint(f, cash_ask, vy, rs, has_rec),
        missing_premise_keys=tuple(keys), scope_out_of_bounds_reason=scope_oob,
        certify_receipt_ask=certify, mentions_unattached_receipt=m_unatt,
        dpl_uses_company_revenue=dpl_rev,
    )  # fmt: skip


__all__ = ["extract_premises"]
