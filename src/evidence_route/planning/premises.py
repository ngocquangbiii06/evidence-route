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
from evidence_route.shared.text_norm import fold_ascii

_PREV_SEG_NON_VIOLATION_RE = re.compile(
    r"\b(?:doanh\s+thu|revenue|r[0-9]{4}|hoa\s+don|bien\s+lai|da\s+chi|prior\s+spend)\b"
)
_CAP_PAIR_CUES = frozenset({("han", "muc"), ("gioi", "han"), ("muc", "toi"), ("quy", "dinh")})
_PAY_ACT_TOKS = frozenset({"thanh", "tra", "dung", "mua"})
_COND_TOKS = frozenset({"neu", "if", "assuming"})
_COND_PAIRS = frozenset({("gia", "su"), ("truong", "hop")})
_K3_GRANT_PAIRS = frozenset({("khoan", "3"), ("tran", "bo"), ("muc", "bo"), ("bo", "sung")})
_BI_META_TOKS = frozenset("phu chieu cot schema coverage record row csv moc".split())
_BI_META_PAIRS = frozenset({("giai", "doan"), ("pham", "vi"), ("mo", "ta"), ("cau", "truc")})
_BAD_TREN, _DEIC3 = _pp._w("vi cong mang he ung nen app kenh tai"), _pp._w("nay do kia")
_DEIC5, _CAT_PRE = _pp._w("nay do kia vua tiep"), _pp._w("nhom loai dang muc")
_PHIEU_MOD, _DOC_P = _pp._w("thu chi"), _pp._p("hoa don|bien lai|chung tu")
_GD_P, _TT_P, _KACT = _pp._p("giao dich"), _pp._p("thanh toan"), _pp._p("thanh toan|chuyen tien")


def _toks(text: str) -> list[str]:
    return [t.strip(_pm._TOK_STRIP) for t in text.split() if t.strip(_pm._TOK_STRIP)]


def _clause_slice(folded: str, pos: int) -> str:
    return folded[max(folded.rfind(ch, 0, pos) for ch in ".;?!\n") + 1 : pos]


def _is_conditional(text: str) -> bool:
    ts = _toks(text)
    return bool((set(ts) & _COND_TOKS) or (set(zip(ts, ts[1:], strict=False)) & _COND_PAIRS))


def _is_rule_ref_method(folded: str, match: re.Match[str]) -> bool:
    ts = _toks(_clause_slice(folded, match.start()))[-7:]
    n = len(ts)
    idx = [
        i for i, t in enumerate(ts)
        if t == "tran" or (i + 1 < n and (t, ts[i + 1]) in _CAP_PAIR_CUES)
    ]  # fmt: skip
    return bool(idx) and not (set(ts[idx[-1] + 1 :]) & _PAY_ACT_TOKS)


def _has_k3_cap_grant(folded: str) -> bool:
    for seg in folded.replace(".", "\n").replace("!", "\n").replace(";", "\n").splitlines():
        if "?" in seg or _is_conditional(seg):
            continue
        ts = _toks(seg)
        if ts and ts[-1] not in ("khong", "chua") and (set(ts) & {"cap", "cho"}) and "nhom" in ts:
            if set(zip(ts, ts[1:], strict=False)) & _K3_GRANT_PAIRS:
                return True
    return False


def _is_uncertain_method_mention(folded: str, match: re.Match[str]) -> bool:
    before, after = folded[: match.start()], folded[match.end() :]
    bounds = list(_pp._CLAUSE_BOUNDARY_RE.finditer(before))
    c_before = before[bounds[-1].end() :] if bounds else before
    if _pp._METHOD_UNCERTAIN_BEFORE_RE.search(c_before) or _pp._METHOD_QUESTIONED_AFTER_RE.match(
        after
    ):
        return True
    if not _pp._METHOD_SOFT_UNCERTAIN_BEFORE_RE.search(c_before):
        return False
    end = _pp._CLAUSE_BOUNDARY_RE.search(after)
    c_after = after[: end.start()] if end else after
    return not ((end is not None and end.group() == "?") or _pp._QUESTION_TAIL_RE.search(c_after))


def _extract_payment_method(cleaned: str) -> PaymentMethod | None:
    """Payment method the user asserts; None when absent or when they say they are unsure."""
    folded = fold_ascii(cleaned)
    cands: tuple[tuple[re.Pattern[str], PaymentMethod], ...] = (
        (_pp._PAYMENT_CASH_RE, "cash"), (_pp._PAYMENT_EWALLET_RE, "e_wallet"),
        (_pp._PAYMENT_BANK_TRANSFER_RE, "bank_transfer"), (_pp._PAYMENT_CARD_RE, "card"),
    )  # fmt: skip
    for pat, _ in cands:
        if any(_is_uncertain_method_mention(folded, m) for m in pat.finditer(folded)):
            return None
    if _pp._PAYMENT_CASH_RE.search(folded) and not _pp._CASH_NEGATED_RE.search(folded):
        return "cash"
    for pat, method in cands[1:]:
        if any(not _is_rule_ref_method(folded, m) for m in pat.finditer(folded)):
            return method
    return "card" if _pp._PAYMENT_CARD_ACCENTED_RE.search(cleaned) else None


def _extract_merchant_exempt(cleaned: str) -> bool | None:
    folded = fold_ascii(cleaned)
    if _pp._MERCHANT_NOT_EXEMPT_RE.search(folded):
        return False
    for m in _pp._MERCHANT_EXEMPT_RE.finditer(folded):
        pre = _clause_slice(folded, m.start())
        if _is_conditional(pre) or tuple(_toks(pre)[-2:]) == ("co", "phai"):
            continue
        after = folded[m.end() :]
        end = _pp._CLAUSE_BOUNDARY_RE.search(after)
        tail = _toks(after[: end.start()] if end else after)
        if not tail or tail[-1] not in ("khong", "chua"):
            return True
    return None


def _extract_essential_service(cleaned: str) -> bool | None:
    if _pp._NOT_ESSENTIAL_RE.search(f := fold_ascii(cleaned)):
        return False

    def u(rx: re.Pattern[str]) -> bool:
        return any(not _is_conditional(_clause_slice(f, m.start())) for m in rx.finditer(f))

    if u(_pp._ESSENTIAL_SERVICE_RE) or _has_k3_cap_grant(f):
        return True
    return False if u(_pp._COMMERCIAL_GOODS_RE) else None


def _extract_monthly_prior_spend(cleaned: str) -> Decimal | None:
    folded = fold_ascii(cleaned)
    for m in _pp._PRIOR_SPEND_AMOUNT_RE.finditer(folded):
        pt = _toks(folded[m.start() : m.start("num")])
        bad = (
            "tran" in pt
            or any(len(t) == 5 and t[0] == "r" and t[1:].isdigit() for t in pt)
            or bool(set(zip(pt, pt[1:], strict=False)) & {("han", "muc"), ("muc", "toi")})
        )
        if not bad and (parsed := _parse_vnd_amount(m.group("num"), m.group("unit"))) is not None:
            return parsed
    return Decimal("0") if _pp._ZERO_PRIOR_SPEND_RE.search(folded) else None


def _extract_violation_year(cleaned: str) -> int | None:
    def fy(m: re.Match[str] | None) -> int | None:
        return None if m is None else next((int(g) for g in m.groups() if g is not None), None)

    m1 = _pm._LEGAL_CITE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), fold_ascii(cleaned))
    masked = _pp._REVENUE_YEAR_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), m1)
    for pat in (_pp._VIOLATION_YEAR_AFTER_RE, _pp._VIOLATION_YEAR_BEFORE_RE):
        if (y := fy(pat.search(masked))) is not None:
            return y
    yr, segs = (
        _pp._VIOLATION_TIME_YEAR_RE,
        [s.strip() for s in re.split(r"[.?!;\n]+", masked) if s.strip()],
    )
    for i, seg in enumerate(segs):
        if _pp._VIOLATION_TRIGGER_RE.search(seg):
            prev = (
                segs[i - 1] if i > 0 and not _PREV_SEG_NON_VIOLATION_RE.search(segs[i - 1]) else ""
            )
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
    return (True, True) if not att and _pp._GENERIC_MY_RECEIPT_RE.search(f) else (False, False)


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
    if any(t.strip(_pm._TOK_STRIP) == "BI" for t in cleaned.split()) or (
        _pp._BI_CONTEXT_FOR_COST_RE.search(f) or seg
    ):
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
    rq = bool(ps & {("khi", "nao"), ("ap", "dung"), ("quy", "dinh")}) or any(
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
    has_desc = bool(_pm._DESCRIBE_CUE_RE.search(f)) and bool(
        (set(ts) & _BI_META_TOKS) or (set(zip(ts, ts[1:], strict=False)) & _BI_META_PAIRS) or is_r
    )
    bdim = _per._detect_breakdown_dimension(ctx.cleaned)
    dp = {(p.start, p.end) for p in ctx.periods}
    is_rat = ctx.rec and bool(
        (rs and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(f) or _pp.has_ratio_pct_ask(f)
    )
    rel_p = bool(_pp._RELATIVE_PERIOD_RE.search(f))
    cmp_p = bool(_pm._COMPARE_CUE_RE.search(f) or bdim is not None)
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


def _collect_legal_missing_premises(ctx: _Ctx, pm: Any, m_ex: Any, prior: Any) -> None:
    f = ctx.folded

    def h(rx: re.Pattern[str]) -> bool:
        return bool(rx.search(f))

    if (
        ctx.dpl and ctx.pen and ctx.dpl_rev
        and ctx.vy is None and not any(p.granularity == "year" for p in ctx.periods)
    ):  # fmt: skip
        ctx.add("violation_year")
        ctx.add("entity_scope") if not ctx.seg else None
    if h(_pp._NOTICE_DEADLINE_ASK_RE) and not h(_pp._SPECIFIC_NOTICE_CONTEXT_RE):
        ctx.add("legal_notice_obligation")
    if (
        ctx.dpl and h(_pp._GENERIC_DPL_MAX_FINE_ASK_RE)
        and not ctx.dpl_rev and not h(_pp._SPECIFIC_DPL_VIOLATION_RE)
    ):  # fmt: skip
        ctx.add("dpl_violation_type")
        ctx.add("dpl_violator_entity_type") if not h(_pp._SPECIFIC_DPL_SUBJECT_RE) else None
    if h(_pp._DPIA_EXEMPT_ASK_RE) and not (
        h(_pp._SPECIFIC_ENTERPRISE_SIZE_RE) or h(_pp._CLOUD_OR_XB_DPIA_RE)
    ):
        ctx.add("enterprise_size_type")
        ctx.add("sensitive_or_large_scale_data_activity")
    if (ctx.dpl or "dieu 24" in f) and h(_pp._CHILD_CONSENT_ASK_RE):
        ctx.add("l91_child_age") if not h(_pp._CHILD_AGE_OR_GENERAL_EXCLUSION_RE) else None
    if h(_pp._V76_LICENSE_TIME_ASK_RE) and not h(_pp._V76_LICENSE_SPECIFIC_STAGE_RE):
        ctx.add("v76_license_procedure_type")
    if (
        not (ctx.att or ctx.gen or ctx.cash or ctx.dpl) and pm in (None, "e_wallet")
        and m_ex is not True and _has_specific_tx_ref(f) and _pp.has_exceed_limit_cue(f)
    ):  # fmt: skip
        ctx.add("is_merchant_exempt") if m_ex is None else None
        ctx.add("monthly_prior_spend_vnd") if prior is None else None


def extract_premises(
    query: str, attached_receipt_ids: Sequence[str] | None = None
) -> ExtractedPremises:
    """Extract deterministic factual premises strictly from the sanitized user query."""
    if not (cleaned := _pm._sanitize_untrusted_query(query)):
        return ExtractedPremises()
    f, nfc = fold_ascii(cleaned), unicodedata.normalize("NFC", cleaned)
    cash_ask, vy = bool(_pp._CASH_PROHIBITION_RE.search(f)), _extract_violation_year(cleaned)
    periods, rs = _per._extract_periods(cleaned), extract_ratio_denominator_spec(cleaned)
    bi_seg = _per._extract_bi_segment_filter(cleaned)
    cost = _pp._UNSUPPORTED_BI_COST_RE.search(f) and _pp._BI_CONTEXT_FOR_COST_RE.search(f)
    oob = _pp._UNSUPPORTED_BI_METRIC_RE.search(f) or (cost and not _pp._TAX_OR_RECEIPT_RE.search(f))
    scope_oob = "unsupported_bi_metric" if oob else None
    certify = bool(_pp._CERTIFY_RECEIPT_RE.search(f) or _pp._CERTIFY_RECEIPT_NFC_RE.search(nfc))
    m_unatt, gen_unatt = _extract_unattached_receipt_flags(cleaned, f, attached_receipt_ids)
    val_att = attached_receipt_ids and _pm._valid_attached_receipt_ids(attached_receipt_ids)
    has_att = bool(val_att or _pm._RECEIPT_ID_INLINE_RE.search(cleaned))
    has_rec = has_att or bool(_pp._RECEIPT_MENTION_FOLDED_RE.search(f))
    bm0 = bool(_pm._BI_METRIC_WORD_RE.search(f))
    dpl_rev = _extract_dpl_uses_company_revenue(cleaned, f, bm0, bi_seg)
    pm, m_ex = _extract_payment_method(cleaned), _extract_merchant_exempt(cleaned)
    prior, keys = _extract_monthly_prior_spend(cleaned), []
    keys.append("unattached_generic_receipt") if gen_unatt else None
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
        _collect_legal_missing_premises(ctx, pm, m_ex, prior)
    hint = _infer_scenario_hint(f, cash_ask, vy, rs, has_rec)
    return ExtractedPremises(
        payment_method_override=pm, is_merchant_exempt=m_ex,
        is_essential_service=_extract_essential_service(cleaned), monthly_prior_spend_vnd=prior,
        violation_year=vy, cash_prohibition_ask=cash_ask, bi_segment_filter=bi_seg,
        scenario_hint=hint, missing_premise_keys=tuple(keys), scope_out_of_bounds_reason=scope_oob,
        certify_receipt_ask=certify, mentions_unattached_receipt=m_unatt,
        dpl_uses_company_revenue=dpl_rev,
    )  # fmt: skip


__all__ = ["extract_premises"]
