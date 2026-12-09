"""Deterministic factual premise extraction from sanitized user queries."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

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


def _has_uncond(folded: str, rx: re.Pattern[str]) -> bool:
    return any(not _is_conditional(_clause_slice(folded, m.start())) for m in rx.finditer(folded))


def _extract_essential_service(cleaned: str) -> bool | None:
    folded = fold_ascii(cleaned)
    if _pp._NOT_ESSENTIAL_RE.search(folded):
        return False
    if _has_uncond(folded, _pp._ESSENTIAL_SERVICE_RE) or _has_k3_cap_grant(folded):
        return True
    return False if _has_uncond(folded, _pp._COMMERCIAL_GOODS_RE) else None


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


def _first_captured_year(match: re.Match[str] | None) -> int | None:
    return None if match is None else next((int(g) for g in match.groups() if g is not None), None)


def _adjacent_segment_violation_year(masked: str) -> int | None:
    segments = [seg.strip() for seg in re.split(r"[.?!;\n]+", masked) if seg.strip()]
    for idx, seg in enumerate(segments):
        if not _pp._VIOLATION_TRIGGER_RE.search(seg):
            continue
        year = _first_captured_year(_pp._VIOLATION_TIME_YEAR_RE.search(seg))
        if year is not None:
            return year
        if idx > 0 and not _PREV_SEG_NON_VIOLATION_RE.search(segments[idx - 1]):
            prev_year = _first_captured_year(_pp._VIOLATION_TIME_YEAR_RE.search(segments[idx - 1]))
            if prev_year is not None:
                return prev_year
    return None


def _extract_violation_year(cleaned: str) -> int | None:
    folded = fold_ascii(cleaned)
    masked = _pm._LEGAL_CITE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), folded)
    masked = _pp._REVENUE_YEAR_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)
    for pattern in (_pp._VIOLATION_YEAR_AFTER_RE, _pp._VIOLATION_YEAR_BEFORE_RE):
        year = _first_captured_year(pattern.search(masked))
        if year is not None:
            return year
    return _adjacent_segment_violation_year(masked)


def _infer_scenario_hint(
    cleaned: str, *, cash_prohibition_ask: bool, violation_year: int | None,
    ratio_spec: RatioDenominatorSpec | None = None,
) -> str:  # fmt: skip
    folded = fold_ascii(cleaned)
    has_limit = bool(_pm._EWALLET_LIMIT_CUE_RE.search(folded))
    has_penalty = bool(_pm._PENALTY_CUE_RE.search(folded)) or violation_year is not None
    has_ratio = bool(
        (ratio_spec and ratio_spec.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded)
    )
    rules = (
        (cash_prohibition_ask, "ewallet_cash_prohibition"),
        (has_limit and (has_ratio or has_penalty), "all_three_compliance_audit"),
        (has_limit, "ewallet_monthly_limit"),
        (has_penalty, "dpl_cross_border_penalty_cap"),
        (has_ratio, "receipt_to_segment_revenue_ratio"),
        (bool(_pm._BREAKDOWN_CUE_RE.search(folded)), "bi_breakdown_change"),
        (bool(_pm._COMPARE_CUE_RE.search(folded)), "bi_compare_periods"),
        (bool(_pm._DESCRIBE_CUE_RE.search(folded)), "bi_describe_dataset"),
    )
    return next((h for ok, h in rules if ok), "")


def _extract_scope_out_of_bounds_reason(folded: str) -> str | None:
    if _pp._UNSUPPORTED_BI_METRIC_RE.search(folded) or (
        _pp._UNSUPPORTED_BI_COST_RE.search(folded)
        and _pp._BI_CONTEXT_FOR_COST_RE.search(folded)
        and not _pp._TAX_OR_RECEIPT_RE.search(folded)
    ):
        return "unsupported_bi_metric"
    return None


def _extract_unattached_receipt_flags(
    cleaned: str, folded: str, attached_receipt_ids: Sequence[str] | None
) -> tuple[bool, bool]:
    """Return (mentions_unattached_receipt, is_generic_unattached)."""
    if attached_receipt_ids is None:
        return False, False
    attached_set = {rid.lower() for rid in _pm._valid_attached_receipt_ids(attached_receipt_ids)}
    mentioned_ids = [rid.lower() for rid in _pm._RECEIPT_ID_INLINE_RE.findall(cleaned)]
    if mentioned_ids:
        return any(rid not in attached_set for rid in mentioned_ids), False
    if not attached_set and _pp._GENERIC_MY_RECEIPT_RE.search(folded):
        return True, True
    return False, False


@dataclass
class _MissingPremiseCtx:
    cleaned: str
    folded: str
    has_dpl: bool
    has_penalty: bool
    has_bi_metric: bool
    dpl_uses_company_revenue: bool
    has_bi_segment: bool
    violation_year: int | None
    periods: Sequence[_per._PeriodSpan]
    ratio_spec: RatioDenominatorSpec | None
    has_attached_or_receipt: bool
    keys: list[str] = field(default_factory=list)

    def add(self, key: str) -> None:
        if key not in self.keys:
            self.keys.append(key)


def _extract_dpl_uses_company_revenue(
    cleaned: str, folded: str, *, has_bi_metric: bool, bi_seg: dict[str, list[str]] | None
) -> bool:
    if (
        any(t.strip(_pm._TOK_STRIP) == "BI" for t in cleaned.split())
        or bool(_pp._BI_CONTEXT_FOR_COST_RE.search(folded))
        or bool(bi_seg)
    ):
        return True
    if not (has_bi_metric and _pp._SPECIFIC_DPL_SUBJECT_RE.search(folded)):
        return False
    toks = _toks(folded)
    n = len(toks)
    if any(toks[i : i + 4] == ["khong", "co", "doanh", "thu"] for i in range(n - 3)):
        return False
    trips = set(zip(toks, toks[1:], toks[2:], strict=False))
    if trips & {
        ("cua", "cong", "ty"), ("cua", "doanh", "nghiep"), ("cong", "ty", "toi"),
        ("cong", "ty", "chung"), ("doanh", "nghiep", "toi"), ("doanh", "nghiep", "chung"),
    }:  # fmt: skip
        return True
    pairs = set(zip(toks, toks[1:], strict=False))
    has_floor = any(
        toks[i] in ("3", "03", "ba") and toks[i + 1] in ("ty", "ti") for i in range(n - 1)
    )
    has_rule_q = bool(pairs & {("khi", "nao"), ("ap", "dung"), ("quy", "dinh")}) or any(
        toks[i : i + 4] == ["bao", "nhieu", "phan", "tram"] for i in range(n - 3)
    )
    return not (has_floor or has_rule_q)


def _collect_bi_missing_premises(ctx: _MissingPremiseCtx) -> None:
    folded, rs, ts = ctx.folded, ctx.ratio_spec, _toks(ctx.folded)
    is_r = any(
        ts[i : i + 3] == ["bao", "nhieu", "dong"]
        and ((i > 0 and ts[i - 1] == "co") or (i + 3 < len(ts) and ts[i + 3] == "du"))
        for i in range(len(ts) - 2)
    )
    has_describe = bool(_pm._DESCRIBE_CUE_RE.search(folded)) and bool(
        (set(ts) & _BI_META_TOKS) or (set(zip(ts, ts[1:], strict=False)) & _BI_META_PAIRS) or is_r
    )
    breakdown_dim = _per._detect_breakdown_dimension(ctx.cleaned)
    distinct_period_bounds = {(p.start, p.end) for p in ctx.periods}
    is_ratio_query = bool(
        ctx.has_attached_or_receipt
        and ((rs is not None and rs.has_ratio_clause) or _pm._RATIO_CUE_RE.search(folded))
    )
    if ctx.has_bi_metric and not ctx.periods:
        bare_period = bool(
            _pp._BARE_MONTH_NUM_RE.search(folded) or _pp._BARE_QUARTER_NUM_RE.search(folded)
        )
        plain_revenue_ask = not (
            has_describe or ctx.has_dpl or ctx.has_attached_or_receipt
            or _pp._RELATIVE_PERIOD_RE.search(folded) or _pm._COMPARE_CUE_RE.search(folded)
            or breakdown_dim is not None
        )  # fmt: skip
        if bare_period or plain_revenue_ask:
            ctx.add("bi_period_year")
    if (
        ctx.has_bi_metric and _pp._RELATIVE_PERIOD_RE.search(folded)
        and len(distinct_period_bounds) < 2
        and not (ctx.has_dpl and ctx.has_penalty and ctx.violation_year is not None)
    ):  # fmt: skip
        ctx.add("bi_comparison_periods")
    if (
        ctx.has_bi_metric and (_pm._COMPARE_CUE_RE.search(folded) or breakdown_dim is not None)
        and len(distinct_period_bounds) < 2 and not is_ratio_query
        and not (ctx.has_dpl and ctx.has_penalty)
    ):  # fmt: skip
        ctx.add("bi_comparison_periods")
    if (
        ctx.has_attached_or_receipt and rs is not None and rs.has_ratio_clause
        and not rs.has_explicit_period
        and not _pm.has_receipt_relative_period(rs.ratio_clause_text or ctx.cleaned)
    ):  # fmt: skip
        ctx.add("bi_denominator_period")


def _collect_legal_missing_premises(ctx: _MissingPremiseCtx) -> None:
    f, has_bi_for_dpl = ctx.folded, ctx.dpl_uses_company_revenue
    if (
        ctx.has_dpl and ctx.has_penalty and has_bi_for_dpl
        and ctx.violation_year is None and not any(p.granularity == "year" for p in ctx.periods)
    ):  # fmt: skip
        ctx.add("violation_year")
        if not ctx.has_bi_segment:
            ctx.add("entity_scope")
    if _pp._NOTICE_DEADLINE_ASK_RE.search(f) and not _pp._SPECIFIC_NOTICE_CONTEXT_RE.search(f):
        ctx.add("legal_notice_obligation")
    if (
        ctx.has_dpl and _pp._GENERIC_DPL_MAX_FINE_ASK_RE.search(f)
        and not has_bi_for_dpl and not _pp._SPECIFIC_DPL_VIOLATION_RE.search(f)
    ):  # fmt: skip
        ctx.add("dpl_violation_type")
        if not _pp._SPECIFIC_DPL_SUBJECT_RE.search(f):
            ctx.add("dpl_violator_entity_type")
    if (
        _pp._DPIA_EXEMPT_ASK_RE.search(f)
        and not _pp._SPECIFIC_ENTERPRISE_SIZE_RE.search(f)
        and not _pp._CLOUD_OR_XB_DPIA_RE.search(f)
    ):
        ctx.add("enterprise_size_type")
        ctx.add("sensitive_or_large_scale_data_activity")
    if (
        (ctx.has_dpl or "dieu 24" in f) and _pp._CHILD_CONSENT_ASK_RE.search(f)
        and not _pp._CHILD_AGE_OR_GENERAL_EXCLUSION_RE.search(f)
    ):  # fmt: skip
        ctx.add("l91_child_age")
    if _pp._V76_LICENSE_TIME_ASK_RE.search(f) and not _pp._V76_LICENSE_SPECIFIC_STAGE_RE.search(f):
        ctx.add("v76_license_procedure_type")


def _extract_missing_premise_keys(
    cleaned: str, folded: str, *, violation_year: int | None, periods: Sequence[_per._PeriodSpan],
    ratio_spec: RatioDenominatorSpec | None, is_generic_unattached: bool,
    scope_out_of_bounds_reason: str | None, has_attached_or_receipt: bool = False,
    dpl_uses_company_revenue: bool = False, has_bi_segment: bool = False,
) -> tuple[str, ...]:  # fmt: skip
    initial_keys = ["unattached_generic_receipt"] if is_generic_unattached else []
    if scope_out_of_bounds_reason is not None:
        return tuple(initial_keys)
    ts = _toks(folded)
    pairs = set(zip(ts, ts[1:], strict=False))
    trips = set(zip(ts, ts[1:], ts[2:], strict=False))
    has_bi_m = bool(
        _pm._BI_METRIC_WORD_RE.search(folded)
        or (pairs & {("doanh", "so")})
        or (trips & {("tien", "ban", "hang")})
    )
    has_pen = bool(
        _pm._PENALTY_CUE_RE.search(folded) or (pairs & {("phat", "toi"), ("tien", "phat")})
    )
    ctx = _MissingPremiseCtx(
        cleaned=cleaned, folded=folded, has_dpl=bool(_pp._DPL_DOMAIN_RE.search(folded)),
        has_penalty=has_pen, has_bi_metric=has_bi_m,
        dpl_uses_company_revenue=dpl_uses_company_revenue, has_bi_segment=has_bi_segment,
        violation_year=violation_year, periods=periods, ratio_spec=ratio_spec,
        has_attached_or_receipt=has_attached_or_receipt, keys=initial_keys,
    )  # fmt: skip
    _collect_bi_missing_premises(ctx)
    _collect_legal_missing_premises(ctx)
    return tuple(ctx.keys)


def extract_premises(
    query: str, attached_receipt_ids: Sequence[str] | None = None
) -> ExtractedPremises:
    """Extract deterministic factual premises strictly from the sanitized user query."""
    cleaned = _pm._sanitize_untrusted_query(query)
    if not cleaned:
        return ExtractedPremises()
    folded = fold_ascii(cleaned)
    cash_prohibition_ask = bool(_pp._CASH_PROHIBITION_RE.search(folded))
    violation_year = _extract_violation_year(cleaned)
    periods, ratio_spec = _per._extract_periods(cleaned), extract_ratio_denominator_spec(cleaned)
    bi_segment_filter = _per._extract_bi_segment_filter(cleaned)
    scope_oob = _extract_scope_out_of_bounds_reason(folded)
    certify_ask = bool(
        _pp._CERTIFY_RECEIPT_RE.search(folded)
        or _pp._CERTIFY_RECEIPT_NFC_RE.search(unicodedata.normalize("NFC", cleaned))
    )
    mentions_unatt, is_gen_unatt = _extract_unattached_receipt_flags(
        cleaned, folded, attached_receipt_ids
    )
    has_rec = bool(
        (attached_receipt_ids and _pm._valid_attached_receipt_ids(attached_receipt_ids))
        or _pm._RECEIPT_ID_INLINE_RE.search(cleaned)
        or _pp._RECEIPT_MENTION_FOLDED_RE.search(folded)
    )
    dpl_co_rev = _extract_dpl_uses_company_revenue(
        cleaned, folded, has_bi_metric=bool(_pm._BI_METRIC_WORD_RE.search(folded)),
        bi_seg=bi_segment_filter,
    )  # fmt: skip
    missing_keys = _extract_missing_premise_keys(
        cleaned, folded, violation_year=violation_year, periods=periods, ratio_spec=ratio_spec,
        is_generic_unattached=is_gen_unatt, scope_out_of_bounds_reason=scope_oob,
        has_attached_or_receipt=has_rec, dpl_uses_company_revenue=dpl_co_rev,
        has_bi_segment=bool(bi_segment_filter),
    )  # fmt: skip
    return ExtractedPremises(
        payment_method_override=_extract_payment_method(cleaned),
        is_merchant_exempt=_extract_merchant_exempt(cleaned),
        is_essential_service=_extract_essential_service(cleaned),
        monthly_prior_spend_vnd=_extract_monthly_prior_spend(cleaned),
        violation_year=violation_year, cash_prohibition_ask=cash_prohibition_ask,
        bi_segment_filter=bi_segment_filter,
        scenario_hint=_infer_scenario_hint(
            cleaned, cash_prohibition_ask=cash_prohibition_ask,
            violation_year=violation_year, ratio_spec=ratio_spec,
        ),
        missing_premise_keys=missing_keys, scope_out_of_bounds_reason=scope_oob,
        certify_receipt_ask=certify_ask, mentions_unattached_receipt=mentions_unatt,
        dpl_uses_company_revenue=dpl_co_rev,
    )  # fmt: skip


__all__ = ["extract_premises"]
