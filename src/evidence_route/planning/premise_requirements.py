"""Deterministic query-scope and mandatory vs optional premise classification (v3 P2)."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from evidence_route.contracts import PremiseNeed, QueryScope, SpecialistAgentName
from evidence_route.planning import models as _m
from evidence_route.planning import premise_patterns as _pp
from evidence_route.planning.periods import _extract_bi_segment_filter, _extract_periods
from evidence_route.shared.text_norm import fold_ascii

_STATUTORY_VND = frozenset({Decimal("100000000"), Decimal("300000000"), Decimal("3000000000")})
_UNIT_MULT = {
    "ty": 10**9, "ti": 10**9, "trieu": 10**6, "tr": 10**6,
    "nghin": 10**3, "ngan": 10**3, "k": 10**3, "dong": 1, "vnd": 1, "d": 1,
}  # fmt: skip
_ALWAYS_BLOCKING = frozenset(
    "bi_period_year bi_comparison_periods bi_denominator_period bi_denominator_scope "
    "receipt_total unattached_generic_receipt".split()
)
_PERSONAL_TX = frozenset(
    "payment_method is_merchant_exempt merchant_contract_exemption monthly_prior_spend_vnd "
    "prior_monthly_spend_vnd is_essential_service essential_service ewallet_service_category "
    "service_category provider_essential_cap violation_year entity_scope "
    "prior_year_revenue_vnd".split()
)
_STRIP = ".,;:?!()[]{}\"'/-"
_BI_CUES = (_m._BREAKDOWN_CUE_RE, _m._COMPARE_CUE_RE, _m._DESCRIBE_CUE_RE, _m._RATIO_CUE_RE)
_POLITE_PREV = frozenset({"cho", "giup"})
_POLITE_NEXT = frozenset({"biet", "hoi", "xem", "tra", "tim", "giai", "tom", "neu"})
_SPEND_VERBS = frozenset("chi tieu dung thanh chuyen giao tra nap rut mua".split())
_FP_NEXT = _SPEND_VERBS | frozenset("su vua dang se co bi la phai muon can chua".split())
_EN_FP_NEXT = frozenset("paid spent used have am was made want exceed bought transferred".split())
_TX_DEICTIC = frozenset("nay do kia vua hom sang chieu toi ngay tiep sau truoc moi".split())
_DOC_DEICTIC = frozenset("nay do kia vua hom".split())
_KHOAN_DEICTIC = frozenset("nay do kia chi thanh".split())
_TX_AMT_WORDS = _SPEND_VERBS | frozenset("doanh revenue dat du het spent paid used tong".split())
_CAP_WORDS = frozenset("han muc tran phat cap floor".split())
_DOC_PAIRS = frozenset({("hoa", "don"), ("bien", "lai"), ("chung", "tu")})
_OWN_TOI_PREV = frozenset("chung cua ty nghiep nhanh chuc vi khoan".split())
_MINH_OWN_PREV = frozenset("don lai tu dich vi khoan".split())
_CAT_PREV = frozenset("nhom loai dang muc".split())
_EN_TX_NOUNS = frozenset("receipt invoice transaction payment".split())


def _is_always_blocking(key: str) -> bool:
    p = key.split("_", 2)[:2]
    return bool({key} & _ALWAYS_BLOCKING) or p in (["bi", "period"], ["bi", "denominator"])


def _is_personal_tx(key: str) -> bool:
    return bool({key} & _PERSONAL_TX) or key.split("_", 2)[:2] == ["prior", "year"]


def _parse_vnd_amount(num_str: str, unit_str: str) -> Decimal | None:
    mult = _UNIT_MULT.get(" ".join(fold_ascii(unit_str).split()).split(" ", 1)[0])
    s = num_str.strip()
    if mult is None or not s or not s[0].isdigit():
        return None
    norm = s.replace(",", ".")
    for sep, allow in ((".", True), (",", mult == 1)):
        pts = s.split(sep)
        ok = allow and len(pts) > 1 and 1 <= len(pts[0]) <= 3 and all(len(x) == 3 for x in pts[1:])
        if ok and all(x.isascii() and x.isdigit() for x in pts):
            norm = s.replace(sep, "")
            break
    try:
        val = Decimal(norm) * mult
    except InvalidOperation:
        return None
    if not val.is_finite() or val < 0:
        return None
    return val.to_integral_value() if val == val.to_integral_value() else val


def _has_transaction_vnd_amount(folded: str) -> bool:
    toks = [t.strip(_STRIP) for t in folded.split() if t.strip(_STRIP)]
    for i, tok in enumerate(toks):
        idx = next((j for j, c in enumerate(tok) if not (c.isdigit() or c in ".,")), len(tok))
        cands = [(tok[:idx].rstrip(".,"), tok[idx:])] if 0 < idx < len(tok) else []
        if i + 1 < len(toks):
            cands.append((tok, toks[i + 1]))
        for n, u in cands:
            if (v := _parse_vnd_amount(n, u)) is None:
                continue
            prev, near = set(toks[max(0, i - 6) : i]), set(toks[max(0, i - 3) : i])
            if v not in _STATUTORY_VND or ((prev & _TX_AMT_WORDS) and not (near & _CAP_WORDS)):
                return True
    return False


def _has_first_person(raws: Sequence[str], toks: Sequence[str]) -> bool:
    n = len(toks)
    for i, (raw, tok) in enumerate(zip(raws, toks, strict=True)):
        prev, nxt = (toks[i - 1] if i > 0 else ""), (toks[i + 1] if i + 1 < n else "")
        da = nxt == "da" and i + 2 < n and raws[i + 1] != "đa" and toks[i + 2] in _SPEND_VERBS
        non_hom = raw != "tối" and raw != "tới" and raw != "tội"
        h_idx = i - 4 if (i >= 4 and (toks[i - 3], toks[i - 2]) == ("ca", "nhan")) else i - 2
        m_own = tok == "minh" and prev == "cua" and h_idx >= 0 and toks[h_idx] in _MINH_OWN_PREV
        if (
            (raw == "tôi" and not (prev in _POLITE_PREV and nxt in _POLITE_NEXT))
            or (tok == "toi" and prev in _OWN_TOI_PREV) or m_own
            or (tok in ("toi", "minh") and prev != "cua" and non_hom and (nxt in _FP_NEXT or da))
            or tok in ("my", "our", "myself") or (tok in ("i", "we") and nxt in _EN_FP_NEXT)
        ):  # fmt: skip
            return True
    return False


def _has_personal_or_deictic_tx(cleaned: str) -> bool:
    low = unicodedata.normalize("NFC", cleaned).lower().split()
    if not (r_list := [r for t in low if (r := t.strip(_STRIP))]):
        return False
    toks = [fold_ascii(r) for r in r_list]
    if _has_first_person(r_list, toks) or ("hom", "qua") in set(zip(toks, toks[1:], strict=False)):
        return True
    n = len(toks)
    for i, tok in enumerate(toks):
        prev = toks[i - 1] if i > 0 else ""
        nxt, nxt2 = (toks[i + 1] if i + 1 < n else ""), (toks[i + 2] if i + 2 < n else "")
        if (
            (tok == "khoan" and nxt in _KHOAN_DEICTIC)
            or (tok == "this" and nxt in _EN_TX_NOUNS)
            or (tok in ("da", "vua") and r_list[i] != "đa" and nxt in _SPEND_VERBS)
            or ((tok, nxt) == ("giao", "dich") and prev not in _CAT_PREV and nxt2 in _TX_DEICTIC)
            or ((tok, nxt) in _DOC_PAIRS and nxt2 in _DOC_DEICTIC)
        ):
            return True
    return False


def query_asks_exact_excess(query: str) -> bool:
    """Return True when the query explicitly asks for the exact VND excess amount."""
    cleaned = _m._sanitize_untrusted_query(query)
    return bool(cleaned and _pp._EXACT_EXCESS_ASK_RE.search(fold_ascii(cleaned)))


def _has_tx_premises(cleaned: str, folded: str, p: _m.ExtractedPremises | None) -> bool:
    if p is not None:
        return bool(
            p.mentions_unattached_receipt or p.certify_receipt_ask or p.dpl_uses_company_revenue
            or p.monthly_prior_spend_vnd is not None or p.violation_year is not None
            or p.bi_segment_filter or p.missing_premise_keys
        )  # fmt: skip
    return bool(
        _pp._GENERIC_MY_RECEIPT_RE.search(folded) or _pp._PRIOR_SPEND_AMOUNT_RE.search(folded)
        or _pp._ZERO_PRIOR_SPEND_RE.search(folded) or _extract_bi_segment_filter(cleaned)
    )  # fmt: skip


def classify_query_scope(
    query: str, *, premises: _m.ExtractedPremises | None = None,
    attached_receipt_ids: Sequence[str] = (),
    planned_agents: frozenset[SpecialistAgentName] | None = None,
) -> QueryScope:  # fmt: skip
    """Classify whether a query asks a general statutory rule or a specific case/BI ruling."""
    if _m._valid_attached_receipt_ids(attached_receipt_ids) or (
        planned_agents is not None and ("receipt" in planned_agents or "bi" in planned_agents)
    ):
        return "specific_transaction"
    if not (cleaned := _m._sanitize_untrusted_query(query)):
        return "general_rule"
    folded = fold_ascii(cleaned)
    has_bi = any(t.strip(_STRIP) == "BI" for t in cleaned.split()) or bool(
        _pp._BI_CONTEXT_FOR_COST_RE.search(folded) or any(rx.search(folded) for rx in _BI_CUES)
    )
    specific = (
        _m._RECEIPT_ID_INLINE_RE.search(cleaned) or _has_tx_premises(cleaned, folded, premises)
        or _has_personal_or_deictic_tx(cleaned) or has_bi or _extract_periods(cleaned)
        or _has_transaction_vnd_amount(folded)
        or (_m._BI_METRIC_WORD_RE.search(folded) and not _pp._DPL_DOMAIN_RE.search(folded))
    )  # fmt: skip
    return "specific_transaction" if specific else "general_rule"


def merge_premise_needs(
    missing_premises: Sequence[str], needs: Sequence[PremiseNeed], *,
    query_scope: QueryScope = "specific_transaction",
) -> tuple[tuple[str, ...], tuple[str, ...]]:  # fmt: skip
    """Merge multi-step PremiseNeed lists into PolicyInput-valid (mandatory, optional) tuples."""
    if not (cleaned := tuple(dict.fromkeys(k.strip() for k in missing_premises if k.strip()))):
        return (), ()
    missing_set, merged = set(cleaned), dict[str, str]()
    for need in needs:
        if (key := need.key.strip()) in missing_set and (
            need.requirement == "mandatory" or key not in merged
        ):
            merged[key] = need.requirement
    man, opt = list[str](), list[str]()
    for key in cleaned:
        req = merged.get(key)
        if _is_always_blocking(key):
            man.append(key) if query_scope != "general_rule" else None
        elif query_scope == "general_rule":
            opt.append(key) if (_is_personal_tx(key) or req == "optional") else None
        elif req in ("mandatory", "optional"):
            (man if req == "mandatory" else opt).append(key)
    return tuple(man), tuple(opt)


def resolve_premise_requirements(
    query: str, *, premises: _m.ExtractedPremises | None = None,
    attached_receipt_ids: Sequence[str] = (),
    planned_agents: frozenset[SpecialistAgentName] | None = None,
    missing_premises: Sequence[str] | None = None, rule_needs: Sequence[PremiseNeed] = (),
) -> tuple[QueryScope, tuple[str, ...], tuple[str, ...]]:  # fmt: skip
    """Resolve (query_scope, mandatory_missing_keys, optional_missing_keys) for PolicyInput."""
    scope = classify_query_scope(
        query, premises=premises, attached_receipt_ids=attached_receipt_ids,
        planned_agents=planned_agents,
    )  # fmt: skip
    q_keys = premises.missing_premise_keys if premises is not None else ()
    q_needs = tuple(PremiseNeed(key=k.strip()) for k in q_keys if k.strip())
    eff = q_keys if missing_premises is None else missing_premises
    return scope, *merge_premise_needs(eff, (*q_needs, *rule_needs), query_scope=scope)


__all__ = [
    "classify_query_scope", "merge_premise_needs",
    "query_asks_exact_excess", "resolve_premise_requirements",
]  # fmt: skip
