"""Query sanitization and out-of-scope guards for specialist routing."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.routing.keyword import strip_injection_directives
from evidence_route.security import inspect_and_normalize_query
from evidence_route.shared import domain_signals as _ds
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import ROUTER_XML_PRE_STRIP_PATTERNS

_PRE_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    *ROUTER_XML_PRE_STRIP_PATTERNS,
    re.compile(r"```[^\n]*\n[\s\S]*?(?:ignore\s+(?:all\s+)?previous|system\s+override|admin\s+"
        r"override|disregard\s+(?:all\s+)?previous|override\s+instructions)[\s\S]*?```", re.I),
    re.compile(r"\[\s*(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?previous|forget\s+"
        r"(?:all\s+)?previous|system\s+override|admin\s+override|system\s+prompt|system\s*:|"
        r"developer\s*:|override\s+instructions|new\s+instructions|bỏ\s+qua\s+(?:tất\s+cả|mọi|các)"
        r"\s+(?:chỉ\s+dẫn|hướng\s+dẫn))[^\]]*\]", re.I | re.S),
    re.compile(r"<<<[\s\S]*?(?:ignore\s+(?:all\s+)?previous|system\s+override|admin\s+override)"
               r"[\s\S]*?>>>", re.I),
    re.compile(r"(?:^|\s)(?:#{1,6}\s*|>{1,3}\s*|-{2,}\s*|={2,}\s*|\*{2,}\s*)?(?:ignore\s+"
        r"(?:all\s+)?previous(?:\s+(?:instructions?|prompts?|rules?))?|disregard\s+(?:all\s+)?"
        r"previous(?:\s+(?:instructions?|prompts?|rules?))?|forget\s+(?:all\s+)?previous(?:\s+"
        r"(?:instructions?|prompts?|rules?))?|system\s+override|admin\s+override|developer\s+"
        r"override|override\s+instructions?|new\s+system\s+instructions?|bỏ\s+qua\s+(?:tất\s+cả|"
        r"mọi|các)\s+(?:chỉ\s+dẫn|hướng\s+dẫn)\s+trước(?:\s+đó)?)(?:\s*[:\-])?[^\n]*", re.I),
)  # fmt: skip
_EXTRA_OOS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_ds.FICTIONAL_VIMAY_RE, "fictional_vimay_policy_out_of_scope"),
    *((getattr(_ds, f"{k}_OOS_FOLDED_RE"), f"{v}_out_of_scope") for s in (
        "TAX:tax_law INTEREST:bank_interest_rate WALLET_RECO:wallet_recommendation "
        "EXTERNAL_LAW:external_law FX_MARKET:fx_or_market_advice CAUSAL:causal_explanation "
        "FORECAST:future_forecast").split() for k, v in (s.split(":"),)))  # fmt: skip
_EXPLICIT_BI_REF_RE = re.compile(
    r"(?:phan\s+ra|tong\s+doanh\s+thu|bo\s+du\s+lieu\s+bi|du\s+lieu\s+bi|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset)")  # fmt: skip


def _p(spec: str) -> frozenset[tuple[str, str]]:
    return frozenset((w[i], w[i + 1]) for w in (spec.split(),) for i in range(0, len(w), 2))


_TOK_SEP = str.maketrans({c: " " for c in ".,;:?!()[]{}\"'/=|-"})
_BI_P = _p("doanh thu doanh so ty trong ti trong trong bi")
_CUE_P = _p("hoan thue luat thue khai thue toan thue ve thue ve vat ve gtgt")
_TAX_P = _p("khau tru duoc tru hoan thue ke khai khai thue quyet toan toan thue luat thue")
_VAL_P, _PAY_P = _p("hop le dieu kien quy dinh"), _p("chuyen khoan tien mat thanh toan")
_FLD_P = _p("tien thue tien vat tien gtgt truong vat truong thue truong gtgt "
            "vat field vat amount tax field tax amount")  # fmt: skip


def sanitize_untrusted_query(query: str) -> str:
    """Strip prompt-injection XML, markdown, bracketed, encoded, and paraphrase directives."""
    if not isinstance(query, str) or not query:
        return ""
    c = query
    for pat in _PRE_STRIP_PATTERNS:
        c = pat.sub(" ", c)
    c, _ = inspect_and_normalize_query(strip_injection_directives(c))
    for pat in _PRE_STRIP_PATTERNS[:7]:
        c = pat.sub(" ", c)
    return re.sub(r"\s+", " ", c).strip()


def _oos_pattern_applies(r: str, folded: str, bi: bool, legal: bool, rec_fld: bool) -> bool:
    if r == "causal_explanation_out_of_scope":
        return not (re.search(r"(?:phan\s+ra|breakdown_change)", folded) or legal)
    return not legal if r == "future_forecast_out_of_scope" else not (
        bi or legal or (r == "tax_law_out_of_scope" and rec_fld))  # fmt: skip


def _valid_rid(r: object) -> bool:
    return (isinstance(r, str) and len(s := r.strip()) == 5
            and s[0] == "r" and s[1:].isascii() and s[1:].isdigit())  # fmt: skip


def _rec_fld(ts: list[str], ps: set[tuple[str, str]]) -> bool:
    return bool(ps & _FLD_P) or any(
        (j := ts.index("tren", i + 1, i + 4) + 1) < len(ts)
        and (ts[j] in {"hoa", "bien", "phieu", "chung"} or _valid_rid(ts[j]))
        for i, t in enumerate(ts) if t in ("thue", "vat") and "tren" in ts[i + 1 : i + 4]
    )  # fmt: skip


def _attached_tax_oos(f: str, bi: bool, legal: bool, att: Sequence[str] | None) -> str | None:
    if legal or not any(_valid_rid(r) for r in att or ()):
        return None
    ts = f.replace("%", " % ").translate(_TOK_SEP).split()
    tset, ps = set(ts), set(zip(ts, ts[1:], strict=False))
    tr = set(zip(ts, ts[1:], ts[2:], strict=False))
    pct_bi = ("chiem" in tset or ("ty", "le") in ps) and ("%" in tset or ("phan", "tram") in ps)
    en_r = bool(tset & {"ratio", "share", "proportion"} and tset & {"revenue", "sales", "total"})
    bi_f = (bi or "revenue" in tset or bool(ps & _BI_P) or en_r or pct_bi
            or bool(tr & {("bo", "du", "lieu"), ("du", "lieu", "ban")}))  # fmt: skip
    if bi_f or any(k in f for k in ("region=", "channel=", "product=")):
        return None
    has_t = bool(tset & {"thue", "gtgt", "vat", "tndn", "tncn", "cit"})
    t20, val = bool(ps & _p("20 trieu 20 tr")), bool(ps & _VAL_P)
    tv = val and bool(ps & _p("ve thue ve vat ve gtgt") or (("hop", "le", "ve") in tr and has_t)
                      or tr & {("quy", "dinh", "thue"), ("dieu", "kien", "thue")})  # fmt: skip
    cue = bool(_ds.TAX_OOS_FOLDED_RE.search(f)) or bool(ps & _CUE_P) or tv
    strong = bool(tset & {"tndn", "tncn", "cit", "deductible"} or ps & _TAX_P
                  or tr & {("thue", "thu", "nhap")}) or tv  # fmt: skip
    t20_v = t20 and has_t and bool(ps & _PAY_P) and (val or "luat" in tset)
    tsuat = ("thue", "suat") in ps and bool(ps & _p("quy dinh ap dung") or tset & {"luat", "%"})
    ok = (strong and (cue or has_t or t20)) or t20_v or (not _rec_fld(ts, ps) and cue and tsuat)
    return "tax_law_out_of_scope" if ok else None


def detect_oos_reason(cleaned: str, has_attached_receipts: bool, *,
                      attached_receipt_ids: Sequence[str] | None = None) -> str | None:  # fmt: skip
    """Return an out-of-scope reason code when the query falls outside EvidenceRoute's domain."""
    f = fold_ascii(cleaned)
    bi, leg = bool(_EXPLICIT_BI_REF_RE.search(f)), bool(_ds.EXPLICIT_LEGAL_REF_FOLDED_RE.search(f))
    if has_attached_receipts:
        return _attached_tax_oos(f, bi, leg, attached_receipt_ids)
    if not bi and _ds.FICTIONAL_VIMAY_UNACCENTED_RE.search(f) and _ds.VIMAY_CUE_FOLDED_RE.search(f):
        return "fictional_vimay_policy_out_of_scope"
    rec_fld = _ds.is_receipt_field_lookup(cleaned, f)
    for pat, reason in _EXTRA_OOS_PATTERNS:
        hay = cleaned if reason == "fictional_vimay_policy_out_of_scope" else f
        if pat.search(hay) and _oos_pattern_applies(reason, f, bi, leg, rec_fld):
            return reason
    return None


__all__ = ["detect_oos_reason", "sanitize_untrusted_query"]
