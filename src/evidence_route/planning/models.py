"""Leaf types, Pydantic contracts, shared cues, and query sanitization for planning."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from evidence_route.contracts import BindingTransform, ContractModel, ExecutionPlan, LLMUsage
from evidence_route.contracts import SubTask as _SubTask
from evidence_route.legal import validation as _lv
from evidence_route.routing import sanitize_untrusted_query
from evidence_route.shared.domain_signals import RECEIPT_ID_RE
from evidence_route.shared.text_norm import fold_ascii

PaymentMethod = Literal["cash", "card", "bank_transfer", "e_wallet", "other"]
BIDimension = Literal["Region", "Channel", "Product"]

_RECEIPT_ID_EXACT_RE = re.compile(r"^r[0-9]{4}\Z")
_RECEIPT_ID_INLINE_RE = RECEIPT_ID_RE
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\Z")
_VALID_BI_DIMENSIONS: dict[str, BIDimension] = {
    "region": "Region", "channel": "Channel", "product": "Product",
}  # fmt: skip


def _kv(spec: str) -> dict[str, str]:
    return {k: v for g in spec.split(";") for v, ks in (g.split(":"),) for k in ks.split(",")}


_VALID_BI_VALUES: dict[BIDimension, dict[str, str]] = {
    "Region": _kv(
        "Central:central,miền trung,mien trung,trung;"
        "North:north,miền bắc,mien bac,bac;South:south,miền nam,mien nam,nam"
    ),
    "Channel": _kv(
        "EWallet:ewallet,ví điện tử,vi dien tu;"
        "BankTransfer:banktransfer,chuyển khoản,chuyen khoan;Card:card,thẻ,the"
    ),
    "Product": {"enterprise": "Enterprise", "subscription": "Subscription", "pos": "POS"},
}
_LEGAL_CITE_MASK_RE = re.compile(
    r"\b\d+/\d{4}/[a-z0-9-]+\b|\b(?:thong\s+tu|nghi\s+dinh|luat|quyet\s+dinh)(?:\s+so)?\s+\d+/\d{4}\b"
)
_BREAKDOWN_CUE_RE = re.compile(r"(?:phan\s+ra|breakdown_change|\bbreakdown\b|dong\s+gop\s+rong)")
_COMPARE_CUE_RE = re.compile(
    r"(?:so\s+sanh|compare_periods|\bcompare\b|chenh\s+lech|tang\s+truong|bien\s+dong|\byoy\b|\bso\s+voi\b|\bvs\.?\b)"
)
_DESCRIBE_CUE_RE = re.compile(
    r"(?:describe_dataset|pham\s+vi\s+(?:thoi\s+gian|du\s+lieu|phu)|du\s+lieu\s+da\s+xac\s+nhan|mo"
    r"\s+ta\s+bo\s+du\s+lieu|cau\s+truc\s+bo\s+du\s+lieu|\bcoverage\b|so\s+dong|bao\s+nhieu\s+dong)"
)
_RATIO_CUE_RE = re.compile(
    r"(?:chiem\s+bao\s+nhieu\s*(?:%|phan\s+tram)|(?:bang|tuong\s+duong)\s+bao\s+nhieu\s*(?:%|phan\s"
    r"+tram)|ty\s+(?:le|trong)(?:\s+phan\s+tram)?|so\s+voi\s+(?:tong\s+)?(?:doanh\s+thu|revenue))"
)
_PENALTY_CUE_RE = re.compile(
    r"(?:muc\s+phat|tran\s+phat|xu\s+phat\s+vi\s+pham\s+hanh\s+chinh|phat\s+tien\s+toi\s+da|dieu\s+"
    r"8\s+khoan\s+[45]|\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b)"
)
_EWALLET_LIMIT_CUE_RE = re.compile(
    r"(?:han\s+muc|vuot\s+tran|vuot\s+muc\s+toi\s+da|muc\s+toi\s+da\s+cho\s+phep|\bover\s+limit\b|"
    r"\bmonthly\s+limit\b|\bwallet\s+limit\b|dieu\s+26\b|100\s*trieu|300\s*trieu)"
)
_BI_METRIC_WORD_RE = re.compile(r"\b(?:doanh\s+thu|revenue)\b")
_PERSONAL_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    _RECEIPT_ID_INLINE_RE,
    *(re.compile(pat, re.IGNORECASE) for pat in (
        r"\b(?:vimay|ví\s+mây)\b", r"\bcorpus\s*[:=]\s*['\"]?[a-z0-9_-]+['\"]?", r"của\s+tôi",
        r"(?:hóa\s+đơn|hoá\s+đơn|biên\s+lai|giao\s+dịch)\s+(?:của\s+tôi|này)",
        r"(?:công\s+ty|chi\s+nhánh|doanh\s+nghiệp|tổ\s+chức)\s+(?:của\s+)?tôi",
        r"\btôi\s+(?:là\s+khách\s+hàng|đã\s+chi|đã\s+thanh\s+toán|dự\s+định|"
        r"có\s+(?:vượt|được|vi\s+phạm|bị\s+phạt|phải))",
        r"\b(?:my\s+(?:receipt|invoice|transaction|company|branch|wallet)|"
        r"this\s+(?:receipt|invoice|transaction))\b",
    )),
)  # fmt: skip
_TOK_STRIP = ".,;:?!()[]{}\"'/-"
_EW_SPEND_CTX = frozenset("chi tieu luy ke han muc truoc dung spend".split())
_REC_NOUNS = frozenset("hoa bien chung giao receipt invoice".split())
_sanitize_untrusted_query = sanitize_untrusted_query


def _ng(spec: str) -> frozenset[tuple[str, ...]]:
    return frozenset(tuple(part.split()) for part in spec.split("|"))


_PRIOR_YR_P = _ng("nam truoc|nam ngoai|prior year|previous year|last year|preceding year")
_REL_MO_P = _ng(
    "cung thang|chinh thang|thang xuat|thang lap|thang do|thang ghi|"
    "issued month|issuance month|same month|that month|receipt month"
)
_REL_YR_P = _ng("cung nam|nam xuat|nam lap|nam do|issued year|same year|that year")
_REL_MO_T = _ng("thang phat hanh|thang tuong ung|month of issuance|month of receipt")
_REL_YR_T = _ng("nam phat hanh|nam tuong ung")


class ExtractedPremises(ContractModel):
    payment_method_override: PaymentMethod | None = None
    is_merchant_exempt: bool | None = None
    is_essential_service: bool | None = None
    monthly_prior_spend_vnd: Decimal | None = None
    violation_year: int | None = None
    cash_prohibition_ask: bool = False
    bi_segment_filter: dict[str, list[str]] | None = None
    scenario_hint: str = ""
    missing_premise_keys: tuple[str, ...] = ()
    scope_out_of_bounds_reason: str | None = None
    certify_receipt_ask: bool = False
    mentions_unattached_receipt: bool = False
    dpl_uses_company_revenue: bool = False


class _DraftModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class DraftArgBinding(_DraftModel):
    target_arg: str = ""
    source_subtask_id: str = ""
    source_field: str = ""
    transform: str = "identity"


class DraftRuleStep(_DraftModel):
    step_id: str = ""
    rule_id: str = ""
    inputs: dict[str, str] = Field(default_factory=dict)


class DraftSubTask(_DraftModel):
    subtask_id: str = ""
    agent: str = ""
    tool: str = ""
    args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    bindings: list[DraftArgBinding] = Field(default_factory=list)


class DraftExecutionPlan(_DraftModel):
    intent: str = ""
    subtasks: list[DraftSubTask] = Field(default_factory=list)
    rule_id: str | None = None
    rule_steps: list[DraftRuleStep] = Field(default_factory=list)


class DecompositionResult(ContractModel):
    plan: ExecutionPlan
    premises: ExtractedPremises
    usage: LLMUsage | None = None
    raw_output_text: str | None = None
    omitted_receipts: bool = False


def _subtask_receipt_lineage(subtask_ids: Iterable[str], by_id: Mapping[str, _SubTask]) -> set[str]:
    stack, seen, receipts = list(subtask_ids), set[str](), set[str]()
    while stack:
        if (sid := stack.pop()) not in seen and sid in by_id:
            seen.add(sid)
            st = by_id[sid]
            receipts.add(sid) if st.agent == "receipt" else stack.extend(st.depends_on)
    return receipts


def _has_db(t: _SubTask) -> bool:
    return any(b.target_arg in ("start", "end", "period_bounds") for b in t.bindings)


def _has_ch_bind(t: _SubTask) -> bool:
    return any(b.target_arg == "filters.Channel" for b in t.bindings)


def _same_bi_slot(f: _SubTask, db: bool, sp: tuple[Any, Any]) -> bool:
    return _has_db(f) == db and (db or (f.args.get("start"), f.args.get("end")) == sp)


def _date_bind_profile(t: _SubTask, rec_map: Mapping[str, str]) -> tuple[str, str] | None:
    dbs = [b for b in t.bindings if b.target_arg in ("start", "end", "period_bounds")]
    if {b.target_arg for b in dbs} not in ({"period_bounds"}, {"start", "end"}):
        return None
    trs, srcs = {b.transform for b in dbs}, {rec_map.get(b.source_subtask_id) for b in dbs}
    rid = next(iter(srcs)) if len(srcs) == 1 else None
    return (rid, next(iter(trs))) if (len(trs) == 1 and rid is not None) else None


def _valid_attached_receipt_ids(attached_receipt_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(
        s for r in attached_receipt_ids
        if isinstance(r, str) and _RECEIPT_ID_EXACT_RE.fullmatch(s := r.strip())
    ))  # fmt: skip


def _rewrite_generic_legal_query(cleaned: str) -> str:
    rw = cleaned
    for pat in _PERSONAL_STRIP_PATTERNS:
        rw = pat.sub(" ", rw)
    rw = " ".join(rw.split()).strip(" ,;:-")[: _lv.MAX_QUERY_LENGTH].rstrip()
    fb = "quy định pháp luật V76 trung gian thanh toán và L91 bảo vệ dữ liệu cá nhân"
    return fb if len(rw) < _lv.MIN_QUERY_LENGTH or _lv.is_personal_case_query(rw) else rw


def receipt_relative_period_transform(
    text: str, *, allow_prior_year: bool = False
) -> BindingTransform | None:
    raws = [s for t in text.lower().split() if (s := t.strip(_TOK_STRIP))]
    toks = [fold_ascii(r) for r in raws]
    n, pairs = len(toks), set(zip(toks, toks[1:], strict=False))
    trips = set(zip(toks, toks[1:], toks[2:], strict=False))

    def cua(head: str) -> bool:
        return any(
            toks[i : i + 2] == [head, "cua"]
            and any(
                t in _REC_NOUNS or (len(t) == 5 and t[0] == "r" and t[1:].isdigit())
                for t in toks[i + 2 : i + 4]
            )
            for i in range(n - 1)
        )

    if allow_prior_year and (
        bool(pairs & _PRIOR_YR_P) or ("nam", "lien", "ke") in trips
        or any(toks[i : i + 4] == ["nam", "tai", "chinh", "truoc"] for i in range(n - 3))
    ):  # fmt: skip
        return "prior_calendar_year_bounds"
    if (pairs & _REL_MO_P) or (trips & _REL_MO_T) or cua("thang"):
        return "month_bounds"
    for i in range(n - 1):
        p, nx = toks[i : i + 2], (toks[i + 2] if i + 2 < n else "")
        if any(c.isdigit() for c in nx):
            continue
        ok_d = p == ["dung", "thang"] and nx not in ("nao", "may")
        if (ok_d and (raws[i][0] != "d" or raws[i].isascii())) or (
            p == ["trong", "thang"] and not (set(toks[max(0, i - 4) : i]) & _EW_SPEND_CTX)
        ):
            return "month_bounds"
    return "year_bounds" if ((pairs & _REL_YR_P) or (trips & _REL_YR_T) or cua("nam")) else None


def has_receipt_relative_period(text: str, *, allow_prior_year: bool = False) -> bool:
    return receipt_relative_period_transform(text, allow_prior_year=allow_prior_year) is not None


__all__ = [
    "BIDimension", "DecompositionResult", "DraftArgBinding", "DraftExecutionPlan",
    "DraftRuleStep", "DraftSubTask", "ExtractedPremises", "PaymentMethod",
    "has_receipt_relative_period", "receipt_relative_period_transform",
]  # fmt: skip
