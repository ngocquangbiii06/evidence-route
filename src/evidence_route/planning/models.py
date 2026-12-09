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
_VALID_BI_VALUES: dict[BIDimension, dict[str, str]] = {
    "Region": {
        **dict.fromkeys(("central", "miền trung", "mien trung", "trung"), "Central"),
        **dict.fromkeys(("north", "miền bắc", "mien bac", "bac"), "North"),
        **dict.fromkeys(("south", "miền nam", "mien nam", "nam"), "South"),
    },
    "Channel": {
        **dict.fromkeys(("ewallet", "ví điện tử", "vi dien tu"), "EWallet"),
        **dict.fromkeys(("banktransfer", "chuyển khoản", "chuyen khoan"), "BankTransfer"),
        **dict.fromkeys(("card", "thẻ", "the"), "Card"),
    },
    "Product": {"enterprise": "Enterprise", "subscription": "Subscription", "pos": "POS"},
}
_LEGAL_CITE_MASK_RE = re.compile(
    r"\b\d+/\d{4}/[a-z0-9-]+\b|"
    r"\b(?:thong\s+tu|nghi\s+dinh|luat|quyet\s+dinh)(?:\s+so)?\s+\d+/\d{4}\b"
)
_BREAKDOWN_CUE_RE = re.compile(r"(?:phan\s+ra|breakdown_change|\bbreakdown\b|dong\s+gop\s+rong)")
_COMPARE_CUE_RE = re.compile(
    r"(?:so\s+sanh|compare_periods|\bcompare\b|chenh\s+lech|tang\s+truong|bien\s+dong|"
    r"\byoy\b|\bso\s+voi\b|\bvs\.?\b)"
)
_DESCRIBE_CUE_RE = re.compile(
    r"(?:describe_dataset|pham\s+vi\s+(?:thoi\s+gian|du\s+lieu|phu)|du\s+lieu\s+da\s+xac\s+nhan|"
    r"mo\s+ta\s+bo\s+du\s+lieu|cau\s+truc\s+bo\s+du\s+lieu|\bcoverage\b|so\s+dong|"
    r"bao\s+nhieu\s+dong)"
)
_RATIO_CUE_RE = re.compile(
    r"(?:chiem\s+bao\s+nhieu\s*(?:%|phan\s+tram)|(?:bang|tuong\s+duong)\s+bao\s+nhieu\s*"
    r"(?:%|phan\s+tram)|ty\s+(?:le|trong)(?:\s+phan\s+tram)?|"
    r"so\s+voi\s+(?:tong\s+)?(?:doanh\s+thu|revenue))"
)
_PENALTY_CUE_RE = re.compile(
    r"(?:muc\s+phat|tran\s+phat|xu\s+phat\s+vi\s+pham\s+hanh\s+chinh|phat\s+tien\s+toi\s+da|"
    r"dieu\s+8\s+khoan\s+[45]|\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b)"
)
_EWALLET_LIMIT_CUE_RE = re.compile(
    r"(?:han\s+muc|vuot\s+tran|vuot\s+muc\s+toi\s+da|muc\s+toi\s+da\s+cho\s+phep|"
    r"\bover\s+limit\b|\bmonthly\s+limit\b|\bwallet\s+limit\b|dieu\s+26\b|100\s*trieu|300\s*trieu)"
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


def _subtask_receipt_lineage(subtask_ids: Iterable[str], by_id: Mapping[str, _SubTask]) -> set[str]:
    stack, seen, receipts = list(subtask_ids), set[str](), set[str]()
    while stack:
        if (sid := stack.pop()) not in seen and sid in by_id:
            seen.add(sid)
            st = by_id[sid]
            receipts.add(sid) if st.agent == "receipt" else stack.extend(st.depends_on)
    return receipts


def _valid_attached_receipt_ids(attached_receipt_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(
        s for r in attached_receipt_ids
        if isinstance(r, str) and _RECEIPT_ID_EXACT_RE.fullmatch(s := r.strip())
    ))  # fmt: skip


def _rewrite_generic_legal_query(cleaned: str) -> str:
    rw = cleaned
    for pat in _PERSONAL_STRIP_PATTERNS:
        rw = pat.sub(" ", rw)
    rw = re.sub(r"\s+", " ", rw).strip(" ,;:-")[: _lv.MAX_QUERY_LENGTH].rstrip()
    fb = "quy định pháp luật V76 trung gian thanh toán và L91 bảo vệ dữ liệu cá nhân"
    return fb if len(rw) < _lv.MIN_QUERY_LENGTH or _lv.is_personal_case_query(rw) else rw


def _has_cua_rec(toks: Sequence[str], head: str) -> bool:
    for i in range(len(toks) - 1):
        if toks[i : i + 2] == [head, "cua"] and any(
            t in _REC_NOUNS or (len(t) == 5 and t[0] == "r" and t[1:].isdigit())
            for t in toks[i + 2 : i + 4]
        ):
            return True
    return False


def _ctx_rel_month(raws: Sequence[str], toks: Sequence[str]) -> bool:
    for i in range(len(toks) - 1):
        p, nx = toks[i : i + 2], (toks[i + 2] if i + 2 < len(toks) else "")
        if any(c.isdigit() for c in nx):
            continue
        ok_d = p == ["dung", "thang"] and nx not in ("nao", "may")
        if (ok_d and (raws[i][0] != "d" or raws[i].isascii())) or (
            p == ["trong", "thang"] and not (set(toks[max(0, i - 4) : i]) & _EW_SPEND_CTX)
        ):
            return True
    return False


def receipt_relative_period_transform(
    text: str, *, allow_prior_year: bool = False
) -> BindingTransform | None:
    raws = [s for t in text.lower().split() if (s := t.strip(_TOK_STRIP))]
    toks = [fold_ascii(r) for r in raws]
    n, pairs = len(toks), set(zip(toks, toks[1:], strict=False))
    trips = set(zip(toks, toks[1:], toks[2:], strict=False))
    if allow_prior_year and (
        bool(pairs & _PRIOR_YR_P) or ("nam", "lien", "ke") in trips
        or any(toks[i : i + 4] == ["nam", "tai", "chinh", "truoc"] for i in range(n - 3))
    ):  # fmt: skip
        return "prior_calendar_year_bounds"
    if (
        (pairs & _REL_MO_P) or (trips & _REL_MO_T)
        or _has_cua_rec(toks, "thang") or _ctx_rel_month(raws, toks)
    ):  # fmt: skip
        return "month_bounds"
    if (pairs & _REL_YR_P) or (trips & _REL_YR_T) or _has_cua_rec(toks, "nam"):
        return "year_bounds"
    return None


def has_receipt_relative_period(text: str, *, allow_prior_year: bool = False) -> bool:
    return receipt_relative_period_transform(text, allow_prior_year=allow_prior_year) is not None


__all__ = [
    "BIDimension", "DecompositionResult", "DraftArgBinding", "DraftExecutionPlan",
    "DraftRuleStep", "DraftSubTask", "ExtractedPremises", "PaymentMethod",
    "has_receipt_relative_period", "receipt_relative_period_transform",
]  # fmt: skip
