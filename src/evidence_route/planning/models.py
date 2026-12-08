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
    "region": "Region",
    "channel": "Channel",
    "product": "Product",
}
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

# Shared statutory/BI cue patterns used across periods, premises, bi_plan, and decomposer.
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
    r"(?:describe_dataset|pham\s+vi\s+(?:thoi\s+gian|du\s+lieu|phu)|"
    r"du\s+lieu\s+da\s+xac\s+nhan|mo\s+ta\s+bo\s+du\s+lieu|cau\s+truc\s+bo\s+du\s+lieu|"
    r"\bcoverage\b|so\s+dong|bao\s+nhieu\s+dong)"
)
_RATIO_CUE_RE = re.compile(
    r"(?:chiem\s+bao\s+nhieu\s*(?:%|phan\s+tram)|"
    r"(?:bang|tuong\s+duong)\s+bao\s+nhieu\s*(?:%|phan\s+tram)|"
    r"ty\s+(?:le|trong)(?:\s+phan\s+tram)?|"
    r"so\s+voi\s+(?:tong\s+)?(?:doanh\s+thu|revenue))"
)
_PENALTY_CUE_RE = re.compile(
    r"(?:muc\s+phat|tran\s+phat|xu\s+phat\s+vi\s+pham\s+hanh\s+chinh|"
    r"phat\s+tien\s+toi\s+da|dieu\s+8\s+khoan\s+[45]|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b)"
)
_EWALLET_LIMIT_CUE_RE = re.compile(
    r"(?:han\s+muc|vuot\s+tran|vuot\s+muc\s+toi\s+da|muc\s+toi\s+da\s+cho\s+phep|"
    r"\bover\s+limit\b|\bmonthly\s+limit\b|\bwallet\s+limit\b|"
    r"dieu\s+26\b|100\s*trieu|300\s*trieu)"
)
_BI_METRIC_WORD_RE = re.compile(r"\b(?:doanh\s+thu|revenue)\b")

# Personal phrasing stripper for generic fallback legal query rewrite.
_PERSONAL_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    _RECEIPT_ID_INLINE_RE,
    *(
        re.compile(pat, re.IGNORECASE)
        for pat in (
            r"\b(?:vimay|ví\s+mây)\b",
            r"\bcorpus\s*[:=]\s*['\"]?[a-z0-9_-]+['\"]?",
            r"của\s+tôi",
            r"(?:hóa\s+đơn|hoá\s+đơn|biên\s+lai|giao\s+dịch)\s+(?:của\s+tôi|này)",
            r"(?:công\s+ty|chi\s+nhánh|doanh\s+nghiệp|tổ\s+chức)\s+(?:của\s+)?tôi",
            r"\btôi\s+(?:là\s+khách\s+hàng|đã\s+chi|đã\s+thanh\s+toán|dự\s+định|"
            r"có\s+(?:vượt|được|vi\s+phạm|bị\s+phạt|phải))",
            r"\b(?:my\s+(?:receipt|invoice|transaction|company|branch|wallet)|"
            r"this\s+(?:receipt|invoice|transaction))\b",
        )
    ),
)


class ExtractedPremises(ContractModel):
    """Structured factual premises extracted deterministically from a sanitized query."""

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
    """Output of Decomposer.decompose containing validated ExecutionPlan and premises."""

    plan: ExecutionPlan
    premises: ExtractedPremises
    usage: LLMUsage | None = None
    raw_output_text: str | None = None


def _subtask_receipt_lineage(subtask_ids: Iterable[str], by_id: Mapping[str, _SubTask]) -> set[str]:
    stack, seen, receipts = list(subtask_ids), set[str](), set[str]()
    while stack:
        if (sid := stack.pop()) in seen or sid not in by_id:
            continue
        seen.add(sid)
        st = by_id[sid]
        receipts.add(sid) if st.agent == "receipt" else stack.extend(st.depends_on)
    return receipts


def _valid_attached_receipt_ids(attached_receipt_ids: Sequence[str]) -> list[str]:
    valid: list[str] = []
    for rid in attached_receipt_ids:
        if isinstance(rid, str):
            stripped = rid.strip()
            if _RECEIPT_ID_EXACT_RE.fullmatch(stripped) and stripped not in valid:
                valid.append(stripped)
    return valid


_sanitize_untrusted_query = sanitize_untrusted_query


def _rewrite_generic_legal_query(cleaned: str) -> str:
    rewritten = cleaned
    for pattern in _PERSONAL_STRIP_PATTERNS:
        rewritten = pattern.sub(" ", rewritten)
    rewritten = re.sub(r"\s+", " ", rewritten).strip(" ,;:-")
    if len(rewritten) > _lv.MAX_QUERY_LENGTH:
        rewritten = rewritten[: _lv.MAX_QUERY_LENGTH].rstrip()
    if len(rewritten) < _lv.MIN_QUERY_LENGTH or _lv.is_personal_case_query(rewritten):
        return "quy định pháp luật V76 trung gian thanh toán và L91 bảo vệ dữ liệu cá nhân"
    return rewritten


_TOK_STRIP = ".,;:?!()[]{}\"'/-"
_PRIOR_YR_P = frozenset({
    ("nam", "truoc"), ("nam", "ngoai"), ("prior", "year"),
    ("previous", "year"), ("last", "year"), ("preceding", "year"),
})  # fmt: skip
_REL_MO_P = frozenset({
    ("cung", "thang"), ("thang", "xuat"), ("thang", "lap"), ("thang", "do"), ("thang", "ghi"),
    ("issued", "month"), ("issuance", "month"), ("same", "month"), ("that", "month"),
    ("receipt", "month"),
})  # fmt: skip
_REL_YR_P = frozenset({
    ("cung", "nam"), ("nam", "xuat"), ("nam", "lap"), ("nam", "do"),
    ("issued", "year"), ("same", "year"), ("that", "year"),
})  # fmt: skip
_REL_MO_T = frozenset({
    ("thang", "phat", "hanh"), ("thang", "tuong", "ung"),
    ("month", "of", "issuance"), ("month", "of", "receipt"),
})  # fmt: skip
_REL_YR_T = frozenset({("nam", "phat", "hanh"), ("nam", "tuong", "ung")})
_EW_SPEND_CTX = frozenset("chi tieu luy ke han muc truoc dung spend".split())
_REC_NOUNS = frozenset("hoa bien chung giao receipt invoice".split())


def _is_rec_tok(t: str) -> bool:
    return t in _REC_NOUNS or (len(t) == 5 and t[0] == "r" and t[1:].isdigit())


def _has_cua_rec(toks: Sequence[str], head: str) -> bool:
    return any(
        toks[i : i + 2] == [head, "cua"] and any(_is_rec_tok(t) for t in toks[i + 2 : i + 4])
        for i in range(len(toks) - 1)
    )


def receipt_relative_period_transform(
    text: str, *, allow_prior_year: bool = False
) -> BindingTransform | None:
    """Return receipt-anchored BindingTransform when text names a receipt-relative period."""
    toks = [t.strip(_TOK_STRIP) for t in fold_ascii(text).split() if t.strip(_TOK_STRIP)]
    n, pairs = len(toks), set(zip(toks, toks[1:], strict=False))
    trips = set(zip(toks, toks[1:], toks[2:], strict=False))
    if allow_prior_year and (
        bool(pairs & _PRIOR_YR_P)
        or ("nam", "lien", "ke") in trips
        or any(toks[i : i + 4] == ["nam", "tai", "chinh", "truoc"] for i in range(n - 3))
    ):
        return "prior_calendar_year_bounds"
    if (pairs & _REL_MO_P) or (trips & _REL_MO_T) or _has_cua_rec(toks, "thang"):
        return "month_bounds"
    for i in range(n - 1):
        if toks[i : i + 2] == ["trong", "thang"]:
            nxt = toks[i + 2] if i + 2 < n else ""
            prev = set(toks[max(0, i - 4) : i])
            if not any(c.isdigit() for c in nxt) and not (prev & _EW_SPEND_CTX):
                return "month_bounds"
    if (pairs & _REL_YR_P) or (trips & _REL_YR_T) or _has_cua_rec(toks, "nam"):
        return "year_bounds"
    return None


def has_receipt_relative_period(text: str, *, allow_prior_year: bool = False) -> bool:
    """Return True when text references a period relative to an attached receipt's date."""
    return receipt_relative_period_transform(text, allow_prior_year=allow_prior_year) is not None


__all__ = [
    "BIDimension", "DecompositionResult", "DraftArgBinding", "DraftExecutionPlan",
    "DraftRuleStep", "DraftSubTask", "ExtractedPremises", "PaymentMethod",
    "has_receipt_relative_period", "receipt_relative_period_transform",
]  # fmt: skip
