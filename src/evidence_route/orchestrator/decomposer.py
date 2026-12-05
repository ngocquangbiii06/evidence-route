"""Query premise extraction and DAG ExecutionPlan decomposer for EvidenceRoute."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import ValidationError

from evidence_route.contracts import (
    ContractModel,
    ExecutionPlan,
    LLMClient,
    LLMMessage,
    LLMResponse,
    LLMUsage,
    SpecialistAgentName,
    SubTask,
)
from evidence_route.mcp_servers.legal import (
    MAX_QUERY_LENGTH,
    MAX_TOP_K,
    MIN_QUERY_LENGTH,
    MIN_TOP_K,
    is_personal_case_query,
)
from evidence_route.orchestrator.llm_router import sanitize_untrusted_query

PaymentMethod = Literal["cash", "card", "bank_transfer", "e_wallet", "other"]
BIDimension = Literal["Region", "Channel", "Product"]

_RECEIPT_ID_EXACT_RE = re.compile(r"^r[0-9]{4}\Z")
_RECEIPT_ID_INLINE_RE = re.compile(r"\br[0-9]{4}\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\Z")

_BI_ALLOWED_TOOLS = frozenset(
    {"describe_dataset", "aggregate_metric", "compare_periods", "breakdown_change"}
)
_VALID_BI_DIMENSIONS: dict[str, BIDimension] = {
    "region": "Region",
    "channel": "Channel",
    "product": "Product",
}
_VALID_BI_VALUES: dict[BIDimension, dict[str, str]] = {
    "Region": {
        "central": "Central",
        "north": "North",
        "south": "South",
        "miền trung": "Central",
        "miền bắc": "North",
        "miền nam": "South",
    },
    "Channel": {
        "ewallet": "EWallet",
        "ví điện tử": "EWallet",
        "banktransfer": "BankTransfer",
        "chuyển khoản": "BankTransfer",
        "card": "Card",
        "thẻ": "Card",
    },
    "Product": {
        "enterprise": "Enterprise",
        "subscription": "Subscription",
        "pos": "POS",
    },
}

# Payment method phrasing patterns (exclude rule names like "hạn mức giao dịch ví điện tử").
_CASH_NEGATED_RE = re.compile(r"không\s+(?:dùng|sử\s+dụng|bằng)\s+tiền\s+mặt", re.IGNORECASE)
_PAYMENT_CASH_RE = re.compile(
    r"(?:thanh\s+toán|trả|chi\s+trả|hóa\s+đơn|hoá\s+đơn|biên\s+lai|giao\s+dịch)"
    r"[^.;?!]{0,40}?\bbằng\s+tiền\s+mặt\b|"
    r"(?:dùng|sử\s+dụng)\s+tiền\s+mặt\s+(?:để\s+)?thanh\s+toán|"
    r"\bhóa\s+đơn\s+tiền\s+mặt\b|\bpay(?:ing|ment)?\s+(?:by|with|in)\s+cash\b",
    re.IGNORECASE,
)
_PAYMENT_EWALLET_RE = re.compile(
    r"(?:bằng|qua|với)\s+(?:cùng\s+)?ví\s+điện\s+tử(?:\s+cá\s+nhân)?|"
    r"(?:dùng|sử\s+dụng)\s+ví\s+điện\s+tử(?:\s+cá\s+nhân)?|"
    r"(?:hóa\s+đơn|hoá\s+đơn|biên\s+lai)\s+(?:thanh\s+toán\s+)?ví\s+điện\s+tử|"
    r"\b(?:by|via|with|using)\s+(?:personal\s+)?e[\-\s]?wallet\b",
    re.IGNORECASE,
)
_PAYMENT_BANK_TRANSFER_RE = re.compile(
    r"(?:bằng|qua|dùng|sử\s+dụng|hóa\s+đơn|hoá\s+đơn|biên\s+lai|thanh\s+toán)"
    r"\s+(?:hình\s+thức\s+)?chuyển\s+khoản(?:\s+ngân\s+hàng)?|"
    r"\b(?:by|via|with|using)\s+bank[\s_]?transfer\b",
    re.IGNORECASE,
)
_PAYMENT_CARD_RE = re.compile(
    r"(?:bằng|qua|dùng|sử\s+dụng|hóa\s+đơn|hoá\s+đơn|biên\s+lai|thanh\s+toán)"
    r"\s+thẻ(?:\s+(?:tín\s+dụng|ghi\s+nợ|ngân\s+hàng|atm))?|"
    r"\b(?:by|via|with|using)\s+(?:credit\s+|debit\s+)?card\b",
    re.IGNORECASE,
)

# Merchant exemption patterns (V76 Điều 26 khoản 1).
_MERCHANT_NOT_EXEMPT_RE = re.compile(
    r"không\s+(?:phải(?:\s+là)?|ký\s+hợp\s+đồng(?:\s+hoặc\s+thỏa\s+thuận)?(?:\s+làm)?|"
    r"thuộc\s+diện)\s+(?:đơn\s+vị\s+chấp\s+nhận\s+thanh\s+toán|đvcntt)|"
    r"chưa\s+ký\s+hợp\s+đồng(?:\s+làm)?\s+(?:đơn\s+vị\s+chấp\s+nhận\s+thanh\s+toán|đvcntt)|"
    r"\bnot\s+(?:a\s+)?(?:contracted\s+)?merchant\b|\bnon[\-\s]?merchant\b",
    re.IGNORECASE,
)
_MERCHANT_EXEMPT_RE = re.compile(
    r"(?:là|đã\s+ký\s+hợp\s+đồng(?:\s+hoặc\s+thỏa\s+thuận)?(?:\s+làm)?|"
    r"có\s+ký\s+hợp\s+đồng(?:\s+hoặc\s+thỏa\s+thuận)?(?:\s+làm)?|"
    r"thuộc\s+diện)\s+(?:đơn\s+vị\s+chấp\s+nhận\s+thanh\s+toán|đvcntt)|"
    r"\b(?:is\s+a\s+|contracted\s+)merchant\b",
    re.IGNORECASE,
)

# Essential service patterns (V76 Điều 26 khoản 3) vs commercial goods.
_NOT_ESSENTIAL_RE = re.compile(
    r"không\s+(?:phải|thuộc)(?:\s+nhóm)?\s+dịch\s+vụ\s+(?:đặc\s+thù|thiết\s+yếu)",
    re.IGNORECASE,
)
_ESSENTIAL_SERVICE_RE = re.compile(
    r"viện\s+phí|học\s+phí|cổng\s+dịch\s+vụ\s+công|dịch\s+vụ\s+công|"
    r"(?:tiền|hóa\s+đơn|hoá\s+đơn|biên\s+lai|thanh\s+toán|cước|dịch\s+vụ)\s+"
    r"(?:điện(?!\s*(?:tử|máy|thoại|lạnh))|nước(?!\s*(?:ngoài|nhà|ta))|viễn\s+thông)|"
    r"\b(?:điện\s+lực|cấp\s+nước|viễn\s+thông|bhxh|bhyt)\b|"
    r"bảo\s+hiểm\s+(?:xã\s+hội|y\s+tế)|phí\s+bảo\s+hiểm|"
    r"giao\s+thông\s+đường\s+bộ|dịch\s+vụ\s+(?:đặc\s+thù|thiết\s+yếu)|"
    r"\b(?:hospital\s+fee|tuition|public\s+service|essential\s+service)\b",
    re.IGNORECASE,
)
_COMMERCIAL_GOODS_RE = re.compile(
    r"thiết\s+bị\s+(?:văn\s+phòng|điện\s+máy|mạng|công\s+nghiệp)|"
    r"nội\s+thất(?:\s+thương\s+mại)?|hàng\s+(?:hóa\s+)?(?:thương\s+mại|thông\s+thường)|"
    r"(?:mua\s+sắm|sản\s+phẩm)\s+thương\s+mại|điện\s+máy|văn\s+phòng\s+phẩm|"
    r"in\s+ấn|máy\s+(?:tính|chủ|in)|đồ\s+gia\s+dụng|"
    r"\bcommercial\s+goods\b",
    re.IGNORECASE,
)

# Vietnamese amount and monthly prior spend patterns.
_AMOUNT_PATTERN = (
    r"(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>tỷ\s+đồng|tỉ\s+đồng|tỷ|tỉ|triệu\s+đồng|triệu|tr|"
    r"nghìn\s+đồng|ngàn\s+đồng|nghìn|ngàn|k|đồng|vnđ|vnd|đ)"
    r"(?![A-Za-zÀ-ỹ0-9])"
)
_PRIOR_SPEND_AMOUNT_RE = re.compile(
    r"(?:"
    r"đã\s+(?:chi(?:\s+tiêu)?|thanh\s+toán(?:\s+và\s+chuyển\s+tiền)?|"
    r"chuyển\s+tiền(?:\s+và\s+thanh\s+toán)?|giao\s+dịch|sử\s+dụng)"
    r"(?:\s+(?:trước\s+đó|qua\s+(?:cùng\s+)?ví(?:\s+điện\s+tử)?|ví\s+điện\s+tử|tổng\s+cộng))*"
    r"(?:\s+trong\s+tháng(?:\s+0?\d{1,2}(?:/\d{4})?)?)?"
    r"(?:\s+là|\s*:)?\s*"
    r"|"
    r"tổng\s+(?:chi(?:\s+tiêu)?|giao\s+dịch)(?:\s+ví(?:\s+điện\s+tử)?)?"
    r"\s+trước\s+đó(?:\s+trong\s+tháng(?:\s+0?\d{1,2}(?:/\d{4})?)?)?\s*(?:là|:)?\s*"
    r"|"
    r"(?:chi\s+tiêu|giao\s+dịch)\s+trước\s+đó(?:\s+trong\s+tháng(?:\s+0?\d{1,2}(?:/\d{4})?)?)?"
    r"\s*(?:là|:)?\s*"
    r"|"
    r"prior\s+(?:monthly\s+)?spend(?:\s+is|\s*[:=])?\s*"
    r")" + _AMOUNT_PATTERN,
    re.IGNORECASE,
)
_ZERO_PRIOR_SPEND_RE = re.compile(
    r"chưa\s+(?:phát\s+sinh|có|thực\s+hiện)\s+giao\s+dịch(?:\s+ví\s+điện\s+tử)?\s+nào"
    r"(?:\s+trước\s+đó)?|"
    r"chưa\s+(?:chi(?:\s+tiêu)?|thanh\s+toán|giao\s+dịch)\s+(?:ví\s+điện\s+tử|gì|nào)?"
    r"\s*(?:trước\s+đó|trong\s+tháng)|"
    r"(?:là\s+)?giao\s+dịch(?:\s+[^.;?!,()]{0,35})?\s+đầu\s+tiên\s+trong\s+tháng|"
    r"\b(?:first\s+transaction\s+(?:of|in)\s+the\s+month|no\s+prior\s+spend)\b",
    re.IGNORECASE,
)

# Cash top-up / withdrawal prohibition (V76 Điều 25 khoản 5).
_CASH_PROHIBITION_RE = re.compile(
    r"(?:tiền\s+mặt[^.;?!]{0,90}?(?:nạp(?:\s+tiền)?\s+vào\s+ví|rút\s+tiền\s+mặt)|"
    r"nạp\s+tiền\s+mặt\s+vào\s+ví|rút\s+tiền\s+mặt\s+từ\s+ví|"
    r"nhận\s+tiền\s+mặt[^.;?!]{0,50}?nạp(?:\s+tiền)?\s+vào\s+ví)",
    re.IGNORECASE,
)

# Violation year patterns (L91 Điều 8).
_VIOLATION_YEAR_RE = re.compile(
    r"(?:vi\s+phạm|xử\s+phạt|phạt\s+tiền)[^.;?!]{0,110}?(?:trong\s+)?năm\s+(20\d{2})\b|"
    r"(?:trong\s+)?năm\s+(20\d{2})[^.;?!]{0,70}?(?:vi\s+phạm|xử\s+phạt)|"
    r"\b(?:violation|penalty|fine)[^.;?!]{0,60}?\bin\s+(20\d{2})\b",
    re.IGNORECASE,
)

# BI segment filter & breakdown cues.
_BREAKDOWN_CUE_RE = re.compile(
    r"(?:phân\s+rã|breakdown_change|\bbreakdown\b|đóng\s+góp\s+ròng)",
    re.IGNORECASE,
)
_COMPARE_CUE_RE = re.compile(
    r"(?:so\s+sánh|compare_periods|\bcompare\b|chênh\s+lệch|tăng\s+trưởng|biến\s+động|"
    r"\bso\s+với\b|\bvs\.?\b)",
    re.IGNORECASE,
)
_DESCRIBE_CUE_RE = re.compile(
    r"(?:describe_dataset|phạm\s+vi\s+(?:thời\s+gian|dữ\s+liệu|phủ)|"
    r"dữ\s+liệu\s+đã\s+xác\s+nhận|mô\s+tả\s+bộ\s+dữ\s+liệu|cấu\s+trúc\s+bộ\s+dữ\s+liệu|"
    r"\bcoverage\b|số\s+dòng|bao\s+nhiêu\s+dòng)",
    re.IGNORECASE,
)
_RATIO_CUE_RE = re.compile(
    r"(?:chiếm\s+bao\s+nhiêu\s*(?:%|phần\s+trăm)|tỷ\s+lệ(?:\s+phần\s+trăm)?|"
    r"so\s+với\s+(?:tổng\s+)?doanh\s+thu)",
    re.IGNORECASE,
)
_PENALTY_CUE_RE = re.compile(
    r"(?:mức\s+phạt|trần\s+phạt|xử\s+phạt\s+vi\s+phạm\s+hành\s+chính|"
    r"phạt\s+tiền\s+tối\s+đa|điều\s+8\s+khoản\s+[45])",
    re.IGNORECASE,
)
_EWALLET_LIMIT_CUE_RE = re.compile(
    r"(?:hạn\s+mức|vượt\s+trần|điều\s+26\b|100\s*triệu|300\s*triệu)",
    re.IGNORECASE,
)
_WHOLE_COMPANY_RE = re.compile(
    r"(?:toàn\s+công\s+ty|toàn\s+doanh\s+nghiệp|\bwhole\s+company\b)",
    re.IGNORECASE,
)

# Period parsing patterns.
_ISO_RANGE_RE = re.compile(
    r"(?:từ|from)\s+(\d{4}-\d{2}-\d{2})\s+(?:đến(?:\s+trước)?|to|until)\s+(\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    r"tháng\s+0?(\d{1,2})\s*(?:/|-|\s+năm\s+)\s*(20\d{2})\b",
    re.IGNORECASE,
)
_QUARTER_YEAR_RE = re.compile(
    r"(?:quý|\bq)\s*([1-4])\s*(?:/|-|\s+năm\s+|\s+)?(20\d{2})\b",
    re.IGNORECASE,
)
_YEAR_CONTEXT_RE = re.compile(
    r"(?:doanh\s+thu(?:\s+(?:toàn\s+công\s+ty|khu\s+vực\s+\w+|region=\w+))?"
    r"(?:\s+trong|\s+của)?\s+(?:cả\s+|trọn\s+)?(?:năm\s+)?|"
    r"(?:trong|của)\s+(?:cả\s+|trọn\s+)?năm\s+|"
    r"\bnăm\s+)(20\d{2})\b",
    re.IGNORECASE,
)
_VS_DIRECTION_RE = re.compile(
    r"(?:so\s+sánh\s+[^.;?!]{0,45}?\s+với|so\s+với|\bvs\.?\b|compared\s+to)",
    re.IGNORECASE,
)
_FROM_TO_DIRECTION_RE = re.compile(r"\btừ\s+tháng|\bfrom\s+", re.IGNORECASE)

# Personal phrasing stripper for generic fallback legal query rewrite.
_PERSONAL_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    _RECEIPT_ID_INLINE_RE,
    re.compile(r"\b(?:vimay|ví\s+mây)\b", re.IGNORECASE),
    re.compile(r"\bcorpus\s*[:=]\s*['\"]?[a-z0-9_-]+['\"]?", re.IGNORECASE),
    re.compile(r"của\s+tôi", re.IGNORECASE),
    re.compile(
        r"(?:hóa\s+đơn|hoá\s+đơn|biên\s+lai|giao\s+dịch)\s+(?:của\s+tôi|này)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:công\s+ty|chi\s+nhánh|doanh\s+nghiệp|tổ\s+chức)\s+(?:của\s+)?tôi",
        re.IGNORECASE,
    ),
    re.compile(
        r"\btôi\s+(?:là\s+khách\s+hàng|đã\s+chi|đã\s+thanh\s+toán|dự\s+định|"
        r"có\s+(?:vượt|được|vi\s+phạm|bị\s+phạt|phải))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:my\s+(?:receipt|invoice|transaction|company|branch|wallet)|"
        r"this\s+(?:receipt|invoice|transaction))\b",
        re.IGNORECASE,
    ),
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

_DECOMPOSER_SYSTEM_PROMPT = (
    "You are the EvidenceRoute query decomposer. Convert the sanitized query and authorized "
    "specialist agents into an ExecutionPlan(intent, subtasks, rule_id).\n"
    "Strict rules:\n"
    "- Emit subtasks ONLY for agents listed in authorized_agents.\n"
    "- receipt: tool='receipt_get', args={'receipt_id': rid} ONLY for attached_receipt_ids.\n"
    "- legal: tool='legal_lookup', args={'query': <pure statutory rule query 3..300 chars, NO "
    "receipt IDs, NO personal pronouns>, 'top_k': 3}. Split multi-topic questions into up to 3 "
    "focused queries.\n"
    "- bi: use exactly these args, no other keys. Dates are ISO 'YYYY-MM-DD', half-open "
    "[start, end).\n"
    "  describe_dataset: args={}.\n"
    "  aggregate_metric: args={'metric_id': 'Revenue', 'start': ..., 'end': ..., "
    "'filters': {...}}.\n"
    "  compare_periods: args={'metric_id': 'Revenue', 'previous_start': ..., "
    "'previous_end': ..., 'current_start': ..., 'current_end': ..., 'filters': {...}}.\n"
    "  breakdown_change: compare_periods args plus 'dimension': 'Region'|'Channel'|'Product'.\n"
    "  'filters' is optional and maps a dimension to a list of values: Region: North, "
    "Central, South; Channel: EWallet, BankTransfer, Card; Product: Enterprise, "
    "Subscription, POS. Example: {'Channel': ['EWallet']}.\n"
    "- Plan a subtask for every fact the query asks for; a requested figure needs its own "
    "aggregate_metric, compare_periods or breakdown_change subtask.\n"
    "- rule_id: one of 'ewallet_monthly_limit', 'dpl_cross_border_penalty_cap', "
    "'receipt_to_segment_revenue_ratio', or null."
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


class DecompositionResult(ContractModel):
    """Output of Decomposer.decompose containing validated ExecutionPlan and premises."""

    plan: ExecutionPlan
    premises: ExtractedPremises
    usage: LLMUsage | None = None


@dataclass(frozen=True)
class _PeriodSpan:
    start: str
    end: str
    pos: int
    granularity: Literal["range", "month", "quarter", "year"]


def _parse_vnd_amount(num_str: str, unit_str: str) -> Decimal | None:
    unit = " ".join(unit_str.strip().lower().split())
    if unit.startswith(("tỷ", "tỉ")):
        multiplier = Decimal("1000000000")
        is_scaled = True
    elif unit.startswith("triệu") or unit == "tr":
        multiplier = Decimal("1000000")
        is_scaled = True
    elif unit.startswith(("nghìn", "ngàn")) or unit == "k":
        multiplier = Decimal("1000")
        is_scaled = True
    else:
        multiplier = Decimal("1")
        is_scaled = False

    cleaned_num = num_str.strip()
    if is_scaled:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned_num):
            normalized = cleaned_num.replace(".", "")
        else:
            normalized = cleaned_num.replace(",", ".")
    else:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned_num):
            normalized = cleaned_num.replace(".", "")
        elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", cleaned_num):
            normalized = cleaned_num.replace(",", "")
        else:
            normalized = cleaned_num.replace(",", ".")

    try:
        value = Decimal(normalized) * multiplier
    except InvalidOperation:
        return None
    if not value.is_finite() or value < 0:
        return None
    if value == value.to_integral_value():
        return value.to_integral_value()
    return value


_CLAUSE_BOUNDARY_RE = re.compile(r"[,.;?!\n]")
# Marker earlier in the same clause that makes the method itself unknown.
_METHOD_UNCERTAIN_BEFORE_RE = re.compile(
    r"không\s+(?:nhớ|chắc|rõ)|chưa\s+(?:rõ|chắc)|\bwhether\b|\bnot\s+sure\b|\bunsure\b|"
    r"\bdo(?:\s+not|n['’]t)\s+know\b",
    re.IGNORECASE,
)
# The method is the thing being asked: "... bằng thẻ không?", "bằng thẻ hay ví điện tử".
_METHOD_QUESTIONED_AFTER_RE = re.compile(
    r"^\s*(?:không|chưa)\s*(?:[,.;?!]|$)|"
    r"^\s*(?:hay|hoặc)\s+(?:không\b|(?:bằng\s+|qua\s+|dùng\s+)?"
    r"(?:thẻ|tiền\s+mặt|ví|chuyển\s+khoản))|"
    r"^\s*or\s+(?:not\b|by\b|with\b|via\b|cash\b|card\b|bank\b|e[\-\s]?wallet\b)",
    re.IGNORECASE,
)


# "Không biết" / "liệu" also soften a question about something else ("Không biết hóa đơn
# trả bằng ví có vượt hạn mức không?"), so they count only when the method's clause is not
# itself a question.
_METHOD_SOFT_UNCERTAIN_BEFORE_RE = re.compile(r"không\s+biết|\bliệu\b", re.IGNORECASE)
_QUESTION_TAIL_RE = re.compile(r"\b(?:không|chưa)\s*$", re.IGNORECASE)


def _is_uncertain_method_mention(cleaned: str, match: re.Match[str]) -> bool:
    before = cleaned[: match.start()]
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(before))
    clause_before = before[boundaries[-1].end() :] if boundaries else before
    if _METHOD_UNCERTAIN_BEFORE_RE.search(clause_before):
        return True
    after = cleaned[match.end() :]
    if _METHOD_QUESTIONED_AFTER_RE.match(after):
        return True
    if not _METHOD_SOFT_UNCERTAIN_BEFORE_RE.search(clause_before):
        return False
    end = _CLAUSE_BOUNDARY_RE.search(after)
    clause_after = after[: end.start()] if end else after
    clause_is_question = (end is not None and end.group() == "?") or bool(
        _QUESTION_TAIL_RE.search(clause_after)
    )
    return not clause_is_question


def _extract_payment_method(cleaned: str) -> PaymentMethod | None:
    """Payment method the user asserts; None when absent or when they say they are unsure."""
    candidates: list[tuple[re.Pattern[str], PaymentMethod]] = [
        (_PAYMENT_CASH_RE, "cash"),
        (_PAYMENT_EWALLET_RE, "e_wallet"),
        (_PAYMENT_BANK_TRANSFER_RE, "bank_transfer"),
        (_PAYMENT_CARD_RE, "card"),
    ]
    for pattern, _method in candidates:
        if any(_is_uncertain_method_mention(cleaned, m) for m in pattern.finditer(cleaned)):
            return None
    if _PAYMENT_CASH_RE.search(cleaned) and not _CASH_NEGATED_RE.search(cleaned):
        return "cash"
    for pattern, method in candidates[1:]:
        if pattern.search(cleaned):
            return method
    return None


def _extract_merchant_exempt(cleaned: str) -> bool | None:
    if _MERCHANT_NOT_EXEMPT_RE.search(cleaned):
        return False
    if _MERCHANT_EXEMPT_RE.search(cleaned):
        return True
    return None


def _extract_essential_service(cleaned: str) -> bool | None:
    if _NOT_ESSENTIAL_RE.search(cleaned):
        return False
    if _ESSENTIAL_SERVICE_RE.search(cleaned):
        return True
    if _COMMERCIAL_GOODS_RE.search(cleaned):
        return False
    return None


def _extract_monthly_prior_spend(cleaned: str) -> Decimal | None:
    match = _PRIOR_SPEND_AMOUNT_RE.search(cleaned)
    if match:
        parsed = _parse_vnd_amount(match.group("num"), match.group("unit"))
        if parsed is not None:
            return parsed
    if _ZERO_PRIOR_SPEND_RE.search(cleaned):
        return Decimal("0")
    return None


def _extract_violation_year(cleaned: str) -> int | None:
    match = _VIOLATION_YEAR_RE.search(cleaned)
    if not match:
        return None
    for group in match.groups():
        if group is not None:
            return int(group)
    return None


def _detect_breakdown_dimension(cleaned: str) -> BIDimension | None:
    if not _BREAKDOWN_CUE_RE.search(cleaned):
        return None
    if re.search(r"(?:theo\s+kênh|\bchannel\b|kênh\s+thanh\s+toán)", cleaned, re.IGNORECASE):
        return "Channel"
    if re.search(
        r"(?:theo\s+khu\s+vực|\bregion\b|theo\s+vùng|theo\s+miền)",
        cleaned,
        re.IGNORECASE,
    ):
        return "Region"
    if re.search(r"(?:theo\s+sản\s+phẩm|\bproduct\b)", cleaned, re.IGNORECASE):
        return "Product"
    return "Channel"


def _extract_bi_segment_filter(cleaned: str) -> dict[str, list[str]] | None:
    breakdown_dim = _detect_breakdown_dimension(cleaned)
    filters: dict[str, list[str]] = {}

    # Region filters (explicit Region=... or "khu vực Central/North/South" or "miền Trung/Bắc/Nam").
    regions: list[str] = []
    for match in re.finditer(
        r"\bregion\s*=\s*(central|north|south)\b|"
        r"khu\s+vực\s+(central|north|south|miền\s+(?:trung|bắc|nam))\b|"
        r"\bmiền\s+(trung|bắc|nam)\b",
        cleaned,
        re.IGNORECASE,
    ):
        raw_val = next(g for g in match.groups() if g is not None).lower().strip()
        if raw_val in ("trung", "bắc", "nam"):
            raw_val = f"miền {raw_val}"
        canonical = _VALID_BI_VALUES["Region"].get(raw_val)
        if canonical and canonical not in regions:
            regions.append(canonical)
    if regions and breakdown_dim != "Region":
        filters["Region"] = regions

    # Channel filters (explicit Channel=... or "kênh (thanh toán) EWallet/BankTransfer/Card").
    channels: list[str] = []
    for match in re.finditer(
        r"\bchannel\s*=\s*(ewallet|banktransfer|card)\b|"
        r"kênh\s+(?:thanh\s+toán\s+)?"
        r"(ewallet|banktransfer|card|ví\s+điện\s+tử|chuyển\s+khoản|thẻ)\b",
        cleaned,
        re.IGNORECASE,
    ):
        matched = next(g for g in match.groups() if g is not None)
        raw_val = re.sub(r"\s+", " ", matched.lower()).strip()
        canonical = _VALID_BI_VALUES["Channel"].get(raw_val)
        if canonical and canonical not in channels:
            channels.append(canonical)
    if channels and breakdown_dim != "Channel":
        filters["Channel"] = channels

    # Product filters (explicit Product=... or "sản phẩm Enterprise/Subscription/POS").
    products: list[str] = []
    for match in re.finditer(
        r"\bproduct\s*=\s*(enterprise|subscription|pos)\b|"
        r"sản\s+phẩm\s+(enterprise|subscription|pos)\b",
        cleaned,
        re.IGNORECASE,
    ):
        raw_val = next(g for g in match.groups() if g is not None).lower().strip()
        canonical = _VALID_BI_VALUES["Product"].get(raw_val)
        if canonical and canonical not in products:
            products.append(canonical)
    if products and breakdown_dim != "Product":
        filters["Product"] = products

    return filters if filters else None


def _infer_scenario_hint(
    cleaned: str,
    *,
    cash_prohibition_ask: bool,
    violation_year: int | None,
) -> str:
    has_limit = bool(_EWALLET_LIMIT_CUE_RE.search(cleaned))
    has_penalty = bool(_PENALTY_CUE_RE.search(cleaned)) or violation_year is not None
    has_ratio = bool(_RATIO_CUE_RE.search(cleaned))
    if cash_prohibition_ask:
        return "ewallet_cash_prohibition"
    if has_limit and (has_ratio or has_penalty):
        return "all_three_compliance_audit"
    if has_limit:
        return "ewallet_monthly_limit"
    if has_penalty:
        return "dpl_cross_border_penalty_cap"
    if has_ratio:
        return "receipt_to_segment_revenue_ratio"
    if _BREAKDOWN_CUE_RE.search(cleaned):
        return "bi_breakdown_change"
    if _COMPARE_CUE_RE.search(cleaned):
        return "bi_compare_periods"
    if _DESCRIBE_CUE_RE.search(cleaned):
        return "bi_describe_dataset"
    return ""


def extract_premises(query: str) -> ExtractedPremises:
    """Extract deterministic factual premises strictly from the sanitized user query."""
    cleaned = sanitize_untrusted_query(query)
    if not cleaned:
        return ExtractedPremises()

    cash_prohibition_ask = bool(_CASH_PROHIBITION_RE.search(cleaned))
    violation_year = _extract_violation_year(cleaned)

    return ExtractedPremises(
        payment_method_override=_extract_payment_method(cleaned),
        is_merchant_exempt=_extract_merchant_exempt(cleaned),
        is_essential_service=_extract_essential_service(cleaned),
        monthly_prior_spend_vnd=_extract_monthly_prior_spend(cleaned),
        violation_year=violation_year,
        cash_prohibition_ask=cash_prohibition_ask,
        bi_segment_filter=_extract_bi_segment_filter(cleaned),
        scenario_hint=_infer_scenario_hint(
            cleaned,
            cash_prohibition_ask=cash_prohibition_ask,
            violation_year=violation_year,
        ),
    )


def _month_bounds(year: int, month: int) -> tuple[str, str]:
    next_year = year + 1 if month == 12 else year
    next_month = 1 if month == 12 else month + 1
    return f"{year:04d}-{month:02d}-01", f"{next_year:04d}-{next_month:02d}-01"


def _quarter_bounds(year: int, quarter: int) -> tuple[str, str]:
    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 3
    end_year = year + 1 if end_month > 12 else year
    end_month_norm = end_month - 12 if end_month > 12 else end_month
    return f"{year:04d}-{start_month:02d}-01", f"{end_year:04d}-{end_month_norm:02d}-01"


def _extract_periods(cleaned: str) -> list[_PeriodSpan]:
    spans: list[_PeriodSpan] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for match in _ISO_RANGE_RE.finditer(cleaned):
        spans.append(
            _PeriodSpan(
                start=match.group(1),
                end=match.group(2),
                pos=match.start(),
                granularity="range",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _MONTH_YEAR_RE.finditer(cleaned):
        if _overlaps(match.start(), match.end()):
            continue
        month = int(match.group(1))
        year = int(match.group(2))
        if 1 <= month <= 12:
            start, end = _month_bounds(year, month)
            spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="month"))
            occupied.append((match.start(), match.end()))

    # Support shorthand "tháng 02 so với tháng 01/2026" where one month omits the shared year.
    month_years = [int(s.start[:4]) for s in spans if s.granularity == "month"]
    if month_years:
        shared_year = month_years[0]
        for match in re.finditer(r"tháng\s+0?(\d{1,2})\b", cleaned, re.IGNORECASE):
            if _overlaps(match.start(), match.end()):
                continue
            month = int(match.group(1))
            if 1 <= month <= 12:
                start, end = _month_bounds(shared_year, month)
                spans.append(
                    _PeriodSpan(start=start, end=end, pos=match.start(), granularity="month")
                )
                occupied.append((match.start(), match.end()))

    for match in _QUARTER_YEAR_RE.finditer(cleaned):
        if _overlaps(match.start(), match.end()):
            continue
        quarter = int(match.group(1))
        year = int(match.group(2))
        start, end = _quarter_bounds(year, quarter)
        spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="quarter"))
        occupied.append((match.start(), match.end()))

    for match in _YEAR_CONTEXT_RE.finditer(cleaned):
        if _overlaps(match.start(), match.end()):
            continue
        year = int(match.group(1))
        spans.append(
            _PeriodSpan(
                start=f"{year:04d}-01-01",
                end=f"{year + 1:04d}-01-01",
                pos=match.start(),
                granularity="year",
            )
        )
        occupied.append((match.start(), match.end()))

    spans.sort(key=lambda item: item.pos)
    return spans


def _select_comparison_periods(
    cleaned: str,
    periods: Sequence[_PeriodSpan],
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    distinct: list[_PeriodSpan] = []
    seen: set[tuple[str, str]] = set()
    for span in periods:
        key = (span.start, span.end)
        if key not in seen:
            seen.add(key)
            distinct.append(span)
    if len(distinct) < 2:
        return None

    first, second = distinct[0], distinct[1]
    if _FROM_TO_DIRECTION_RE.search(cleaned):
        return (first.start, first.end), (second.start, second.end)
    if _VS_DIRECTION_RE.search(cleaned):
        # Vietnamese "so sánh A với B" / "A so với B" compares current=A against previous=B.
        return (second.start, second.end), (first.start, first.end)
    if first.start <= second.start:
        return (first.start, first.end), (second.start, second.end)
    return (second.start, second.end), (first.start, first.end)


def _rewrite_generic_legal_query(cleaned: str) -> str:
    rewritten = cleaned
    for pattern in _PERSONAL_STRIP_PATTERNS:
        rewritten = pattern.sub(" ", rewritten)
    rewritten = re.sub(r"\s+", " ", rewritten).strip(" ,;:-")
    if len(rewritten) > MAX_QUERY_LENGTH:
        rewritten = rewritten[:MAX_QUERY_LENGTH].rstrip()
    if len(rewritten) < MIN_QUERY_LENGTH or is_personal_case_query(rewritten):
        return "quy định pháp luật V76 trung gian thanh toán và L91 bảo vệ dữ liệu cá nhân"
    return rewritten


def _build_legal_queries(cleaned: str, premises: ExtractedPremises) -> list[str]:
    """Generate 1..3 pure statutory queries (never personal-case queries)."""
    queries: list[str] = []

    def _add(query_text: str) -> None:
        if query_text not in queries and len(queries) < 3:
            queries.append(query_text)

    has_sme_or_eff = bool(
        re.search(
            r"(?:doanh\s+nghiệp\s+nhỏ|doanh\s+nghiệp\s+khởi\s+nghiệp|"
            r"hiệu\s+lực(?:\s+thi\s+hành)?[^.;?!]{0,40}?(?:91/2025|bảo\s+vệ\s+dữ\s+liệu|\bl91\b)|"
            r"(?:91/2025|bảo\s+vệ\s+dữ\s+liệu|\bl91\b)[^.;?!]{0,50}?hiệu\s+lực|"
            r"điều\s+38\b)",
            cleaned,
            re.IGNORECASE,
        )
    )

    # 1. V76 Điều 25 khoản 5 (cash top-up / cash withdrawal / credit / interest prohibition).
    if premises.cash_prohibition_ask or re.search(
        r"(?:điều\s+25\s+khoản\s+5|cấp\s+tín\s+dụng[^.;?!]{0,40}?ví|"
        r"trả\s+lãi\s+trên\s+số\s+dư\s+ví)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "V76 Điều 25 khoản 5 tổ chức cung ứng dịch vụ ví điện tử không được nhận tiền mặt "
            "nạp ví không cho rút tiền mặt cấp tín dụng trả lãi"
        )

    # 2. V76 Điều 26 (personal e-wallet monthly limits: khoản 3 essential 300M vs khoản 1 100M).
    has_ewallet_limit = bool(
        _EWALLET_LIMIT_CUE_RE.search(cleaned)
        and re.search(
            r"(?:ví\s+điện\s+tử|\bv76\b|76/vbhn-nhnn|điều\s+26\b)",
            cleaned,
            re.IGNORECASE,
        )
    )
    if has_ewallet_limit:
        wants_k3 = premises.is_essential_service is True or bool(
            re.search(
                r"(?:300\s*triệu|khoản\s+3|dịch\s+vụ\s+đặc\s+thù|viện\s+phí|học\s+phí)",
                cleaned,
                re.IGNORECASE,
            )
        )
        if wants_k3:
            _add(
                "V76 Điều 26 khoản 3 hạn mức giao dịch bổ sung ví điện tử cá nhân thanh toán "
                "viện phí học phí dịch vụ đặc thù tối đa 300 triệu đồng một tháng"
            )
        else:
            _add(
                "V76 Điều 26 khoản 1 tổng hạn mức giao dịch qua ví điện tử cá nhân tối đa "
                "100 triệu đồng một tháng và miễn trừ đơn vị chấp nhận thanh toán"
            )

    # 3. V76 Điều 25 khoản 2 (permitted uses of e-wallet).
    if re.search(
        r"(?:điều\s+25\s+khoản\s+2|phạm\s+vi\s+sử\s+dụng\s+ví\s+điện\s+tử|"
        r"chủ\s+ví\s+điện\s+tử\s+được\s+sử\s+dụng\s+ví)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "V76 Điều 25 khoản 2 phạm vi sử dụng ví điện tử rút tiền chuyển tiền thanh toán "
            "hàng hóa dịch vụ công"
        )

    # 4. V76 Điều 4 khoản 2 (license fee 15 business days).
    if re.search(
        r"(?:lệ\s+phí[^.;?!]{0,40}?giấy\s+phép|giấy\s+phép[^.;?!]{0,40}?lệ\s+phí|"
        r"điều\s+4\s+khoản\s+2)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "V76 Điều 4 khoản 2 thời hạn nộp lệ phí cấp Giấy phép tại Ngân hàng Nhà nước "
            "Sở Giao dịch"
        )

    # 5. V76 Điều 27 khoản 1 (payment guarantee account balance).
    if re.search(
        r"(?:tài\s+khoản\s+đảm\s+bảo\s+thanh\s+toán|đảm\s+bảo\s+thanh\s+toán|"
        r"điều\s+27\s+khoản\s+1|điều\s+27\b)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "V76 Điều 27 khoản 1 yêu cầu duy trì tổng số dư tài khoản đảm bảo thanh toán "
            "ví điện tử so với tổng số dư ví đã phát hành"
        )

    # 6. V76 Điều 28 khoản 3 (ID expiry notice 30 days).
    if re.search(
        r"(?:giấy\s+tờ\s+tùy\s+thân|điều\s+28\s+khoản\s+3|điều\s+28\b)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "V76 Điều 28 khoản 3 thời hạn thông báo tối thiểu trước khi giấy tờ tùy thân "
            "của chủ ví điện tử hết hiệu lực và tạm dừng giao dịch"
        )

    # 7. V76 Điều 30 khoản 2 (monthly fraud report by 10th).
    if re.search(
        r"(?:gian\s+lận|lừa\s+đảo|phụ\s+lục\s+(?:số\s+)?0?1|báo\s+cáo\s+ví|"
        r"điều\s+30\s+khoản\s+2|điều\s+30\b)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "V76 Điều 30 khoản 2 thời hạn gửi báo cáo hàng tháng cho Ngân hàng Nhà nước về "
            "ví điện tử nghi ngờ gian lận lừa đảo theo Phụ lục 01 02"
        )

    # 8. V76 Điều 32 khoản 3 (foreign payment service notice 1 month).
    if re.search(
        r"(?:nước\s+ngoài[^.;?!]{0,50}?(?:thanh\s+toán|cung\s+ứng)|"
        r"(?:thanh\s+toán|cung\s+ứng)[^.;?!]{0,50}?nước\s+ngoài|"
        r"điều\s+32\s+khoản\s+3|điều\s+32\b)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "V76 Điều 32 khoản 3 thời hạn gửi thông báo bằng văn bản cho Ngân hàng Nhà nước "
            "qua Vụ Thanh toán trước khi bắt đầu cung ứng dịch vụ trung gian thanh toán"
        )

    # 9. V76 Điều 37 khoản 9 (trade name / brand change notice 1 month).
    if re.search(
        r"(?:tên\s+thương\s+mại|thương\s+hiệu\s+ví|điều\s+37\s+khoản\s+9|điều\s+37\b)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "V76 Điều 37 khoản 9 thời hạn thông báo cho Ngân hàng Nhà nước khi thay đổi "
            "tên thương mại hoặc thương hiệu ví điện tử"
        )

    # 10. L91 Điều 8 khoản 4-5 (cross-border PDP penalty cap: 5% revenue or 3B VND floor).
    if _PENALTY_CUE_RE.search(cleaned) and re.search(
        r"(?:dữ\s+liệu\s+cá\s+nhân|\bdlcn\b|xuyên\s+biên\s+giới|\bl91\b|91/2025|điều\s+8\b)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "L91 Điều 8 khoản 4 khoản 5 mức phạt tiền tối đa xử phạt vi phạm hành chính "
            "chuyển dữ liệu cá nhân xuyên biên giới 5% doanh thu năm trước liền kề và 03 tỷ đồng"
        )

    # 11. L91 Điều 23 khoản 1 (72-hour breach notification).
    if re.search(
        r"(?:thông\s+báo\s+vi\s+phạm|72\s*giờ|phát\s+hiện\s+vi\s+phạm|điều\s+23\b)",
        cleaned,
        re.IGNORECASE,
    ):
        _add(
            "L91 Điều 23 khoản 1 thời hạn chậm nhất thông báo vi phạm quy định về bảo vệ "
            "dữ liệu cá nhân kể từ khi phát hiện"
        )

    # 12. L91 Điều 20 khoản 2, Điều 21 khoản 1, Điều 22 khoản 1 (DPIA filing 60d & update 6m).
    has_dpia = bool(
        re.search(
            r"(?:đánh\s+giá\s+tác\s+động|đgtđ|hồ\s+sơ[^.;?!]{0,40}?(?:xử\s+lý|chuyển\s+dữ\s+liệu)|"
            r"cập\s+nhật\s+định\s+kỳ|điều\s+20\b)",
            cleaned,
            re.IGNORECASE,
        )
        or (
            not has_sme_or_eff and re.search(r"(?:điều\s+21\b|điều\s+22\b)", cleaned, re.IGNORECASE)
        )
    )
    if has_dpia:
        wants_filing = bool(
            re.search(
                r"(?:gửi\s+hồ\s+sơ|ngày\s+đầu\s+tiên|60\s*ngày|điều\s+20\b|điều\s+21\b|"
                r"xử\s+lý\s+và\s+chuyển)",
                cleaned,
                re.IGNORECASE,
            )
        )
        wants_update = bool(
            re.search(
                r"(?:cập\s+nhật\s+định\s+kỳ|bao\s+nhiêu\s+tháng|06\s*tháng|6\s*tháng|điều\s+22\b)",
                cleaned,
                re.IGNORECASE,
            )
        )
        if wants_filing or not wants_update:
            _add(
                "L91 Điều 20 khoản 2 Điều 21 khoản 1 thời hạn lập và gửi hồ sơ đánh giá tác động "
                "xử lý và chuyển dữ liệu cá nhân xuyên biên giới kể từ ngày đầu tiên"
            )
        if wants_update:
            _add(
                "L91 Điều 22 khoản 1 thời hạn cập nhật định kỳ hồ sơ đánh giá tác động xử lý "
                "và chuyển dữ liệu cá nhân xuyên biên giới"
            )

    # 13. L91 Điều 38 khoản 1-2 (effective date 01/01/2026 & SME/startup 5-year option).
    if has_sme_or_eff:
        _add(
            "L91 Điều 38 khoản 1 khoản 2 ngày có hiệu lực thi hành Luật Bảo vệ dữ liệu cá nhân "
            "và thời gian doanh nghiệp nhỏ doanh nghiệp khởi nghiệp được quyền lựa chọn thực hiện"
        )

    if not queries:
        _add(_rewrite_generic_legal_query(cleaned))

    return queries


def _build_bi_subtasks(
    cleaned: str,
    premises: ExtractedPremises,
    *,
    has_receipt: bool,
    has_legal: bool,
) -> list[SubTask]:
    subtasks: list[SubTask] = []
    periods = _extract_periods(cleaned)
    breakdown_dim = _detect_breakdown_dimension(cleaned)
    wants_describe = bool(_DESCRIBE_CUE_RE.search(cleaned))
    has_penalty = bool(has_legal and _PENALTY_CUE_RE.search(cleaned))
    has_ratio = bool(has_receipt and _RATIO_CUE_RE.search(cleaned))

    def _next_id() -> str:
        return f"bi_{len(subtasks) + 1}"

    # Case 1: Combined receipt-segment ratio AND L91 annual penalty cap (e.g. dev_030).
    if has_ratio and has_penalty:
        month_or_q = [p for p in periods if p.granularity in ("month", "quarter", "range")]
        if month_or_q:
            seg_start, seg_end = month_or_q[0].start, month_or_q[0].end
        else:
            seg_start, seg_end = "2026-01-01", "2026-02-01"
        seg_args: dict[str, Any] = {
            "metric_id": "Revenue",
            "start": seg_start,
            "end": seg_end,
        }
        if premises.bi_segment_filter:
            seg_args["filters"] = dict(premises.bi_segment_filter)
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="aggregate_metric", args=seg_args)
        )

        target_year = premises.violation_year - 1 if premises.violation_year is not None else 2025
        year_args: dict[str, Any] = {
            "metric_id": "Revenue",
            "start": f"{target_year:04d}-01-01",
            "end": f"{target_year + 1:04d}-01-01",
        }
        if (
            not _WHOLE_COMPANY_RE.search(cleaned)
            and premises.bi_segment_filter
            and "Region" in premises.bi_segment_filter
        ):
            year_args["filters"] = {"Region": list(premises.bi_segment_filter["Region"])}
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="aggregate_metric", args=year_args)
        )
        if target_year >= 2026:
            subtasks.append(
                SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
            )
        return subtasks

    # Case 2: L91 cross-border penalty cap (needs prior-year revenue for violation_year).
    if has_penalty:
        if premises.violation_year is not None:
            target_year = premises.violation_year - 1
        else:
            year_spans = [p for p in periods if p.granularity == "year"]
            target_year = int(year_spans[0].start[:4]) if year_spans else 2025
        agg_args: dict[str, Any] = {
            "metric_id": "Revenue",
            "start": f"{target_year:04d}-01-01",
            "end": f"{target_year + 1:04d}-01-01",
        }
        if premises.bi_segment_filter:
            agg_args["filters"] = dict(premises.bi_segment_filter)
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="aggregate_metric", args=agg_args)
        )
        if wants_describe or target_year >= 2026:
            subtasks.append(
                SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
            )
        return subtasks

    # Case 3: breakdown_change across two periods by dimension.
    if breakdown_dim is not None:
        comp = _select_comparison_periods(cleaned, periods)
        if comp is not None:
            (prev_start, prev_end), (curr_start, curr_end) = comp
            bd_args: dict[str, Any] = {
                "metric_id": "Revenue",
                "dimension": breakdown_dim,
                "previous_start": prev_start,
                "previous_end": prev_end,
                "current_start": curr_start,
                "current_end": curr_end,
            }
            if premises.bi_segment_filter:
                filtered = {
                    k: list(v) for k, v in premises.bi_segment_filter.items() if k != breakdown_dim
                }
                if filtered:
                    bd_args["filters"] = filtered
            subtasks.append(
                SubTask(subtask_id=_next_id(), agent="bi", tool="breakdown_change", args=bd_args)
            )
            if wants_describe:
                subtasks.append(
                    SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
                )
            return subtasks

    # Case 4: compare_periods across two distinct periods (not receipt-to-segment ratio).
    if not has_ratio and _COMPARE_CUE_RE.search(cleaned):
        comp = _select_comparison_periods(cleaned, periods)
        if comp is not None:
            (prev_start, prev_end), (curr_start, curr_end) = comp
            cmp_args: dict[str, Any] = {
                "metric_id": "Revenue",
                "previous_start": prev_start,
                "previous_end": prev_end,
                "current_start": curr_start,
                "current_end": curr_end,
            }
            if premises.bi_segment_filter:
                cmp_args["filters"] = dict(premises.bi_segment_filter)
            subtasks.append(
                SubTask(subtask_id=_next_id(), agent="bi", tool="compare_periods", args=cmp_args)
            )
            if wants_describe:
                subtasks.append(
                    SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
                )
            return subtasks

    # Case 5: Pure dataset metadata request without period/metric aggregation.
    has_metric_query = bool(
        periods
        or premises.bi_segment_filter
        or re.search(r"(?:doanh\s+thu|\brevenue\b|bao\s+nhiêu\s+vnd)", cleaned, re.IGNORECASE)
    )
    if wants_describe and not has_metric_query:
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
        )
        return subtasks

    # Case 6: Standard aggregate_metric (plus optional describe_dataset if coverage asked).
    if periods:
        # Prefer explicit ISO range or month/quarter when present over incidental year mentions.
        preferred = [p for p in periods if p.granularity in ("range", "month", "quarter")]
        chosen = preferred[0] if preferred else periods[0]
        start, end = chosen.start, chosen.end
    else:
        start, end = "2025-01-01", "2026-01-01"

    agg_args = {
        "metric_id": "Revenue",
        "start": start,
        "end": end,
    }
    if premises.bi_segment_filter:
        agg_args["filters"] = dict(premises.bi_segment_filter)
    subtasks.append(
        SubTask(subtask_id=_next_id(), agent="bi", tool="aggregate_metric", args=agg_args)
    )
    if wants_describe:
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
        )
    return subtasks


def _select_rule_id(
    cleaned: str,
    agents: Sequence[SpecialistAgentName],
    premises: ExtractedPremises,
) -> str | None:
    agent_set = set(agents)
    if (
        "receipt" in agent_set
        and "legal" in agent_set
        and not premises.cash_prohibition_ask
        and _EWALLET_LIMIT_CUE_RE.search(cleaned)
    ):
        return "ewallet_monthly_limit"
    if (
        "bi" in agent_set
        and "legal" in agent_set
        and (_PENALTY_CUE_RE.search(cleaned) or premises.violation_year is not None)
    ):
        return "dpl_cross_border_penalty_cap"
    if "receipt" in agent_set and "bi" in agent_set and _RATIO_CUE_RE.search(cleaned):
        return "receipt_to_segment_revenue_ratio"
    return None


def _valid_attached_receipt_ids(attached_receipt_ids: Sequence[str]) -> list[str]:
    valid: list[str] = []
    for rid in attached_receipt_ids:
        if isinstance(rid, str):
            stripped = rid.strip()
            if _RECEIPT_ID_EXACT_RE.fullmatch(stripped) and stripped not in valid:
                valid.append(stripped)
    return valid


def _build_deterministic_plan(
    cleaned: str,
    agents: Sequence[SpecialistAgentName],
    attached_receipt_ids: Sequence[str],
    premises: ExtractedPremises,
) -> ExecutionPlan:
    agent_set = set(agents)
    subtasks: list[SubTask] = []

    if "receipt" in agent_set:
        for idx, rid in enumerate(_valid_attached_receipt_ids(attached_receipt_ids), start=1):
            subtasks.append(
                SubTask(
                    subtask_id=f"rec_{idx}",
                    agent="receipt",
                    tool="receipt_get",
                    args={"receipt_id": rid},
                )
            )

    if "legal" in agent_set:
        for idx, legal_query in enumerate(_build_legal_queries(cleaned, premises), start=1):
            subtasks.append(
                SubTask(
                    subtask_id=f"legal_{idx}",
                    agent="legal",
                    tool="legal_lookup",
                    args={"query": legal_query, "top_k": 3},
                )
            )

    if "bi" in agent_set:
        subtasks.extend(
            _build_bi_subtasks(
                cleaned,
                premises,
                has_receipt="receipt" in agent_set,
                has_legal="legal" in agent_set,
            )
        )

    rule_id = _select_rule_id(cleaned, agents, premises)
    intent = premises.scenario_hint or ("_".join(agents) if agents else "empty_plan")
    return ExecutionPlan(intent=intent, subtasks=subtasks, rule_id=rule_id)


def _parse_plan_draft(response: LLMResponse) -> ExecutionPlan | None:
    if response.parsed is not None:
        if isinstance(response.parsed, ExecutionPlan):
            return response.parsed
        if isinstance(response.parsed, dict):
            try:
                return ExecutionPlan.model_validate(response.parsed)
            except ValidationError:
                return None

    content = (response.content or "").strip()
    if not content:
        return None

    candidates = [content]
    fence_match = _CODE_FENCE_RE.search(content)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    brace_start = content.find("{")
    brace_end = content.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(content[brace_start : brace_end + 1])

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            try:
                return ExecutionPlan.model_validate(payload)
            except ValidationError:
                continue
    return None


_BI_ARG_KEYS: dict[str, frozenset[str]] = {
    "aggregate_metric": frozenset({"metric_id", "start", "end", "filters"}),
    "compare_periods": frozenset(
        {"metric_id", "previous_start", "previous_end", "current_start", "current_end", "filters"}
    ),
    "breakdown_change": frozenset(
        {
            "metric_id",
            "dimension",
            "previous_start",
            "previous_end",
            "current_start",
            "current_end",
            "filters",
        }
    ),
}


def _canonical_bi_filter(dim_key: Any, raw_vals: Any) -> tuple[BIDimension, list[str]] | None:
    dim = _VALID_BI_DIMENSIONS.get(str(dim_key).strip().lower())
    if dim is None:
        return None
    values = raw_vals if isinstance(raw_vals, list) else [raw_vals]
    canonical: list[str] = []
    for value in values:
        mapped = (
            _VALID_BI_VALUES[dim].get(value.strip().lower()) if isinstance(value, str) else None
        )
        if mapped is None:
            return None
        if mapped not in canonical:
            canonical.append(mapped)
    return (dim, canonical) if canonical else None


def _canonicalize_bi_args(tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """Map LLM spellings onto the BI tool contract; None when any key cannot be mapped.

    A filter written outside ``filters`` or with lowercase keys / scalar values is kept as a
    filter, never dropped, so a plan cannot silently widen the segment it computes over. Two
    spellings of one argument must agree, otherwise the subtask is rejected.
    """
    if tool == "describe_dataset":
        # Zero-argument tool: a scoped call means the planner wanted a metric, not metadata.
        return {} if all(key == "metric_id" for key in args) else None
    allowed = _BI_ARG_KEYS.get(tool)
    if allowed is None:
        return None
    out: dict[str, Any] = {}
    filters: dict[str, list[str]] = {}

    def add_filter(dim_key: Any, raw_vals: Any) -> bool:
        parsed = _canonical_bi_filter(dim_key, raw_vals)
        if parsed is None:
            return False
        dim, values = parsed
        if dim in filters and set(filters[dim]) != set(values):
            return False
        filters.setdefault(dim, values)
        return True

    def set_arg(name: str, value: Any) -> bool:
        if name in out and out[name] != value:
            return False
        out[name] = value
        return True

    for key, value in args.items():
        name = key[: -len("_date")] if key.endswith("_date") and key[:-5] in allowed else key
        if name == "filters":
            if value is None:
                continue
            if not isinstance(value, dict):
                return None
            if not all(add_filter(fk, fv) for fk, fv in value.items()):
                return None
        elif name == "metric_id" and isinstance(value, str) and value.strip().lower() == "revenue":
            if not set_arg(name, "Revenue"):
                return None
        elif name == "dimension" and isinstance(value, str):
            if not set_arg(name, _VALID_BI_DIMENSIONS.get(value.strip().lower(), value)):
                return None
        elif name in allowed:
            if not set_arg(name, value):
                return None
        elif str(key).strip().lower() in _VALID_BI_DIMENSIONS:
            if not add_filter(key, value):
                return None
        else:
            return None
    if filters:
        out["filters"] = filters
    return out


def _is_valid_bi_args(tool: str, args: dict[str, Any]) -> bool:
    if tool == "describe_dataset":
        return True
    if args.get("metric_id") != "Revenue":
        return False
    filters = args.get("filters")
    if filters is not None:
        if not isinstance(filters, dict):
            return False
        for dim_key, dim_vals in filters.items():
            if dim_key not in _VALID_BI_VALUES or not isinstance(dim_vals, list) or not dim_vals:
                return False
            allowed = set(_VALID_BI_VALUES[dim_key].values())
            if not all(isinstance(v, str) and v in allowed for v in dim_vals):
                return False
    if tool == "aggregate_metric":
        return bool(
            isinstance(args.get("start"), str)
            and _ISO_DATE_RE.fullmatch(args["start"])
            and isinstance(args.get("end"), str)
            and _ISO_DATE_RE.fullmatch(args["end"])
        )
    if tool in ("compare_periods", "breakdown_change"):
        dates_ok = all(
            isinstance(args.get(k), str) and _ISO_DATE_RE.fullmatch(args[k])
            for k in ("previous_start", "previous_end", "current_start", "current_end")
        )
        if not dates_ok:
            return False
        if tool == "breakdown_change":
            return args.get("dimension") in _VALID_BI_VALUES
        return True
    return False


def _sanitize_llm_plan(
    draft: ExecutionPlan,
    *,
    cleaned: str,
    agents: Sequence[SpecialistAgentName],
    attached_receipt_ids: Sequence[str],
    premises: ExtractedPremises,
    fallback: ExecutionPlan,
) -> ExecutionPlan:
    allowed_agents = set(agents)
    attached_valid = set(_valid_attached_receipt_ids(attached_receipt_ids))
    sanitized_tasks: list[SubTask] = []
    rejected_agents: set[str] = set()
    legal_count = 0

    for task in draft.subtasks:
        if task.agent not in allowed_agents:
            continue
        if task.agent == "receipt":
            if task.tool != "receipt_get":
                continue
            rid = task.args.get("receipt_id")
            if not isinstance(rid, str) or rid not in attached_valid:
                continue
            sanitized_tasks.append(
                SubTask(
                    subtask_id=task.subtask_id,
                    agent="receipt",
                    tool="receipt_get",
                    args={"receipt_id": rid},
                )
            )
        elif task.agent == "legal":
            if task.tool != "legal_lookup" or legal_count >= 3:
                continue
            raw_q = task.args.get("query")
            q_text = raw_q.strip() if isinstance(raw_q, str) else ""
            if not (MIN_QUERY_LENGTH <= len(q_text) <= MAX_QUERY_LENGTH) or is_personal_case_query(
                q_text
            ):
                q_text = _rewrite_generic_legal_query(q_text or cleaned)
            raw_top_k = task.args.get("top_k", 3)
            top_k = (
                max(MIN_TOP_K, min(MAX_TOP_K, raw_top_k))
                if isinstance(raw_top_k, int) and not isinstance(raw_top_k, bool)
                else 3
            )
            legal_count += 1
            sanitized_tasks.append(
                SubTask(
                    subtask_id=task.subtask_id,
                    agent="legal",
                    tool="legal_lookup",
                    args={"query": q_text, "top_k": top_k},
                )
            )
        elif task.agent == "bi":
            canonical = (
                _canonicalize_bi_args(task.tool, task.args)
                if task.tool in _BI_ALLOWED_TOOLS
                else None
            )
            if canonical is None or not _is_valid_bi_args(task.tool, canonical):
                rejected_agents.add("bi")
                continue
            sanitized_tasks.append(
                SubTask(
                    subtask_id=task.subtask_id,
                    agent="bi",
                    tool=task.tool,
                    args=canonical,
                )
            )

    # Ensure every authorized agent has coverage; an agent whose LLM subtask was rejected
    # also gets the deterministic subtasks it does not already have.
    present_agents = {t.agent for t in sanitized_tasks}
    seen_ids = {t.subtask_id for t in sanitized_tasks}
    for fb_task in fallback.subtasks:
        if fb_task.agent in present_agents and fb_task.agent not in rejected_agents:
            continue
        if any(t.tool == fb_task.tool and t.args == fb_task.args for t in sanitized_tasks):
            continue
        subtask_id = fb_task.subtask_id
        suffix = 1
        while subtask_id in seen_ids:
            subtask_id = f"{fb_task.subtask_id}_{suffix}"
            suffix += 1
        seen_ids.add(subtask_id)
        sanitized_tasks.append(fb_task.model_copy(update={"subtask_id": subtask_id}))

    valid_rule_ids = {
        "ewallet_monthly_limit",
        "dpl_cross_border_penalty_cap",
        "receipt_to_segment_revenue_ratio",
    }
    rule_id = draft.rule_id if draft.rule_id in valid_rule_ids else fallback.rule_id
    return ExecutionPlan(
        intent=draft.intent or fallback.intent,
        subtasks=sanitized_tasks,
        rule_id=rule_id,
    )


def _is_replay_miss_error(exc: Exception) -> bool:
    if isinstance(exc, (KeyError, LookupError, FileNotFoundError)):
        return True
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return any(
        token in name or token in message
        for token in ("replay", "cache_miss", "cache miss", "no snapshot", "snapshot")
    )


class Decomposer:
    """Decomposes sanitized queries into validated ExecutionPlan DAGs and ExtractedPremises."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    async def decompose(
        self,
        query: str,
        agents: Sequence[SpecialistAgentName],
        *,
        attached_receipt_ids: Sequence[str] = (),
        llm_client: LLMClient | None = None,
    ) -> DecompositionResult:
        """Build an ExecutionPlan DAG and ExtractedPremises from the sanitized query."""
        cleaned = sanitize_untrusted_query(query)
        premises = extract_premises(query)
        deterministic_plan = _build_deterministic_plan(
            cleaned,
            agents,
            attached_receipt_ids,
            premises,
        )

        active_client = llm_client if llm_client is not None else self.llm_client
        if active_client is None or not agents:
            return DecompositionResult(plan=deterministic_plan, premises=premises, usage=None)

        valid_attached = _valid_attached_receipt_ids(attached_receipt_ids)
        attached_label = ", ".join(valid_attached) if valid_attached else "none"
        messages = [
            LLMMessage(role="system", content=_DECOMPOSER_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    f"Sanitized query: {cleaned}\n"
                    f"Authorized agents: {', '.join(agents)}\n"
                    f"Attached receipt IDs: {attached_label}"
                ),
            ),
        ]
        try:
            response = await active_client.complete(
                messages,
                tools=None,
                schema=ExecutionPlan,
            )
        except Exception as exc:
            if _is_replay_miss_error(exc):
                return DecompositionResult(plan=deterministic_plan, premises=premises, usage=None)
            raise

        draft = _parse_plan_draft(response)
        if draft is None:
            return DecompositionResult(
                plan=deterministic_plan,
                premises=premises,
                usage=response.usage,
            )

        sanitized_plan = _sanitize_llm_plan(
            draft,
            cleaned=cleaned,
            agents=agents,
            attached_receipt_ids=attached_receipt_ids,
            premises=premises,
            fallback=deterministic_plan,
        )
        return DecompositionResult(
            plan=sanitized_plan,
            premises=premises,
            usage=response.usage,
        )


__all__ = [
    "BIDimension",
    "Decomposer",
    "DecompositionResult",
    "ExtractedPremises",
    "PaymentMethod",
    "extract_premises",
]
