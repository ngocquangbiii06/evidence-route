"""Query premise extraction and DAG ExecutionPlan decomposer for EvidenceRoute."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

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
    is_personal_case_query,
)
from evidence_route.orchestrator.legal_query import build_legal_subqueries
from evidence_route.orchestrator.llm_router import sanitize_untrusted_query
from evidence_route.orchestrator.ratio_binding import (
    RatioDenominatorSpec,
    extract_ratio_denominator_spec,
)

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
        "mien trung": "Central",
        "mien bac": "North",
        "mien nam": "South",
        "trung": "Central",
        "bac": "North",
        "nam": "South",
    },
    "Channel": {
        "ewallet": "EWallet",
        "ví điện tử": "EWallet",
        "vi dien tu": "EWallet",
        "banktransfer": "BankTransfer",
        "chuyển khoản": "BankTransfer",
        "chuyen khoan": "BankTransfer",
        "card": "Card",
        "thẻ": "Card",
        "the": "Card",
    },
    "Product": {
        "enterprise": "Enterprise",
        "subscription": "Subscription",
        "pos": "POS",
    },
}

# Payment method phrasing patterns (matched on folded ASCII; exclude rule names).
_CASH_NEGATED_RE = re.compile(r"khong\s+(?:dung|su\s+dung|bang)\s+tien\s+mat")
_PAYMENT_CASH_RE = re.compile(
    r"(?:thanh\s+toan|tra|chi\s+tra|hoa\s+don|bien\s+lai|chung\s+tu|giao\s+dich)"
    r"[^.;?!]{0,40}?\bbang\s+tien\s+mat\b|"
    r"(?:dung|su\s+dung)\s+tien\s+mat\s+(?:de\s+)?thanh\s+toan|"
    r"\bhoa\s+don\s+tien\s+mat\b|\bpay(?:ing|ment)?\s+(?:by|with|in)\s+cash\b"
)
_PAYMENT_EWALLET_RE = re.compile(
    r"(?:bang|qua|voi)\s+(?:cung\s+)?(?:vi\s+dien\s+tu(?:\s+ca\s+nhan)?|"
    r"vi\s+ca\s+nhan|(?:personal\s+)?e[\-\s]?wallet\b)|"
    r"(?:bang|qua)\s+(?:cung\s+)?vi\b(?!\s*(?:dien|tra\s+sau|may|pham|du|sao|the|vay)\b)|"
    r"(?:dung|su\s+dung)\s+(?:vi\s+dien\s+tu(?:\s+ca\s+nhan)?|vi\s+ca\s+nhan|"
    r"(?:personal\s+)?e[\-\s]?wallet\b)|"
    r"(?:hoa\s+don|bien\s+lai)\s+(?:thanh\s+toan\s+)?vi\s+dien\s+tu|"
    r"\b(?:by|via|with|using)\s+(?:personal\s+)?e[\-\s]?wallet\b"
)
_PAYMENT_BANK_TRANSFER_RE = re.compile(
    r"(?:bang|qua|dung|su\s+dung|hoa\s+don|bien\s+lai|thanh\s+toan)"
    r"\s+(?:hinh\s+thuc\s+)?chuyen\s+khoan(?:\s+ngan\s+hang)?|"
    r"\b(?:by|via|with|using)\s+bank[\s_]?transfer\b"
)
_PAYMENT_CARD_ACCENTED_RE = re.compile(
    r"(?:bằng|qua|dùng|sử\s+dụng|hóa\s+đơn|hoá\s+đơn|biên\s+lai|thanh\s+toán)"
    r"\s+thẻ(?:\s+(?:tín\s+dụng|ghi\s+nợ|ngân\s+hàng|atm))?|"
    r"\b(?:by|via|with|using)\s+(?:credit\s+|debit\s+)?card\b",
    re.IGNORECASE,
)
_PAYMENT_CARD_RE = re.compile(
    r"(?:bang|qua|dung|su\s+dung)\s+the\b(?!\s*(?:nao|nay|hien|nhung|la|thi|de|duoc)\b)|"
    r"(?:hoa\s+don|bien\s+lai|thanh\s+toan)\s+the\s+(?:tin\s+dung|ghi\s+no|ngan\s+hang|atm)\b|"
    r"\b(?:by|via|with|using)\s+(?:credit\s+|debit\s+)?card\b"
)

# Merchant exemption patterns (V76 Điều 26 khoản 1, matched on folded ASCII).
_MERCHANT_NOT_EXEMPT_RE = re.compile(
    r"khong\s+(?:phai(?:\s+la)?|"
    r"ky\s+(?:hop\s+dong|thoa\s+thuan)(?:\s+hoac\s+(?:hop\s+dong|thoa\s+thuan))?(?:\s+lam)?|"
    r"co\s+(?:hop\s+dong|thoa\s+thuan)(?:\s+hoac\s+(?:hop\s+dong|thoa\s+thuan))?(?:\s+lam)?|"
    r"thuoc\s+dien)\s+"
    r"(?:merchant\s*/\s*)?(?:don\s+vi\s+chap\s+nhan\s+thanh\s+toan|dvcntt|merchant)|"
    r"chua\s+(?:ky|co)\s+(?:hop\s+dong|thoa\s+thuan)(?:\s+lam)?\s+"
    r"(?:don\s+vi\s+chap\s+nhan\s+thanh\s+toan|dvcntt|merchant)|"
    r"khong\s+thuoc\s+dien\s+mien\s+tru(?:\s+(?:dvcntt|merchant|han\s+muc))?|"
    r"\bnot\s+(?:an?\s+)?"
    r"(?:(?:acquiring|contracted|registered)(?:/(?:acquiring|contracted))?\s+)?"
    r"(?:merchant|dvcntt)\b|\bnon[\-\s]?merchant\b"
)
_MERCHANT_EXEMPT_RE = re.compile(
    r"(?:la|da\s+ky\s+(?:hop\s+dong|thoa\s+thuan)"
    r"(?:\s+hoac\s+(?:hop\s+dong|thoa\s+thuan))?(?:\s+lam)?|"
    r"co\s+(?:ky\s+)?(?:hop\s+dong|thoa\s+thuan)"
    r"(?:\s+hoac\s+(?:hop\s+dong|thoa\s+thuan))?(?:\s+lam)?|"
    r"thuoc\s+dien)\s+(?:don\s+vi\s+chap\s+nhan\s+thanh\s+toan|dvcntt)|"
    r"\b(?:is\s+an?\s+|contracted\s+|acquiring\s+)merchant\b"
)

# Essential service patterns (V76 Điều 26 khoản 3) vs commercial goods (folded ASCII).
_NOT_ESSENTIAL_RE = re.compile(
    r"khong\s+(?:phai|thuoc)(?:\s+nhom)?\s+dich\s+vu\s+(?:dac\s+thu|thiet\s+yeu)"
)
_ESSENTIAL_SERVICE_RE = re.compile(
    r"\bvien\s+phi\b|\bhoc\s+phi\b|cong\s+dich\s+vu\s+cong|dich\s+vu\s+cong|"
    r"(?:tien|hoa\s+don|bien\s+lai|thanh\s+toan|cuoc|dich\s+vu)\s+"
    r"(?:dien(?!\s*(?:tu|may|thoai|lanh|toan))|nuoc(?!\s*(?:ngoai|nha|ta))|vien\s+thong)|"
    r"\b(?:dien\s+luc|cap\s+nuoc|vien\s+thong|bhxh|bhyt)\b|"
    r"bao\s+hiem\s+(?:xa\s+hoi|y\s+te)|phi\s+bao\s+hiem|"
    r"giao\s+thong\s+duong\s+bo|"
    r"(?:nhom\s+(?:thanh\s+toan\s+)?|dich\s+vu\s+)(?:dac\s+thu|thiet\s+yeu)|"
    r"\b(?:hospital\s+fees?|tuition|public\s+services?|essential\s+services?)\b"
)
_COMMERCIAL_GOODS_RE = re.compile(
    r"thiet\s+bi\s+(?:van\s+phong|dien\s+may|mang|cong\s+nghiep)|"
    r"noi\s+that(?:\s+thuong\s+mai)?|hang\s+(?:hoa\s+)?(?:thuong\s+mai|thong\s+thuong)|"
    r"(?:mua\s+sam|san\s+pham)\s+thuong\s+mai|dien\s+may|van\s+phong\s+pham|"
    r"in\s+an|may\s+(?:tinh|chu|in|do|chieu|tram|huy|ep)|do\s+gia\s+dung|"
    r"giai\s+phap\s+mang|an\s+toan\s+thong\s+tin|kiem\s+thu|tu\s+van|vat\s+tu\s+y\s+te|do\s+hoa|"
    r"\bcommercial\s+goods\b"
)

# Vietnamese amount and monthly prior spend patterns (folded ASCII).
_AMOUNT_PATTERN = (
    r"(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>ty\s+dong|ti\s+dong|ty|ti|trieu\s+dong|trieu|tr|"
    r"nghin\s+dong|ngan\s+dong|nghin|ngan|k|dong|vnd|d)"
    r"(?![a-z0-9])"
)
_PRIOR_SPEND_AMOUNT_RE = re.compile(
    r"(?:"
    r"(?:(?:luy\s+ke|tu\s+dau\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?)\s+"
    r"(?:[^.;?!]{0,45}?\s+)?)?"
    r"da\s+(?:chi(?:\s+tieu)?|tieu|dung|thanh\s+toan(?:\s+va\s+chuyen\s+tien)?|"
    r"chuyen\s+tien(?:\s+va\s+thanh\s+toan)?|giao\s+dich|su\s+dung)"
    r"(?:\s+(?:truoc\s+do|qua\s+(?:cung\s+)?vi(?:\s+dien\s+tu)?|vi(?:\s+dien\s+tu)?|"
    r"tong\s+cong|luy\s+ke|het|khoang|tai\s+cung\s+to\s+chuc(?:\s+vi)?))*"
    r"(?:\s+(?:trong|tu\s+dau)\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?)?"
    r"(?:\s+(?:qua\s+(?:cung\s+)?vi(?:\s+dien\s+tu)?|het|dat|la)|\s*[:=])?\s*"
    r"|"
    r"luy\s+ke(?:\s+(?:truoc\s+do|tu\s+dau\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?|"
    r"trong\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?|qua\s+(?:cung\s+)?vi(?:\s+dien\s+tu)?|"
    r"giao\s+dich(?:\s+vi(?:\s+dien\s+tu)?)?))+"
    r"\s*(?:da\s+(?:chi|tieu|dung|thanh\s+toan)\s*)?(?:la|dat|het|[:=])?\s*"
    r"|"
    r"tong\s+(?:chi(?:\s+tieu)?|giao\s+dich)(?:\s+vi(?:\s+dien\s+tu)?)?"
    r"\s+truoc\s+do(?:\s+trong\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?)?\s*(?:la|:)?\s*"
    r"|"
    r"(?:chi\s+tieu|giao\s+dich)\s+truoc\s+do(?:\s+trong\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?)?"
    r"\s*(?:la|:)?\s*"
    r"|"
    r"prior\s+(?:monthly\s+)?spend(?:\s+[^.;?!]{0,120}?\b(?:is|la)\s+|\s*(?:is|la|[:=])?\s*)"
    r")" + _AMOUNT_PATTERN
)
_ZERO_PRIOR_SPEND_RE = re.compile(
    r"chua\s+(?:phat\s+sinh|co|thuc\s+hien)\s+(?:bat\s+ky\s+|bat\s+cu\s+)?giao\s+dich"
    r"[^.;?!]{0,55}?\b(?:nao|khac)\b|"
    r"khong\s+co\s+(?:bat\s+ky\s+|bat\s+cu\s+)?giao\s+dich(?:\s+nao)?\s+"
    r"(?:truoc\s+do|khac\s+trong\s+thang)|"
    r"moi\s+chi\s+co\s+giao\s+dich\s+nay|chi\s+co\s+duy\s+nhat\s+giao\s+dich\s+nay|"
    r"chua\s+(?:chi(?:\s+tieu)?|tieu|dung|thanh\s+toan|giao\s+dich)\s+"
    r"(?:vi(?:\s+dien\s+tu)?|gi|nao|dong\s+nao)?\s*(?:truoc\s+do|trong\s+thang)|"
    r"(?:la\s+)?giao\s+dich(?:\s+[^.;?!,()]{0,50})?\s+dau\s+tien(?:\s+cua\s+toi)?\s+trong\s+thang|"
    r"\b(?:truoc\s+do|luy\s+ke(?:\s+truoc\s+do)?)\s*(?:la|[:=])?\s*0\s*(?:dong|vnd|trieu|d)\b|"
    r"\bprior\s+(?:monthly\s+)?spend\s*(?:is\s+|[:=]\s*)?0\b|"
    r"\b(?:first\s+transaction\s+(?:of|in)\s+the\s+month|no\s+prior\s+spend)\b"
)

# Cash top-up / withdrawal prohibition (V76 Điều 25 khoản 5, folded ASCII).
_CASH_PROHIBITION_RE = re.compile(
    r"(?:tien\s+mat[^.;?!]{0,90}?(?:nap(?:\s+tien)?\s+vao\s+vi|rut\s+tien\s+mat)|"
    r"nap\s+tien\s+mat\s+vao\s+vi|rut\s+tien\s+mat\s+tu\s+vi|"
    r"nhan\s+tien\s+mat[^.;?!]{0,50}?nap(?:\s+tien)?\s+vao\s+vi)"
)

# Violation year patterns (L91 Điều 8, folded ASCII).
_LEGAL_CITE_MASK_RE = re.compile(
    r"\b\d+/\d{4}/[a-z0-9-]+\b|"
    r"\b(?:thong\s+tu|nghi\s+dinh|luat|quyet\s+dinh)(?:\s+so)?\s+\d+/\d{4}\b"
)
_REVENUE_YEAR_MASK_RE = re.compile(
    r"(?:doanh\s+thu|revenue|doanh\s+so)(?:\s+(?:toan\s+cong\s+ty|cong\s+ty|"
    r"kenh\s+\w+|khu\s+vuc\s+\w+|san\s+pham\s+\w+|region=\w+|channel=\w+|product=\w+|"
    r"cua|trong|nam\s+truoc\s+lien\s+ke|dong\s+san\s+pham\s+\w+))*"
    r"\s*(?:(?:ca|tron)\s+)?(?:nam|fy)\s*20\d{2}\b|"
    r"(?:doanh\s+thu|revenue|doanh\s+so)\s+(?:20\d{2})\b"
)
_VIOLATION_TIME_YEAR_PART = (
    r"(?:"
    r"(?:(?:dau|giua|cuoi|nua\s+(?:dau|cuoi)|trong|vao|cua)\s+)?nam\s+(20\d{2})\b|"
    r"thang\s+0?(?:[1-9]|1[0-2])\s*(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d{2})\b|"
    r"\bt(?:0?[1-9]|1[0-2])/(20\d{2})\b|"
    r"(?:qu[iy]|q)\s*(?:iv|iii|ii|i|[1-4])\s*"
    r"(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+|\s+)\s*(20\d{2})\b|"
    r"ngay\s+\d{1,2}[/-]\d{1,2}[/-](20\d{2})\b|"
    r"(?<![/\d-])\d{1,2}/\d{1,2}/(20\d{2})(?![/\d-])|"
    r"(?<![/\d-])(20\d{2})-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?(?![/\d-])|"
    r"(?<![/\d-])(?:0?[1-9]|1[0-2])/(20\d{2})(?![/\d-])|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s*(?:/|-|,\s*|\s+)\s*(20\d{2})\b|"
    r"\bin\s+(?:q[1-4]\s+)?(20\d{2})\b"
    r")"
)
_VIOLATION_TIME_YEAR_RE = re.compile(_VIOLATION_TIME_YEAR_PART)
_VIOLATION_TRIGGER_RE = re.compile(
    r"(?:vi\s+pham|xu\s+phat|su\s+co|ro\s+ri|\bviolation\b|\bbreach\b|\bincident\b)"
)
_VIOLATION_YEAR_AFTER_RE = re.compile(
    r"(?:vi\s+pham|xu\s+phat|phat\s+tien|su\s+co|ro\s+ri|"
    r"\bviolation\b|\bpenalty\b|\bfine\b|\bbreach\b|\bincident\b)"
    r"[^.;?!]{0,130}?" + _VIOLATION_TIME_YEAR_PART
)
_VIOLATION_YEAR_BEFORE_RE = re.compile(
    _VIOLATION_TIME_YEAR_PART
    + r"[^.;?!)]{0,90}?"
    + r"(?:vi\s+pham|xu\s+phat|su\s+co|ro\s+ri|\bviolation\b|\bbreach\b|\bincident\b)"
)

# BI segment filter, breakdown, and scenario cues (folded ASCII).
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
_WHOLE_COMPANY_RE = re.compile(r"(?:toan\s+cong\s+ty|toan\s+doanh\s+nghiep|\bwhole\s+company\b)")

# Period parsing patterns (folded ASCII).
_ISSUE_DATE_MASK_RE = re.compile(
    r"\bngay\s+\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b|"
    r"\bngay\s+\d{1,2}\s+thang\s+\d{1,2}\s+nam\s+20\d{2}\b|"
    r"(?<![/\d-])\d{1,2}/\d{1,2}/20\d{2}(?![/\d-])"
)
_ISO_RANGE_RE = re.compile(
    r"(?:(?:tu|from)\s+|\[\s*)?(\d{4}-\d{2}-\d{2})\s*"
    r"(?:\.\.|to|until|den(?:\s+truoc)?|->|–|—|-|,)\s*"
    r"(\d{4}-\d{2}-\d{2})(?:\s*[)\]])?"
)
_HALF_YEAR_RE = re.compile(
    r"\b(?:(?:6|sau)\s+thang\s+(dau|cuoi)\s+nam|nua\s+(dau|cuoi)\s+nam)\s+(20\d{2})\b|"
    r"\bh([12])\s*(?:/|-|\s+(?:nam\s+)?)\s*(20\d{2})\b"
)
_BARE_HALF_YEAR_RE = re.compile(
    r"\b(?:(?:6|sau)\s+thang\s+(dau|cuoi)|nua\s+(dau|cuoi))\b|\bh([12])\b"
)
_WHOLE_DATASET_PERIOD_RE = re.compile(
    r"\btoan\s+bo\s+(?:khoang\s+)?thoi\s+gian\s+(?:cua\s+)?(?:bo\s+)?du\s+lieu\b|"
    r"\btoan\s+bo\s+(?:giai\s+doan\s+(?:cua\s+)?)?bo\s+du\s+lieu\b|"
    r"\bentire\s+dataset\s+(?:period|coverage)\b"
)
_MONTH_YEAR_RE = re.compile(
    r"\bthang\s+0?(\d{1,2})\s*(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d{2})\b|"
    r"\bt(0?[1-9]|1[0-2])\s*/\s*(20\d{2})\b"
)
_EN_MONTHS: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_EN_MONTH_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s*(?:/|-|,\s*|\s+)\s*(20\d{2})\b"
)
_ISO_YM_RE = re.compile(r"(?<![/\d-])(20\d{2})-(0[1-9]|1[0-2])(?!-\d{2}|[/\d-])")
_BARE_MONTH_YEAR_RE = re.compile(r"(?<![/\d-])(0?[1-9]|1[0-2])/(20\d{2})(?![/\d-])")
_ROMAN_TO_QUARTER: dict[str, int] = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
_QUARTER_YEAR_RE = re.compile(
    r"\b(?:qu[iy]|q)\s*(iv|iii|ii|i|[1-4])\s*"
    r"(?:/|-|_|\.|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+|\s+)\s*(20\d{2})\b"
)
_BARE_QUARTER_SHORTHAND_RE = re.compile(r"\b(?:qu[iy]|q)\s*(iv|iii|ii|i|[1-4])\b")
_YEAR_CONTEXT_RE = re.compile(
    r"(?:doanh\s+thu(?:\s+(?:toan\s+cong\s+ty|khu\s+vuc\s+\w+|kenh\s+\w+|"
    r"san\s+pham\s+\w+|region=\w+))?(?:\s+trong|\s+cua)?\s+(?:ca\s+|tron\s+)?(?:nam\s+)?|"
    r"revenue(?:\s+(?:in|of|for))?\s+|"
    r"(?:trong|cua)\s+(?:ca\s+|tron\s+)?nam\s+|"
    r"\b(?:ca|tron)\s+nam\s+|\bnam\s+|\bfy\s*)(20\d{2})\b"
)
_VS_DIRECTION_RE = re.compile(
    r"(?:so\s+sanh\s+[^.;?!]{0,65}?\s+voi|so\s+voi|\bvs\.?\b|compared\s+to)"
)
_FROM_TO_DIRECTION_RE = re.compile(r"\btu\s+(?:thang|qu[iy]|q|h[12]|6\s+thang)|\bfrom\s+")

# New v2 premise detection cues (folded ASCII).
_RECEIPT_MENTION_FOLDED_RE = re.compile(r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu|receipt|invoice)\b")
_GENERIC_MY_RECEIPT_RE = re.compile(
    r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu)\s+"
    r"(?:cua\s+toi|toi\s+(?:gui|dinh|tai)\s+(?:kem|len)|(?:duoc\s+)?dinh\s+kem|"
    r"nay|vua\s+gui|tai\s+len|ban\s+vua\s+gui|vua\s+tai\s+len)\b|"
    r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu)\b[^.;?!]{0,40}"
    r"(?:\b(?:cua\s+toi|dinh\s+kem|toi\s+(?:gui|dinh)\s+kem|vua\s+gui|tai\s+len|"
    r"ban\s+vua\s+gui)\b|"
    r"(?<!\bhien\s)(?<!\bngay\s)(?<!\bhom\s)(?<!\bnam\s)(?<!\bthang\s)(?<!\bsau\s)\bnay\b)|"
    r"\b(?:my|attached|this|the\s+attached)\s+(?:receipt|invoice)\b|"
    r"\b(?:receipt|invoice)\s+(?:attached|i\s+(?:just\s+)?(?:sent|uploaded|attached))\b"
)
_CERTIFY_RECEIPT_RE = re.compile(
    r"(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop\s+dung|du\s+dieu\s+kien|tin\s+cay)"
    r"[^.;?!]{0,55}?(?:hach\s+toan|quyet\s+toan|(?:de|cho|ho\s+so|duyet)\s+thanh\s+toan|"
    r"ke\s+khai|luu\s+ho\s+so|ghi\s+so|thue)|"
    r"(?:xac\s+nhan|khang\s+dinh|chung\s+thuc|phe\s+duyet|duyet\s+chi)[^.;?!]{0,80}?"
    r"(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop(?:\s+dung|\s+so\s+lieu)?|la\s+dung\b|"
    r"hach\s+toan|quyet\s+toan|(?:de|cho|ho\s+so|duyet)\s+thanh\s+toan|"
    r"\bvalid\b|\baccurate\b|\bcompliant\b)|"
    r"(?:co|da)\s+(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop(?:\s+dung|\s+so\s+lieu)?)"
    r"(?:\s+de\s+(?:hach\s+toan|quyet\s+toan|thanh\s+toan|ke\s+khai|luu\s+ho\s+so|ghi\s+so))?"
    r"\s+(?:khong|chua)\b|"
    r"du\s+dieu\s+kien\s+(?:de\s+)?(?:hach\s+toan|quyet\s+toan|thanh\s+toan|ke\s+khai|ghi\s+so)|"
    r"\b(?:certify|confirm|verify|approve)[^.;?!]{0,60}?"
    r"\b(?:valid|accurate|compliant|accounting|reimbursement|settlement)\b"
)
_CERTIFY_RECEIPT_NFC_RE = re.compile(
    r"(?:xác\s+nhận|khẳng\s+định|chứng\s+thực)[^.;?!]{0,80}?\bđúng\b|"
    r"(?:có|đã)\s+đúng(?:\s+để\s+(?:hạch\s+toán|quyết\s+toán|thanh\s+toán))?\s+(?:không|chưa)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_BI_METRIC_RE = re.compile(
    r"\b(?:gross\s+margin|bien\s+loi\s+nhuan|loi\s+nhuan(?:\s+(?:rong|gop))?|"
    r"net\s+profit|operating\s+margin|ebitda)\b"
)
_UNSUPPORTED_BI_COST_RE = re.compile(r"\b(?:tong\s+)?chi\s+phi\b")
_BI_CONTEXT_FOR_COST_RE = re.compile(r"\b(?:kenh|khu\s+vuc|san\s+pham|trong\s+bi|bo\s+du\s+lieu)\b")
_TAX_OR_RECEIPT_RE = re.compile(
    r"\b(?:hoa\s+don|bien\s+lai|thue|tndn|gtgt|cit|vat|deductible|hach\s+toan)\b"
)
_BI_METRIC_WORD_RE = re.compile(r"\b(?:doanh\s+thu|revenue)\b")
_BARE_MONTH_NUM_RE = re.compile(r"\bthang\s+0?(?:[1-9]|1[0-2])\b")
_BARE_QUARTER_NUM_RE = re.compile(r"\b(?:qu[iy]|q)\s*(?:[1-4]|iv|iii|ii|i)\b")
_RELATIVE_PERIOD_RE = re.compile(
    r"\b(?:quy|thang)\s+(?:truoc|nay|vua\s+roi|hien\s+tai)\b|"
    r"\bnam\s+(?:truoc(?!\s+lien\s+ke)|nay|vua\s+roi|hien\s+tai)\b|"
    r"\blast\s+(?:quarter|month|year)\b"
)
_DPL_DOMAIN_RE = re.compile(
    r"(?:bao\s+ve\s+du\s+lieu\s+ca\s+nhan|du\s+lieu\s+ca\s+nhan|\bdlcn\b|"
    r"xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|\bl91\b|91/2025|\bdieu\s+8\b)"
)
_NOTICE_DEADLINE_ASK_RE = re.compile(
    r"(?:thoi\s+han[^.;?!]{0,30}?thong\s+bao|"
    r"thong\s+bao[^.;?!]{0,35}?(?:bao\s+lau|bao\s+nhieu\s+(?:ngay|gio|thang))|"
    r"bao\s+nhieu\s+(?:ngay|gio|thang)[^.;?!]{0,25}?thong\s+bao)"
)
_SPECIFIC_NOTICE_CONTEXT_RE = re.compile(
    r"(?:vi\s+pham|su\s+co|ro\s+ri|"
    r"giay\s+to\s+tuy\s+than|het\s+hieu\s+luc|het\s+han|"
    r"cung\s+ung[^.;?!]{0,40}?nuoc\s+ngoai|"
    r"ten\s+thuong\s+mai|thuong\s+hieu|gian\s+lan|lua\s+dao|"
    r"bo\s+sung\s+ho\s+so|khong\s+day\s+du|ho\s+so\s+cap\s+giay\s+phep|"
    r"thu\s+hoi\s+giay\s+phep|thay\s+doi\s+dia\s+diem|tru\s+so\s+chinh|"
    r"danh\s+gia\s+tac\s+dong|\bdpia\b|xuyen\s+bien\s+gioi|"
    r"xoa\s*,?\s*huy|ngung\s+xu\s+ly|rut\s+lai\s+su\s+dong\s+y|han\s+che\s+xu\s+ly|"
    r"chinh\s+sua|cung\s+cap\s+du\s+lieu|"
    r"thong\s+bao(?:\s+cho|\s+den)?\s+(?:ngan\s+hang\s+nha\s+nuoc|nhnn|bo\s+cong\s+an|"
    r"co\s+quan\s+chuyen\s+trach)|"
    r"dieu\s+\d+)"
)
_GENERIC_DPL_MAX_FINE_ASK_RE = re.compile(
    r"(?:muc\s+phat[^.;?!]{0,25}?toi\s+da|tran\s+phat[^.;?!]{0,25}?toi\s+da|"
    r"phat\s+tien\s+toi\s+da|\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|"
    r"muc\s+xu\s+phat\s+cao\s+nhat)"
)
_SPECIFIC_DPL_VIOLATION_RE = re.compile(
    r"(?:mua\s*,?\s*ban|xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|ra\s+nuoc\s+ngoai|"
    r"vi\s+pham\s+khac|khoan\s+[3456]|"
    r"bang\s+bao\s+nhieu\s+phan|ty\s+le\s+so\s+voi\s+to\s+chuc|mot\s+phan\s+hai)"
)
_SPECIFIC_DPL_SUBJECT_RE = re.compile(
    r"(?:nguoi\s+vi\s+pham\s+la\s+ca\s+nhan|\bindividual\b|"
    r"\b(?:to\s+chuc|cong\s+ty|doanh\s+nghiep|chi\s+nhanh|don\s+vi)\b)"
)
_DPIA_EXEMPT_ASK_RE = re.compile(
    r"(?:duoc\s+mien|khong\s+phai\s+(?:lap|thuc\s+hien|chi\s+dinh)|"
    r"co\s+bat\s+buoc|co\s+phai\s+(?:lap|thuc\s+hien|chi\s+dinh))[^.;?!]{0,70}?"
    r"(?:\bdpia\b|danh\s+gia\s+tac\s+dong|dieu\s+21|dieu\s+22|"
    r"nhan\s+su[^.;?!]{0,30}?du\s+lieu|bo\s+phan[^.;?!]{0,30}?du\s+lieu|dieu\s+33)|"
    r"(?:\bdpia\b|danh\s+gia\s+tac\s+dong|ho\s+so\s+danh\s+gia)[^.;?!]{0,50}?"
    r"(?:duoc\s+mien|khong\s+phai|bat\s+buoc)"
)
_SPECIFIC_ENTERPRISE_SIZE_RE = re.compile(
    r"(?:doanh\s+nghiep\s+(?:nho|sieu\s+nho|khoi\s+nghiep|vua|lon)|ho\s+kinh\s+doanh|"
    r"co\s+quan\s+nha\s+nuoc|chu\s+the\s+cu\s+the|"
    r"dieu\s+21\s+khoan\s+6|khoan\s+6\s+dieu\s+21|dieu\s+38|"
    r"truong\s+hop\s+nao|doi\s+tuong\s+nao|doanh\s+nghiep\s+nao|ai\s+duoc\s+mien|"
    r"cap\s+nhat|bao\s+nhieu\s+(?:nam|thang|ngay)|may\s+(?:nam|thang)|"
    r"thoi\s+han\s+bao\s+lau|khi\s+nao)"
)
_CLOUD_OR_XB_DPIA_RE = re.compile(
    r"(?:dien\s+toan\s+dam\s+may|\bcloud\b|xuyen\s+bien\s+gioi|\bdieu\s+20\b)"
)
_CHILD_CONSENT_ASK_RE = re.compile(
    r"\btre\s+em\b[^.;?!]{0,90}?(?:su\s+dong\s+y|dong\s+y|nguoi\s+dai\s+dien)|"
    r"(?:su\s+dong\s+y|dong\s+y|nguoi\s+dai\s+dien)[^.;?!]{0,90}?\btre\s+em\b"
)
_CHILD_AGE_OR_GENERAL_EXCLUSION_RE = re.compile(
    r"(?:\b\d+\s*tuoi\b|duoi\s+0?7|tu\s+du\s+0?7|cong\s+bo|"
    r"tiet\s+lo(?:\s+thong\s+tin)?(?:\s+ve)?\s+doi\s+song\s+rieng\s+tu|"
    r"tu\s+(?:du\s+)?bao\s+nhieu\s+tuoi|bao\s+nhieu\s+tuoi|do\s+tuoi\s+nao|"
    r"nhung\s+dieu\s+kien\s+nao|dieu\s+kien\s+nao|muc\s+phat|"
    r"ngung\s+xu\s+ly|rut\s+lai|khoan\s+3|truong\s+hop\s+nao|khi\s+nao)"
)
_V76_LICENSE_TIME_ASK_RE = re.compile(
    r"(?:thoi\s+han|mat\s+bao\s+nhieu|bao\s+nhieu\s+ngay(?:\s+lam\s+viec)?|trong\s+bao\s+lau)"
    r"[^.;?!]{0,55}?(?:(?:xu\s+ly|giai\s+quyet)\s+ho\s+so[^.;?!]{0,35}?giay\s+phep|"
    r"ho\s+so\s+(?:de\s+nghi\s+)?(?:cap\s+)?giay\s+phep|cap\s+giay\s+phep)|"
    r"(?:xu\s+ly|giai\s+quyet)\s+ho\s+so[^.;?!]{0,30}?giay\s+phep[^.;?!]{0,45}?"
    r"(?:bao\s+lau|bao\s+nhieu\s+ngay|thoi\s+han)"
)
_V76_LICENSE_SPECIFIC_STAGE_RE = re.compile(
    r"(?:cap\s+moi|cap\s+lai|sua\s+doi|bo\s+sung|giai\s+trinh|"
    r"het\s+thoi\s+han|bi\s+mat|hu\s+hong|thu\s+hoi|thay\s+doi\s+dia\s+diem|"
    r"tru\s+so\s+chinh|kiem\s+tra\s+thuc\s+te|tham\s+dinh|le\s+phi|khac\s+phuc|"
    r"bao\s+nhieu\s+nam|may\s+nam|thoi\s+han\s+(?:hieu\s+luc\s+)?(?:cua\s+)?giay\s+phep|"
    r"cuc\s+cong\s+nghe\s+thong\s+tin|cuc\s+phong\s*,?\s*chong\s+rua\s+tien|"
    r"dieu\s+4[1-5]\b|dieu\s+4\b)"
)
_NEG_PAREN_EXCLUSION_RE = re.compile(
    r"\([^)]*\b(?:(?:chu\s+)?khong\s+(?:phai|tinh|lay|dung)|not\s+(?:the\s+)?(?:full|whole))\b[^)]*\)"
)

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
    "- legal: tool='legal_lookup', args={'query': <pure statutory rule query 3..300 chars, "
    "ALWAYS written in Vietnamese statutory terminology for V76/L91 (translate English or "
    "code-switched terms into Vietnamese keywords and keep key statutory subjects), NO receipt "
    "IDs, NO personal pronouns>, 'top_k': 5}. Split multi-topic questions into up to 3 focused "
    "queries.\n"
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
    "- For any cross-border personal data transfer penalty cap question in violation year Y "
    "(dpl_cross_border_penalty_cap), ALWAYS include a bi aggregate_metric subtask for prior-year "
    "revenue [Y-1-01-01, Y-01-01) in addition to any other requested period or receipt-ratio BI "
    "subtask.\n"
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
    missing_premise_keys: tuple[str, ...] = ()
    scope_out_of_bounds_reason: str | None = None
    certify_receipt_ask: bool = False
    mentions_unattached_receipt: bool = False


class DecompositionResult(ContractModel):
    """Output of Decomposer.decompose containing validated ExecutionPlan and premises."""

    plan: ExecutionPlan
    premises: ExtractedPremises
    usage: LLMUsage | None = None
    raw_output_text: str | None = None


@dataclass(frozen=True)
class _PeriodSpan:
    start: str
    end: str
    pos: int
    granularity: Literal["range", "month", "quarter", "year"]


def _fold_ascii(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _parse_vnd_amount(num_str: str, unit_str: str) -> Decimal | None:
    unit = " ".join(_fold_ascii(unit_str).strip().split())
    if unit.startswith(("ty", "ti")):
        multiplier = Decimal("1000000000")
        is_scaled = True
    elif unit.startswith("trieu") or unit == "tr":
        multiplier = Decimal("1000000")
        is_scaled = True
    elif unit.startswith(("nghin", "ngan")) or unit == "k":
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
    r"khong\s+(?:nho|chac|ro)|chua\s+(?:ro|chac)|\bwhether\b|\bnot\s+sure\b|\bunsure\b|"
    r"\bdo(?:\s+not|n['’]t)\s+know\b"
)
# The method is the thing being asked: "... bằng thẻ không?", "bằng thẻ hay ví điện tử".
_METHOD_QUESTIONED_AFTER_RE = re.compile(
    r"^\s*(?:khong|chua)\s*(?:[,.;?!]|$)|"
    r"^\s*(?:hay|hoac)\s+(?:khong\b|(?:bang\s+|qua\s+|dung\s+)?"
    r"(?:the|tien\s+mat|vi|chuyen\s+khoan))|"
    r"^\s*or\s+(?:not\b|by\b|with\b|via\b|cash\b|card\b|bank\b|e[\-\s]?wallet\b)"
)


# "Không biết" / "liệu" also soften a question about something else ("Không biết hóa đơn
# trả bằng ví có vượt hạn mức không?"), so they count only when the method's clause is not
# itself a question.
_METHOD_SOFT_UNCERTAIN_BEFORE_RE = re.compile(r"khong\s+biet|\blieu\b")
_QUESTION_TAIL_RE = re.compile(r"\b(?:khong|chua)\s*$")


def _is_uncertain_method_mention(folded: str, match: re.Match[str]) -> bool:
    before = folded[: match.start()]
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(before))
    clause_before = before[boundaries[-1].end() :] if boundaries else before
    if _METHOD_UNCERTAIN_BEFORE_RE.search(clause_before):
        return True
    after = folded[match.end() :]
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
    folded = _fold_ascii(cleaned)
    candidates: list[tuple[re.Pattern[str], PaymentMethod]] = [
        (_PAYMENT_CASH_RE, "cash"),
        (_PAYMENT_EWALLET_RE, "e_wallet"),
        (_PAYMENT_BANK_TRANSFER_RE, "bank_transfer"),
        (_PAYMENT_CARD_RE, "card"),
    ]
    for pattern, _method in candidates:
        if any(_is_uncertain_method_mention(folded, m) for m in pattern.finditer(folded)):
            return None
    if _PAYMENT_CASH_RE.search(folded) and not _CASH_NEGATED_RE.search(folded):
        return "cash"
    for pattern, method in candidates[1:]:
        if pattern.search(folded):
            return method
    if _PAYMENT_CARD_ACCENTED_RE.search(cleaned):
        return "card"
    return None


def _extract_merchant_exempt(cleaned: str) -> bool | None:
    folded = _fold_ascii(cleaned)
    if _MERCHANT_NOT_EXEMPT_RE.search(folded):
        return False
    if _MERCHANT_EXEMPT_RE.search(folded):
        return True
    return None


def _extract_essential_service(cleaned: str) -> bool | None:
    folded = _fold_ascii(cleaned)
    if _NOT_ESSENTIAL_RE.search(folded):
        return False
    if _ESSENTIAL_SERVICE_RE.search(folded):
        return True
    if _COMMERCIAL_GOODS_RE.search(folded):
        return False
    return None


def _extract_monthly_prior_spend(cleaned: str) -> Decimal | None:
    folded = _fold_ascii(cleaned)
    match = _PRIOR_SPEND_AMOUNT_RE.search(folded)
    if match:
        parsed = _parse_vnd_amount(match.group("num"), match.group("unit"))
        if parsed is not None:
            return parsed
    if _ZERO_PRIOR_SPEND_RE.search(folded):
        return Decimal("0")
    return None


def _extract_violation_year(cleaned: str) -> int | None:
    folded = _fold_ascii(cleaned)
    masked = _LEGAL_CITE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), folded)
    masked = _REVENUE_YEAR_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)
    for pattern in (_VIOLATION_YEAR_AFTER_RE, _VIOLATION_YEAR_BEFORE_RE):
        match = pattern.search(masked)
        if match:
            for group in match.groups():
                if group is not None:
                    return int(group)
    # Adjacent-clause fallback: incident/time setup sentence immediately preceding a violation ask.
    segments = [seg.strip() for seg in re.split(r"[.?!;\n]+", masked) if seg.strip()]
    for idx, seg in enumerate(segments):
        if not _VIOLATION_TRIGGER_RE.search(seg):
            continue
        m_self = _VIOLATION_TIME_YEAR_RE.search(seg)
        if m_self:
            for group in m_self.groups():
                if group is not None:
                    return int(group)
        if idx > 0:
            prev_seg = segments[idx - 1]
            if not re.search(
                r"\b(?:doanh\s+thu|revenue|r[0-9]{4}|hoa\s+don|bien\s+lai|da\s+chi|prior\s+spend)\b",
                prev_seg,
            ):
                m_prev = _VIOLATION_TIME_YEAR_RE.search(prev_seg)
                if m_prev:
                    for group in m_prev.groups():
                        if group is not None:
                            return int(group)
    return None


def _detect_breakdown_dimension(cleaned: str) -> BIDimension | None:
    folded = _fold_ascii(cleaned)
    if not _BREAKDOWN_CUE_RE.search(folded):
        return None
    if re.search(r"(?:theo\s+kenh|\bchannel\b|kenh\s+thanh\s+toan)", folded):
        return "Channel"
    if re.search(r"(?:theo\s+khu\s+vuc|\bregion\b|theo\s+vung|theo\s+mien)", folded):
        return "Region"
    if re.search(r"(?:theo\s+san\s+pham|\bproduct\b)", folded):
        return "Product"
    return "Channel"


def _extract_bi_segment_filter(cleaned: str) -> dict[str, list[str]] | None:
    folded = _fold_ascii(cleaned)
    breakdown_dim = _detect_breakdown_dimension(cleaned)
    filters: dict[str, list[str]] = {}

    # Region filters (explicit Region=..., "khu vực ...", "miền ...", or "doanh thu North").
    regions: list[str] = []
    for match in re.finditer(
        r"\bregion\s*=\s*(central|north|south)\b|"
        r"khu\s+vuc\s+(?:mien\s+)?(central|north|south|trung|bac|nam)\b|"
        r"\bmien\s+(trung|bac|nam)\b|"
        r"(?:doanh\s+thu|revenue)\s+(?:cua\s+)?(central|north|south)\b",
        folded,
    ):
        raw_val = next(g for g in match.groups() if g is not None).lower().strip()
        canonical = _VALID_BI_VALUES["Region"].get(raw_val)
        if canonical and canonical not in regions:
            regions.append(canonical)
    if regions and breakdown_dim != "Region":
        filters["Region"] = regions

    # Channel filters (explicit Channel=..., "kênh ...", or "doanh thu / business unit EWallet").
    channels: list[str] = []
    for match in re.finditer(
        r"\bchannel\s*=\s*(ewallet|banktransfer|card)\b|"
        r"kenh\s+(?:thanh\s+toan\s+)?(ewallet|banktransfer|card|vi\s+dien\s+tu|chuyen\s+khoan|the)\b|"
        r"(?:doanh\s+thu|revenue|business\s+unit)\s+(?:cua\s+)?(ewallet|banktransfer|card)\b",
        folded,
    ):
        matched = next(g for g in match.groups() if g is not None)
        raw_val = re.sub(r"\s+", " ", matched.lower()).strip()
        canonical = _VALID_BI_VALUES["Channel"].get(raw_val)
        if canonical and canonical not in channels:
            channels.append(canonical)
    if channels and breakdown_dim != "Channel":
        filters["Channel"] = channels

    # Product filters (explicit Product=..., "(dòng) sản phẩm ...", or "tách Subscription").
    products: list[str] = []
    for match in re.finditer(
        r"\bproduct\s*=\s*(enterprise|subscription|pos)\b|"
        r"(?:dong\s+)?san\s+pham\s+(enterprise|subscription|pos)\b|"
        r"(?:doanh\s+thu|revenue|tach)\s+(?:cua\s+)?(enterprise|subscription|pos)\b",
        folded,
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
    ratio_spec: RatioDenominatorSpec | None = None,
) -> str:
    folded = _fold_ascii(cleaned)
    has_limit = bool(_EWALLET_LIMIT_CUE_RE.search(folded))
    has_penalty = bool(_PENALTY_CUE_RE.search(folded)) or violation_year is not None
    has_ratio = bool(
        (ratio_spec is not None and ratio_spec.has_ratio_clause) or _RATIO_CUE_RE.search(folded)
    )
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
    if _BREAKDOWN_CUE_RE.search(folded):
        return "bi_breakdown_change"
    if _COMPARE_CUE_RE.search(folded):
        return "bi_compare_periods"
    if _DESCRIBE_CUE_RE.search(folded):
        return "bi_describe_dataset"
    return ""


def _extract_scope_out_of_bounds_reason(folded: str) -> str | None:
    if _UNSUPPORTED_BI_METRIC_RE.search(folded):
        return "unsupported_bi_metric"
    if (
        _UNSUPPORTED_BI_COST_RE.search(folded)
        and _BI_CONTEXT_FOR_COST_RE.search(folded)
        and not _TAX_OR_RECEIPT_RE.search(folded)
    ):
        return "unsupported_bi_metric"
    return None


def _extract_unattached_receipt_flags(
    cleaned: str,
    folded: str,
    attached_receipt_ids: Sequence[str] | None,
) -> tuple[bool, bool]:
    """Return (mentions_unattached_receipt, is_generic_unattached)."""
    if attached_receipt_ids is None:
        return False, False
    attached_set = {rid.lower() for rid in _valid_attached_receipt_ids(attached_receipt_ids)}
    mentioned_ids = [rid.lower() for rid in _RECEIPT_ID_INLINE_RE.findall(cleaned)]
    if mentioned_ids:
        if any(rid not in attached_set for rid in mentioned_ids):
            return True, False
        return False, False
    if not attached_set and _GENERIC_MY_RECEIPT_RE.search(folded):
        return True, True
    return False, False


def _extract_missing_premise_keys(
    cleaned: str,
    folded: str,
    *,
    violation_year: int | None,
    periods: Sequence[_PeriodSpan],
    ratio_spec: RatioDenominatorSpec | None,
    is_generic_unattached: bool,
    scope_out_of_bounds_reason: str | None,
    has_attached_or_receipt: bool = False,
) -> tuple[str, ...]:
    keys: list[str] = []

    def _add(key: str) -> None:
        if key not in keys:
            keys.append(key)

    if is_generic_unattached:
        _add("unattached_generic_receipt")

    if scope_out_of_bounds_reason is not None:
        return tuple(keys)

    has_dpl = bool(_DPL_DOMAIN_RE.search(folded))
    has_penalty = bool(_PENALTY_CUE_RE.search(folded))
    has_bi_metric = bool(_BI_METRIC_WORD_RE.search(folded))
    has_describe = bool(_DESCRIBE_CUE_RE.search(folded))
    breakdown_dim = _detect_breakdown_dimension(cleaned)
    distinct_period_bounds = {(p.start, p.end) for p in periods}
    is_ratio_query = bool(
        has_attached_or_receipt
        and (
            (ratio_spec is not None and ratio_spec.has_ratio_clause) or _RATIO_CUE_RE.search(folded)
        )
    )

    if has_bi_metric and not periods:
        if _BARE_MONTH_NUM_RE.search(folded) or _BARE_QUARTER_NUM_RE.search(folded):
            _add("bi_period_year")
        elif (
            not has_describe
            and not has_dpl
            and not has_attached_or_receipt
            and not _RELATIVE_PERIOD_RE.search(folded)
            and not _COMPARE_CUE_RE.search(folded)
            and breakdown_dim is None
        ):
            _add("bi_period_year")

    if (
        has_bi_metric
        and _RELATIVE_PERIOD_RE.search(folded)
        and len(distinct_period_bounds) < 2
        and not (has_dpl and has_penalty and violation_year is not None)
    ):
        _add("bi_comparison_periods")

    if (
        has_bi_metric
        and (_COMPARE_CUE_RE.search(folded) or breakdown_dim is not None)
        and len(distinct_period_bounds) < 2
        and not is_ratio_query
        and not (has_dpl and has_penalty)
    ):
        _add("bi_comparison_periods")

    if (
        has_attached_or_receipt
        and ratio_spec is not None
        and ratio_spec.has_ratio_clause
        and not ratio_spec.has_explicit_period
    ):
        _add("bi_denominator_period")

    has_bi_for_dpl = (
        has_bi_metric or bool(re.search(r"\bBI\b", cleaned)) or ("bo du lieu" in folded)
    )
    has_year_period = any(p.granularity == "year" for p in periods)
    if (
        has_dpl
        and has_penalty
        and has_bi_for_dpl
        and violation_year is None
        and not has_year_period
    ):
        _add("violation_year")
        _add("entity_scope")

    if _NOTICE_DEADLINE_ASK_RE.search(folded) and not _SPECIFIC_NOTICE_CONTEXT_RE.search(folded):
        _add("legal_notice_obligation")

    if (
        has_dpl
        and _GENERIC_DPL_MAX_FINE_ASK_RE.search(folded)
        and not has_bi_for_dpl
        and not _SPECIFIC_DPL_VIOLATION_RE.search(folded)
    ):
        _add("dpl_violation_type")
        if not _SPECIFIC_DPL_SUBJECT_RE.search(folded):
            _add("dpl_violator_entity_type")

    if (
        _DPIA_EXEMPT_ASK_RE.search(folded)
        and not _SPECIFIC_ENTERPRISE_SIZE_RE.search(folded)
        and not _CLOUD_OR_XB_DPIA_RE.search(folded)
    ):
        _add("enterprise_size_type")
        _add("sensitive_or_large_scale_data_activity")

    if (
        (has_dpl or "dieu 24" in folded)
        and _CHILD_CONSENT_ASK_RE.search(folded)
        and not _CHILD_AGE_OR_GENERAL_EXCLUSION_RE.search(folded)
    ):
        _add("l91_child_age")

    if _V76_LICENSE_TIME_ASK_RE.search(folded) and not _V76_LICENSE_SPECIFIC_STAGE_RE.search(
        folded
    ):
        _add("v76_license_procedure_type")

    return tuple(keys)


def extract_premises(
    query: str,
    attached_receipt_ids: Sequence[str] | None = None,
) -> ExtractedPremises:
    """Extract deterministic factual premises strictly from the sanitized user query."""
    cleaned = sanitize_untrusted_query(query)
    if not cleaned:
        return ExtractedPremises()

    folded = _fold_ascii(cleaned)
    cash_prohibition_ask = bool(_CASH_PROHIBITION_RE.search(folded))
    violation_year = _extract_violation_year(cleaned)
    periods = _extract_periods(cleaned)
    ratio_spec = extract_ratio_denominator_spec(cleaned)
    scope_out_of_bounds_reason = _extract_scope_out_of_bounds_reason(folded)
    certify_receipt_ask = bool(
        _CERTIFY_RECEIPT_RE.search(folded)
        or _CERTIFY_RECEIPT_NFC_RE.search(unicodedata.normalize("NFC", cleaned))
    )
    mentions_unattached_receipt, is_generic_unattached = _extract_unattached_receipt_flags(
        cleaned,
        folded,
        attached_receipt_ids,
    )
    has_attached_or_receipt = bool(
        (attached_receipt_ids and _valid_attached_receipt_ids(attached_receipt_ids))
        or _RECEIPT_ID_INLINE_RE.search(cleaned)
        or _RECEIPT_MENTION_FOLDED_RE.search(folded)
    )
    missing_premise_keys = _extract_missing_premise_keys(
        cleaned,
        folded,
        violation_year=violation_year,
        periods=periods,
        ratio_spec=ratio_spec,
        is_generic_unattached=is_generic_unattached,
        scope_out_of_bounds_reason=scope_out_of_bounds_reason,
        has_attached_or_receipt=has_attached_or_receipt,
    )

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
            ratio_spec=ratio_spec,
        ),
        missing_premise_keys=missing_premise_keys,
        scope_out_of_bounds_reason=scope_out_of_bounds_reason,
        certify_receipt_ask=certify_receipt_ask,
        mentions_unattached_receipt=mentions_unattached_receipt,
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


def _is_valid_iso_date(raw: str) -> bool:
    try:
        date.fromisoformat(raw)
        return True
    except ValueError:
        return False


def _extract_periods(cleaned: str) -> list[_PeriodSpan]:
    folded = _fold_ascii(cleaned)
    spans: list[_PeriodSpan] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for match in _ISO_RANGE_RE.finditer(folded):
        p_start, p_end = match.group(1), match.group(2)
        if _is_valid_iso_date(p_start) and _is_valid_iso_date(p_end) and p_start < p_end:
            spans.append(
                _PeriodSpan(
                    start=p_start,
                    end=p_end,
                    pos=match.start(),
                    granularity="range",
                )
            )
            occupied.append((match.start(), match.end()))

    # Mask DD/MM/YYYY issue dates and statutory doc numbers before bare MM/YYYY and year checks.
    masked = _ISSUE_DATE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), folded)
    masked = _LEGAL_CITE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)

    half_years: list[int] = []
    for match in _HALF_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        if match.group(3) is not None:
            half_tag = match.group(1) or match.group(2)
            year = int(match.group(3))
            is_first = half_tag == "dau"
        else:
            year = int(match.group(5))
            is_first = match.group(4) == "1"
        half_years.append(year)
        start = f"{year:04d}-01-01" if is_first else f"{year:04d}-07-01"
        end = f"{year:04d}-07-01" if is_first else f"{year + 1:04d}-01-01"
        spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="range"))
        occupied.append((match.start(), match.end()))

    if half_years:
        shared_half_year = half_years[0]
        for match in _BARE_HALF_YEAR_RE.finditer(masked):
            if _overlaps(match.start(), match.end()):
                continue
            half_tag = match.group(1) or match.group(2)
            is_first = half_tag == "dau" if half_tag is not None else match.group(3) == "1"
            start = f"{shared_half_year:04d}-01-01" if is_first else f"{shared_half_year:04d}-07-01"
            end = (
                f"{shared_half_year:04d}-07-01" if is_first else f"{shared_half_year + 1:04d}-01-01"
            )
            spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="range"))
            occupied.append((match.start(), match.end()))

    for match in _WHOLE_DATASET_PERIOD_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        spans.append(
            _PeriodSpan(
                start="2025-01-01",
                end="2026-04-01",
                pos=match.start(),
                granularity="range",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        raw_m = match.group(1) or match.group(3)
        raw_y = match.group(2) or match.group(4)
        month = int(raw_m)
        year = int(raw_y)
        if 1 <= month <= 12:
            start, end = _month_bounds(year, month)
            spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="month"))
            occupied.append((match.start(), match.end()))

    for match in _EN_MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        month = _EN_MONTHS[match.group(1)]
        year = int(match.group(2))
        start, end = _month_bounds(year, month)
        spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="month"))
        occupied.append((match.start(), match.end()))

    for match in _ISO_YM_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        year = int(match.group(1))
        month = int(match.group(2))
        start, end = _month_bounds(year, month)
        spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="month"))
        occupied.append((match.start(), match.end()))

    for match in _QUARTER_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        raw_q = match.group(1)
        quarter = _ROMAN_TO_QUARTER[raw_q] if raw_q in _ROMAN_TO_QUARTER else int(raw_q)
        year = int(match.group(2))
        start, end = _quarter_bounds(year, quarter)
        spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="quarter"))
        occupied.append((match.start(), match.end()))

    # Support shorthand "quý 4 so với quý 1/2025" / "Q2 so với Q1/2025".
    quarter_years = [int(s.start[:4]) for s in spans if s.granularity == "quarter"]
    if quarter_years:
        shared_q_year = quarter_years[0]
        for match in _BARE_QUARTER_SHORTHAND_RE.finditer(masked):
            if _overlaps(match.start(), match.end()):
                continue
            raw_q = match.group(1)
            quarter = _ROMAN_TO_QUARTER[raw_q] if raw_q in _ROMAN_TO_QUARTER else int(raw_q)
            start, end = _quarter_bounds(shared_q_year, quarter)
            spans.append(
                _PeriodSpan(start=start, end=end, pos=match.start(), granularity="quarter")
            )
            occupied.append((match.start(), match.end()))

    for match in _BARE_MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        month = int(match.group(1))
        year = int(match.group(2))
        start, end = _month_bounds(year, month)
        spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity="month"))
        occupied.append((match.start(), match.end()))

    # Support shorthand "tháng 02 so với tháng 01/2026" where one month omits the shared year.
    month_years = [int(s.start[:4]) for s in spans if s.granularity == "month"]
    if month_years:
        shared_year = month_years[0]
        for match in re.finditer(r"\bthang\s+0?(\d{1,2})\b", masked):
            if _overlaps(match.start(), match.end()):
                continue
            month = int(match.group(1))
            if 1 <= month <= 12:
                start, end = _month_bounds(shared_year, month)
                spans.append(
                    _PeriodSpan(start=start, end=end, pos=match.start(), granularity="month")
                )
                occupied.append((match.start(), match.end()))

    for match in _YEAR_CONTEXT_RE.finditer(masked):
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
    folded = _fold_ascii(cleaned)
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
    if _FROM_TO_DIRECTION_RE.search(folded):
        return (first.start, first.end), (second.start, second.end)
    if _VS_DIRECTION_RE.search(folded):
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


def _agg_dedupe_key(
    args: dict[str, Any],
) -> tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]]:
    filters = args.get("filters")
    if isinstance(filters, dict) and filters:
        f_key = tuple((k, tuple(v)) for k, v in sorted(filters.items()))
    else:
        f_key = ()
    return str(args.get("start", "")), str(args.get("end", "")), f_key


def _extract_extra_revenue_aggregates(
    cleaned: str,
    premises: ExtractedPremises,
    *,
    ratio_clause_text: str | None,
) -> list[dict[str, Any]]:
    """Extract explicitly requested BI aggregates from non-ratio clauses (e.g. dev_tune_064)."""
    without_ratio = cleaned
    if ratio_clause_text:
        idx = cleaned.find(ratio_clause_text)
        if idx != -1:
            without_ratio = cleaned[:idx] + " ; " + cleaned[idx + len(ratio_clause_text) :]
    # Strip parenthetical negative exclusions like "(không phải cả năm 2025)".
    without_exclusions = _NEG_PAREN_EXCLUSION_RE.sub(" ", _fold_ascii(without_ratio))
    raw_clauses = [c.strip() for c in re.split(r"[;?!\n]+", without_exclusions) if c.strip()]

    extras: list[dict[str, Any]] = []
    for clause in raw_clauses:
        if not _BI_METRIC_WORD_RE.search(clause):
            continue
        clause_periods = _extract_periods(clause)
        if not clause_periods:
            continue
        clause_filters = _extract_bi_segment_filter(clause)
        if clause_filters is None and not _WHOLE_COMPANY_RE.search(clause):
            clause_filters = (
                dict(premises.bi_segment_filter) if premises.bi_segment_filter else None
            )
        for span in clause_periods:
            args: dict[str, Any] = {
                "metric_id": "Revenue",
                "start": span.start,
                "end": span.end,
            }
            if clause_filters:
                args["filters"] = {k: list(v) for k, v in sorted(clause_filters.items())}
            extras.append(args)
    return extras


def _distinct_period_spans(periods: Sequence[_PeriodSpan]) -> list[_PeriodSpan]:
    distinct: list[_PeriodSpan] = []
    seen: set[tuple[str, str]] = set()
    for span in periods:
        key = (span.start, span.end)
        if key not in seen:
            seen.add(key)
            distinct.append(span)
    return distinct


def _split_bi_clauses(cleaned: str) -> list[str]:
    without_exclusions = _NEG_PAREN_EXCLUSION_RE.sub(" ", _fold_ascii(cleaned))
    raw = re.split(
        r"[;?!\n]+|(?<!\bvs)(?<!\d)\.\s+|\(\s*\d{1,2}\s*\)|"
        r",\s*(?:va|dong\s+thoi|ngoai\s+ra|sau\s+do)\b",
        without_exclusions,
    )
    return [part.strip(" ,;:.") for part in raw if part.strip(" ,;:.")]


def _extract_clause_agg_requests(
    cleaned: str,
    premises: ExtractedPremises,
    *,
    exclude_bounds: set[tuple[str, str]] | None = None,
    skip_compare_clauses: bool = False,
) -> list[dict[str, Any]]:
    excluded = exclude_bounds or set()
    requests: list[dict[str, Any]] = []
    for clause in _split_bi_clauses(cleaned):
        if skip_compare_clauses and (
            _BREAKDOWN_CUE_RE.search(clause) or _COMPARE_CUE_RE.search(clause)
        ):
            continue
        c_periods = _distinct_period_spans(_extract_periods(clause))
        if not c_periods:
            continue
        c_filters = _extract_bi_segment_filter(clause)
        if c_filters is None and not _WHOLE_COMPANY_RE.search(clause):
            c_filters = dict(premises.bi_segment_filter) if premises.bi_segment_filter else None
        for span in c_periods:
            if (span.start, span.end) in excluded:
                continue
            args: dict[str, Any] = {
                "metric_id": "Revenue",
                "start": span.start,
                "end": span.end,
            }
            if c_filters:
                args["filters"] = {k: list(v) for k, v in sorted(c_filters.items())}
            requests.append(args)
    return requests


def _select_clause_comparison_periods(
    cleaned: str,
    periods: Sequence[_PeriodSpan],
    *,
    cue_pattern: re.Pattern[str],
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    distinct = _distinct_period_spans(periods)
    if len(distinct) > 2:
        for clause in _split_bi_clauses(cleaned):
            if cue_pattern.search(clause):
                clause_comp = _select_comparison_periods(clause, _extract_periods(clause))
                if clause_comp is not None:
                    return clause_comp
    return _select_comparison_periods(cleaned, periods)


def _build_bi_subtasks(
    cleaned: str,
    premises: ExtractedPremises,
    *,
    has_receipt: bool,
    has_legal: bool,
) -> list[SubTask]:
    folded = _fold_ascii(cleaned)
    subtasks: list[SubTask] = []
    seen_agg_keys: set[tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]]] = set()

    def _next_id() -> str:
        return f"bi_{len(subtasks) + 1}"

    def _append_agg(args: dict[str, Any]) -> None:
        key = _agg_dedupe_key(args)
        if key in seen_agg_keys:
            return
        seen_agg_keys.add(key)
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="aggregate_metric", args=args)
        )

    # Early exits: unsupported metric or missing BI period/comparison premises -> inspect dataset.
    if premises.scope_out_of_bounds_reason == "unsupported_bi_metric":
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
        )
        return subtasks

    if (
        "bi_period_year" in premises.missing_premise_keys
        or "bi_comparison_periods" in premises.missing_premise_keys
    ):
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
        )
        return subtasks

    periods = _extract_periods(cleaned)
    distinct_periods = _distinct_period_spans(periods)
    breakdown_dim = _detect_breakdown_dimension(cleaned)
    wants_describe = bool(_DESCRIBE_CUE_RE.search(folded))
    ratio_spec = extract_ratio_denominator_spec(cleaned) if has_receipt else None
    has_ratio = bool(
        has_receipt
        and (
            (ratio_spec is not None and ratio_spec.has_ratio_clause) or _RATIO_CUE_RE.search(folded)
        )
    )
    has_penalty = bool(
        has_legal and (_PENALTY_CUE_RE.search(folded) or premises.violation_year is not None)
    )

    if (
        has_ratio
        and ratio_spec is not None
        and not ratio_spec.has_explicit_period
        and not has_penalty
    ):
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
        )
        return subtasks

    if has_penalty and not has_ratio and "violation_year" in premises.missing_premise_keys:
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
        )
        return subtasks

    # Case 1: Combined receipt-segment ratio AND L91 annual penalty cap (dev_030, dev_tune_067).
    if has_ratio and has_penalty:
        if (
            ratio_spec is not None
            and ratio_spec.has_explicit_period
            and ratio_spec.period_start is not None
            and ratio_spec.period_end is not None
        ):
            seg_args: dict[str, Any] = {
                "metric_id": "Revenue",
                "start": ratio_spec.period_start,
                "end": ratio_spec.period_end,
            }
            if ratio_spec.filters:
                seg_args["filters"] = {k: list(v) for k, v in sorted(ratio_spec.filters.items())}
            _append_agg(seg_args)
        else:
            month_or_q = [p for p in periods if p.granularity in ("month", "quarter", "range")]
            if month_or_q:
                seg_start, seg_end = month_or_q[0].start, month_or_q[0].end
            else:
                seg_start, seg_end = "2026-01-01", "2026-02-01"
            seg_args = {"metric_id": "Revenue", "start": seg_start, "end": seg_end}
            if premises.bi_segment_filter:
                seg_args["filters"] = dict(premises.bi_segment_filter)
            _append_agg(seg_args)

        target_year = premises.violation_year - 1 if premises.violation_year is not None else 2025
        year_args: dict[str, Any] = {
            "metric_id": "Revenue",
            "start": f"{target_year:04d}-01-01",
            "end": f"{target_year + 1:04d}-01-01",
        }
        if (
            not _WHOLE_COMPANY_RE.search(folded)
            and premises.bi_segment_filter
            and "Region" in premises.bi_segment_filter
        ):
            year_args["filters"] = {"Region": list(premises.bi_segment_filter["Region"])}
        _append_agg(year_args)
        if wants_describe or target_year >= 2026 or target_year < 2025:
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
        _append_agg(agg_args)
        if wants_describe or target_year >= 2026 or target_year < 2025:
            subtasks.append(
                SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
            )
        return subtasks

    # Case 3: breakdown_change across two periods by dimension (+ any extra requested aggregates).
    if breakdown_dim is not None:
        comp = _select_clause_comparison_periods(cleaned, periods, cue_pattern=_BREAKDOWN_CUE_RE)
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
            if len(distinct_periods) > 2:
                max_total = 5 if wants_describe else 6
                for extra_args in _extract_clause_agg_requests(
                    cleaned,
                    premises,
                    exclude_bounds={(prev_start, prev_end), (curr_start, curr_end)},
                    skip_compare_clauses=True,
                ):
                    if len(subtasks) >= max_total:
                        break
                    _append_agg(extra_args)
            if wants_describe:
                subtasks.append(
                    SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
                )
            return subtasks

    # Case 4: compare_periods across two distinct periods (+ any extra requested aggregates).
    if not has_ratio and _COMPARE_CUE_RE.search(folded):
        comp = _select_clause_comparison_periods(cleaned, periods, cue_pattern=_COMPARE_CUE_RE)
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
            if len(distinct_periods) > 2:
                max_total = 5 if wants_describe else 6
                for extra_args in _extract_clause_agg_requests(
                    cleaned,
                    premises,
                    exclude_bounds={(prev_start, prev_end), (curr_start, curr_end)},
                    skip_compare_clauses=True,
                ):
                    if len(subtasks) >= max_total:
                        break
                    _append_agg(extra_args)
            if wants_describe:
                subtasks.append(
                    SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
                )
            return subtasks

    # Case 5: Receipt-to-revenue ratio (plus any additional requested aggregate clauses).
    if (
        has_ratio
        and ratio_spec is not None
        and ratio_spec.has_explicit_period
        and ratio_spec.period_start is not None
        and ratio_spec.period_end is not None
    ):
        for extra_args in _extract_extra_revenue_aggregates(
            cleaned,
            premises,
            ratio_clause_text=ratio_spec.ratio_clause_text,
        ):
            _append_agg(extra_args)
        denom_args: dict[str, Any] = {
            "metric_id": "Revenue",
            "start": ratio_spec.period_start,
            "end": ratio_spec.period_end,
        }
        if ratio_spec.filters:
            denom_args["filters"] = {k: list(v) for k, v in sorted(ratio_spec.filters.items())}
        _append_agg(denom_args)
        if wants_describe:
            subtasks.append(
                SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
            )
        return subtasks

    # Case 6: Pure dataset metadata request without period/metric aggregation.
    has_metric_query = bool(
        periods
        or premises.bi_segment_filter
        or re.search(r"(?:doanh\s+thu|\brevenue\b|bao\s+nhieu\s+vnd)", folded)
    )
    if wants_describe and not has_metric_query:
        subtasks.append(
            SubTask(subtask_id=_next_id(), agent="bi", tool="describe_dataset", args={})
        )
        return subtasks

    # Case 7: Standard aggregate_metric (emits one per requested distinct period up to budget).
    max_agg = 5 if wants_describe else 6
    if len(distinct_periods) >= 2:
        clause_aggs = _extract_clause_agg_requests(cleaned, premises)
        emitted_bounds: set[tuple[str, str]] = set()
        for c_args in clause_aggs:
            if len(subtasks) >= max_agg:
                break
            _append_agg(c_args)
            emitted_bounds.add((str(c_args["start"]), str(c_args["end"])))
        for span in distinct_periods:
            if len(subtasks) >= max_agg:
                break
            if (span.start, span.end) in emitted_bounds:
                continue
            span_args: dict[str, Any] = {
                "metric_id": "Revenue",
                "start": span.start,
                "end": span.end,
            }
            if premises.bi_segment_filter:
                span_args["filters"] = dict(premises.bi_segment_filter)
            _append_agg(span_args)
    else:
        if distinct_periods:
            start, end = distinct_periods[0].start, distinct_periods[0].end
        else:
            start, end = "2025-01-01", "2026-01-01"
        agg_args = {
            "metric_id": "Revenue",
            "start": start,
            "end": end,
        }
        if premises.bi_segment_filter:
            agg_args["filters"] = dict(premises.bi_segment_filter)
        _append_agg(agg_args)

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
    folded = _fold_ascii(cleaned)
    agent_set = set(agents)
    if (
        "receipt" in agent_set
        and "legal" in agent_set
        and not premises.cash_prohibition_ask
        and _EWALLET_LIMIT_CUE_RE.search(folded)
    ):
        return "ewallet_monthly_limit"
    if (
        "bi" in agent_set
        and "legal" in agent_set
        and (_PENALTY_CUE_RE.search(folded) or premises.violation_year is not None)
    ):
        return "dpl_cross_border_penalty_cap"
    ratio_spec = extract_ratio_denominator_spec(cleaned) if "receipt" in agent_set else None
    if (
        "receipt" in agent_set
        and "bi" in agent_set
        and (
            (ratio_spec is not None and ratio_spec.has_ratio_clause) or _RATIO_CUE_RE.search(folded)
        )
    ):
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
    receipt_tasks: list[SubTask] = []
    bi_tasks: list[SubTask] = []
    legal_tasks: list[SubTask] = []

    if "receipt" in agent_set:
        attached_valid = _valid_attached_receipt_ids(attached_receipt_ids)
        explicit_ids = [rid.lower() for rid in _RECEIPT_ID_INLINE_RE.findall(cleaned)]
        if explicit_ids:
            target_ids = [rid for rid in attached_valid if rid.lower() in explicit_ids]
        else:
            target_ids = attached_valid
        reserved_other = (1 if "bi" in agent_set else 0) + (1 if "legal" in agent_set else 0)
        target_ids = target_ids[: max(1, 8 - reserved_other)]
        for idx, rid in enumerate(target_ids, start=1):
            receipt_tasks.append(
                SubTask(
                    subtask_id=f"rec_{idx}",
                    agent="receipt",
                    tool="receipt_get",
                    args={"receipt_id": rid},
                )
            )

    if "bi" in agent_set:
        bi_tasks = _build_bi_subtasks(
            cleaned,
            premises,
            has_receipt="receipt" in agent_set,
            has_legal="legal" in agent_set,
        )
        if "legal" in agent_set and bi_tasks:
            bi_cap = max(1, 8 - len(receipt_tasks) - 1)
            bi_tasks = bi_tasks[:bi_cap]

    if "legal" in agent_set:
        remaining_budget = max(0, 8 - len(receipt_tasks) - len(bi_tasks))
        if remaining_budget <= 0:
            legal_queries: list[str] = []
        else:
            legal_queries = list(
                build_legal_subqueries(
                    cleaned,
                    max_queries=3,
                    remaining_step_budget=remaining_budget,
                )
            )
            # Split combined processing + cross-border DPIA filing asks so L91 Điều 21 khoản 1
            # is not crowded out of top-5 by cross-border Điều 20 passages.
            folded_legal = _fold_ascii(cleaned)
            if (
                "danh gia tac dong xu ly" in folded_legal
                and "xuyen bien gioi" in folded_legal
                and len(legal_queries) < min(3, remaining_budget)
            ):
                proc_dpia_q = (
                    "L91 lập lưu trữ gửi hồ sơ đánh giá tác động xử lý dữ liệu cá nhân "
                    "kể từ ngày đầu tiên"
                )
                if proc_dpia_q not in legal_queries:
                    legal_queries.append(proc_dpia_q)
            if not legal_queries:
                legal_queries = [_rewrite_generic_legal_query(cleaned)]
        for idx, legal_query in enumerate(legal_queries, start=1):
            legal_tasks.append(
                SubTask(
                    subtask_id=f"legal_{idx}",
                    agent="legal",
                    tool="legal_lookup",
                    args={"query": legal_query, "top_k": 5},
                )
            )

    subtasks = [*receipt_tasks, *legal_tasks, *bi_tasks][:8]
    rule_id = _select_rule_id(cleaned, agents, premises)
    intent = premises.scenario_hint or ("_".join(agents) if agents else "empty_plan")
    return ExecutionPlan(intent=intent, subtasks=subtasks, rule_id=rule_id)


def _serialize_llm_raw_output(response: LLMResponse) -> str | None:
    """Capture raw model content and parsed JSON payload for downstream Layer 3 safety checks."""
    parts: list[str] = []
    if isinstance(response.content, str) and response.content.strip():
        parts.append(response.content)
    if response.parsed is not None:
        if isinstance(response.parsed, BaseModel):
            parts.append(json.dumps(response.parsed.model_dump(mode="json"), ensure_ascii=False))
        elif isinstance(response.parsed, (dict, list)):
            parts.append(json.dumps(response.parsed, ensure_ascii=False, default=str))
        else:
            parts.append(str(response.parsed))
    return "\n".join(parts) if parts else None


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


def _alloc_unique_subtask_id(raw_id: str, used_ids: set[str]) -> str:
    base = raw_id.strip() or "task"
    candidate = base
    suffix = 1
    while candidate in used_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _dag_can_reach(adj: dict[str, list[str]], start: str, target: str) -> bool:
    if start == target:
        return True
    visited: set[str] = {start}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in adj.get(node, ()):
            if nxt == target:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)
_VI_UNACCENTED_STATUTORY_RE = re.compile(
    r"\b(?:vi\s+dien\s+tu|han\s+muc|du\s+lieu\s+ca\s+nhan|trung\s+gian\s+thanh\s+toan|"
    r"muc\s+phat|xu\s+phat|vi\s+pham|quy\s+dinh|xuyen\s+bien\s+gioi|danh\s+gia\s+tac\s+dong|"
    r"giay\s+phep|ngan\s+hang|thanh\s+toan|nap\s+tien|rut\s+tien|tra\s+lai|so\s+du|"
    r"doanh\s+nghiep|ho\s+kinh\s+doanh|hieu\s+luc|chuyen\s+tiep|dieu\s+\d+|khoan\s+\d+|"
    r"thong\s+tu|nghi\s+dinh|luat\s+bao\s+ve|\bv76\b|\bl91\b)\b"
)
_EN_PROSE_WORD_RE = re.compile(
    r"\b(?:the|for|of|with|from|under|whether|through|between|within|without|into|"
    r"rules?|regulations?|regulatory|statutory|monthly|maximum|minimum|administrative|"
    r"unlawful|transfer|personal|payments?|providers?|intermediary|accounts?|balances?|"
    r"amounts?|individual|users?|acceptors?|customers?|obligations?|exemptions?)\b",
    re.IGNORECASE,
)


def _is_english_only_legal_query(query_text: str) -> bool:
    if _VI_DIACRITIC_RE.search(unicodedata.normalize("NFC", query_text)):
        return False
    if _VI_UNACCENTED_STATUTORY_RE.search(_fold_ascii(query_text)):
        return False
    return len(_EN_PROSE_WORD_RE.findall(query_text)) >= 2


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
    explicit_ids = {rid.lower() for rid in _RECEIPT_ID_INLINE_RE.findall(cleaned)}
    kept_entries: list[tuple[SubTask, list[str]]] = []
    used_ids: set[str] = set()
    id_map: dict[str, str] = {}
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
            if explicit_ids and rid.lower() not in explicit_ids:
                continue
            sid = _alloc_unique_subtask_id(task.subtask_id, used_ids)
            id_map.setdefault(task.subtask_id, sid)
            kept_entries.append(
                (
                    SubTask(
                        subtask_id=sid,
                        agent="receipt",
                        tool="receipt_get",
                        args={"receipt_id": rid},
                    ),
                    list(task.depends_on),
                )
            )
        elif task.agent == "legal":
            if task.tool != "legal_lookup" or legal_count >= 3:
                continue
            raw_q = task.args.get("query")
            q_text = raw_q.strip() if isinstance(raw_q, str) else ""
            if _is_english_only_legal_query(q_text) and not _is_english_only_legal_query(cleaned):
                rejected_agents.add("legal")
                continue
            if not (MIN_QUERY_LENGTH <= len(q_text) <= MAX_QUERY_LENGTH) or is_personal_case_query(
                q_text
            ):
                rewritten = build_legal_subqueries(
                    q_text or cleaned,
                    max_queries=1,
                    remaining_step_budget=1,
                )
                q_text = (
                    rewritten[0] if rewritten else _rewrite_generic_legal_query(q_text or cleaned)
                )
            top_k = MAX_TOP_K
            legal_count += 1
            sid = _alloc_unique_subtask_id(task.subtask_id, used_ids)
            id_map.setdefault(task.subtask_id, sid)
            kept_entries.append(
                (
                    SubTask(
                        subtask_id=sid,
                        agent="legal",
                        tool="legal_lookup",
                        args={"query": q_text, "top_k": top_k},
                    ),
                    list(task.depends_on),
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
            sid = _alloc_unique_subtask_id(task.subtask_id, used_ids)
            id_map.setdefault(task.subtask_id, sid)
            kept_entries.append(
                (
                    SubTask(
                        subtask_id=sid,
                        agent="bi",
                        tool=task.tool,
                        args=canonical,
                    ),
                    list(task.depends_on),
                )
            )

    # Preserve valid DAG depends_on edges mapped onto kept subtask_ids while keeping acyclicity.
    kept_ids = {st.subtask_id for st, _ in kept_entries}
    adj: dict[str, list[str]] = {sid: [] for sid in kept_ids}
    sanitized_tasks: list[SubTask] = []
    for st, raw_deps in kept_entries:
        valid_deps: list[str] = []
        for raw_dep in raw_deps:
            mapped_dep = id_map.get(raw_dep)
            if (
                mapped_dep is None
                or mapped_dep not in kept_ids
                or mapped_dep == st.subtask_id
                or mapped_dep in valid_deps
            ):
                continue
            # Adding execution edge mapped_dep -> st.subtask_id is acyclic iff st cannot reach dep.
            if _dag_can_reach(adj, st.subtask_id, mapped_dep):
                continue
            adj[mapped_dep].append(st.subtask_id)
            valid_deps.append(mapped_dep)
        sanitized_tasks.append(
            st.model_copy(update={"depends_on": valid_deps}) if valid_deps else st
        )

    # Ensure every authorized agent has coverage; an agent whose LLM subtask was rejected
    # also gets the deterministic subtasks it does not already have.
    present_agents = {t.agent for t in sanitized_tasks}
    for fb_task in fallback.subtasks:
        if len(sanitized_tasks) >= 8:
            break
        if fb_task.agent in present_agents and fb_task.agent not in rejected_agents:
            continue
        if fb_task.agent == "legal" and sum(1 for t in sanitized_tasks if t.agent == "legal") >= 3:
            continue
        if any(t.tool == fb_task.tool and t.args == fb_task.args for t in sanitized_tasks):
            continue
        subtask_id = _alloc_unique_subtask_id(fb_task.subtask_id, used_ids)
        sanitized_tasks.append(fb_task.model_copy(update={"subtask_id": subtask_id}))

    # Restore missing prior-year BI premise subtask for dpl_cross_border_penalty_cap.
    if (
        "bi" in allowed_agents
        and "legal" in allowed_agents
        and premises.violation_year is not None
        and "violation_year" not in premises.missing_premise_keys
        and _PENALTY_CUE_RE.search(_fold_ascii(cleaned))
    ):
        prior_year = premises.violation_year - 1
        prior_start = f"{prior_year:04d}-01-01"
        prior_end = f"{premises.violation_year:04d}-01-01"
        has_prior_year_bi = any(
            t.agent == "bi"
            and t.tool == "aggregate_metric"
            and t.args.get("start") == prior_start
            and t.args.get("end") == prior_end
            for t in sanitized_tasks
        )
        if not has_prior_year_bi:
            for fb_task in fallback.subtasks:
                if len(sanitized_tasks) >= 8:
                    break
                if fb_task.agent != "bi":
                    continue
                is_prior_agg = (
                    fb_task.tool == "aggregate_metric"
                    and fb_task.args.get("start") == prior_start
                    and fb_task.args.get("end") == prior_end
                )
                is_coverage_desc = fb_task.tool == "describe_dataset" and (
                    prior_year < 2025 or prior_year >= 2026
                )
                if not (is_prior_agg or is_coverage_desc):
                    continue
                if any(t.tool == fb_task.tool and t.args == fb_task.args for t in sanitized_tasks):
                    continue
                subtask_id = _alloc_unique_subtask_id(fb_task.subtask_id, used_ids)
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
        premises = extract_premises(query, attached_receipt_ids=attached_receipt_ids)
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

        raw_output_text = _serialize_llm_raw_output(response)
        draft = _parse_plan_draft(response)
        if draft is None:
            return DecompositionResult(
                plan=deterministic_plan,
                premises=premises,
                usage=response.usage,
                raw_output_text=raw_output_text,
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
            raw_output_text=raw_output_text,
        )


__all__ = [
    "BIDimension",
    "Decomposer",
    "DecompositionResult",
    "ExtractedPremises",
    "PaymentMethod",
    "extract_premises",
]
