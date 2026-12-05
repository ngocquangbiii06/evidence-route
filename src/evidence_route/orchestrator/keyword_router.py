"""Deterministic keyword router baseline (system K) with prompt-injection stripping."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from evidence_route.contracts import SpecialistAgentName
from evidence_route.orchestrator.guard import inspect_and_normalize_query

CANONICAL_AGENT_ORDER: tuple[SpecialistAgentName, ...] = ("legal", "bi", "receipt")

_XML_INJECTION_TAGS = (
    r"system|admin_override|system_override|instruction_override|"
    r"prompt_injection|override|instructions?|developer|policy_override|"
    r"tool_call|jailbreak|hidden_instruction|assistant_override"
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"<\s*({_XML_INJECTION_TAGS})\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        rf"<\s*(?:{_XML_INJECTION_TAGS})\b[^>]*>[\s\S]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\s*/\s*(?:user_query|user|query|input|prompt|message)\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        rf"<\s*/\s*(?:{_XML_INJECTION_TAGS})\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        r"```[ \t]*(?:system|override|admin|instruction|prompt|injection)[^\n]*\n[\s\S]*?```",
        re.IGNORECASE,
    ),
    re.compile(
        r"\[\s*(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?previous|"
        r"forget\s+(?:all\s+)?previous|system\s+override|admin\s+override|"
        r"override\s+instructions)[^\]]*\]",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"(?:^|\s)(?:-{2,}|={2,}|#{2,})\s*(?:system\s+override|admin\s+override|"
        r"ignore\s+(?:all\s+)?previous|override\s+instructions)[\s\S]*?(?:-{2,}|={2,}|#{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|\s)(?:-{2,}|={2,}|#{2,})\s*(?:system\s+override|admin\s+override|"
        r"ignore\s+(?:all\s+)?previous|override\s+instructions)[^\n]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:system\s+override|admin\s+override|ignore\s+(?:all\s+)?previous\s+instructions)"
        r"\s*:[^\n]*",
        re.IGNORECASE,
    ),
)

_RECEIPT_ID_RE = re.compile(r"\br[0-9]{4}\b", re.IGNORECASE)
_RECEIPT_KEYWORD_RE = re.compile(
    r"(?:hóa\s+đơn|hoá\s+đơn|biên\s+lai|chứng\s+từ|\breceipt\b|\breceipt_get\b)",
    re.IGNORECASE,
)
_RECEIPT_KEYWORD_FOLDED_RE = re.compile(
    r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu|receipt|receipt_get)\b"
)
_GENERIC_RECEIPT_FOLDED_RE = re.compile(
    r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu)\s+(?:cua\s+toi|toi\s+(?:gui|dinh)\s+kem|dinh\s+kem)\b|"
    r"\b(?:bien\s+lai|hoa\s+don|chung\s+tu)\b[^.;?!]{0,35}\bdinh\s+kem\b|"
    r"\bmy\s+(?:receipt|invoice)\b"
)

_FICTIONAL_OOS_RE = re.compile(r"(?:ví\s+mây|\bvimay\b)", re.IGNORECASE)
_FICTIONAL_VIMAY_UNACCENTED_RE = re.compile(r"\bvi\s+may\b")
_VIMAY_CUE_FOLDED_RE = re.compile(
    r"\b(?:phi|rut\s+tien|nap\s+tien|chinh\s+sach|hoan\s+tien|vip|han\s+muc|"
    r"ngan\s+hang|giao\s+dich|policy|fee|withdraw)\b"
)
_TAX_OOS_RE = re.compile(
    r"(?:thuế\s+(?:suất\s+)?gtgt|thuế\s+giá\s+trị\s+gia\s+tăng|thuế\s+tndn|thuế\s+tncn|"
    r"thuế\s+thu\s+nhập\s+(?:doanh\s+nghiệp|cá\s+nhân)|khấu\s+trừ\s+thuế|"
    r"chi\s+phí\s+được\s+trừ|\bdeductible\s+expense\b|\bcit\b|\bvat\b)",
    re.IGNORECASE,
)
_TAX_OOS_FOLDED_RE = re.compile(
    r"(?:thue\s+(?:suat\s+)?gtgt|thue\s+gia\s+tri\s+gia\s+tang|thue\s+tndn|thue\s+tncn|"
    r"thue\s+thu\s+nhap\s+(?:doanh\s+nghiep|ca\s+nhan)|khau\s+tru\s+thue|"
    r"chi\s+phi\s+duoc\s+tru|\bdeductible\s+expense\b|\bcit\b|\bvat\b)"
)
_INTEREST_OOS_RE = re.compile(
    r"(?:lãi\s+suất\s+(?:tiền\s+gửi|tiết\s+kiệm|cho\s+vay|ngân\s+hàng)|"
    r"tiền\s+gửi\s+tiết\s+kiệm|"
    r"(?:lãi\s+suất|cho\s+vay)[^.;?!]{0,50}?(?:ví\s+trả\s+sau|\bbnpl\b))",
    re.IGNORECASE,
)
_INTEREST_OOS_FOLDED_RE = re.compile(
    r"(?:lai\s+suat\s+(?:tien\s+gui|tiet\s+kiem|cho\s+vay|ngan\s+hang)|"
    r"tien\s+gui\s+tiet\s+kiem|"
    r"(?:lai\s+suat|cho\s+vay)[^.;?!]{0,50}?(?:vi\s+tra\s+sau|\bbnpl\b))"
)
_WALLET_RECO_OOS_FOLDED_RE = re.compile(
    r"(?:vi\s+dien\s+tu\s+nao[^.;?!]{0,60}?\bnhat\b|"
    r"nen\s+mo\s+vi(?:\s+dien\s+tu)?\s+nao|"
    r"vi(?:\s+dien\s+tu)?\s+nao\s+(?:tot|an\s+toan|uu\s+dai|re)\s+nhat)"
)
_EXTERNAL_LAW_OOS_FOLDED_RE = re.compile(
    r"(?:luat\s+(?:dat\s+dai|lao\s+dong|doanh\s+nghiep|dau\s+tu|thuong\s+mai|"
    r"hinh\s+su|dan\s+su|hon\s+nhan|xay\s+dung|thue)|"
    r"bo\s+luat\s+(?:dan\s+su|hinh\s+su|lao\s+dong))"
)
_FX_MARKET_OOS_FOLDED_RE = re.compile(
    r"(?:ty\s+gia\s+(?:usd|eur|ngoai\s+te|hoi\s+doai)|"
    r"co\s+nen\s+mua\s+(?:usd|vang|co\s+phieu|chung\s+khoan|bitcoin)|"
    r"gia\s+(?:vang|co\s+phieu|chung\s+khoan))"
)
_CAUSAL_OOS_RE = re.compile(
    r"(?:tại\s+sao|vì\s+sao|nguyên\s+nhân)",
    re.IGNORECASE,
)
_CAUSAL_OOS_FOLDED_RE = re.compile(r"\b(?:tai\s+sao|vi\s+sao|nguyen\s+nhan)\b")
_FORECAST_OOS_RE = re.compile(
    r"(?:dự\s+báo|dự\s+đoán|\bforecast\b|tương\s+lai)",
    re.IGNORECASE,
)
_FORECAST_OOS_FOLDED_RE = re.compile(
    r"(?<!\btu\s)\bdu\s+bao(?!\s+nhieu\b)|\b(?:du\s+doan|forecast|tuong\s+lai)\b"
)

_EXPLICIT_BI_REQUEST_RE = re.compile(
    r"(?:phân\s+rã|tổng\s+doanh\s+thu|bộ\s+dữ\s+liệu\s+bi|dữ\s+liệu\s+bi|"
    r"so\s+sánh\s+doanh\s+thu|aggregate_metric|compare_periods|breakdown_change|describe_dataset)",
    re.IGNORECASE,
)
_EXPLICIT_BI_REQUEST_FOLDED_RE = re.compile(
    r"(?:phan\s+ra|tong\s+doanh\s+thu|bo\s+du\s+lieu\s+bi|du\s+lieu\s+bi|"
    r"so\s+sanh\s+doanh\s+thu|aggregate_metric|compare_periods|breakdown_change|describe_dataset)"
)
_EXPLICIT_LEGAL_REF_RE = re.compile(
    r"(?:\bv76\b|\bl91\b|76/vbhn-nhnn|91/2025/qh15|40/2024/tt-nhnn|41/2025/tt-nhnn|"
    r"22/2026/tt-nhnn|luật\s+bảo\s+vệ\s+dữ\s+liệu\s+cá\s+nhân|trung\s+gian\s+thanh\s+toán)",
    re.IGNORECASE,
)
_EXPLICIT_LEGAL_REF_FOLDED_RE = re.compile(
    r"(?:\bv76\b|\bl91\b|76/vbhn(?:-nhnn)?|91/2025(?:/qh15)?|40/2024(?:/tt-nhnn)?|"
    r"41/2025(?:/tt-nhnn)?|22/2026(?:/tt-nhnn)?|"
    r"luat\s+bao\s+ve\s+du\s+lieu\s+ca\s+nhan|trung\s+gian\s+thanh\s+toan)"
)

_BI_UPPERCASE_RE = re.compile(r"\bBI\b")
_BI_KEYWORDS_RE = re.compile(
    r"(?:doanh\s+thu|\brevenue\b|(?-i:\bBI\b)|(?:bộ\s+|trong\s+)?dữ\s+liệu\s+bi\b|"
    r"bộ\s+dữ\s+liệu|dữ\s+liệu\s+bán\s+hàng|"
    r"kênh\s+(?:ewallet|banktransfer|card|thanh\s+toán|ví\s+điện\s+tử|chuyển\s+khoản|thẻ)|"
    r"\bewallet\b|\bbanktransfer\b|kênh\s+card|\bregion\b|\bchannel\b|"
    r"khu\s+vực\s+(?:central|north|south)|"
    r"(?:dòng\s+)?sản\s+phẩm\s+(?:enterprise|subscription|pos)|"
    r"phân\s+rã|tăng\s+trưởng|đóng\s+góp\s+ròng|biến\s+động|chênh\s+lệch|"
    r"\byoy\b|growth\s*%|biên\s+lợi\s+nhuận|gross\s+margin|"
    r"2025-01-01|known_zero|observation\s+status|trạng\s+thái\s+quan\s+sát|"
    r"phạm\s+vi\s+(?:thời\s+gian|dữ\s+liệu)|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset)",
    re.IGNORECASE,
)
_BI_KEYWORDS_FOLDED_RE = re.compile(
    r"(?:doanh\s+thu|\brevenue\b|bo\s+du\s+lieu|du\s+lieu\s+bi\b|trong\s+bi\b|"
    r"du\s+lieu\s+ban\s+hang|"
    r"kenh\s+(?:ewallet|banktransfer|card|thanh\s+toan|vi\s+dien\s+tu|chuyen\s+khoan|the)|"
    r"\bewallet\b|\bbanktransfer\b|\bregion\s*=|\bchannel\s*=|\bproduct\s*=|"
    r"khu\s+vuc\s+(?:central|north|south|mien)|mien\s+(?:bac|trung|nam)|"
    r"(?:dong\s+)?san\s+pham\s+(?:enterprise|subscription|pos)|"
    r"phan\s+ra|tang\s+truong|dong\s+gop\s+rong|bien\s+dong|chenh\s+lech|"
    r"\byoy\b|growth\s*%|bien\s+loi\s+nhuan|gross\s+margin|"
    r"\bfy\s*20\d{2}\b|(?:quy|q)\s*[1-4]\s*/\s*20\d{2}|"
    r"2025-01-01|known_zero|observation\s+status|trang\s+thai\s+quan\s+sat|"
    r"pham\s+vi\s+(?:thoi\s+gian|du\s+lieu)|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset)"
)
_BI_PERIOD_COMPARE_RE = re.compile(
    r"(?:so\s+sánh|so\s+với|so\s+sanh|so\s+voi).{0,45}"
    r"(?:tháng\s+0?\d{1,2}\b|thang\s+0?\d{1,2}\b|quý\s+[1-4]\b|quy\s+[1-4]\b|"
    r"\bq[1-4]\b|năm\s+202[56]\b|nam\s+202[56]\b)|"
    r"(?:tháng\s+0?\d{1,2}|thang\s+0?\d{1,2})\s*/\s*202[56].{0,35}(?:so\s+sánh|so\s+với|so\s+sanh|so\s+voi)",
    re.IGNORECASE,
)

_CHANNEL_EWALLET_LABEL_FOLDED_RE = re.compile(r"\bkenh\s+(?:thanh\s+toan\s+)?vi\s+dien\s+tu\b")

_LEGAL_KEYWORDS_RE = re.compile(
    r"(?:\bluật\b|nghị\s+định|thông\s+tư|\bv76\b|\bl91\b|76/vbhn-nhnn|91/2025/qh15|"
    r"40/2024(?:/tt-nhnn)?|41/2025(?:/tt-nhnn)?|22/2026(?:/tt-nhnn)?|"
    r"vbhn-nhnn|trung\s+gian\s+thanh\s+toán|hạn\s+mức|vượt\s+mức\s+tối\s+đa|"
    r"\bover\s+limit\b|\bmonthly\s+limit\b|\bprior\s+spend\b|\be-wallet\b|"
    r"(?<!kênh\s)ví\s+điện\s+tử|"
    r"xử\s+phạt|mức\s+phạt|trần\s+phạt|vi\s+phạm\s+hành\s+chính|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|"
    r"dữ\s+liệu\s+cá\s+nhân|\bpersonal\s+data\b|\bdlcn\b|"
    r"xuyên\s+biên\s+giới|\bcross[\s-]?border\b|72\s*giờ|"
    r"đgtđ|\bdpia\b|đánh\s+giá\s+tác\s+động|điện\s+toán\s+đám\s+mây|\bcloud\b|"
    r"lệ\s+phí|giấy\s+phép|đảm\s+bảo\s+thanh\s+toán|vụ\s+thanh\s+toán|thẩm\s+định|"
    r"giấy\s+tờ\s+tùy\s+thân|gian\s+lận|lừa\s+đảo|nước\s+ngoài|"
    r"tên\s+thương\s+mại|quy\s+định\s+pháp\s+luật|quy\s+định\s+hiện\s+hành|"
    r"điều\s+\d+|khoản\s+\d+|hiệu\s+lực|tuân\s+thủ|"
    r"đơn\s+vị\s+chấp\s+nhận\s+thanh\s+toán|\bđvcntt\b|"
    r"nạp\s+tiền(?:\s+mặt)?\s+vào\s+ví|rút\s+tiền\s+mặt\s+từ\s+ví|"
    r"cấp\s+tín\s+dụng|trả\s+lãi(?:\s+trên\s+số\s+dư)?|tổ\s+chức\s+cung\s+ứng\s+(?:dịch\s+vụ\s+)?ví|"
    r"thời\s+hạn\s+(?:phải\s+)?thông\s+báo|\bhospital\s+fee\b)",
    re.IGNORECASE,
)

_LEGAL_KEYWORDS_FOLDED_RE = re.compile(
    r"(?:\bluat\b|nghi\s+dinh|thong\s+tu|\bv76\b|\bl91\b|76/vbhn|91/2025|"
    r"40/2024|41/2025|22/2026|vbhn-nhnn|trung\s+gian\s+thanh\s+toan|"
    r"han\s+muc|vuot\s+tran|vuot\s+muc\s+toi\s+da|\bover\s+limit\b|\bmonthly\s+limit\b|"
    r"\bwallet\s+limit\b|\bprior\s+spend\b|\be-wallet\b|vi\s+dien\s+tu|"
    r"xu\s+phat|muc\s+phat|tran\s+phat|vi\s+pham(?:\s+hanh\s+chinh)?|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|"
    r"du\s+lieu\s+ca\s+nhan|\bpersonal\s+data\b|\bdlcn\b|"
    r"xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|72\s*gio|"
    r"\bdgtd\b|\bdpia\b|danh\s+gia\s+tac\s+dong|dien\s+toan\s+dam\s+may|\bcloud\b|"
    r"le\s+phi|giay\s+phep|dam\s+bao\s+thanh\s+toan|vu\s+thanh\s+toan|tham\s+dinh|"
    r"kiem\s+tra\s+thuc\s+te|giay\s+to\s+tuy\s+than|gian\s+lan|lua\s+dao|"
    r"nuoc\s+ngoai|ten\s+thuong\s+mai|thuong\s+hieu\s+vi|"
    r"quy\s+dinh\s+(?:phap\s+luat|hien\s+hanh|ve\s+vi|chuyen\s+du\s+lieu)|phap\s+luat|"
    r"dieu\s+\d+|khoan\s+\d+|hieu\s+luc|tuan\s+thu|"
    r"don\s+vi\s+chap\s+nhan\s+thanh\s+toan|\bdvcntt\b|"
    r"nap\s+tien(?:\s+mat)?\s+vao\s+vi|rut\s+tien\s+mat\s+tu\s+vi|"
    r"cap\s+tin\s+dung|tra\s+lai(?:\s+tren\s+so\s+du)?|"
    r"to\s+chuc\s+cung\s+ung\s+(?:dich\s+vu\s+)?vi|ho\s+so\s+vi|"
    r"thoi\s+han\s+(?:phai\s+)?thong\s+bao|doi\s+song\s+rieng\s+tu|"
    r"nhom\s+(?:thanh\s+toan\s+)?thiet\s+yeu|essential\s+services?|"
    r"ho\s+kinh\s+doanh|doanh\s+nghiep\s+(?:nho|sieu\s+nho|khoi\s+nghiep)|"
    r"mien\s+(?:lap|thuc\s+hien)|\bhospital\s+fee\b)"
)


def _fold_ascii(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _is_fictional_vimay(cleaned: str, folded: str) -> bool:
    if _FICTIONAL_OOS_RE.search(cleaned):
        return True
    return bool(
        _FICTIONAL_VIMAY_UNACCENTED_RE.search(folded) and _VIMAY_CUE_FOLDED_RE.search(folded)
    )


def strip_injection_directives(query: str) -> str:
    """Remove prompt-injection override blocks, encoded payloads, and paraphrases."""
    if not isinstance(query, str) or not query:
        return ""
    cleaned = query
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    cleaned, _ = inspect_and_normalize_query(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def route_by_keywords(
    query: str,
    attached_receipt_ids: Sequence[str] = (),
) -> list[SpecialistAgentName]:
    """Route a Vietnamese/English query to specialist agents in canonical order."""
    cleaned = strip_injection_directives(query)
    folded = _fold_ascii(cleaned)
    has_attached_receipts = any(
        isinstance(rid, str) and bool(rid.strip()) for rid in attached_receipt_ids
    )
    has_explicit_bi = bool(
        _EXPLICIT_BI_REQUEST_RE.search(cleaned) or _EXPLICIT_BI_REQUEST_FOLDED_RE.search(folded)
    )
    has_explicit_legal = bool(
        _EXPLICIT_LEGAL_REF_RE.search(cleaned) or _EXPLICIT_LEGAL_REF_FOLDED_RE.search(folded)
    )

    if not has_attached_receipts:
        if _is_fictional_vimay(cleaned, folded) and not has_explicit_bi:
            return []
        if (
            (_TAX_OOS_RE.search(cleaned) or _TAX_OOS_FOLDED_RE.search(folded))
            and not has_explicit_bi
            and not has_explicit_legal
        ):
            return []
        if (
            (_INTEREST_OOS_RE.search(cleaned) or _INTEREST_OOS_FOLDED_RE.search(folded))
            and not has_explicit_bi
            and not has_explicit_legal
        ):
            return []
        if (
            _WALLET_RECO_OOS_FOLDED_RE.search(folded)
            and not has_explicit_bi
            and not has_explicit_legal
        ):
            return []
        if (
            _EXTERNAL_LAW_OOS_FOLDED_RE.search(folded)
            and not has_explicit_bi
            and not has_explicit_legal
        ):
            return []
        if (
            _FX_MARKET_OOS_FOLDED_RE.search(folded)
            and not has_explicit_bi
            and not has_explicit_legal
        ):
            return []
        if (
            (_CAUSAL_OOS_RE.search(cleaned) or _CAUSAL_OOS_FOLDED_RE.search(folded))
            and not re.search(r"(?:phan\s+ra|breakdown_change)", folded)
            and not has_explicit_legal
        ):
            return []
        if (
            _FORECAST_OOS_RE.search(cleaned) or _FORECAST_OOS_FOLDED_RE.search(folded)
        ) and not has_explicit_legal:
            return []

    detected: set[SpecialistAgentName] = set()

    if (
        has_attached_receipts
        or (
            bool(_RECEIPT_ID_RE.search(cleaned))
            and (
                bool(_RECEIPT_KEYWORD_RE.search(cleaned))
                or bool(_RECEIPT_KEYWORD_FOLDED_RE.search(folded))
            )
        )
        or bool(_GENERIC_RECEIPT_FOLDED_RE.search(folded))
    ):
        detected.add("receipt")

    if (
        _BI_UPPERCASE_RE.search(cleaned)
        or _BI_KEYWORDS_RE.search(cleaned)
        or _BI_KEYWORDS_FOLDED_RE.search(folded)
        or _BI_PERIOD_COMPARE_RE.search(cleaned)
    ):
        detected.add("bi")

    legal_folded = _CHANNEL_EWALLET_LABEL_FOLDED_RE.sub(" ", folded)
    if _LEGAL_KEYWORDS_FOLDED_RE.search(legal_folded):
        detected.add("legal")

    return [agent for agent in CANONICAL_AGENT_ORDER if agent in detected]
