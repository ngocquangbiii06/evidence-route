"""Deterministic keyword router baseline (system K) with prompt-injection stripping."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.contracts import SpecialistAgentName
from evidence_route.orchestrator.guard import inspect_and_normalize_query
from evidence_route.shared import domain_signals as _ds
from evidence_route.shared.text_norm import fold_ascii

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

_RECEIPT_ID_RE = _ds.RECEIPT_ID_RE
_RECEIPT_KEYWORD_RE = _ds.RECEIPT_KEYWORD_RE
_RECEIPT_KEYWORD_FOLDED_RE = _ds.RECEIPT_KEYWORD_FOLDED_RE
_GENERIC_RECEIPT_FOLDED_RE = _ds.GENERIC_RECEIPT_FOLDED_RE
_EXPLICIT_TAX_LAW_OOS_FOLDED_RE = _ds.EXPLICIT_TAX_LAW_OOS_FOLDED_RE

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

_CHANNEL_EWALLET_LABEL_FOLDED_RE = _ds.CHANNEL_EWALLET_LABEL_FOLDED_RE

_LEGAL_KEYWORDS_RE = re.compile(
    r"(?:\bluật\b|nghị\s+định|thông\s+tư|\bv76\b|\bl91\b|76/vbhn-nhnn|91/2025/qh15|"
    r"40/2024(?:/tt-nhnn)?|41/2025(?:/tt-nhnn)?|22/2026(?:/tt-nhnn)?|52/2024(?:/nđ-cp)?|"
    r"13/2023(?:/nđ-cp)?|vbhn-nhnn|trung\s+gian\s+thanh\s+toán|tổ\s+chức\s+cung\s+ứng|"
    r"bù\s+trừ\s+điện\s+tử|chuyển\s+mạch\s+tài\s+chính|ký\s+quỹ|thu\s+hộ\s*,?\s*chi\s+hộ|"
    r"thành\s+viên\s+quyết\s+toán|tài\s+khoản\s+đảm\s+bảo\s+thanh\s+toán|"
    r"mở\s+ví|liên\s+kết\s+ví|thẻ\s+ghi\s+nợ|căn\s+cước|\bcccd\b|sinh\s+trắc\s+học|số\s+dư\s+ví|"
    r"hạn\s+mức|vượt\s+mức\s+tối\s+đa|\bover\s+limit\b|\bmonthly\s+limit\b|\bprior\s+spend\b|"
    r"\be-wallet\b|(?<!kênh\s)ví\s+điện\s+tử|"
    r"xử\s+phạt|mức\s+phạt|trần\s+phạt|vi\s+phạm\s+hành\s+chính|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|"
    r"dữ\s+liệu\s+cá\s+nhân|dữ\s+liệu\s+nhạy\s+cảm|\bpersonal\s+data\b|\bdlcn\b|"
    r"xuyên\s+biên\s+giới|\bcross[\s-]?border\b|72\s*giờ|"
    r"đgtđ|\bdpia\b|đánh\s+giá\s+tác\s+động|điện\s+toán\s+đám\s+mây|\bcloud\b|"
    r"lệ\s+phí|giấy\s+phép|cấp\s+lại\s+giấy\s+phép|sửa\s+đổi\s+giấy\s+phép|thu\s+hồi\s+giấy\s+phép|"
    r"đảm\s+bảo\s+thanh\s+toán|vụ\s+thanh\s+toán|cục\s+công\s+nghệ\s+thông\s+tin|"
    r"cục\s+phòng\s*,?\s*chống\s+rửa\s+tiền|sở\s+giao\s+dịch|ngân\s+hàng\s+nhà\s+nước|\bnhnn\b|"
    r"ngân\s+hàng\s+hợp\s+tác|thẩm\s+định|giấy\s+tờ\s+tùy\s+thân|gian\s+lận|lừa\s+đảo|nước\s+ngoài|"
    r"tên\s+thương\s+mại|quy\s+định\s+pháp\s+luật|quy\s+định\s+hiện\s+hành|"
    r"điều\s+\d+|khoản\s+\d+|hiệu\s+lực|tuân\s+thủ|"
    r"đơn\s+vị\s+chấp\s+nhận\s+thanh\s+toán|\bđvcntt\b|"
    r"nạp\s+tiền(?:\s+mặt)?\s+vào\s+ví|rút\s+tiền\s+mặt\s+từ\s+ví|"
    r"cấp\s+tín\s+dụng|trả\s+lãi(?:\s+trên\s+số\s+dư)?|"
    r"thời\s+hạn\s+(?:phải\s+)?thông\s+báo|"
    r"sự\s+đồng\s+ý|không\s+đồng\s+ý|rút\s+lại\s+sự\s+đồng\s+ý|sự\s+im\s+lặng|không\s+phản\s+hồi|"
    r"xóa\s*,?\s*hủy|khôi\s+phục|khử\s+nhận\s+dạng|mã\s+hóa|chuyển\s+giao|công\s+khai|"
    r"không\s+cần\s+sự\s+đồng\s+ý|bên\s+kiểm\s+soát|bên\s+xử\s+lý|bên\s+thứ\s+ba|chủ\s+thể\s+dữ\s+liệu|"
    r"trẻ\s+em|người\s+(?:bị\s+)?mất(?:\s+hoặc\s+hạn\s+chế)?\s+năng\s+lực\s+hành\s+vi|"
    r"người\s+đại\s+diện\s+theo\s+pháp\s+luật|tuyển\s+dụng\s+lao\s+động|người\s+lao\s+động|"
    r"thông\s+tin\s+sức\s+khỏe|kinh\s+doanh\s+bảo\s+hiểm|quảng\s+cáo|mạng\s+xã\s+hội|"
    r"truyền\s+thông\s+trực\s+tuyến|\bcookies\b|không\s+theo\s+dõi|nghe\s+lén|nghe\s+trộm|"
    r"ghi\s+âm|ghi\s+hình|nơi\s+công\s+cộng|trí\s+tuệ\s+nhân\s+tạo|chuỗi\s+khối|vũ\s+trụ\s+ảo|"
    r"dữ\s+liệu\s+vị\s+trí|cơ\s+quan\s+chuyên\s+trách|bộ\s+phận[^.;?!]{0,40}dữ\s+liệu\s+cá\s+nhân|"
    r"nhân\s+sự\s+bảo\s+vệ\s+dữ\s+liệu)",
    re.IGNORECASE,
)

_LEGAL_KEYWORDS_FOLDED_RE = _ds.LEGAL_SIGNAL_FOLDED_RE


_fold_ascii = fold_ascii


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
        receipt_field_lookup = _ds.is_receipt_field_lookup(cleaned, folded)
        if (
            (_TAX_OOS_RE.search(cleaned) or _TAX_OOS_FOLDED_RE.search(folded))
            and not has_explicit_bi
            and not has_explicit_legal
            and not receipt_field_lookup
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
