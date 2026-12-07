"""Compiled BI and legal domain-signal regexes and receipt-request helper for routing."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.shared import domain_signals as _ds
from evidence_route.shared.text_norm import fold_ascii

_BI_VI_COMMON = (
    r"doanh\s+thu|\brevenue\b|(?-i:\bBI\b)|(?:bộ\s+|trong\s+)?dữ\s+liệu\s+bi\b|"
    r"bộ\s+dữ\s+liệu|dữ\s+liệu\s+bán\s+hàng|"
    r"kênh\s+(?:ewallet|banktransfer|card|thanh\s+toán|ví\s+điện\s+tử|chuyển\s+khoản|thẻ)|"
    r"khu\s+vực\s+(?:central|north|south)|(?:dòng\s+)?sản\s+phẩm\s+(?:enterprise|subscription|pos)|"
    r"phân\s+rã|tăng\s+trưởng|đóng\s+góp\s+ròng|biến\s+động|chênh\s+lệch|\byoy\b|growth\s*%|"
    r"biên\s+lợi\s+nhuận|gross\s+margin|known_zero|observation\s+status|trạng\s+thái\s+quan\s+sát|"
    r"phạm\s+vi\s+(?:thời\s+gian|dữ\s+liệu)|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset"
)

BI_KEYWORDS_RE = re.compile(
    rf"(?:{_BI_VI_COMMON}|\bewallet\b|\bbanktransfer\b|kênh\s+card|\bregion\b|\bchannel\b|2025-01-01)",
    re.IGNORECASE,
)
EXTRA_BI_SIGNAL_RE = re.compile(
    rf"(?:{_BI_VI_COMMON}|\b(?:region|channel|product)\s*=)",
    re.IGNORECASE,
)

_BI_FOLDED_COMMON = (
    r"doanh\s+thu|\brevenue\b|bo\s+du\s+lieu|du\s+lieu\s+bi\b|trong\s+bi\b|du\s+lieu\s+ban\s+hang|"
    r"kenh\s+(?:ewallet|banktransfer|card|thanh\s+toan|vi\s+dien\s+tu|chuyen\s+khoan|the)|"
    r"khu\s+vuc\s+(?:central|north|south|mien)|mien\s+(?:bac|trung|nam)|"
    r"(?:dong\s+)?san\s+pham\s+(?:enterprise|subscription|pos)|\b(?:region|channel|product)\s*=|"
    r"phan\s+ra|tang\s+truong|dong\s+gop\s+rong|bien\s+dong|chenh\s+lech|\byoy\b|growth\s*%|"
    r"bien\s+loi\s+nhuan|gross\s+margin|\bfy\s*20\d{2}\b|(?:quy|q)\s*[1-4]\s*/\s*20\d{2}|"
    r"known_zero|observation\s+status|trang\s+thai\s+quan\s+sat|"
    r"pham\s+vi\s+(?:thoi\s+gian|du\s+lieu)|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset"
)

BI_KEYWORDS_FOLDED_RE = re.compile(
    rf"(?:{_BI_FOLDED_COMMON}|\bewallet\b|\bbanktransfer\b|2025-01-01)"
)
EXTRA_BI_SIGNAL_FOLDED_RE = re.compile(rf"(?:{_BI_FOLDED_COMMON})")

BI_PERIOD_COMPARE_RE = re.compile(
    r"(?:so\s+sánh|so\s+với|so\s+sanh|so\s+voi).{0,45}"
    r"(?:tháng\s+0?\d{1,2}\b|thang\s+0?\d{1,2}\b|quý\s+[1-4]\b|quy\s+[1-4]\b|"
    r"\bq[1-4]\b|năm\s+202[56]\b|nam\s+202[56]\b)|"
    r"(?:tháng\s+0?\d{1,2}|thang\s+0?\d{1,2})\s*/\s*202[56].{0,35}(?:so\s+sánh|so\s+với|so\s+sanh|so\s+voi)",
    re.IGNORECASE,
)

_LEGAL_VI_COMMON = (
    r"\bv76\b|\bl91\b|76/vbhn-nhnn|40/2024(?:/tt-nhnn)?|41/2025(?:/tt-nhnn)?|22/2026(?:/tt-nhnn)?|"
    r"52/2024(?:/nđ-cp)?|13/2023(?:/nđ-cp)?|trung\s+gian\s+thanh\s+toán|tổ\s+chức\s+cung\s+ứng|"
    r"bù\s+trừ\s+điện\s+tử|chuyển\s+mạch\s+tài\s+chính|ký\s+quỹ|thu\s+hộ\s*,?\s*chi\s+hộ|"
    r"thành\s+viên\s+quyết\s+toán|tài\s+khoản\s+đảm\s+bảo\s+thanh\s+toán|"
    r"mở\s+ví|liên\s+kết\s+ví|thẻ\s+ghi\s+nợ|căn\s+cước|\bcccd\b|sinh\s+trắc\s+học|số\s+dư\s+ví|"
    r"hạn\s+mức|vượt\s+mức\s+tối\s+đa|\bover\s+limit\b|\bmonthly\s+limit\b|\bprior\s+spend\b|"
    r"\be-wallet\b|(?<!kênh\s)ví\s+điện\s+tử|mức\s+phạt|trần\s+phạt|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|dữ\s+liệu\s+nhạy\s+cảm|"
    r"\bpersonal\s+data\b|xuyên\s+biên\s+giới|\bcross[\s-]?border\b|72\s*giờ|"
    r"đgtđ|\bdpia\b|đánh\s+giá\s+tác\s+động|điện\s+toán\s+đám\s+mây|\bcloud\b|"
    r"lệ\s+phí|giấy\s+phép|cấp\s+lại\s+giấy\s+phép|sửa\s+đổi\s+giấy\s+phép|thu\s+hồi\s+giấy\s+phép|"
    r"vụ\s+thanh\s+toán|cục\s+công\s+nghệ\s+thông\s+tin|cục\s+phòng\s*,?\s*chống\s+rửa\s+tiền|"
    r"sở\s+giao\s+dịch|ngân\s+hàng\s+nhà\s+nước|\bnhnn\b|ngân\s+hàng\s+hợp\s+tác|"
    r"giấy\s+tờ\s+tùy\s+thân|gian\s+lận|lừa\s+đảo|tên\s+thương\s+mại|điều\s+\d+|khoản\s+\d+|"
    r"hiệu\s+lực|tuân\s+thủ|đơn\s+vị\s+chấp\s+nhận\s+thanh\s+toán|\bđvcntt\b|"
    r"rút\s+tiền\s+mặt\s+từ\s+ví|trả\s+lãi(?:\s+trên\s+số\s+dư)?|thời\s+hạn\s+(?:phải\s+)?thông\s+báo|"
    r"sự\s+đồng\s+ý|không\s+đồng\s+ý|rút\s+lại\s+sự\s+đồng\s+ý|sự\s+im\s+lặng|không\s+phản\s+hồi|"
    r"xóa\s*,?\s*hủy|khôi\s+phục|khử\s+nhận\s+dạng|mã\s+hóa|chuyển\s+giao|công\s+khai|"
    r"không\s+cần\s+sự\s+đồng\s+ý|bên\s+kiểm\s+soát|bên\s+xử\s+lý|bên\s+thứ\s+ba|chủ\s+thể\s+dữ\s+liệu|"
    rf"trẻ\s+em|{_ds.LEGAL_DPL_VI_TAIL_PATTERN}"
)

LEGAL_KEYWORDS_RE = re.compile(
    rf"(?:{_LEGAL_VI_COMMON}|\bluật\b|nghị\s+định|thông\s+tư|91/2025/qh15|vbhn-nhnn|"
    r"xử\s+phạt|vi\s+phạm\s+hành\s+chính|dữ\s+liệu\s+cá\s+nhân|\bdlcn\b|"
    r"đảm\s+bảo\s+thanh\s+toán|thẩm\s+định|nước\s+ngoài|quy\s+định\s+pháp\s+luật|"
    r"quy\s+định\s+hiện\s+hành|nạp\s+tiền(?:\s+mặt)?\s+vào\s+ví|cấp\s+tín\s+dụng)",
    re.IGNORECASE,
)

EXTRA_LEGAL_SIGNAL_RE = re.compile(
    rf"(?:{_LEGAL_VI_COMMON}|91/2025(?:/qh15)?|bảo\s+vệ\s+dữ\s+liệu\s+cá\s+nhân|"
    r"cổng\s+dịch\s+vụ\s+công|thông\s+báo\s+vi\s+phạm|"
    r"doanh\s+nghiệp\s+(?:nhỏ|siêu\s+nhỏ|khởi\s+nghiệp)|cấp\s+tín\s+dụng.*ví|"
    r"nạp\s+tiền\s+(?:mặt\s+)?vào\s+ví|xử\s+phạt\s+vi\s+phạm\s+hành\s+chính)",
    re.IGNORECASE,
)


def has_sanitized_receipt_request(cleaned: str, attached_ids: Sequence[str]) -> bool:
    """Return True when receipts are attached or the sanitized query references a receipt."""
    if any(isinstance(rid, str) and bool(rid.strip()) for rid in attached_ids):
        return True
    folded = fold_ascii(cleaned)
    if _ds.RECEIPT_ID_RE.search(cleaned) and (
        _ds.RECEIPT_KEYWORD_RE.search(cleaned) or _ds.RECEIPT_KEYWORD_FOLDED_RE.search(folded)
    ):
        return True
    return bool(_ds.GENERIC_RECEIPT_FOLDED_RE.search(folded))


__all__ = [
    "BI_KEYWORDS_FOLDED_RE",
    "BI_KEYWORDS_RE",
    "BI_PERIOD_COMPARE_RE",
    "EXTRA_BI_SIGNAL_FOLDED_RE",
    "EXTRA_BI_SIGNAL_RE",
    "EXTRA_LEGAL_SIGNAL_RE",
    "LEGAL_KEYWORDS_RE",
    "has_sanitized_receipt_request",
]
