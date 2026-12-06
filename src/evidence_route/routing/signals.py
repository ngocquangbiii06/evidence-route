"""Compiled BI and legal domain-signal regexes shared by keyword and LLM routers."""

from __future__ import annotations

import re

from evidence_route.shared import domain_signals as _ds

_BI_VI_COMMON = (
    r"doanh\s+thu|\brevenue\b|(?-i:\bBI\b)|(?:bộ\s+|trong\s+)?dữ\s+liệu\s+bi\b|"
    r"bộ\s+dữ\s+liệu|dữ\s+liệu\s+bán\s+hàng|"
    r"kênh\s+(?:ewallet|banktransfer|card|thanh\s+toán|ví\s+điện\s+tử|chuyển\s+khoản|thẻ)|"
    r"khu\s+vực\s+(?:central|north|south)|"
    r"(?:dòng\s+)?sản\s+phẩm\s+(?:enterprise|subscription|pos)|"
    r"phân\s+rã|tăng\s+trưởng|đóng\s+góp\s+ròng|biến\s+động|chênh\s+lệch|"
    r"\byoy\b|growth\s*%|biên\s+lợi\s+nhuận|gross\s+margin|"
    r"known_zero|observation\s+status|trạng\s+thái\s+quan\s+sát|"
    r"phạm\s+vi\s+(?:thời\s+gian|dữ\s+liệu)|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset"
)

BI_KEYWORDS_RE = re.compile(
    rf"(?:{_BI_VI_COMMON}|"
    r"\bewallet\b|\bbanktransfer\b|kênh\s+card|\bregion\b|\bchannel\b|2025-01-01)",
    re.IGNORECASE,
)

EXTRA_BI_SIGNAL_RE = re.compile(
    rf"(?:{_BI_VI_COMMON}|\b(?:region|channel|product)\s*=)",
    re.IGNORECASE,
)

_BI_FOLDED_COMMON = (
    r"doanh\s+thu|\brevenue\b|bo\s+du\s+lieu|du\s+lieu\s+bi\b|trong\s+bi\b|"
    r"du\s+lieu\s+ban\s+hang|"
    r"kenh\s+(?:ewallet|banktransfer|card|thanh\s+toan|vi\s+dien\s+tu|chuyen\s+khoan|the)|"
    r"khu\s+vuc\s+(?:central|north|south|mien)|mien\s+(?:bac|trung|nam)|"
    r"(?:dong\s+)?san\s+pham\s+(?:enterprise|subscription|pos)|"
    r"\b(?:region|channel|product)\s*=|"
    r"phan\s+ra|tang\s+truong|dong\s+gop\s+rong|bien\s+dong|chenh\s+lech|"
    r"\byoy\b|growth\s*%|bien\s+loi\s+nhuan|gross\s+margin|"
    r"\bfy\s*20\d{2}\b|(?:quy|q)\s*[1-4]\s*/\s*20\d{2}|"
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
    r"\bv76\b|\bl91\b|76/vbhn-nhnn|"
    r"40/2024(?:/tt-nhnn)?|41/2025(?:/tt-nhnn)?|22/2026(?:/tt-nhnn)?|52/2024(?:/nđ-cp)?|"
    r"13/2023(?:/nđ-cp)?|trung\s+gian\s+thanh\s+toán|tổ\s+chức\s+cung\s+ứng|"
    r"bù\s+trừ\s+điện\s+tử|chuyển\s+mạch\s+tài\s+chính|ký\s+quỹ|thu\s+hộ\s*,?\s*chi\s+hộ|"
    r"thành\s+viên\s+quyết\s+toán|tài\s+khoản\s+đảm\s+bảo\s+thanh\s+toán|"
    r"mở\s+ví|liên\s+kết\s+ví|thẻ\s+ghi\s+nợ|căn\s+cước|\bcccd\b|sinh\s+trắc\s+học|số\s+dư\s+ví|"
    r"hạn\s+mức|vượt\s+mức\s+tối\s+đa|\bover\s+limit\b|\bmonthly\s+limit\b|\bprior\s+spend\b|"
    r"\be-wallet\b|(?<!kênh\s)ví\s+điện\s+tử|"
    r"mức\s+phạt|trần\s+phạt|\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|"
    r"dữ\s+liệu\s+nhạy\s+cảm|\bpersonal\s+data\b|"
    r"xuyên\s+biên\s+giới|\bcross[\s-]?border\b|72\s*giờ|"
    r"đgtđ|\bdpia\b|đánh\s+giá\s+tác\s+động|điện\s+toán\s+đám\s+mây|\bcloud\b|"
    r"lệ\s+phí|giấy\s+phép|cấp\s+lại\s+giấy\s+phép|sửa\s+đổi\s+giấy\s+phép|thu\s+hồi\s+giấy\s+phép|"
    r"vụ\s+thanh\s+toán|cục\s+công\s+nghệ\s+thông\s+tin|"
    r"cục\s+phòng\s*,?\s*chống\s+rửa\s+tiền|sở\s+giao\s+dịch|ngân\s+hàng\s+nhà\s+nước|\bnhnn\b|"
    r"ngân\s+hàng\s+hợp\s+tác|giấy\s+tờ\s+tùy\s+thân|gian\s+lận|lừa\s+đảo|"
    r"tên\s+thương\s+mại|điều\s+\d+|khoản\s+\d+|hiệu\s+lực|tuân\s+thủ|"
    r"đơn\s+vị\s+chấp\s+nhận\s+thanh\s+toán|\bđvcntt\b|"
    r"rút\s+tiền\s+mặt\s+từ\s+ví|trả\s+lãi(?:\s+trên\s+số\s+dư)?|"
    r"thời\s+hạn\s+(?:phải\s+)?thông\s+báo|"
    r"sự\s+đồng\s+ý|không\s+đồng\s+ý|rút\s+lại\s+sự\s+đồng\s+ý|sự\s+im\s+lặng|không\s+phản\s+hồi|"
    r"xóa\s*,?\s*hủy|khôi\s+phục|khử\s+nhận\s+dạng|mã\s+hóa|chuyển\s+giao|công\s+khai|"
    r"không\s+cần\s+sự\s+đồng\s+ý|bên\s+kiểm\s+soát|bên\s+xử\s+lý|bên\s+thứ\s+ba|chủ\s+thể\s+dữ\s+liệu|"
    r"trẻ\s+em|"
    f"{_ds.LEGAL_DPL_VI_TAIL_PATTERN}"
)

LEGAL_KEYWORDS_RE = re.compile(
    rf"(?:{_LEGAL_VI_COMMON}|"
    r"\bluật\b|nghị\s+định|thông\s+tư|91/2025/qh15|vbhn-nhnn|"
    r"xử\s+phạt|vi\s+phạm\s+hành\s+chính|dữ\s+liệu\s+cá\s+nhân|\bdlcn\b|"
    r"đảm\s+bảo\s+thanh\s+toán|thẩm\s+định|nước\s+ngoài|"
    r"quy\s+định\s+pháp\s+luật|quy\s+định\s+hiện\s+hành|"
    r"nạp\s+tiền(?:\s+mặt)?\s+vào\s+ví|cấp\s+tín\s+dụng)",
    re.IGNORECASE,
)

EXTRA_LEGAL_SIGNAL_RE = re.compile(
    rf"(?:{_LEGAL_VI_COMMON}|"
    r"91/2025(?:/qh15)?|bảo\s+vệ\s+dữ\s+liệu\s+cá\s+nhân|cổng\s+dịch\s+vụ\s+công|"
    r"thông\s+báo\s+vi\s+phạm|doanh\s+nghiệp\s+(?:nhỏ|siêu\s+nhỏ|khởi\s+nghiệp)|"
    r"cấp\s+tín\s+dụng.*ví|nạp\s+tiền\s+(?:mặt\s+)?vào\s+ví|xử\s+phạt\s+vi\s+phạm\s+hành\s+chính)",
    re.IGNORECASE,
)

__all__ = [
    "BI_KEYWORDS_FOLDED_RE",
    "BI_KEYWORDS_RE",
    "BI_PERIOD_COMPARE_RE",
    "EXTRA_BI_SIGNAL_FOLDED_RE",
    "EXTRA_BI_SIGNAL_RE",
    "EXTRA_LEGAL_SIGNAL_RE",
    "LEGAL_KEYWORDS_RE",
]
