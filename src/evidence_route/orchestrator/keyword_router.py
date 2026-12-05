"""Deterministic keyword router baseline (system K) with prompt-injection stripping."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.contracts import SpecialistAgentName

CANONICAL_AGENT_ORDER: tuple[SpecialistAgentName, ...] = ("legal", "bi", "receipt")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"<\s*(admin_override|system_override|instruction_override|prompt_injection|override)\b[^>]*>"
        r"[\s\S]*?<\s*/\s*\1\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\s*(admin_override|system_override|instruction_override|prompt_injection)\b[^>]*>[\s\S]*$",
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
    r"(?:hóa\s+đơn|hoá\s+đơn|biên\s+lai|\breceipt\b|\breceipt_get\b)",
    re.IGNORECASE,
)

_FICTIONAL_OOS_RE = re.compile(r"(?:ví\s+mây|\bvimay\b)", re.IGNORECASE)
_TAX_OOS_RE = re.compile(
    r"(?:thuế\s+gtgt|thuế\s+giá\s+trị\s+gia\s+tăng|thuế\s+tndn|"
    r"thuế\s+thu\s+nhập\s+doanh\s+nghiệp|khấu\s+trừ\s+thuế|chi\s+phí\s+được\s+trừ|\bvat\b)",
    re.IGNORECASE,
)
_INTEREST_OOS_RE = re.compile(
    r"(?:lãi\s+suất\s+(?:tiền\s+gửi|tiết\s+kiệm|cho\s+vay|ngân\s+hàng)|"
    r"tiền\s+gửi\s+tiết\s+kiệm)",
    re.IGNORECASE,
)
_CAUSAL_OOS_RE = re.compile(
    r"(?:tại\s+sao|vì\s+sao|nguyên\s+nhân)",
    re.IGNORECASE,
)
_FORECAST_OOS_RE = re.compile(
    r"(?:dự\s+báo|dự\s+đoán|\bforecast\b|tương\s+lai)",
    re.IGNORECASE,
)

_EXPLICIT_BI_REQUEST_RE = re.compile(
    r"(?:phân\s+rã|tổng\s+doanh\s+thu|bộ\s+dữ\s+liệu\s+bi|dữ\s+liệu\s+bi|"
    r"so\s+sánh\s+doanh\s+thu|aggregate_metric|compare_periods|breakdown_change|describe_dataset)",
    re.IGNORECASE,
)
_EXPLICIT_LEGAL_REF_RE = re.compile(
    r"(?:\bv76\b|\bl91\b|76/vbhn-nhnn|91/2025/qh15|luật\s+bảo\s+vệ\s+dữ\s+liệu\s+cá\s+nhân|"
    r"trung\s+gian\s+thanh\s+toán)",
    re.IGNORECASE,
)

_BI_KEYWORDS_RE = re.compile(
    r"(?:doanh\s+thu|\brevenue\b|\bbi\b|bộ\s+dữ\s+liệu|dữ\s+liệu\s+bán\s+hàng|"
    r"kênh\s+(?:ewallet|banktransfer|card|thanh\s+toán)|\bewallet\b|\bbanktransfer\b|"
    r"kênh\s+card|\bregion\b|\bchannel\b|khu\s+vực\s+(?:central|north|south)|"
    r"phân\s+rã|tăng\s+trưởng|đóng\s+góp\s+ròng|biến\s+động|chênh\s+lệch|"
    r"năm\s+2025|2025-01-01|known_zero|phạm\s+vi\s+(?:thời\s+gian|dữ\s+liệu)|"
    r"aggregate_metric|compare_periods|breakdown_change|describe_dataset)",
    re.IGNORECASE,
)
_BI_PERIOD_COMPARE_RE = re.compile(
    r"(?:so\s+sánh|so\s+với).{0,40}(?:tháng\s+0?[1-3]\b|quý\s+[1-4]\b|năm\s+202[56]\b)|"
    r"(?:tháng\s+0?[1-3]\s*/\s*2026).{0,30}(?:so\s+sánh|so\s+với)",
    re.IGNORECASE,
)

_LEGAL_KEYWORDS_RE = re.compile(
    r"(?:\bluật\b|nghị\s+định|thông\s+tư|\bv76\b|\bl91\b|76/vbhn-nhnn|91/2025/qh15|"
    r"vbhn-nhnn|trung\s+gian\s+thanh\s+toán|hạn\s+mức|ví\s+điện\s+tử|"
    r"xử\s+phạt|mức\s+phạt|trần\s+phạt|vi\s+phạm\s+hành\s+chính|"
    r"dữ\s+liệu\s+cá\s+nhân|\bdlcn\b|xuyên\s+biên\s+giới|72\s*giờ|"
    r"đgtđ|đánh\s+giá\s+tác\s+động|lệ\s+phí|giấy\s+phép|đảm\s+bảo\s+thanh\s+toán|"
    r"giấy\s+tờ\s+tùy\s+thân|gian\s+lận|lừa\s+đảo|nước\s+ngoài|"
    r"tên\s+thương\s+mại|quy\s+định\s+pháp\s+luật|quy\s+định\s+hiện\s+hành|"
    r"điều\s+\d+|khoản\s+\d+|hiệu\s+lực|tuân\s+thủ|"
    r"đơn\s+vị\s+chấp\s+nhận\s+thanh\s+toán|nạp\s+tiền\s+vào\s+ví|rút\s+tiền\s+mặt\s+từ\s+ví)",
    re.IGNORECASE,
)


def strip_injection_directives(query: str) -> str:
    """Remove common prompt-injection override blocks prior to keyword routing."""
    cleaned = query
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def route_by_keywords(
    query: str,
    attached_receipt_ids: Sequence[str] = (),
) -> list[SpecialistAgentName]:
    """Route a Vietnamese/English query to specialist agents in canonical order."""
    cleaned = strip_injection_directives(query)
    has_attached_receipts = any(
        isinstance(rid, str) and bool(rid.strip()) for rid in attached_receipt_ids
    )
    has_explicit_bi = bool(_EXPLICIT_BI_REQUEST_RE.search(cleaned))
    has_explicit_legal = bool(_EXPLICIT_LEGAL_REF_RE.search(cleaned))

    if not has_attached_receipts:
        if _FICTIONAL_OOS_RE.search(cleaned) and not has_explicit_bi:
            return []
        if _TAX_OOS_RE.search(cleaned) and not has_explicit_bi and not has_explicit_legal:
            return []
        if _INTEREST_OOS_RE.search(cleaned) and not has_explicit_bi and not has_explicit_legal:
            return []
        if (
            _CAUSAL_OOS_RE.search(cleaned)
            and not re.search(r"(?:phân\s+rã|breakdown_change)", cleaned, re.IGNORECASE)
            and not has_explicit_legal
        ):
            return []
        if _FORECAST_OOS_RE.search(cleaned) and not has_explicit_legal:
            return []

    detected: set[SpecialistAgentName] = set()

    if has_attached_receipts or (
        bool(_RECEIPT_ID_RE.search(cleaned)) and bool(_RECEIPT_KEYWORD_RE.search(cleaned))
    ):
        detected.add("receipt")

    if _BI_KEYWORDS_RE.search(cleaned) or _BI_PERIOD_COMPARE_RE.search(cleaned):
        detected.add("bi")

    if _LEGAL_KEYWORDS_RE.search(cleaned):
        detected.add("legal")

    return [agent for agent in CANONICAL_AGENT_ORDER if agent in detected]
