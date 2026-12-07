"""Context extraction and anaphora/domain-bridge enrichment for legal subqueries."""

from __future__ import annotations

import re
from dataclasses import dataclass

from evidence_route.legal.query_patterns import (
    _DPIA_EXEMPT_FOLDED_RE,
    _ENTERPRISE_SIZE_OR_GENERIC_FOLDED_RE,
    _ESSENTIAL_CUE_FOLDED_RE,
    _EWALLET_LIMIT_FOLDED_RE,
    _EWALLET_MENTION_FOLDED_RE,
)
from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace


@dataclass(frozen=True)
class _QueryContext:
    has_l91: bool
    has_v76: bool
    has_essential_service: bool
    has_dpia: bool
    has_xb_dpia: bool
    has_dpl_fine: bool
    has_onsite_check: bool
    has_essential_list_intro: bool
    explicit_doc_prefix: str


def _resolve_dpia_and_fine_anaphora(text: str, folded: str, ctx: _QueryContext) -> tuple[str, str]:
    if ctx.has_xb_dpia and re.search(r"danh\s+gia\s+tac\s+dong\s+nay", folded):
        text = re.sub(
            r"[đd][áa]nh\s+gi[áa]\s+t[áa]c\s+[đd][ộo]ng\s+n[àa]y",
            "đánh giá tác động chuyển dữ liệu cá nhân xuyên biên giới",
            text,
            flags=re.IGNORECASE,
        )
        folded = normalize_whitespace(fold_ascii(text))

    if (
        ctx.has_dpia
        and re.search(r"cap\s+nhat\s+ho\s+so", folded)
        and "danh gia tac dong" not in folded
    ):
        text = f"L91 hồ sơ đánh giá tác động xử lý dữ liệu cá nhân {text}"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        ctx.has_dpl_fine
        and not re.search(r"du\s+lieu\s+ca\s+nhan|l91|91/2025", folded)
        and re.search(
            r"(?:muc\s+tran|hanh\s+vi\s+vi\s+pham\s+khac|khong\s+co\s+khoan\s+thu)", folded
        )
    ):
        text = f"L91 mức phạt tiền tối đa bảo vệ dữ liệu cá nhân {text}"
        folded = normalize_whitespace(fold_ascii(text))
    return text, folded


def _resolve_doc_and_topic_anaphora(text: str, folded: str, ctx: _QueryContext) -> tuple[str, str]:
    if ctx.explicit_doc_prefix and not re.search(
        r"(?:\bv76\b|\bl91\b|76/vbhn|40/2024|41/2025|22/2026|91/2025)", folded
    ):
        text = f"{ctx.explicit_doc_prefix} {text}"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        ctx.has_onsite_check
        and not re.search(r"kiem\s+tra\s+thuc\s+te|giay\s+phep", folded)
        and re.search(r"khac\s+phuc|khong\s+dap\s+ung", folded)
    ):
        text = f"V76 kiểm tra thực tế cấp Giấy phép {text}"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        ctx.has_essential_list_intro
        and re.search(r"nhom\s+(?:do|nay|giao\s+dich)", folded)
        and not re.search(r"hoc\s+phi|vien\s+phi|dien\s+nuoc|vi\s+dien\s+tu", folded)
    ):
        text = f"hạn mức ví điện tử cá nhân học phí viện phí điện nước {text}"
        folded = normalize_whitespace(fold_ascii(text))
    return text, folded


def _apply_ewallet_and_transfer_bridges(
    text: str,
    folded: str,
    ctx: _QueryContext,
) -> tuple[str, str]:
    if (
        re.search(r"du\s+lieu\s+ca\s+nhan", folded)
        and re.search(r"ra\s+nuoc\s+ngoai", folded)
        and "xuyen bien gioi" not in folded
    ):
        text = f"{text} xuyên biên giới"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        (ctx.has_essential_service or _ESSENTIAL_CUE_FOLDED_RE.search(folded))
        and _EWALLET_LIMIT_FOLDED_RE.search(folded)
        and (_EWALLET_MENTION_FOLDED_RE.search(folded) or ctx.has_v76)
        and not re.search(r"hoc\s+phi.*vien\s+phi|vien\s+phi.*hoc\s+phi", folded)
    ):
        text = f"hạn mức giao dịch ví điện tử cá nhân học phí viện phí điện nước {text}"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        _EWALLET_LIMIT_FOLDED_RE.search(folded)
        and _EWALLET_MENTION_FOLDED_RE.search(folded)
        and not ctx.has_essential_service
        and not _ESSENTIAL_CUE_FOLDED_RE.search(folded)
        and "tong han muc giao dich" not in folded
    ):
        text = f"{text} tổng hạn mức giao dịch ví điện tử cá nhân một tháng"
        folded = normalize_whitespace(fold_ascii(text))
    return text, folded


def _apply_dpia_and_penalty_bridges(text: str, folded: str) -> str:
    if (
        _DPIA_EXEMPT_FOLDED_RE.search(folded)
        and _ENTERPRISE_SIZE_OR_GENERIC_FOLDED_RE.search(folded)
        and "xuyen bien gioi" not in folded
        and "dien toan dam may" not in folded
        and not re.search(r"\bdieu\s+20\b", folded)
    ):
        if "dieu 21" not in folded and "dieu 22" not in folded:
            if "dieu 38" not in folded:
                doc_tag = "" if re.search(r"\bl91\b|91/2025", folded) else "L91 "
                text = (
                    f"{text} {doc_tag}được quyền lựa chọn không phải thực hiện quy định "
                    "xử lý dữ liệu cá nhân Điều 38"
                )
                folded = normalize_whitespace(fold_ascii(text))
        elif "dieu 38" not in folded and "khong phai thuc hien" not in folded:
            text = f"{text} không phải thực hiện quy định tại Điều 21 Điều 22"
            folded = normalize_whitespace(fold_ascii(text))

    if re.search(r"muc\s+tran", folded) and not re.search(r"muc\s+phat\s+tien\s+toi\s+da", folded):
        text = re.sub(
            r"m[ứu]c\s+tr[ầa]n(?:\s+chung)?",
            "mức phạt tiền tối đa",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _apply_context_enrichment(segment: str, ctx: _QueryContext) -> str:
    folded = normalize_whitespace(fold_ascii(segment))
    text, folded = _resolve_dpia_and_fine_anaphora(segment, folded, ctx)
    text, folded = _resolve_doc_and_topic_anaphora(text, folded, ctx)
    text, folded = _apply_ewallet_and_transfer_bridges(text, folded, ctx)
    return _apply_dpia_and_penalty_bridges(text, folded)
