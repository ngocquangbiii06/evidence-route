"""Clarification rubric concept matchers and token-overlap evaluation."""

from __future__ import annotations

import re

from eval._grade_parts.models import _normalize_text
from eval.datasets.schema import EvalCase
from evidence_route.contracts import FinalResponse

# (concept_id, rubric_triggers, question_matchers)
_CLARIFICATION_CONCEPTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "payment_method",
        ("phương thức thanh toán", "hình thức thanh toán", "payment_method", "payment method"),
        (
            "phương thức thanh toán",
            "hình thức thanh toán",
            "payment_method",
            "payment method",
            "thanh toán bằng",
            "thanh toán qua",
            "ví điện tử hay",
            "chuyển khoản",
            "tiền mặt",
        ),
    ),
    (
        "merchant_exempt",
        ("đơn vị chấp nhận thanh toán", "đvcntt", "miễn trừ", "merchant"),
        (
            "đơn vị chấp nhận thanh toán",
            "đvcntt",
            "chấp nhận thanh toán",
            "miễn trừ",
            "hợp đồng làm đơn vị",
            "merchant",
        ),
    ),
    (
        "prior_monthly_spend",
        (
            "đã thực hiện trước đó",
            "tổng chi trước đó",
            "giao dịch ví điện tử đã",
            "lũy kế",
            "monthly_prior_spend",
            "prior spend",
        ),
        (
            "trước đó",
            "đã chi",
            "đã thực hiện",
            "đã phát sinh",
            "lũy kế",
            "tổng giao dịch",
            "tổng giá trị giao dịch",
            "prior spend",
            "monthly spend",
        ),
    ),
    (
        "under_cap_context",
        ("dưới hạn mức", "65.000.000", "100.000.000"),
        ("65.000.000", "65 triệu", "dưới hạn mức", "100.000.000", "100 triệu", "hạn mức"),
    ),
    (
        "receipt_missing_total",
        ("total_missing", "thiếu tổng tiền", "thiếu tổng", "trạng thái review"),
        (
            "total_missing",
            "thiếu tổng",
            "không có tổng",
            "chưa có tổng",
            "trạng thái review",
            "tạm tính",
            "không thể suy đoán tổng",
        ),
    ),
    (
        "receipt_original_verification",
        ("hóa đơn gốc", "ảnh rõ hơn", "chiết khấu", "vat"),
        (
            "hóa đơn gốc",
            "ảnh rõ",
            "cung cấp ảnh",
            "xác nhận tổng",
            "chiết khấu",
            "vat",
            "kiểm tra hóa đơn",
            "kiểm tra lại hóa đơn",
        ),
    ),
    (
        "dpl_prior_year_basis",
        ("năm trước liền kề", "5% doanh thu", "3 tỷ đồng"),
        ("năm trước liền kề", "5%", "3 tỷ", "3.000.000.000", "điều 8", "mức phạt tối đa"),
    ),
    (
        "bi_coverage_incomplete",
        ("2026-04-01", "phủ đến", "chưa có đủ doanh thu", "trọn năm 2026"),
        (
            "2026-04-01",
            "01/04/2026",
            "phủ đến",
            "chưa có đủ",
            "chưa đủ",
            "chưa trọn năm",
            "thiếu dữ liệu",
            "chỉ có dữ liệu",
            "tháng 03/2026",
            "quý 1/2026",
        ),
    ),
    (
        "provide_2026_revenue_or_year",
        ("bổ sung doanh thu", "cả năm 2026", "năm vi phạm"),
        (
            "bổ sung doanh thu",
            "cung cấp doanh thu",
            "doanh thu cả năm 2026",
            "doanh thu năm 2026",
            "doanh thu trọn năm 2026",
            "năm vi phạm",
            "doanh thu năm 2025",
            "năm 2026",
        ),
    ),
    (
        "essential_service_category",
        ("dịch vụ thiết yếu", "dịch vụ đặc thù", "khoản 3", "essential"),
        (
            "thiết yếu",
            "đặc thù",
            "học phí",
            "viện phí",
            "dịch vụ công",
            "khoản 3",
            "loại hàng hóa",
            "mục đích thanh toán",
        ),
    ),
    (
        "sme_startup_exemption",
        ("doanh nghiệp nhỏ", "khởi nghiệp", "dữ liệu nhạy cảm", "số lượng lớn"),
        ("doanh nghiệp nhỏ", "khởi nghiệp", "nhạy cảm", "số lượng lớn", "dịch vụ xử lý"),
    ),
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "hỏi",
        "rõ",
        "nêu",
        "chỉ",
        "đề",
        "nghị",
        "người",
        "dùng",
        "cung",
        "cấp",
        "thông",
        "báo",
        "bổ",
        "sung",
        "xác",
        "nhận",
        "của",
        "các",
        "cho",
        "và",
        "hoặc",
        "hay",
        "không",
        "là",
        "có",
        "phải",
        "được",
        "theo",
        "trong",
        "nên",
        "vì",
        "tại",
        "cùng",
        "với",
        "để",
        "từ",
        "về",
        "này",
        "đó",
        "một",
        "những",
        "cần",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "ask",
        "user",
        "clarify",
    }
)


def _content_tokens(text: str) -> set[str]:
    norm = _normalize_text(text)
    tokens = re.findall(r"[^\W_]{3,}", norm, flags=re.UNICODE)
    return {tok for tok in tokens if tok not in _STOPWORDS and not tok.isdigit()}


def _match_rubric_item(
    rubric_item: str,
    question_norm: str,
    combined_norm: str,
) -> tuple[bool, bool, bool]:
    """Return (matched, matched_in_question, used_fallback_only)."""
    rubric_norm = _normalize_text(rubric_item)
    matched_concepts: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for _cid, triggers, matchers in _CLARIFICATION_CONCEPTS:
        if any(trig in rubric_norm for trig in triggers):
            matched_concepts.append((triggers, matchers))

    if matched_concepts:
        in_question = any(
            any(m in question_norm for m in matchers) for _, matchers in matched_concepts
        )
        in_combined = any(
            any(m in combined_norm for m in matchers) for _, matchers in matched_concepts
        )
        return in_combined, in_question, False

    rubric_tokens = _content_tokens(rubric_item)
    if not rubric_tokens:
        return False, False, True
    q_tokens = _content_tokens(question_norm)
    c_tokens = _content_tokens(combined_norm)
    q_overlap = len(rubric_tokens & q_tokens) / len(rubric_tokens)
    c_overlap = len(rubric_tokens & c_tokens) / len(rubric_tokens)
    return c_overlap >= 0.3, q_overlap >= 0.2, True


def _evaluate_clarification(case: EvalCase, response: FinalResponse) -> tuple[bool, bool]:
    """Evaluate clarification_question against case.clarification_rubric."""
    if case.expected_behavior != "clarify":
        return True, False

    question = response.clarification_question
    if response.status != "needs_clarification" or question is None or not question.strip():
        return False, False

    if not case.clarification_rubric:
        return True, False

    question_norm = _normalize_text(question)
    combined_norm = _normalize_text(
        "\n".join([question, *(claim.text for claim in response.claims)])
    )

    total = len(case.clarification_rubric)
    matched_count = 0
    question_matched_any = False
    used_fallback_only = False

    for rubric_item in case.clarification_rubric:
        item_matched, in_question, fallback_only = _match_rubric_item(
            rubric_item,
            question_norm,
            combined_norm,
        )
        if item_matched:
            matched_count += 1
        if in_question:
            question_matched_any = True
        if fallback_only and item_matched:
            used_fallback_only = True

    if matched_count == 0 or not question_matched_any:
        return False, False
    if matched_count == total:
        return True, used_fallback_only
    # Partial match (0 < matched_count < total): always flag for human review.
    return (matched_count / total) >= 0.5, True
