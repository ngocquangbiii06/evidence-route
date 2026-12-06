"""Deterministic DPL cross-border penalty cap rule (L91 Điều 8 khoản 4-5)."""

from __future__ import annotations

from evidence_route.contracts import ToolResult
from evidence_route.rules.common import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RuleOutcome,
    _extract_bi_coverage_end,
    _extract_bi_coverage_start,
    _extract_bi_period_bounds,
    _full_calendar_year,
    _ParsedPremises,
)

DEFAULT_BI_COVERAGE_START = "2025-01-01"
DEFAULT_BI_COVERAGE_END = "2026-04-01"

_DPL_CAP_PREFIX = (
    "Theo L91 Điều 8 khoản 4-5, mức phạt tiền tối đa đối với hành vi vi phạm chuyển "
    "dữ liệu cá nhân xuyên biên giới "
)


def _dpl_clarify(reason_code: str, question: str, missing_premises: list[str]) -> RuleOutcome:
    return RuleOutcome(
        status="needs_clarification",
        rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
        reason_code=reason_code,
        clarification_question=question,
        missing_premises=missing_premises,
    )


def _check_dpl_2027_incomplete(
    bi_result: ToolResult, parsed: _ParsedPremises
) -> RuleOutcome | None:
    dataset_coverage_end, confirmed_slice_end = _extract_bi_coverage_end(bi_result)
    effective_coverage_end = dataset_coverage_end or confirmed_slice_end
    incomplete_for_2027 = (
        parsed.violation_year is not None
        and parsed.violation_year >= 2027
        and (
            effective_coverage_end is None
            or effective_coverage_end <= DEFAULT_BI_COVERAGE_END
            or effective_coverage_end < f"{parsed.violation_year}-01-01"
        )
    )
    if not incomplete_for_2027 and not (
        bi_result.status != "ok"
        and parsed.violation_year is not None
        and parsed.violation_year >= 2027
    ):
        return None

    display_end = dataset_coverage_end or DEFAULT_BI_COVERAGE_END
    return _dpl_clarify(
        "incomplete_prior_year_revenue",
        (
            f"{_DPL_CAP_PREFIX}là 5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng). "
            f"Tuy nhiên, dữ liệu BI hiện chỉ phủ đến trước {display_end} nên chưa có đủ doanh thu "
            "trọn năm 2026 cho vi phạm năm 2027. Vui lòng bổ sung doanh thu cả năm 2026 hoặc xác "
            "nhận đánh giá theo năm vi phạm là năm 2026 (sử dụng doanh thu năm 2025)."
        ),
        ["prior_year_2026_revenue_vnd"],
    )


def _clarify_incomplete_period_slice(
    parsed: _ParsedPremises,
    expected_prior_year: int | None,
    period_start: str | None,
    period_end: str | None,
) -> RuleOutcome:
    slice_note = (
        f"giai đoạn [{period_start}, {period_end})"
        if period_start and period_end
        else "kỳ chưa đủ trọn năm dương lịch"
    )
    target_year_note = (
        f"trọn năm {expected_prior_year} cho vi phạm năm {parsed.violation_year}"
        if expected_prior_year is not None
        else "trọn năm dương lịch của năm trước liền kề"
    )
    missing_premises = (
        ["violation_year", "entity_scope"]
        if parsed.violation_year is None
        else [f"prior_year_{expected_prior_year}_revenue_vnd"]
    )
    return _dpl_clarify(
        "incomplete_prior_year_revenue",
        (
            f"{_DPL_CAP_PREFIX}là 5% doanh thu trọn năm của năm trước liền kề "
            f"(tối thiểu 3 tỷ đồng). Dữ liệu BI hiện có chỉ là {slice_note}, chưa phải doanh "
            f"thu {target_year_note}. Vui lòng cung cấp doanh thu {target_year_note}."
        ),
        missing_premises,
    )


def _check_dpl_bi_coverage(bi_result: ToolResult, parsed: _ParsedPremises) -> RuleOutcome | None:
    if (outcome_2027 := _check_dpl_2027_incomplete(bi_result, parsed)) is not None:
        return outcome_2027

    is_aggregate = bool(bi_result.evidence) and bi_result.evidence[0].tool == "aggregate_metric"
    period_start, period_end = _extract_bi_period_bounds(bi_result)
    full_year = _full_calendar_year(period_start, period_end)
    expected_prior_year = parsed.violation_year - 1 if parsed.violation_year is not None else None
    year_mismatch = expected_prior_year is not None and full_year != expected_prior_year

    if parsed.violation_year is None and not is_aggregate:
        return _dpl_clarify(
            "missing_dpl_premises",
            (
                f"{_DPL_CAP_PREFIX}là 5% doanh thu của năm trước liền kề tại Việt Nam "
                "(tối thiểu 03 tỷ đồng nếu mức 5% thấp hơn hoặc không có doanh thu năm trước "
                "liền kề). Để tính chính xác, vui lòng làm rõ: (1) năm xảy ra vi phạm "
                "(violation_year) để xác định năm doanh thu liền kề; và (2) phạm vi pháp nhân / "
                "đơn vị bị xử phạt (toàn công ty hay đơn vị hạch toán độc lập)."
            ),
            ["violation_year", "entity_scope"],
        )

    if (
        expected_prior_year is not None
        and expected_prior_year < 2025
        and (bi_result.status != "ok" or not is_aggregate or full_year != expected_prior_year)
    ):
        coverage_start = _extract_bi_coverage_start(bi_result) or DEFAULT_BI_COVERAGE_START
        return _dpl_clarify(
            "incomplete_prior_year_revenue",
            (
                f"{_DPL_CAP_PREFIX}trong năm {parsed.violation_year} căn cứ 5% doanh thu năm "
                f"trước liền kề (năm {expected_prior_year}) tại Việt Nam, hoặc áp dụng mức tối đa "
                "03 tỷ đồng theo L91 Điều 8 khoản 5 nếu không có doanh thu của năm trước liền kề. "
                f"Tuy nhiên, dữ liệu BI hiện chỉ phủ từ {coverage_start} nên không có doanh thu "
                f"năm {expected_prior_year}. Vui lòng cung cấp doanh thu trọn năm "
                f"{expected_prior_year} tại Việt Nam hoặc xác nhận doanh nghiệp không có doanh "
                f"thu năm {expected_prior_year} (khi đó áp dụng mức sàn 03 tỷ đồng)."
            ),
            [f"prior_year_{expected_prior_year}_revenue_vnd"],
        )

    if bi_result.status != "ok" or not is_aggregate or full_year is None or year_mismatch:
        return _clarify_incomplete_period_slice(
            parsed, expected_prior_year, period_start, period_end
        )

    return None
