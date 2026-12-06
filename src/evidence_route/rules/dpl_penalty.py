"""Deterministic DPL cross-border penalty cap rule (L91 Điều 8 khoản 4-5)."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import Claim, EvidenceItem, ToolResult
from evidence_route.rules.common import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RULES_SOURCE_VERSION,
    RuleOutcome,
    _clean_decimal,
    _extract_bi_coverage_end,
    _extract_bi_coverage_start,
    _extract_bi_period_bounds,
    _extract_bi_revenue,
    _format_vnd,
    _full_calendar_year,
    _make_calc_evidence_id,
    _parse_premises,
    _ParsedPremises,
    _select_legal_evidence,
    _validate_run_id,
)

DPL_REVENUE_RATE = Decimal("0.05")
DPL_STATUTORY_FLOOR_VND = Decimal("3000000000")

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


def _build_dpl_penalty_outcome(
    *,
    run_id: str,
    prior_year_revenue: Decimal,
    bi_evs: list[EvidenceItem],
    legal_result: ToolResult,
) -> RuleOutcome:
    five_pct = _clean_decimal(prior_year_revenue * DPL_REVENUE_RATE)
    floor = DPL_STATUTORY_FLOOR_VND
    cap = max(five_pct, floor)
    floor_applied = five_pct < floor

    legal_evs = _select_legal_evidence(
        legal_result, doc_prefix="L91", article="8", clauses=("4", "5")
    )
    digest_base = f"{run_id}:{prior_year_revenue}:{five_pct}:{cap}"
    five_pct_ev = EvidenceItem(
        evidence_id=_make_calc_evidence_id("dpl", "five_pct", digest_base),
        run_id=run_id,
        agent="rules",
        tool="rules.dpl_cross_border_penalty_cap",
        source_ref="L91 Điều 8 khoản 4",
        source_version=RULES_SOURCE_VERSION,
        value=five_pct,
        unit="VND",
        quote=f"five_pct_revenue_vnd = 5% * {prior_year_revenue} = {five_pct} VND",
    )
    cap_ev = EvidenceItem(
        evidence_id=_make_calc_evidence_id("dpl", "cap", digest_base),
        run_id=run_id,
        agent="rules",
        tool="rules.dpl_cross_border_penalty_cap",
        source_ref="L91 Điều 8 khoản 4-5",
        source_version=RULES_SOURCE_VERSION,
        value=cap,
        unit="VND",
        quote=f"max_penalty_cap_vnd = max({five_pct}, {floor}) = {cap} VND",
    )

    rev_fmt = _format_vnd(prior_year_revenue)
    five_pct_fmt = _format_vnd(five_pct)
    floor_fmt = _format_vnd(floor)
    cap_fmt = _format_vnd(cap)
    cmp_phrase = (
        f"thấp hơn mức sàn tối thiểu {floor_fmt}"
        if floor_applied
        else f"cao hơn hoặc bằng mức sàn {floor_fmt}"
    )
    claim_text = (
        f"Căn cứ doanh thu năm trước liền kề là {rev_fmt}, mức 5% doanh thu bằng "
        f"{five_pct_fmt}, {cmp_phrase} theo L91 Điều 8 khoản 5; "
        f"do đó mức phạt tiền tối đa áp dụng theo L91 Điều 8 khoản 4-5 là {cap_fmt}."
    )
    evidence_ids = [
        five_pct_ev.evidence_id,
        cap_ev.evidence_id,
        *(ev.evidence_id for ev in bi_evs),
        *(ev.evidence_id for ev in legal_evs),
    ]
    claim = Claim(
        claim_id=f"claim_{RULE_DPL_CROSS_BORDER_PENALTY_CAP}",
        kind="derived",
        text=claim_text,
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    )
    return RuleOutcome(
        status="ok",
        rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
        reason_code="statutory_floor_applied" if floor_applied else "five_pct_cap_applied",
        calc_evidence=[five_pct_ev, cap_ev],
        derived_claims=[claim],
    )


def evaluate_dpl_cross_border_penalty_cap(
    *,
    run_id: str,
    bi_result: ToolResult,
    legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None = None,
) -> RuleOutcome:
    """Deterministically compute max cross-border DPL penalty cap under L91 Điều 8 khoản 4-5."""
    _validate_run_id(run_id)
    parsed = _parse_premises(premises)
    if (coverage_issue := _check_dpl_bi_coverage(bi_result, parsed)) is not None:
        return coverage_issue

    if legal_result is None or legal_result.status != "ok" or not legal_result.evidence:
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
            reason_code="legal_evidence_missing",
        )

    prior_year_revenue, bi_evs = _extract_bi_revenue(bi_result)
    if prior_year_revenue is None or prior_year_revenue < 0 or not bi_evs:
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
            reason_code="bi_revenue_unavailable",
        )

    return _build_dpl_penalty_outcome(
        run_id=run_id,
        prior_year_revenue=prior_year_revenue,
        bi_evs=bi_evs,
        legal_result=legal_result,
    )
