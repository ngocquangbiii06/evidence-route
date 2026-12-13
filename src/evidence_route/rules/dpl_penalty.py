"""Deterministic DPL cross-border penalty cap rule (L91 Điều 8 khoản 4-5)."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import EvidenceItem, PremiseNeed, ToolResult
from evidence_route.rules import common as _cm
from evidence_route.shared.json_utils import exact_decimal_context

_R_DPL = _cm.RULE_DPL_CROSS_BORDER_PENALTY_CAP
DPL_REVENUE_RATE = Decimal("0.05")
DPL_STATUTORY_FLOOR_VND = Decimal("3000000000")
DEFAULT_BI_COVERAGE_START, DEFAULT_BI_COVERAGE_END = "2025-01-01", "2026-04-01"
_DPL_CAP_PREFIX = (
    "Theo L91 Điều 8 khoản 4-5, mức phạt tiền tối đa đối với hành vi vi phạm chuyển "
    "dữ liệu cá nhân xuyên biên giới "
)


def _dpl_clarify(reason_code: str, question: str, missing_premises: list[str]) -> _cm.RuleOutcome:
    return _cm.RuleOutcome(
        status="needs_clarification", rule_id=_R_DPL, reason_code=reason_code,
        clarification_question=question, missing_premises=missing_premises,
    )  # fmt: skip


def _check_dpl_2027_incomplete(
    bi_result: ToolResult, parsed: _cm._ParsedPremises
) -> _cm.RuleOutcome | None:
    ds_end, slice_end = _cm._extract_bi_coverage_end(bi_result)
    eff_end = ds_end or slice_end
    yr = parsed.violation_year
    inc = yr is not None and yr >= 2027 and (
        eff_end is None or eff_end <= DEFAULT_BI_COVERAGE_END or eff_end < f"{yr}-01-01"
    )  # fmt: skip
    if not inc and not (bi_result.status != "ok" and yr is not None and yr >= 2027):
        return None
    assert yr is not None
    prior_yr, display_end = yr - 1, ds_end or DEFAULT_BI_COVERAGE_END
    if yr == 2027:
        tail = " hoặc xác nhận đánh giá theo năm vi phạm là năm 2026 (sử dụng doanh thu năm 2025)."
    else:
        cov_start = _cm._extract_bi_coverage_start(bi_result) or DEFAULT_BI_COVERAGE_START
        tail = (
            f" (phạm vi dữ liệu BI hiện có chỉ phủ từ {cov_start} đến trước {display_end}, "
            "tức giai đoạn 2025–2026)."
        )
    return _dpl_clarify(
        "incomplete_prior_year_revenue",
        (
            f"{_DPL_CAP_PREFIX}là 5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng). "
            f"Tuy nhiên, dữ liệu BI hiện chỉ phủ đến trước {display_end} nên chưa có đủ doanh thu "
            f"trọn năm {prior_yr} cho vi phạm năm {yr}. Vui lòng bổ sung doanh thu cả năm "
            f"{prior_yr}{tail}"
        ),
        [f"prior_year_{prior_yr}_revenue_vnd"],
    )


def _dpl_premise_flags(p: Mapping[str, Any] | BaseModel | None) -> tuple[bool, bool]:
    s, k, vy = "bi_segment_filter", "missing_premise_keys", "violation_year"
    seg, has_k, raw = (
        (bool(p.get(s)), k in p, p.get(k)) if isinstance(p, Mapping)
        else (bool(getattr(p, s, None)), hasattr(p, k), getattr(p, k, None))
    )  # fmt: skip
    return seg, not has_k or (isinstance(raw, tuple | list | set | frozenset) and vy in raw)


def _dpl_missing_premises(has_seg: bool) -> _cm.RuleOutcome:
    miss = ["violation_year"] if has_seg else ["violation_year", "entity_scope"]
    tail = "" if has_seg else (
        "; và (2) phạm vi pháp nhân / đơn vị bị xử phạt "
        "(toàn công ty hay đơn vị hạch toán độc lập)"
    )  # fmt: skip
    q = (
        f"{_DPL_CAP_PREFIX}là 5% doanh thu của năm trước liền kề tại Việt Nam "
        "(tối thiểu 03 tỷ đồng nếu mức 5% thấp hơn hoặc không có doanh thu năm trước "
        "liền kề). Để tính chính xác, vui lòng làm rõ: (1) năm xảy ra vi phạm "
        f"(violation_year) để xác định năm doanh thu liền kề{tail}."
    )
    return _dpl_clarify("missing_dpl_premises", q, miss)


def _clarify_incomplete_period_slice(
    parsed: _cm._ParsedPremises,
    exp_yr: int | None,
    p_s: str | None,
    p_e: str | None,
    *,
    has_seg: bool = False,
) -> _cm.RuleOutcome:
    slice_note = f"giai đoạn [{p_s}, {p_e})" if p_s and p_e else "kỳ chưa đủ trọn năm dương lịch"
    target_note = (
        f"trọn năm {exp_yr} cho vi phạm năm {parsed.violation_year}"
        if exp_yr is not None
        else "trọn năm dương lịch của năm trước liền kề"
    )
    miss = (
        (["violation_year"] if has_seg else ["violation_year", "entity_scope"])
        if parsed.violation_year is None
        else [f"prior_year_{exp_yr}_revenue_vnd"]
    )
    return _dpl_clarify(
        "incomplete_prior_year_revenue",
        (
            f"{_DPL_CAP_PREFIX}là 5% doanh thu trọn năm của năm trước liền kề "
            f"(tối thiểu 3 tỷ đồng). Dữ liệu BI hiện có chỉ là {slice_note}, chưa phải doanh "
            f"thu {target_note}. Vui lòng cung cấp doanh thu {target_note}."
        ),
        miss,
    )


def _check_dpl_bi_coverage(
    bi_result: ToolResult, parsed: _cm._ParsedPremises, *, has_seg: bool = False
) -> _cm.RuleOutcome | None:
    if (outcome_2027 := _check_dpl_2027_incomplete(bi_result, parsed)) is not None:
        return outcome_2027

    is_aggregate = bool(bi_result.evidence) and bi_result.evidence[0].tool == "aggregate_metric"
    period_start, period_end = _cm._extract_bi_period_bounds(bi_result)
    full_year = _cm._full_calendar_year(period_start, period_end)
    expected_prior_year = parsed.violation_year - 1 if parsed.violation_year is not None else None
    year_mismatch = expected_prior_year is not None and full_year != expected_prior_year

    if parsed.violation_year is None and not is_aggregate:
        return _dpl_missing_premises(has_seg)

    if (
        expected_prior_year is not None
        and expected_prior_year < 2025
        and (bi_result.status != "ok" or not is_aggregate or full_year != expected_prior_year)
    ):
        coverage_start = _cm._extract_bi_coverage_start(bi_result) or DEFAULT_BI_COVERAGE_START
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
            parsed, expected_prior_year, period_start, period_end, has_seg=has_seg
        )

    return None


def _build_dpl_penalty_outcome(
    *, run_id: str, prior_year_revenue: Decimal,
    bi_evs: list[EvidenceItem], legal_evs: list[EvidenceItem], scope_desc: str | None = None,
) -> _cm.RuleOutcome:  # fmt: skip
    with exact_decimal_context(38):
        five_pct = _cm._clean_decimal(prior_year_revenue * DPL_REVENUE_RATE)
    floor = DPL_STATUTORY_FLOOR_VND
    cap = max(five_pct, floor)
    floor_applied = five_pct < floor

    digest_base = f"{run_id}:{prior_year_revenue}:{five_pct}:{cap}"
    tool_name = "rules.dpl_cross_border_penalty_cap"
    five_pct_ev = _cm._make_calc_evidence(
        run_id, "dpl", "five_pct", digest_base, tool_name, "L91 Điều 8 khoản 4",
        five_pct, f"five_pct_revenue_vnd = 5% * {prior_year_revenue} = {five_pct} VND", unit="VND",
    )  # fmt: skip
    cap_ev = _cm._make_calc_evidence(
        run_id, "dpl", "cap", digest_base, tool_name, "L91 Điều 8 khoản 4-5",
        cap, f"max_penalty_cap_vnd = max({five_pct}, {floor}) = {cap} VND", unit="VND",
    )  # fmt: skip

    rev_fmt, five_pct_fmt = _cm._format_vnd(prior_year_revenue), _cm._format_vnd(five_pct)
    floor_fmt, cap_fmt = _cm._format_vnd(floor), _cm._format_vnd(cap)
    cmp_phrase = (
        f"thấp hơn mức sàn tối thiểu {floor_fmt}" if floor_applied
        else f"cao hơn hoặc bằng mức sàn {floor_fmt}"
    )  # fmt: skip
    scope_part = f" ({scope_desc})" if scope_desc else ""
    claim_text = (
        f"Căn cứ doanh thu năm trước liền kề{scope_part} là {rev_fmt}, mức 5% doanh thu bằng "
        f"{five_pct_fmt}, {cmp_phrase} theo L91 Điều 8 khoản 5; "
        f"do đó mức phạt tiền tối đa áp dụng theo L91 Điều 8 khoản 4-5 là {cap_fmt}."
    )
    claim = _cm._make_derived_claim(
        _R_DPL, claim_text,
        [
            five_pct_ev.evidence_id, cap_ev.evidence_id,
            *(ev.evidence_id for ev in bi_evs), *(ev.evidence_id for ev in legal_evs),
        ],
    )  # fmt: skip
    return _cm.RuleOutcome(
        status="ok", rule_id=_R_DPL,
        reason_code="statutory_floor_applied" if floor_applied else "five_pct_cap_applied",
        calc_evidence=[five_pct_ev, cap_ev], derived_claims=[claim],
    )  # fmt: skip


def classify_dpl_premise_needs(
    *, bi_result: ToolResult | None = None,
    premises: Mapping[str, Any] | BaseModel | None = None, step_id: str | None = None,
) -> tuple[PremiseNeed, ...]:  # fmt: skip
    """Classify mandatory PremiseNeed entries for L91 Điều 8 khoản 4-5 penalty cap."""
    parsed, (has_seg, _) = _cm._parse_premises(premises), _dpl_premise_flags(premises)
    if bi_result is not None:
        issue = _check_dpl_bi_coverage(bi_result, parsed, has_seg=has_seg)
        keys = issue.missing_premises if issue is not None else []
    elif parsed.violation_year is None:
        keys = ["violation_year"] if has_seg else ["violation_year", "entity_scope"]
    elif (
        parsed.violation_year - 1 < int(DEFAULT_BI_COVERAGE_START[:4])
        or f"{parsed.violation_year:04d}-01-01" > DEFAULT_BI_COVERAGE_END
    ):
        keys = [f"prior_year_{parsed.violation_year - 1}_revenue_vnd"]
    else:
        keys = []
    return tuple(
        PremiseNeed(key=k, requirement="mandatory", rule_id=_R_DPL, step_id=step_id) for k in keys
    )


_L91_HDR = frozenset({"l91", "luat", "91", "2025", "qh15", "so"})


def _primary_article_clause(source_ref: str) -> tuple[str, str]:
    folded = " ".join(_cm._strip_diacritics(source_ref).split())
    for sep in (",", ";", "(", "\u2013", "\u2014", " - "):
        folded = folded.split(sep, 1)[0]
    toks = "".join(c if (c.isascii() and c.isalnum()) else " " for c in folded).split()
    i = next((k for k, t in enumerate(toks) if t == "dieu" or t == "khoan"), -1)
    if i < 0 or i + 4 > len(toks) or any(t not in _L91_HDR for t in toks[:i]):
        return "", ""
    w0, w1, w2, w3 = toks[i : i + 4]
    if "dieu" in toks[i + 4 :] or not (w1.isdigit() and w3.isdigit()):
        return "", ""
    if w0 == "dieu" and w2 == "khoan":
        return str(int(w1)), str(int(w3))
    return (str(int(w3)), str(int(w1))) if (w0 == "khoan" and w2 == "dieu") else ("", "")


def _select_dpl_statute_evidence(
    legal_result: ToolResult | None, run_id: str, miss_vy: bool = False, has_seg: bool = False
) -> tuple[list[EvidenceItem], _cm.RuleOutcome | None]:
    if legal_result is None or legal_result.status != "ok" or not legal_result.evidence:
        return [], _cm._abstain_outcome(_R_DPL, "legal_evidence_missing")
    cands = _cm._select_statute_evidence(
        legal_result, run_id, doc_prefix="L91", article="8", clauses=("4", "5")
    )
    matched, k4_ids, k5_ids = list[EvidenceItem](), set[str](), set[str]()
    for ev in cands:
        if ev.evidence_id[:7] == "EV_RAG_":
            p = _primary_article_clause(ev.source_ref)
            if p == ("8", "4") or p == ("8", "5"):
                matched.append(ev)
                (k4_ids if p[1] == "4" else k5_ids).add(ev.evidence_id)
    if not k4_ids and not k5_ids:
        return [], _cm._abstain_outcome(_R_DPL, "legal_statute_mismatch")
    if not (k4_ids and k5_ids and len(k4_ids | k5_ids) >= 2):
        if miss_vy:
            return [], _dpl_missing_premises(has_seg)
        return [], _cm._abstain_outcome(_R_DPL, "missing_statutory_clause_mismatch")
    return matched, None


def evaluate_dpl_cross_border_penalty_cap(
    *, run_id: str, bi_result: ToolResult, legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None = None,
) -> _cm.RuleOutcome:  # fmt: skip
    """Deterministically compute max cross-border DPL penalty cap under L91 Điều 8 khoản 4-5."""
    _cm._validate_run_id(run_id)
    parsed, (has_seg, miss_vy) = _cm._parse_premises(premises), _dpl_premise_flags(premises)
    if (cov := _check_dpl_bi_coverage(bi_result, parsed, has_seg=has_seg)) is not None:
        return cov

    miss_p = parsed.violation_year is None and miss_vy
    legal_evs, legal_issue = _select_dpl_statute_evidence(legal_result, run_id, miss_p, has_seg)
    if legal_issue is not None:
        return legal_issue

    prior_year_revenue, bi_evs = _cm._extract_bi_revenue(bi_result)
    if prior_year_revenue is None or prior_year_revenue < 0 or not bi_evs:
        return _cm._abstain_outcome(_R_DPL, "bi_revenue_unavailable")

    scope = _cm._extract_bi_scope(bi_result, strip_fragment=False) or {}
    if not (
        scope.get("metric_id") == "Revenue"
        and scope.get("unit") == "VND"
        and type(scope.get("scale")) is int
        and scope["scale"] == 0
        and all(e.unit == "VND" and e.run_id == run_id for e in bi_evs)
    ):
        return _cm._abstain_outcome(_R_DPL, "bi_operand_mismatch")
    has_f = isinstance(scope.get("filters"), dict) and scope["filters"]
    sd = _cm._format_bi_scope_desc(bi_result)[0] if has_f else None
    return _build_dpl_penalty_outcome(
        run_id=run_id, prior_year_revenue=prior_year_revenue,
        bi_evs=bi_evs, legal_evs=legal_evs, scope_desc=sd,
    )  # fmt: skip
