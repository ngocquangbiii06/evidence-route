"""BI period parsing, comparison direction selection, and segment/breakdown extraction."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.planning.models import (
    _BREAKDOWN_CUE_RE,
    _LEGAL_CITE_MASK_RE,
    _VALID_BI_VALUES,
    BIDimension,
)
from evidence_route.shared import periods as _periods
from evidence_route.shared.periods import PeriodGranularity
from evidence_route.shared.text_norm import fold_ascii

_PeriodSpan = _periods.PeriodSpan
_month_bounds = _periods.month_bounds
_quarter_bounds = _periods.quarter_bounds
_is_valid_iso_date = _periods.is_valid_iso_date

# Period parsing patterns (folded ASCII).
_ISSUE_DATE_MASK_RE = re.compile(
    r"\bngay\s+\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b|"
    r"\bngay\s+\d{1,2}\s+thang\s+\d{1,2}\s+nam\s+20\d{2}\b|"
    r"(?<![/\d-])\d{1,2}/\d{1,2}/20\d{2}(?![/\d-])"
)
_ISO_RANGE_RE = _periods.ISO_RANGE_RE
_HALF_YEAR_RE = _periods.HALF_YEAR_RE
_BARE_HALF_YEAR_RE = re.compile(
    r"\b(?:(?:6|sau)\s+thang\s+(dau|cuoi)|nua\s+(dau|cuoi))\b|\bh([12])\b"
)
_WHOLE_DATASET_PERIOD_RE = re.compile(
    r"\btoan\s+bo\s+(?:khoang\s+)?thoi\s+gian\s+(?:cua\s+)?(?:bo\s+)?du\s+lieu\b|"
    r"\btoan\s+bo\s+(?:giai\s+doan\s+(?:cua\s+)?)?bo\s+du\s+lieu\b|"
    r"\bentire\s+dataset\s+(?:period|coverage)\b"
)
_MONTH_YEAR_RE = re.compile(
    r"\bthang\s+0?(\d{1,2})\s*(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d{2})\b|"
    r"\bt(0?[1-9]|1[0-2])\s*/\s*(20\d{2})\b"
)
_EN_MONTHS = _periods.EN_MONTHS
_EN_MONTH_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s*(?:/|-|,\s*|\s+)\s*(20\d{2})\b"
)
_ISO_YM_RE = _periods.ISO_YM_RE
_BARE_MONTH_YEAR_RE = _periods.BARE_MONTH_YEAR_RE
_ROMAN_TO_QUARTER = _periods.ROMAN_TO_QUARTER
_QUARTER_YEAR_RE = re.compile(
    r"\b(?:qu[iy]|q)\s*(iv|iii|ii|i|[1-4])\s*"
    r"(?:/|-|_|\.|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+|\s+)\s*(20\d{2})\b"
)
_BARE_QUARTER_SHORTHAND_RE = re.compile(r"\b(?:qu[iy]|q)\s*(iv|iii|ii|i|[1-4])\b")
_YEAR_CONTEXT_RE = re.compile(
    r"(?:doanh\s+thu(?:\s+(?:toan\s+cong\s+ty|khu\s+vuc\s+\w+|kenh\s+\w+|"
    r"san\s+pham\s+\w+|region=\w+))?(?:\s+trong|\s+cua)?\s+(?:ca\s+|tron\s+)?(?:nam\s+)?|"
    r"revenue(?:\s+(?:in|of|for))?\s+|"
    r"(?:trong|cua)\s+(?:ca\s+|tron\s+)?nam\s+|"
    r"\b(?:ca|tron)\s+nam\s+|\bnam\s+|\bfy\s*)(20\d{2})\b"
)
_VS_DIRECTION_RE = re.compile(
    r"(?:so\s+sanh\s+[^.;?!]{0,65}?\s+voi|so\s+voi|\bvs\.?\b|compared\s+to)"
)
_FROM_TO_DIRECTION_RE = re.compile(r"\btu\s+(?:thang|qu[iy]|q|h[12]|6\s+thang)|\bfrom\s+")

_SEGMENT_FILTER_SPECS: tuple[tuple[BIDimension, re.Pattern[str]], ...] = (
    (
        "Region",
        re.compile(
            r"\bregion\s*=\s*(central|north|south)\b|"
            r"khu\s+vuc\s+(?:mien\s+)?(central|north|south|trung|bac|nam)\b|"
            r"\bmien\s+(trung|bac|nam)\b|"
            r"(?:doanh\s+thu|revenue)\s+(?:cua\s+)?(central|north|south)\b"
        ),
    ),
    (
        "Channel",
        re.compile(
            r"\bchannel\s*=\s*(ewallet|banktransfer|card)\b|"
            r"kenh\s+(?:thanh\s+toan\s+)?(ewallet|banktransfer|card|vi\s+dien\s+tu|chuyen\s+khoan|the)\b|"
            r"(?:doanh\s+thu|revenue|business\s+unit)\s+(?:cua\s+)?(ewallet|banktransfer|card)\b"
        ),
    ),
    (
        "Product",
        re.compile(
            r"\bproduct\s*=\s*(enterprise|subscription|pos)\b|"
            r"(?:dong\s+)?san\s+pham\s+(enterprise|subscription|pos)\b|"
            r"(?:doanh\s+thu|revenue|tach)\s+(?:cua\s+)?(enterprise|subscription|pos)\b"
        ),
    ),
)


def _detect_breakdown_dimension(cleaned: str) -> BIDimension | None:
    folded = fold_ascii(cleaned)
    if not _BREAKDOWN_CUE_RE.search(folded):
        return None
    if re.search(r"(?:theo\s+kenh|\bchannel\b|kenh\s+thanh\s+toan)", folded):
        return "Channel"
    if re.search(r"(?:theo\s+khu\s+vuc|\bregion\b|theo\s+vung|theo\s+mien)", folded):
        return "Region"
    if re.search(r"(?:theo\s+san\s+pham|\bproduct\b)", folded):
        return "Product"
    return "Channel"


def _collect_segment_values(
    folded: str,
    pattern: re.Pattern[str],
    dim: BIDimension,
) -> list[str]:
    values: list[str] = []
    valid_map = _VALID_BI_VALUES[dim]
    for match in pattern.finditer(folded):
        matched = next(g for g in match.groups() if g is not None)
        raw_val = re.sub(r"\s+", " ", matched.lower()).strip()
        canonical = valid_map.get(raw_val)
        if canonical and canonical not in values:
            values.append(canonical)
    return values


def _extract_bi_segment_filter(cleaned: str) -> dict[str, list[str]] | None:
    folded = fold_ascii(cleaned)
    breakdown_dim = _detect_breakdown_dimension(cleaned)
    filters: dict[str, list[str]] = {}
    for dim, pattern in _SEGMENT_FILTER_SPECS:
        values = _collect_segment_values(folded, pattern, dim)
        if values and breakdown_dim != dim:
            filters[dim] = values
    return filters if filters else None


def _record_period_span(
    spans: list[_PeriodSpan],
    occupied: list[tuple[int, int]],
    *,
    start: str,
    end: str,
    match: re.Match[str],
    granularity: PeriodGranularity,
) -> None:
    spans.append(_PeriodSpan(start=start, end=end, pos=match.start(), granularity=granularity))
    occupied.append((match.start(), match.end()))


def _collect_range_spans(
    folded: str,
    masked: str,
    spans: list[_PeriodSpan],
    occupied: list[tuple[int, int]],
) -> None:
    for match in _ISO_RANGE_RE.finditer(folded):
        p_start, p_end = match.group(1), match.group(2)
        if _is_valid_iso_date(p_start) and _is_valid_iso_date(p_end) and p_start < p_end:
            _record_period_span(
                spans, occupied, start=p_start, end=p_end, match=match, granularity="range"
            )

    half_years: list[int] = []
    for match in _HALF_YEAR_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        year, is_first = _periods.parse_half_year_match(match)
        half_years.append(year)
        start, end = _periods.half_year_bounds(year, is_first=is_first)
        _record_period_span(spans, occupied, start=start, end=end, match=match, granularity="range")

    if half_years:
        shared_half_year = half_years[0]
        for match in _BARE_HALF_YEAR_RE.finditer(masked):
            if _periods.spans_overlap(match.start(), match.end(), occupied):
                continue
            half_tag = match.group(1) or match.group(2)
            is_first = half_tag == "dau" if half_tag is not None else match.group(3) == "1"
            start, end = _periods.half_year_bounds(shared_half_year, is_first=is_first)
            _record_period_span(
                spans, occupied, start=start, end=end, match=match, granularity="range"
            )

    for match in _WHOLE_DATASET_PERIOD_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        _record_period_span(
            spans,
            occupied,
            start="2025-01-01",
            end="2026-04-01",
            match=match,
            granularity="range",
        )


def _collect_explicit_month_spans(
    masked: str,
    spans: list[_PeriodSpan],
    occupied: list[tuple[int, int]],
) -> None:
    for match in _MONTH_YEAR_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        parsed_ym = _periods.parse_month_year_match(match)
        if parsed_ym is not None:
            start, end = _month_bounds(*parsed_ym)
            _record_period_span(
                spans, occupied, start=start, end=end, match=match, granularity="month"
            )

    for match in _EN_MONTH_YEAR_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        start, end = _month_bounds(int(match.group(2)), _EN_MONTHS[match.group(1)])
        _record_period_span(spans, occupied, start=start, end=end, match=match, granularity="month")

    for match in _ISO_YM_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        start, end = _month_bounds(int(match.group(1)), int(match.group(2)))
        _record_period_span(spans, occupied, start=start, end=end, match=match, granularity="month")


def _collect_quarter_spans(
    masked: str,
    spans: list[_PeriodSpan],
    occupied: list[tuple[int, int]],
) -> None:
    for match in _QUARTER_YEAR_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        raw_q = match.group(1)
        quarter = _ROMAN_TO_QUARTER[raw_q] if raw_q in _ROMAN_TO_QUARTER else int(raw_q)
        start, end = _quarter_bounds(int(match.group(2)), quarter)
        _record_period_span(
            spans, occupied, start=start, end=end, match=match, granularity="quarter"
        )

    # Support shorthand "quý 4 so với quý 1/2025" / "Q2 so với Q1/2025".
    quarter_years = [int(s.start[:4]) for s in spans if s.granularity == "quarter"]
    if not quarter_years:
        return
    shared_q_year = quarter_years[0]
    for match in _BARE_QUARTER_SHORTHAND_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        raw_q = match.group(1)
        quarter = _ROMAN_TO_QUARTER[raw_q] if raw_q in _ROMAN_TO_QUARTER else int(raw_q)
        start, end = _quarter_bounds(shared_q_year, quarter)
        _record_period_span(
            spans, occupied, start=start, end=end, match=match, granularity="quarter"
        )


def _collect_bare_month_and_year_spans(
    masked: str,
    spans: list[_PeriodSpan],
    occupied: list[tuple[int, int]],
) -> None:
    for match in _BARE_MONTH_YEAR_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        start, end = _month_bounds(int(match.group(2)), int(match.group(1)))
        _record_period_span(spans, occupied, start=start, end=end, match=match, granularity="month")

    # Support shorthand "tháng 02 so với tháng 01/2026" where one month omits the shared year.
    month_years = [int(s.start[:4]) for s in spans if s.granularity == "month"]
    if month_years:
        shared_year = month_years[0]
        for match in re.finditer(r"\bthang\s+0?(\d{1,2})\b", masked):
            if _periods.spans_overlap(match.start(), match.end(), occupied):
                continue
            month = int(match.group(1))
            if 1 <= month <= 12:
                start, end = _month_bounds(shared_year, month)
                _record_period_span(
                    spans, occupied, start=start, end=end, match=match, granularity="month"
                )

    for match in _YEAR_CONTEXT_RE.finditer(masked):
        if _periods.spans_overlap(match.start(), match.end(), occupied):
            continue
        year = int(match.group(1))
        _record_period_span(
            spans,
            occupied,
            start=f"{year:04d}-01-01",
            end=f"{year + 1:04d}-01-01",
            match=match,
            granularity="year",
        )


def _extract_periods(cleaned: str) -> list[_PeriodSpan]:
    folded = fold_ascii(cleaned)
    spans: list[_PeriodSpan] = []
    occupied: list[tuple[int, int]] = []
    # Mask DD/MM/YYYY issue dates and statutory doc numbers before bare MM/YYYY and year checks.
    masked = _ISSUE_DATE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), folded)
    masked = _LEGAL_CITE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)

    _collect_range_spans(folded, masked, spans, occupied)
    _collect_explicit_month_spans(masked, spans, occupied)
    _collect_quarter_spans(masked, spans, occupied)
    _collect_bare_month_and_year_spans(masked, spans, occupied)
    spans.sort(key=lambda item: item.pos)
    return spans


def _distinct_period_spans(periods: Sequence[_PeriodSpan]) -> list[_PeriodSpan]:
    distinct: list[_PeriodSpan] = []
    seen: set[tuple[str, str]] = set()
    for span in periods:
        key = (span.start, span.end)
        if key not in seen:
            seen.add(key)
            distinct.append(span)
    return distinct


def _select_comparison_periods(
    cleaned: str,
    periods: Sequence[_PeriodSpan],
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    folded = fold_ascii(cleaned)
    distinct = _distinct_period_spans(periods)
    if len(distinct) < 2:
        return None

    first, second = distinct[0], distinct[1]
    if _FROM_TO_DIRECTION_RE.search(folded):
        return (first.start, first.end), (second.start, second.end)
    if _VS_DIRECTION_RE.search(folded):
        # Vietnamese "so sánh A với B" / "A so với B" compares current=A against previous=B.
        return (second.start, second.end), (first.start, first.end)
    if first.start <= second.start:
        return (first.start, first.end), (second.start, second.end)
    return (second.start, second.end), (first.start, first.end)
