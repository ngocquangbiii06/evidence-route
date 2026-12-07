"""Unit tests for evidence_route.shared.periods."""

from __future__ import annotations

import re

from evidence_route.shared.periods import (
    BARE_MONTH_YEAR_RE,
    EN_MONTHS,
    HALF_YEAR_RE,
    ISO_RANGE_RE,
    ISO_YM_RE,
    ROMAN_TO_QUARTER,
    PeriodSpan,
    half_year_bounds,
    is_valid_iso_date,
    month_bounds,
    parse_half_year_match,
    parse_month_year_match,
    quarter_bounds,
    spans_overlap,
)


def test_month_quarter_and_half_year_bounds() -> None:
    assert month_bounds(2025, 1) == ("2025-01-01", "2025-02-01")
    assert month_bounds(2025, 12) == ("2025-12-01", "2026-01-01")
    assert quarter_bounds(2025, 1) == ("2025-01-01", "2025-04-01")
    assert quarter_bounds(2025, 4) == ("2025-10-01", "2026-01-01")
    assert half_year_bounds(2025, is_first=True) == ("2025-01-01", "2025-07-01")
    assert half_year_bounds(2025, is_first=False) == ("2025-07-01", "2026-01-01")


def test_is_valid_iso_date_and_spans_overlap() -> None:
    assert is_valid_iso_date("2025-02-28")
    assert not is_valid_iso_date("2025-02-29")
    assert is_valid_iso_date("2024-02-29")
    assert spans_overlap(5, 10, [(0, 6)])
    assert not spans_overlap(6, 10, [(0, 6)])
    assert not spans_overlap(0, 5, [(5, 10)])


def test_period_regexes_and_match_parsers() -> None:
    m_range = ISO_RANGE_RE.search("tu 2025-01-01 den 2025-04-01")
    assert m_range is not None
    assert m_range.groups() == ("2025-01-01", "2025-04-01")

    m_h1 = HALF_YEAR_RE.search("6 thang dau nam 2025")
    assert m_h1 is not None
    assert parse_half_year_match(m_h1) == (2025, True)

    m_h2 = HALF_YEAR_RE.search("h2/2025")
    assert m_h2 is not None
    assert parse_half_year_match(m_h2) == (2025, False)

    m_ym = ISO_YM_RE.search("doanh thu 2026-02")
    assert m_ym is not None
    assert m_ym.groups() == ("2026", "02")

    m_bare = BARE_MONTH_YEAR_RE.search("ky 03/2026")
    assert m_bare is not None
    assert m_bare.groups() == ("03", "2026")

    month_re = re.compile(
        r"\bthang\s+0?(\d{1,2})\s*/\s*(20\d{2})\b|\bt(0?[1-9]|1[0-2])/(20\d{2})\b"
    )
    m_valid = month_re.search("thang 02/2026")
    assert m_valid is not None
    assert parse_month_year_match(m_valid) == (2026, 2)
    m_invalid = month_re.search("thang 13/2026")
    assert m_invalid is not None
    assert parse_month_year_match(m_invalid) is None

    assert EN_MONTHS["sept"] == 9
    assert ROMAN_TO_QUARTER["iv"] == 4
    span = PeriodSpan(start="2026-01-01", end="2026-02-01", pos=0, granularity="month")
    assert span.end_pos == 0
