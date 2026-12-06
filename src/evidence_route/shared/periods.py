"""Shared BI period models, date-bound calculators, and folded-ASCII period regexes."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

PeriodGranularity = Literal["range", "month", "quarter", "year"]


@dataclass(frozen=True)
class PeriodSpan:
    """Half-open ``[start, end)`` ISO date period extracted from a folded query."""

    start: str
    end: str
    pos: int
    granularity: PeriodGranularity
    end_pos: int = 0


ISO_RANGE_RE = re.compile(
    r"(?:(?:tu|from)\s+|\[\s*)?(\d{4}-\d{2}-\d{2})\s*"
    r"(?:\.\.|to|until|den(?:\s+truoc)?|->|–|—|-|,)\s*"
    r"(\d{4}-\d{2}-\d{2})(?:\s*[)\]])?"
)
HALF_YEAR_RE = re.compile(
    r"\b(?:(?:6|sau)\s+thang\s+(dau|cuoi)\s+nam|nua\s+(dau|cuoi)\s+nam)\s+(20\d{2})\b|"
    r"\bh([12])\s*(?:/|-|\s+(?:nam\s+)?)\s*(20\d{2})\b"
)
ISO_YM_RE = re.compile(r"(?<![/\d-])(20\d{2})-(0[1-9]|1[0-2])(?!-\d{2}|[/\d-])")
BARE_MONTH_YEAR_RE = re.compile(r"(?<![/\d-])(0?[1-9]|1[0-2])/(20\d{2})(?![/\d-])")

EN_MONTHS: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
ROMAN_TO_QUARTER: dict[str, int] = {"i": 1, "ii": 2, "iii": 3, "iv": 4}


def month_bounds(year: int, month: int) -> tuple[str, str]:
    """Return half-open ``[start, end)`` ISO dates covering ``year-month``."""
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    return f"{year:04d}-{month:02d}-01", f"{next_year:04d}-{next_month:02d}-01"


def quarter_bounds(year: int, quarter: int) -> tuple[str, str]:
    """Return half-open ``[start, end)`` ISO dates covering ``Q<quarter>/<year>``."""
    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 3
    end_year = year + 1 if end_month > 12 else year
    end_month_norm = end_month - 12 if end_month > 12 else end_month
    return f"{year:04d}-{start_month:02d}-01", f"{end_year:04d}-{end_month_norm:02d}-01"


def half_year_bounds(year: int, *, is_first: bool) -> tuple[str, str]:
    """Return half-open ``[start, end)`` ISO dates covering H1 or H2 of ``year``."""
    start = f"{year:04d}-01-01" if is_first else f"{year:04d}-07-01"
    end = f"{year:04d}-07-01" if is_first else f"{year + 1:04d}-01-01"
    return start, end


def is_valid_iso_date(raw: str) -> bool:
    """Return True when ``raw`` parses as a valid ISO-8601 calendar date."""
    try:
        date.fromisoformat(raw)
        return True
    except ValueError:
        return False


def spans_overlap(start: int, end: int, occupied: Sequence[tuple[int, int]]) -> bool:
    """Return True when ``[start, end)`` intersects any interval in ``occupied``."""
    return any(not (end <= s or start >= e) for s, e in occupied)


def parse_half_year_match(match: re.Match[str]) -> tuple[int, bool]:
    """Parse a ``HALF_YEAR_RE`` match into ``(year, is_first_half)``."""
    if match.group(3) is not None:
        half_tag = match.group(1) or match.group(2)
        return int(match.group(3)), half_tag == "dau"
    return int(match.group(5)), match.group(4) == "1"


def parse_month_year_match(match: re.Match[str]) -> tuple[int, int] | None:
    """Parse a 4-group month/year match into ``(year, month)`` if ``1 <= month <= 12``."""
    raw_m = match.group(1) or match.group(3)
    raw_y = match.group(2) or match.group(4)
    month = int(raw_m)
    if 1 <= month <= 12:
        return int(raw_y), month
    return None
