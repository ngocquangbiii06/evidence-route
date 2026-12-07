"""Shared BI date, period-interval, and month extraction helpers for eval modules."""

from __future__ import annotations

import re

ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
ISO_INTERVAL_RE = re.compile(r"\[\s*(\d{4})-(\d{2})-(\d{2})\s*,\s*(\d{4})-(\d{2})-(\d{2})\s*\)")
MONTH_SLASH_RE = re.compile(r"(?<!\d)(0?[1-9]|1[0-2])/(20\d{2})(?!\d)")
MONTH_VN_RE = re.compile(r"\btháng\s+0?([1-9]|1[0-2])\s+năm\s+(20\d{2})\b", re.IGNORECASE)
ISO_YM_RE = re.compile(r"(?<!\d)(20\d{2})-(0[1-9]|1[0-2])(?!-\d{2}|\d)")
MONTH_NAME_MAP: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
FACT_MONTH_NAME_RE = re.compile(
    r"(?<![a-z0-9])(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[_\s-]+(20\d{2})(?![a-z0-9])",
    re.IGNORECASE,
)


def parse_iso_ymd(value: str) -> tuple[int, int, int] | None:
    """Parse a strict ``YYYY-MM-DD`` string into ``(year, month, day)``."""
    match = ISO_DATE_RE.fullmatch(value.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def month_from_iso_bounds(start: str, end: str) -> tuple[int, int] | None:
    """Return ``(year, month)`` when ``[start, end)`` spans exactly one calendar month."""
    start_ymd = parse_iso_ymd(start)
    end_ymd = parse_iso_ymd(end)
    if start_ymd is None or end_ymd is None:
        return None
    sy, sm, sd = start_ymd
    ey, em, ed = end_ymd
    if sd != 1 or ed != 1:
        return None
    next_period = (sy + 1, 1) if sm == 12 else (sy, sm + 1)
    return (sy, sm) if (ey, em) == next_period else None


def full_year_from_iso_bounds(start: str, end: str) -> int | None:
    """Return ``year`` when ``[start, end)`` spans exactly one full calendar year."""
    start_ymd = parse_iso_ymd(start)
    end_ymd = parse_iso_ymd(end)
    if start_ymd is None or end_ymd is None:
        return None
    sy, sm, sd = start_ymd
    ey, em, ed = end_ymd
    if sm == 1 and sd == 1 and em == 1 and ed == 1 and ey == sy + 1:
        return sy
    return None


def extract_months_from_normalized(norm_text: str) -> set[tuple[int, int]]:
    """Extract ``(year, month)`` pairs from NFC-lowercased text."""
    months: set[tuple[int, int]] = set()

    def _consume_interval(match: re.Match[str]) -> str:
        start_iso = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
        end_iso = f"{match.group(4)}-{match.group(5)}-{match.group(6)}"
        mon = month_from_iso_bounds(start_iso, end_iso)
        if mon is not None:
            months.add(mon)
        return " " * len(match.group(0))

    remainder = ISO_INTERVAL_RE.sub(_consume_interval, norm_text)
    for match in MONTH_SLASH_RE.finditer(remainder):
        months.add((int(match.group(2)), int(match.group(1))))
    for match in MONTH_VN_RE.finditer(remainder):
        months.add((int(match.group(2)), int(match.group(1))))
    for match in ISO_YM_RE.finditer(remainder):
        months.add((int(match.group(1)), int(match.group(2))))
    return months
