"""BI period parsing, comparison direction selection, and segment/breakdown extraction."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.planning.models import (
    _BREAKDOWN_CUE_RE,
    _VALID_BI_VALUES,
    BIDimension,
)
from evidence_route.shared import periods as _periods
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
