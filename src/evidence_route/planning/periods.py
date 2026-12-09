"""BI period parsing, comparison direction selection, and segment/breakdown extraction."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.planning import models as _pm
from evidence_route.planning.models import BIDimension
from evidence_route.shared import periods as _periods
from evidence_route.shared.periods import PeriodGranularity
from evidence_route.shared.text_norm import fold_ascii

_PeriodSpan = _periods.PeriodSpan
_ISSUE_DATE_MASK_RE = re.compile(
    r"\bngay\s+\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b|\bngay\s+\d{1,2}\s+thang\s+\d{1,2}\s+nam\s+20\d{2}\b"
    r"|(?<![/\d-])\d{1,2}/\d{1,2}/20\d{2}(?![/\d-])"
)
_BARE_HALF_YEAR_RE = re.compile(
    r"\b(?:(?:6|sau)\s+thang\s+(dau|cuoi)|nua\s+(dau|cuoi))\b|\bh([12])\b"
)
_WHOLE_DATASET_PERIOD_RE = re.compile(
    r"\btoan\s+bo\s+(?:khoang\s+)?thoi\s+gian\s+(?:cua\s+)?(?:bo\s+)?du\s+lieu\b|\btoan\s+bo\s+(?:g"
    r"iai\s+doan\s+(?:cua\s+)?)?bo\s+du\s+lieu\b|\bentire\s+dataset\s+(?:period|coverage)\b"
)
_MONTH_YEAR_RE = re.compile(
    r"\bthang\s+0?(\d{1,2})\s*(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d{2})\b|\bt(0?[1-9]|"
    r"1[0-2])\s*/\s*(20\d{2})\b"
)
_EN_MONTH_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?"
    r":t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*(?:/|-|,\s*|\s+)\s*(20\d{2})\b"
)
_QUARTER_YEAR_RE = re.compile(
    r"\b(?:qu[iy]|q)\s*(iv|iii|ii|i|[1-4])\s*(?:/|-|_|\.|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+|\s+)\s*(20\d{2})\b"
)
_BARE_QUARTER_SHORTHAND_RE = re.compile(r"\b(?:qu[iy]|q)\s*(iv|iii|ii|i|[1-4])\b")
_YEAR_CONTEXT_RE = re.compile(
    r"(?:doanh\s+thu(?:\s+(?:toan\s+cong\s+ty|khu\s+vuc\s+\w+|kenh\s+\w+|san\s+pham\s+\w+|region=\w"
    r"+))?(?:\s+trong|\s+cua)?\s+(?:ca\s+|tron\s+)?(?:nam\s+)?|revenue(?:\s+(?:in|of|for))?\s+|(?:t"
    r"rong|cua)\s+(?:ca\s+|tron\s+)?nam\s+|\b(?:ca|tron)\s+nam\s+|\bnam\s+|\bfy\s*)(20\d{2})\b"
)
_VS_DIRECTION_RE = re.compile(
    r"(?:so\s+sanh\s+[^.;?!]{0,65}?\s+voi|so\s+voi|\bvs\.?\b|compared\s+to)"
)
_FROM_TO_DIRECTION_RE = re.compile(r"\btu\s+(?:thang|qu[iy]|q|h[12]|6\s+thang)|\bfrom\s+")
_REG_SEG_RE = re.compile(
    r"\bregion\s*=\s*(central|north|south)\b|khu\s+vuc\s+(?:mien\s+)?(central|north|south|trung|bac"
    r"|nam)\b|\bmien\s+(trung|bac|nam)\b|(?:doanh\s+thu|revenue)\s+(?:cua\s+)?(central|north|south)"
    r"\b"
)
_CH_SEG_RE = re.compile(
    r"\bchannel\s*=\s*(ewallet|banktransfer|card)\b|kenh\s+(?:thanh\s+toan\s+)?(ewallet|banktransfe"
    r"r|card|vi\s+dien\s+tu|chuyen\s+khoan|the)\b|(?:doanh\s+thu|revenue|business\s+unit)\s+(?:cua"
    r"\s+)?(ewallet|banktransfer|card)\b"
)
_PROD_SEG_RE = re.compile(
    r"\bproduct\s*=\s*(enterprise|subscription|pos)\b|(?:dong\s+)?san\s+pham\s+(enterprise|subscrip"
    r"tion|pos)\b|(?:doanh\s+thu|revenue|tach)\s+(?:cua\s+)?(enterprise|subscription|pos)\b"
)


def _detect_breakdown_dimension(cleaned: str) -> BIDimension | None:
    folded = fold_ascii(cleaned)
    if not _pm._BREAKDOWN_CUE_RE.search(folded):
        return None
    if re.search(r"(?:theo\s+kenh|\bchannel\b|kenh\s+thanh\s+toan)", folded):
        return "Channel"
    if re.search(r"(?:theo\s+khu\s+vuc|\bregion\b|theo\s+vung|theo\s+mien)", folded):
        return "Region"
    return "Product" if re.search(r"(?:theo\s+san\s+pham|\bproduct\b)", folded) else "Channel"


def _extract_bi_segment_filter(cleaned: str) -> dict[str, list[str]] | None:
    folded, bdim, flt = fold_ascii(cleaned), _detect_breakdown_dimension(cleaned), {}
    specs: tuple[tuple[BIDimension, re.Pattern[str]], ...] = (
        ("Region", _REG_SEG_RE),
        ("Channel", _CH_SEG_RE),
        ("Product", _PROD_SEG_RE),
    )
    for dim, pat in specs:
        if bdim == dim:
            continue
        vm = _pm._VALID_BI_VALUES[dim]
        ms = [next(g for g in m.groups() if g).lower().split() for m in pat.finditer(folded)]
        if vals := list(dict.fromkeys(c for p in ms if (c := vm.get(" ".join(p))))):
            flt[dim] = vals
    return flt or None


class _PeriodAccumulator:
    def __init__(self) -> None:
        self.spans, self._occupied = list[_PeriodSpan](), list[tuple[int, int]]()

    def overlaps(self, m: re.Match[str]) -> bool:
        return _periods.spans_overlap(m.start(), m.end(), self._occupied)

    def add(self, m: re.Match[str], start: str, end: str, gran: PeriodGranularity) -> None:
        if not self.overlaps(m):
            self.spans.append(_PeriodSpan(start=start, end=end, pos=m.start(), granularity=gran))
            self._occupied.append((m.start(), m.end()))


def _collect_range_spans(folded: str, masked: str, acc: _PeriodAccumulator) -> None:
    for m in _periods.ISO_RANGE_RE.finditer(folded):
        s, e = m.group(1), m.group(2)
        if _periods.is_valid_iso_date(s) and _periods.is_valid_iso_date(e) and s < e:
            acc.add(m, s, e, "range")
    half_years: list[int] = []
    for m in _periods.HALF_YEAR_RE.finditer(masked):
        if not acc.overlaps(m):
            year, is_first = _periods.parse_half_year_match(m)
            half_years.append(year)
            acc.add(m, *_periods.half_year_bounds(year, is_first=is_first), "range")
    if half_years:
        for m in _BARE_HALF_YEAR_RE.finditer(masked):
            tag = m.group(1) or m.group(2)
            first = tag == "dau" if tag is not None else m.group(3) == "1"
            acc.add(m, *_periods.half_year_bounds(half_years[0], is_first=first), "range")
    for m in _WHOLE_DATASET_PERIOD_RE.finditer(masked):
        acc.add(m, "2025-01-01", "2026-04-01", "range")


def _collect_month_and_year_spans(masked: str, acc: _PeriodAccumulator) -> None:
    for m in _MONTH_YEAR_RE.finditer(masked):
        if not acc.overlaps(m) and (ym := _periods.parse_month_year_match(m)):
            acc.add(m, *_periods.month_bounds(*ym), "month")
    for m in _EN_MONTH_YEAR_RE.finditer(masked):
        ym = (int(m.group(2)), _periods.EN_MONTHS[m.group(1)])
        acc.add(m, *_periods.month_bounds(*ym), "month")
    for m in _periods.ISO_YM_RE.finditer(masked):
        acc.add(m, *_periods.month_bounds(int(m.group(1)), int(m.group(2))), "month")
    for m in _QUARTER_YEAR_RE.finditer(masked):
        q = _periods.ROMAN_TO_QUARTER.get(m.group(1)) or int(m.group(1))
        acc.add(m, *_periods.quarter_bounds(int(m.group(2)), q), "quarter")
    for m in _periods.BARE_MONTH_YEAR_RE.finditer(masked):
        acc.add(m, *_periods.month_bounds(int(m.group(2)), int(m.group(1))), "month")


def _collect_shorthand_and_years(masked: str, acc: _PeriodAccumulator) -> None:
    if q_years := [int(s.start[:4]) for s in acc.spans if s.granularity == "quarter"]:
        for m in _BARE_QUARTER_SHORTHAND_RE.finditer(masked):
            q = _periods.ROMAN_TO_QUARTER.get(m.group(1)) or int(m.group(1))
            acc.add(m, *_periods.quarter_bounds(q_years[0], q), "quarter")
    if m_years := [int(s.start[:4]) for s in acc.spans if s.granularity == "month"]:
        for m in re.finditer(r"\bthang\s+0?(\d{1,2})\b", masked):
            if 1 <= (mo := int(m.group(1))) <= 12:
                acc.add(m, *_periods.month_bounds(m_years[0], mo), "month")
    for m in _YEAR_CONTEXT_RE.finditer(masked):
        yr = int(m.group(1))
        acc.add(m, f"{yr:04d}-01-01", f"{yr + 1:04d}-01-01", "year")


def _extract_periods(cleaned: str) -> list[_PeriodSpan]:
    folded, acc = fold_ascii(cleaned), _PeriodAccumulator()
    masked = _ISSUE_DATE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), folded)
    masked = _pm._LEGAL_CITE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)
    _collect_range_spans(folded, masked, acc)
    _collect_month_and_year_spans(masked, acc)
    _collect_shorthand_and_years(masked, acc)
    acc.spans.sort(key=lambda item: item.pos)
    return acc.spans


def _distinct_period_spans(periods: Sequence[_PeriodSpan]) -> list[_PeriodSpan]:
    seen: dict[tuple[str, str], _PeriodSpan] = {}
    for s in periods:
        seen.setdefault((s.start, s.end), s)
    return list(seen.values())


def _select_comparison_periods(
    cleaned: str, periods: Sequence[_PeriodSpan]
) -> tuple[tuple[str, str], tuple[str, str]] | None:
    if len(dist := _distinct_period_spans(periods)) < 2:
        return None
    a, b, folded = dist[0], dist[1], fold_ascii(cleaned)
    sa, sb = (a.start, a.end), (b.start, b.end)
    if _FROM_TO_DIRECTION_RE.search(folded):
        return sa, sb
    if _VS_DIRECTION_RE.search(folded):
        return sb, sa
    return (sa, sb) if a.start <= b.start else (sb, sa)
