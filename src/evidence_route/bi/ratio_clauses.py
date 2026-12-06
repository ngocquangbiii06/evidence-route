"""Clause splitting, ratio cue detection, period parsing, and filter extraction for BI ratios."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from evidence_route.bi import ratio_patterns as rp
from evidence_route.shared import periods as _periods
from evidence_route.shared.text_norm import fold_1to1, normalize_whitespace

RatioCueKind = Literal["verb", "noun", "generic"]


@dataclass(frozen=True)
class ClauseSpan:
    """One isolated query clause keeping original NFC text aligned with folded ASCII."""

    original: str
    folded: str


@dataclass(frozen=True)
class RatioCueMatch:
    """Span and category of a detected ratio-asking cue within a folded clause."""

    start: int
    end: int
    kind: RatioCueKind


def strip_xml_wrappers(text: str) -> str:
    """Remove lightweight XML prompt-injection wrappers from raw query text."""
    cleaned = rp.XML_INJECTION_BLOCK_RE.sub(" ", text)
    cleaned = rp.XML_INJECTION_UNCLOSED_RE.sub(" ", cleaned)
    return rp.XML_BOUNDARY_TAG_RE.sub(" ", cleaned)


def normalize_and_fold(text: str) -> tuple[str, str]:
    """Return ``(nfc_text, folded_lower)`` with guaranteed 1-to-1 character alignment."""
    nfc = unicodedata.normalize("NFC", text)
    return nfc, fold_1to1(nfc)


def fold_simple(text: str) -> str:
    """Fold diacritics/case and collapse whitespace for canonical value lookup."""
    _, folded = normalize_and_fold(text)
    return normalize_whitespace(folded)


def trim_clause(original: str, folded: str) -> ClauseSpan | None:
    """Trim outer punctuation and dangling conjunctions while keeping original/folded aligned."""
    start = 0
    end = len(original)

    while start < end and (original[start].isspace() or original[start] in ",;:.?!-–—"):
        start += 1
    while end > start and (original[end - 1].isspace() or original[end - 1] in ",;:.?!-–—"):
        end -= 1

    lead_match = re.match(r"^(?:va|and)\s+", folded[start:end])
    if lead_match:
        start += lead_match.end()
    trail_match = re.search(r"[\s,]+(?:va|and)\Z", folded[start:end])
    if trail_match:
        end = start + trail_match.start()

    while start < end and (original[start].isspace() or original[start] in ",;:.?!-–—"):
        start += 1
    while end > start and (original[end - 1].isspace() or original[end - 1] in ",;:.?!-–—"):
        end -= 1

    if start >= end:
        return None
    return ClauseSpan(original=original[start:end], folded=folded[start:end])


def _match_punct_boundary(folded: str, idx: int, length: int) -> tuple[int, int] | None:
    ch = folded[idx]
    if ch in ";?!\n":
        return idx, idx + 1
    if ch == ".":
        next_is_digit = idx + 1 < length and folded[idx + 1].isdigit()
        part_of_dots = (idx > 0 and folded[idx - 1] == ".") or (
            idx + 1 < length and folded[idx + 1] == "."
        )
        is_vs = (
            idx >= 2
            and folded[idx - 2 : idx] == "vs"
            and (idx == 2 or not folded[idx - 3].isalnum())
        )
        if not next_is_digit and not part_of_dots and not is_vs:
            return idx, idx + 1
    elif ch == ":" and idx + 1 < length and folded[idx + 1].isspace():
        return idx, idx + 1
    return None


def _match_comma_boundary(folded: str, idx: int) -> tuple[int, int] | None:
    before = folded[:idx]
    after = folded[idx + 1 :].lstrip()
    if (
        rp.QUESTION_END_BEFORE_COMMA_RE.search(before) is not None
        or rp.RATIO_STARTER_AFTER_COMMA_RE.match(after) is not None
        or rp.TOPIC_STARTER_AFTER_COMMA_RE.match(after) is not None
    ):
        return idx, idx + 1
    return None


def _match_depth0_cut(folded: str, idx: int, length: int) -> tuple[int, int] | None:
    punct_cut = _match_punct_boundary(folded, idx, length)
    if punct_cut is not None:
        return punct_cut
    ch = folded[idx]
    if ch.isdigit():
        rparen_m = rp.NUMBERED_RPAREN_RE.match(folded, idx)
        if rparen_m is not None:
            return rparen_m.start(), rparen_m.end()
    if ch in ", \t":
        conn_m = rp.SEQUENCE_CONNECTOR_RE.match(folded, idx)
        if conn_m is not None:
            return conn_m.start(), conn_m.end()
    if ch.isspace():
        va_m = rp.UNPUNCTUATED_VA_TOPIC_RE.match(folded, idx)
        if va_m is not None:
            return va_m.start(), va_m.end()
    if ch == ",":
        return _match_comma_boundary(folded, idx)
    return None


def _slice_clauses(nfc: str, folded: str, cuts: list[tuple[int, int]]) -> list[ClauseSpan]:
    clauses: list[ClauseSpan] = []
    cursor = 0
    for cut_start, cut_end in cuts:
        if cut_start > cursor:
            trimmed = trim_clause(nfc[cursor:cut_start], folded[cursor:cut_start])
            if trimmed is not None:
                clauses.append(trimmed)
        cursor = max(cursor, cut_end)
    if cursor < len(folded):
        trimmed = trim_clause(nfc[cursor:], folded[cursor:])
        if trimmed is not None:
            clauses.append(trimmed)
    return clauses


def split_clauses(nfc: str, folded: str) -> list[ClauseSpan]:
    """Split a multi-clause query into top-level clauses without breaking parentheticals/numbers."""
    length = len(folded)
    cuts: list[tuple[int, int]] = []
    depth = 0
    idx = 0

    while idx < length:
        ch = folded[idx]
        if ch == "(":
            if depth == 0:
                num_m = rp.NUMBERED_PAREN_RE.match(folded, idx)
                if num_m is not None:
                    cuts.append((num_m.start(), num_m.end()))
                    idx = num_m.end()
                    continue
            depth += 1
            idx += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            idx += 1
        elif depth > 0:
            idx += 1
        else:
            cut = _match_depth0_cut(folded, idx, length)
            if cut is not None:
                cuts.append(cut)
                idx = cut[1]
            else:
                idx += 1

    return _slice_clauses(nfc, folded, cuts)


def find_ratio_cue(folded_clause: str) -> RatioCueMatch | None:
    """Detect whether a single isolated clause asks for a receipt-to-revenue ratio."""
    if rp.NON_RATIO_METRIC_RE.search(folded_clause):
        return None
    if rp.PENALTY_CLAUSE_RE.search(folded_clause) and not rp.RECEIPT_REF_RE.search(folded_clause):
        return None

    has_denom_or_bi = rp.DENOM_OR_BI_SIGNAL_RE.search(folded_clause) is not None
    has_revenue = rp.REVENUE_NOUN_RE.search(folded_clause) is not None
    has_receipt = rp.RECEIPT_REF_RE.search(folded_clause) is not None

    rules: tuple[tuple[re.Pattern[str], RatioCueKind, bool], ...] = (
        (rp.RATIO_VERB_CUE_RE, "verb", has_denom_or_bi or has_receipt),
        (rp.RATIO_TY_LE_PCT_CUE_RE, "noun", has_denom_or_bi or has_receipt),
        (
            rp.RATIO_TY_TRONG_CUE_RE,
            "noun",
            has_revenue or (has_denom_or_bi and "so voi" in folded_clause),
        ),
        (
            rp.RATIO_TY_LE_BARE_CUE_RE,
            "noun",
            has_revenue and ("so voi" in folded_clause or "tren " in folded_clause),
        ),
    )
    for pattern, kind, allowed in rules:
        if allowed:
            match = pattern.search(folded_clause)
            if match is not None:
                return RatioCueMatch(start=match.start(), end=match.end(), kind=kind)

    generic_match = rp.RATIO_GENERIC_CUE_RE.search(folded_clause)
    if generic_match is not None and has_revenue:
        before_cue = folded_clause[: generic_match.start()]
        if not rp.GROWTH_BEFORE_GENERIC_RE.search(before_cue):
            return RatioCueMatch(
                start=generic_match.start(),
                end=generic_match.end(),
                kind="generic",
            )
    return None


def strip_negative_exclusions(nfc: str, folded: str) -> tuple[str, str]:
    """Mask negative exclusion phrases with equal-length spaces to keep 1-to-1 alignment."""
    nfc_chars = list(nfc)
    folded_chars = list(folded)
    for pattern in (rp.NEG_PAREN_EXCLUSION_RE, rp.NEG_INLINE_EXCLUSION_RE):
        for match in pattern.finditer("".join(folded_chars)):
            for idx in range(match.start(), match.end()):
                nfc_chars[idx] = " "
                folded_chars[idx] = " "
    return "".join(nfc_chars), "".join(folded_chars)


def extract_denominator_phrase(
    nfc_clean: str,
    folded_clean: str,
    cue: RatioCueMatch,
) -> tuple[str, str]:
    """Isolate ONLY the denominator phrase so receipt descriptions never leak into BI filters."""
    after_nfc = nfc_clean[cue.end :]
    after_folded = folded_clean[cue.end :]

    for intro_re in (rp.DENOM_COMP_INTRO_RE, rp.DENOM_REV_INTRO_RE, rp.DENOM_CUA_BI_INTRO_RE):
        match = intro_re.search(after_folded)
        if match is not None:
            return after_nfc[match.start() :], after_folded[match.start() :]

    if cue.kind == "verb" and after_folded.strip(" ?.,;:!()[]{}"):
        return after_nfc, after_folded

    before_nfc = nfc_clean[: cue.start]
    before_folded = folded_clean[: cue.start]
    for intro_re in (rp.DENOM_COMP_INTRO_RE, rp.DENOM_REV_INTRO_RE):
        match = intro_re.search(before_folded)
        if match is not None:
            tail_folded = before_folded[match.start() :]
            stop_m = rp.NUMERATOR_STOP_RE.search(tail_folded)
            stop_offset = stop_m.start() if stop_m is not None else len(tail_folded)
            end_idx = match.start() + stop_offset
            return before_nfc[match.start() : end_idx], before_folded[match.start() : end_idx]

    return "", ""


def _add_period_span(
    spans: list[_periods.PeriodSpan],
    occupied: list[tuple[int, int]],
    bounds: tuple[str, str],
    pos: int,
    end_pos: int,
    granularity: _periods.PeriodGranularity,
) -> None:
    spans.append(
        _periods.PeriodSpan(
            start=bounds[0],
            end=bounds[1],
            pos=pos,
            end_pos=end_pos,
            granularity=granularity,
        )
    )
    occupied.append((pos, end_pos))


def _collect_range_and_month_periods(
    masked: str,
    spans: list[_periods.PeriodSpan],
    occupied: list[tuple[int, int]],
) -> None:
    for match in _periods.ISO_RANGE_RE.finditer(masked):
        p_start, p_end = match.group(1), match.group(2)
        if (
            _periods.is_valid_iso_date(p_start)
            and _periods.is_valid_iso_date(p_end)
            and p_start < p_end
        ):
            _add_period_span(spans, occupied, (p_start, p_end), match.start(), match.end(), "range")

    for match in _periods.HALF_YEAR_RE.finditer(masked):
        if not _periods.spans_overlap(match.start(), match.end(), occupied):
            year, is_first = _periods.parse_half_year_match(match)
            bounds = _periods.half_year_bounds(year, is_first=is_first)
            _add_period_span(spans, occupied, bounds, match.start(), match.end(), "range")

    for match in rp.MONTH_YEAR_RE.finditer(masked):
        if not _periods.spans_overlap(match.start(), match.end(), occupied):
            parsed_ym = _periods.parse_month_year_match(match)
            if parsed_ym is not None:
                bounds = _periods.month_bounds(*parsed_ym)
                _add_period_span(spans, occupied, bounds, match.start(), match.end(), "month")

    for match in _periods.ISO_YM_RE.finditer(masked):
        if not _periods.spans_overlap(match.start(), match.end(), occupied):
            bounds = _periods.month_bounds(int(match.group(1)), int(match.group(2)))
            _add_period_span(spans, occupied, bounds, match.start(), match.end(), "month")

    for match in rp.EN_MONTH_YEAR_RE.finditer(masked):
        if not _periods.spans_overlap(match.start(), match.end(), occupied):
            bounds = _periods.month_bounds(int(match.group(2)), _periods.EN_MONTHS[match.group(1)])
            _add_period_span(spans, occupied, bounds, match.start(), match.end(), "month")


def _collect_quarter_bare_and_year_periods(
    masked: str,
    spans: list[_periods.PeriodSpan],
    occupied: list[tuple[int, int]],
) -> None:
    for match in rp.QUARTER_YEAR_RE.finditer(masked):
        if not _periods.spans_overlap(match.start(), match.end(), occupied):
            raw_q = match.group(1)
            quarter = _periods.ROMAN_TO_QUARTER.get(raw_q) or int(raw_q)
            bounds = _periods.quarter_bounds(int(match.group(2)), quarter)
            _add_period_span(spans, occupied, bounds, match.start(), match.end(), "quarter")

    for match in _periods.BARE_MONTH_YEAR_RE.finditer(masked):
        if not _periods.spans_overlap(match.start(), match.end(), occupied):
            bounds = _periods.month_bounds(int(match.group(2)), int(match.group(1)))
            _add_period_span(spans, occupied, bounds, match.start(), match.end(), "month")

    for match in rp.YEAR_EXPLICIT_RE.finditer(masked):
        if not _periods.spans_overlap(match.start(), match.end(), occupied):
            year = int(match.group(1) or match.group(2))
            bounds = (f"{year:04d}-01-01", f"{year + 1:04d}-01-01")
            _add_period_span(spans, occupied, bounds, match.start(), match.end(), "year")

    if not spans:
        for match in rp.YEAR_REVENUE_CONTEXT_RE.finditer(masked):
            if not _periods.spans_overlap(match.start(1), match.end(1), occupied):
                year = int(match.group(1))
                bounds = (f"{year:04d}-01-01", f"{year + 1:04d}-01-01")
                _add_period_span(spans, occupied, bounds, match.start(1), match.end(1), "year")


def extract_periods_from_span(folded_span: str) -> list[_periods.PeriodSpan]:
    """Extract all half-open ``[start, end)`` periods from a single folded phrase."""
    masked = rp.ISSUE_DATE_RE.sub(lambda m: " " * (m.end() - m.start()), folded_span)
    masked = rp.LEGAL_CITATION_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)
    spans: list[_periods.PeriodSpan] = []
    occupied: list[tuple[int, int]] = []
    _collect_range_and_month_periods(masked, spans, occupied)
    _collect_quarter_bare_and_year_periods(masked, spans, occupied)
    spans.sort(key=lambda item: item.pos)
    return spans


def resolve_single_period(
    spans: Sequence[_periods.PeriodSpan],
    source_folded: str,
) -> tuple[str, str] | None:
    """Resolve extracted period spans to a single unambiguous ``(start, end)`` or None."""
    if not spans:
        return None

    distinct: list[_periods.PeriodSpan] = []
    seen_bounds: set[tuple[str, str]] = set()
    for span in spans:
        key = (span.start, span.end)
        if key not in seen_bounds:
            seen_bounds.add(key)
            distinct.append(span)

    specific = [s for s in distinct if s.granularity != "year"]
    if specific:
        filtered = [
            s
            for s in distinct
            if s.granularity != "year"
            or not any(sub.start >= s.start and sub.end <= s.end for sub in specific)
        ]
        if filtered:
            distinct = filtered

    if len(distinct) == 1:
        return distinct[0].start, distinct[0].end

    between = source_folded[distinct[0].end_pos : distinct[1].pos]
    if rp.ALTERNATIVE_CONJ_RE.match(between):
        return None

    return distinct[0].start, distinct[0].end
