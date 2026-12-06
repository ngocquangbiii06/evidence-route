"""Deterministic numeric and date span extractor for Vietnamese legal quotes."""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Sequence
from decimal import Decimal, InvalidOperation

from evidence_route.contracts import EvidenceItem, ExtractedLegalSpan
from evidence_route.legal.extract_patterns import (
    _AGE_YEARS_RE,
    _BUSINESS_DAYS_RE,
    _CONDITION_CUE_RE,
    _DAYS_RE,
    _HOURS_RE,
    _MONTHLY_DAY_RE,
    _MONTHS_RE,
    _PERCENT_RE,
    _STATUTORY_DATE_RE,
    _STRUCTURAL_MASK_PATTERNS,
    _TIMES_RE,
    _VN_RATIO_PATTERNS,
    _VND_RAW_RE,
    _VND_SCALED_RE,
    _YEARS_RE,
)
from evidence_route.shared.text_norm import normalize_whitespace

_SpanRow = tuple[int, Decimal | str, str, str, str, str]
_SpanRecorder = Callable[[int, int, Decimal | str, str], None]

_DURATION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_HOURS_RE, "hours"),
    (_DAYS_RE, "days"),
    (_MONTHS_RE, "months"),
    (_YEARS_RE, "years"),
    (_AGE_YEARS_RE, "years"),
)


def _mask_structural_references(quote: str) -> str:
    """Replace structural legal references with equal-length spaces on a working copy."""
    chars = list(quote)
    for pattern in _STRUCTURAL_MASK_PATTERNS:
        for match in pattern.finditer(quote):
            for idx in range(match.start(), match.end()):
                if chars[idx] != "\n":
                    chars[idx] = " "
    return "".join(chars)


def _clean_decimal(value: Decimal) -> Decimal:
    if value == 0:
        return Decimal(0)
    if value == value.to_integral_value():
        return value.to_integral_value()
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return Decimal(text)


def _parse_scaled_vnd(num_str: str, scale_str: str) -> Decimal | None:
    scale_low = scale_str.strip().lower()
    if scale_low in {"tỷ", "tỉ"}:
        mult = Decimal("1000000000")
    elif scale_low == "triệu":
        mult = Decimal("1000000")
    elif scale_low in {"nghìn", "ngàn"}:
        mult = Decimal("1000")
    else:
        return None
    normalized = num_str.strip().replace(",", ".")
    try:
        parsed = Decimal(normalized) * mult
    except InvalidOperation:
        return None
    if not parsed.is_finite() or parsed < 0:
        return None
    return _clean_decimal(parsed)


def _parse_raw_vnd(num_str: str) -> Decimal | None:
    cleaned = num_str.strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned):
        normalized = cleaned.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", cleaned):
        normalized = cleaned.replace(",", "")
    else:
        normalized = cleaned.replace(",", ".")
    try:
        parsed = Decimal(normalized)
    except InvalidOperation:
        return None
    if not parsed.is_finite() or parsed < 0:
        return None
    return _clean_decimal(parsed)


def _extract_local_context(quote: str, start: int, end: int) -> tuple[str, str]:
    """Extract concise (subject, condition) strings from the clause containing [start:end]."""
    left_line = quote.rfind("\n", 0, start)
    right_line = quote.find("\n", end)
    line_start = 0 if left_line == -1 else left_line + 1
    line_end = len(quote) if right_line == -1 else right_line
    line = quote[line_start:line_end]

    rel_start = start - line_start
    rel_end = end - line_start
    seg_left = max(line.rfind(". ", 0, rel_start), line.rfind("; ", 0, rel_start))
    seg_start = 0 if seg_left == -1 else seg_left + 2
    dot_right = line.find(". ", rel_end)
    semi_right = line.find("; ", rel_end)
    candidates = [pos for pos in (dot_right, semi_right) if pos != -1]
    seg_end = min(candidates) if candidates else len(line)
    clause = normalize_whitespace(line[seg_start:seg_end])
    clause = re.sub(r"^(?:\d+\.|[a-zđ]\))\s*", "", clause, flags=re.IGNORECASE).strip(" ;.")

    cond_match = _CONDITION_CUE_RE.search(clause)
    condition = normalize_whitespace(cond_match.group(1)).strip(" ,;.")[:120] if cond_match else ""
    subject = clause[:120]
    return subject, condition


def _collect_date_and_vnd_spans(working: str, record: _SpanRecorder) -> None:
    for m in _STATUTORY_DATE_RE.finditer(working):
        try:
            iso = datetime.date(
                int(m.group("year")), int(m.group("month")), int(m.group("day"))
            ).isoformat()
        except ValueError:
            continue
        record(m.start(), m.end(), iso, "date")

    for m in _MONTHLY_DAY_RE.finditer(working):
        day = int(m.group("day"))
        if 1 <= day <= 31:
            record(m.start(), m.end(), Decimal(day), "day_of_month")

    for m in _VND_SCALED_RE.finditer(working):
        val = _parse_scaled_vnd(m.group("num"), m.group("scale"))
        if val is not None:
            record(m.start(), m.end(), val, "VND")

    for m in _VND_RAW_RE.finditer(working):
        val = _parse_raw_vnd(m.group("num"))
        if val is not None:
            record(m.start(), m.end(), val, "VND")


def _collect_rate_duration_and_ratio_spans(working: str, record: _SpanRecorder) -> None:
    for m in _PERCENT_RE.finditer(working):
        try:
            pct = _clean_decimal(Decimal(m.group("num").replace(",", ".")))
        except InvalidOperation:
            continue
        if pct.is_finite():
            record(m.start(), m.end(), pct, "percent")

    for m in _BUSINESS_DAYS_RE.finditer(working):
        record(m.start(), m.end(), Decimal(int(m.group("num"))), "business_days")

    for pattern, unit in _DURATION_PATTERNS:
        for m in pattern.finditer(working):
            record(m.start(), m.end(), Decimal(int(m.group("num"))), unit)

    for m in _TIMES_RE.finditer(working):
        record(m.start(), m.end(), Decimal(int(m.group("num"))), "times")

    for pattern, ratio_val in _VN_RATIO_PATTERNS:
        for m in pattern.finditer(working):
            record(m.start(), m.end(), ratio_val, "ratio")


def _build_unique_spans(item: EvidenceItem, found: list[_SpanRow]) -> list[ExtractedLegalSpan]:
    found.sort(key=lambda row: row[0])
    spans: list[ExtractedLegalSpan] = []
    seen_keys: set[tuple[Decimal | str, str, str, str]] = set()
    for _start, value, unit, quote_span, subject, condition in found:
        dedupe_key = (value, unit, quote_span, subject)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        spans.append(
            ExtractedLegalSpan(
                evidence_id=item.evidence_id,
                source_ref=item.source_ref,
                source_version=item.source_version,
                value=value,
                unit=unit,
                quote_span=quote_span,
                subject=subject,
                condition=condition,
            )
        )
    return spans


def _extract_spans_from_item(item: EvidenceItem) -> list[ExtractedLegalSpan]:
    quote = item.quote
    if not quote or not quote.strip():
        return []

    working = _mask_structural_references(quote)
    claimed = [False] * len(working)
    found: list[_SpanRow] = []

    def _record(start: int, end: int, value: Decimal | str, unit: str) -> None:
        if start < 0 or end > len(quote) or start >= end or any(claimed[start:end]):
            return
        quote_span = quote[start:end].strip()
        if not quote_span:
            return
        claimed[start:end] = [True] * (end - start)
        subject, condition = _extract_local_context(quote, start, end)
        found.append((start, value, unit, quote_span, subject, condition))

    _collect_date_and_vnd_spans(working, _record)
    _collect_rate_duration_and_ratio_spans(working, _record)
    return _build_unique_spans(item, found)


def extract_legal_spans(evidence_items: Sequence[EvidenceItem]) -> list[ExtractedLegalSpan]:
    """Deterministically extract numeric/date spans from legal EV_RAG_* quotes without mutation."""
    results: list[ExtractedLegalSpan] = []
    for item in evidence_items:
        if item.agent != "legal" and not item.evidence_id.startswith("EV_RAG_"):
            continue
        results.extend(_extract_spans_from_item(item))
    return results


__all__ = ["extract_legal_spans"]
