"""Clause-level BI ratio denominator extraction and strict ToolResult binding (R05).

Standalone module (stdlib + pydantic + evidence_route.contracts only) so rules,
decomposer, engine, and single_agent can import it without circular dependencies.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import Field

from evidence_route.bi import ratio_clauses as _rc
from evidence_route.bi import ratio_patterns as _rp
from evidence_route.contracts import ContractModel, ToolResult
from evidence_route.shared import periods as _periods

RatioBindingStatus = Literal["bound", "missing_period", "ambiguous", "not_applicable"]
_PeriodGranularity = _periods.PeriodGranularity
_RatioCueKind = _rc.RatioCueKind


class RatioDenominatorSpec(ContractModel):
    """Parsed clause-level denominator specification for a receipt-to-revenue ratio query."""

    has_ratio_clause: bool
    ratio_clause_text: str
    period_start: str | None = None
    period_end: str | None = None
    filters: dict[str, list[str]] = Field(default_factory=dict)
    whole_company: bool = False
    has_explicit_period: bool = False
    has_explicit_segment: bool = False


class RatioBindingResult(ContractModel):
    """Outcome of binding a ratio clause strictly against BI aggregate_metric invocations."""

    status: RatioBindingStatus
    spec: RatioDenominatorSpec | None = None
    selected_bi_result: ToolResult | None = None
    target_period: tuple[str, str] | None = None
    target_filters: dict[str, list[str]] = Field(default_factory=dict)
    missing_premises: tuple[str, ...] = ()
    clarification_question: str | None = None


_ClauseSpan = _rc.ClauseSpan
_RatioCueMatch = _rc.RatioCueMatch
_PeriodSpan = _periods.PeriodSpan

_REVENUE_NOUN_RE = _rp.REVENUE_NOUN_RE
_DISQUALIFY_SETUP_CLAUSE_RE = _rp.DISQUALIFY_SETUP_CLAUSE_RE
_PURE_SETUP_FRAMING_TOKENS = _rp.PURE_SETUP_FRAMING_TOKENS
_NEG_PAREN_EXCLUSION_RE = _rp.NEG_PAREN_EXCLUSION_RE
_NEG_INLINE_EXCLUSION_RE = _rp.NEG_INLINE_EXCLUSION_RE
_DENOM_COMP_INTRO_RE = _rp.DENOM_COMP_INTRO_RE
_DENOM_REV_INTRO_RE = _rp.DENOM_REV_INTRO_RE
_DENOM_CUA_BI_INTRO_RE = _rp.DENOM_CUA_BI_INTRO_RE
_NUMERATOR_STOP_RE = _rp.NUMERATOR_STOP_RE
_WHOLE_COMPANY_RE = _rp.WHOLE_COMPANY_RE

_ISSUE_DATE_RE = _rp.ISSUE_DATE_RE
_LEGAL_CITATION_MASK_RE = _rp.LEGAL_CITATION_MASK_RE
_ISO_RANGE_RE = _periods.ISO_RANGE_RE
_HALF_YEAR_RE = _periods.HALF_YEAR_RE
_MONTH_YEAR_RE = _rp.MONTH_YEAR_RE
_ISO_YM_RE = _periods.ISO_YM_RE
_EN_MONTHS = _periods.EN_MONTHS
_EN_MONTH_YEAR_RE = _rp.EN_MONTH_YEAR_RE
_BARE_MONTH_YEAR_RE = _periods.BARE_MONTH_YEAR_RE
_QUARTER_YEAR_RE = _rp.QUARTER_YEAR_RE
_ROMAN_TO_QUARTER = _periods.ROMAN_TO_QUARTER
_YEAR_EXPLICIT_RE = _rp.YEAR_EXPLICIT_RE
_YEAR_REVENUE_CONTEXT_RE = _rp.YEAR_REVENUE_CONTEXT_RE
_ALTERNATIVE_CONJ_RE = _rp.ALTERNATIVE_CONJ_RE
_CANONICAL_DIM_MAP = _rp.CANONICAL_DIM_MAP
_CANONICAL_VALUE_MAP = _rp.CANONICAL_VALUE_MAP
_CHANNEL_PATTERNS = _rp.CHANNEL_PATTERNS
_REGION_PATTERNS = _rp.REGION_PATTERNS
_PRODUCT_PATTERNS = _rp.PRODUCT_PATTERNS


_strip_xml_wrappers = _rc.strip_xml_wrappers
_normalize_and_fold = _rc.normalize_and_fold
_fold_simple = _rc.fold_simple
_trim_clause = _rc.trim_clause
_split_clauses = _rc.split_clauses
_find_ratio_cue = _rc.find_ratio_cue


def _strip_negative_exclusions(nfc: str, folded: str) -> tuple[str, str]:
    """Mask negative exclusion phrases with equal-length spaces to keep 1-to-1 alignment."""
    nfc_chars = list(nfc)
    folded_chars = list(folded)
    for pattern in (_NEG_PAREN_EXCLUSION_RE, _NEG_INLINE_EXCLUSION_RE):
        for match in pattern.finditer("".join(folded_chars)):
            for idx in range(match.start(), match.end()):
                nfc_chars[idx] = " "
                folded_chars[idx] = " "
    return "".join(nfc_chars), "".join(folded_chars)


def _extract_denominator_phrase(
    nfc_clean: str,
    folded_clean: str,
    cue: _RatioCueMatch,
) -> tuple[str, str]:
    """Isolate ONLY the denominator phrase so receipt descriptions never leak into BI filters."""
    after_nfc = nfc_clean[cue.end :]
    after_folded = folded_clean[cue.end :]

    for intro_re in (_DENOM_COMP_INTRO_RE, _DENOM_REV_INTRO_RE, _DENOM_CUA_BI_INTRO_RE):
        match = intro_re.search(after_folded)
        if match is not None:
            return after_nfc[match.start() :], after_folded[match.start() :]

    if cue.kind == "verb" and after_folded.strip(" ?.,;:!()[]{}"):
        return after_nfc, after_folded

    # Inverted order fallback (denominator precedes ratio cue).
    before_nfc = nfc_clean[: cue.start]
    before_folded = folded_clean[: cue.start]
    for intro_re in (_DENOM_COMP_INTRO_RE, _DENOM_REV_INTRO_RE):
        match = intro_re.search(before_folded)
        if match is not None:
            tail_folded = before_folded[match.start() :]
            stop_m = _NUMERATOR_STOP_RE.search(tail_folded)
            stop_offset = stop_m.start() if stop_m is not None else len(tail_folded)
            end_idx = match.start() + stop_offset
            return before_nfc[match.start() : end_idx], before_folded[match.start() : end_idx]

    return "", ""


_month_bounds = _periods.month_bounds
_quarter_bounds = _periods.quarter_bounds
_is_valid_iso_date = _periods.is_valid_iso_date


def _extract_periods_from_span(folded_span: str) -> list[_PeriodSpan]:
    """Extract all half-open [start, end) periods from a single folded phrase."""
    # Mask receipt issue dates and statutory doc numbers so they are not confused with BI periods.
    masked = _ISSUE_DATE_RE.sub(lambda m: " " * (m.end() - m.start()), folded_span)
    masked = _LEGAL_CITATION_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)
    spans: list[_PeriodSpan] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return _periods.spans_overlap(start, end, occupied)

    for match in _ISO_RANGE_RE.finditer(masked):
        p_start, p_end = match.group(1), match.group(2)
        if _is_valid_iso_date(p_start) and _is_valid_iso_date(p_end) and p_start < p_end:
            spans.append(
                _PeriodSpan(
                    start=p_start,
                    end=p_end,
                    pos=match.start(),
                    end_pos=match.end(),
                    granularity="range",
                )
            )
            occupied.append((match.start(), match.end()))

    for match in _HALF_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        year, is_first = _periods.parse_half_year_match(match)
        p_start, p_end = _periods.half_year_bounds(year, is_first=is_first)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="range",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        parsed_ym = _periods.parse_month_year_match(match)
        if parsed_ym is not None:
            p_start, p_end = _month_bounds(*parsed_ym)
            spans.append(
                _PeriodSpan(
                    start=p_start,
                    end=p_end,
                    pos=match.start(),
                    end_pos=match.end(),
                    granularity="month",
                )
            )
            occupied.append((match.start(), match.end()))

    for match in _ISO_YM_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        year = int(match.group(1))
        month = int(match.group(2))
        p_start, p_end = _month_bounds(year, month)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="month",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _EN_MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        month = _EN_MONTHS[match.group(1)]
        year = int(match.group(2))
        p_start, p_end = _month_bounds(year, month)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="month",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _QUARTER_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        raw_q = match.group(1)
        quarter = _ROMAN_TO_QUARTER[raw_q] if raw_q in _ROMAN_TO_QUARTER else int(raw_q)
        year = int(match.group(2))
        p_start, p_end = _quarter_bounds(year, quarter)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="quarter",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _BARE_MONTH_YEAR_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        month = int(match.group(1))
        year = int(match.group(2))
        p_start, p_end = _month_bounds(year, month)
        spans.append(
            _PeriodSpan(
                start=p_start,
                end=p_end,
                pos=match.start(),
                end_pos=match.end(),
                granularity="month",
            )
        )
        occupied.append((match.start(), match.end()))

    for match in _YEAR_EXPLICIT_RE.finditer(masked):
        if _overlaps(match.start(), match.end()):
            continue
        year = int(match.group(1) or match.group(2))
        spans.append(
            _PeriodSpan(
                start=f"{year:04d}-01-01",
                end=f"{year + 1:04d}-01-01",
                pos=match.start(),
                end_pos=match.end(),
                granularity="year",
            )
        )
        occupied.append((match.start(), match.end()))

    if not spans:
        for match in _YEAR_REVENUE_CONTEXT_RE.finditer(masked):
            if _overlaps(match.start(1), match.end(1)):
                continue
            year = int(match.group(1))
            spans.append(
                _PeriodSpan(
                    start=f"{year:04d}-01-01",
                    end=f"{year + 1:04d}-01-01",
                    pos=match.start(1),
                    end_pos=match.end(1),
                    granularity="year",
                )
            )
            occupied.append((match.start(1), match.end(1)))

    spans.sort(key=lambda item: item.pos)
    return spans


def _resolve_single_period(
    spans: Sequence[_PeriodSpan],
    source_folded: str,
) -> tuple[str, str] | None:
    """Resolve extracted period spans to a single unambiguous (start, end) or None."""
    if not spans:
        return None

    # Deduplicate identical bounds (e.g. "tháng 01/2026 (2026-01-01..2026-02-01)").
    distinct: list[_PeriodSpan] = []
    seen_bounds: set[tuple[str, str]] = set()
    for span in spans:
        key = (span.start, span.end)
        if key not in seen_bounds:
            seen_bounds.add(key)
            distinct.append(span)

    # Drop an enclosing year when a specific sub-period inside that year is present
    # (e.g. "tháng 01/2026 trong năm 2026").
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

    # Explicit alternative periods ("tháng 01/2026 hay tháng 02/2026") require clarification.
    between = source_folded[distinct[0].end_pos : distinct[1].pos]
    if _ALTERNATIVE_CONJ_RE.match(between):
        return None

    return distinct[0].start, distinct[0].end


def _normalize_filters(raw_filters: Any) -> dict[str, list[str]]:
    """Canonicalize BI filter mappings to sorted keys and deduplicated sorted value lists."""
    if not isinstance(raw_filters, Mapping) or not raw_filters:
        return {}

    normalized: dict[str, list[str]] = {}
    for raw_key, raw_val in raw_filters.items():
        if raw_key is None or raw_val is None:
            continue
        key_clean = str(raw_key).strip()
        if not key_clean:
            continue
        dim = _CANONICAL_DIM_MAP.get(key_clean.lower(), key_clean)

        if isinstance(raw_val, str):
            raw_items: list[Any] = [raw_val]
        elif isinstance(raw_val, (list, tuple, set, frozenset)):
            raw_items = list(raw_val)
        else:
            raw_items = [raw_val]

        val_map = _CANONICAL_VALUE_MAP.get(dim, {})
        values: list[str] = []
        for item in raw_items:
            if item is None:
                continue
            item_clean = str(item).strip()
            if not item_clean:
                continue
            folded_item = _fold_simple(item_clean)
            canonical_val = val_map.get(folded_item, item_clean)
            if canonical_val not in values:
                values.append(canonical_val)

        if values:
            existing = normalized.get(dim, [])
            merged = sorted(set(existing).union(values))
            normalized[dim] = merged

    return {k: normalized[k] for k in sorted(normalized)}


def _extract_denominator_filters(denom_nfc: str, denom_folded: str) -> dict[str, list[str]]:
    """Extract canonical BI dimension filters strictly from the denominator phrase."""
    if not denom_folded.strip():
        return {}

    raw: dict[str, list[str]] = {}

    channels: list[str] = []
    for canonical, pattern, use_nfc in _CHANNEL_PATTERNS:
        target_text = denom_nfc if use_nfc else denom_folded
        if pattern.search(target_text) and canonical not in channels:
            channels.append(canonical)
    if channels:
        raw["Channel"] = channels

    regions: list[str] = []
    for canonical, pattern in _REGION_PATTERNS:
        if pattern.search(denom_folded) and canonical not in regions:
            regions.append(canonical)
    if regions:
        raw["Region"] = regions

    products: list[str] = []
    for canonical, pattern in _PRODUCT_PATTERNS:
        if pattern.search(denom_folded) and canonical not in products:
            products.append(canonical)
    if products:
        raw["Product"] = products

    return _normalize_filters(raw)


def _is_period_only_setup_clause(
    prev_folded_clean: str,
    prev_periods: Sequence[_PeriodSpan],
) -> bool:
    """Allow setup-clause period inheritance ONLY for pure period-framing lead-ins."""
    if not prev_periods or len(prev_folded_clean) > 80:
        return False
    if _DISQUALIFY_SETUP_CLAUSE_RE.search(prev_folded_clean) is not None:
        return False
    if len({(p.start, p.end) for p in prev_periods}) != 1:
        return False

    chars = list(prev_folded_clean)
    for span in prev_periods:
        for idx in range(max(0, span.pos), min(len(chars), span.end_pos)):
            chars[idx] = " "
    remainder = "".join(chars)
    remaining_tokens = re.findall(r"[a-z0-9]+", remainder)
    return all(tok in _PURE_SETUP_FRAMING_TOKENS for tok in remaining_tokens)


def extract_ratio_denominator_spec(query: str) -> RatioDenominatorSpec | None:
    """Isolate the ratio-asking clause and parse its BI denominator period & segment filters."""
    if not isinstance(query, str) or not query.strip():
        return None

    stripped = re.sub(r"[ \t]+", " ", _strip_xml_wrappers(query))
    if not stripped.strip():
        return None

    nfc, folded = _normalize_and_fold(stripped)
    clauses = _split_clauses(nfc, folded)

    candidates: list[tuple[int, RatioDenominatorSpec]] = []
    for clause_idx, clause in enumerate(clauses):
        cue = _find_ratio_cue(clause.folded)
        if cue is None:
            continue

        nfc_clean, folded_clean = _strip_negative_exclusions(clause.original, clause.folded)
        denom_nfc, denom_folded = _extract_denominator_phrase(nfc_clean, folded_clean, cue)

        filters = _extract_denominator_filters(denom_nfc, denom_folded)
        has_explicit_segment = bool(filters)
        whole_company = (
            not has_explicit_segment
            and bool(denom_folded.strip())
            and (
                _WHOLE_COMPANY_RE.search(denom_folded) is not None
                or _REVENUE_NOUN_RE.search(denom_folded) is not None
            )
        )

        # Prefer period inside the denominator phrase, else the same isolated ratio clause,
        # else an unambiguous period-only leading setup clause immediately preceding it.
        denom_periods = _extract_periods_from_span(denom_folded)
        resolved_period = _resolve_single_period(denom_periods, denom_folded)
        clause_periods: list[_PeriodSpan] = []
        if resolved_period is None and not denom_periods:
            clause_periods = _extract_periods_from_span(folded_clean)
            resolved_period = _resolve_single_period(clause_periods, folded_clean)
        if resolved_period is None and not denom_periods and not clause_periods and clause_idx > 0:
            prev_clause = clauses[clause_idx - 1]
            if (
                len(prev_clause.folded) <= 80
                and _DISQUALIFY_SETUP_CLAUSE_RE.search(prev_clause.folded) is None
            ):
                _, prev_folded_clean = _strip_negative_exclusions(
                    prev_clause.original, prev_clause.folded
                )
                prev_periods = _extract_periods_from_span(prev_folded_clean)
                if _is_period_only_setup_clause(prev_folded_clean, prev_periods):
                    resolved_period = _resolve_single_period(prev_periods, prev_folded_clean)

        period_start = resolved_period[0] if resolved_period is not None else None
        period_end = resolved_period[1] if resolved_period is not None else None
        has_explicit_period = resolved_period is not None

        clause_text = re.sub(r"\s+", " ", clause.original).strip()
        spec = RatioDenominatorSpec(
            has_ratio_clause=True,
            ratio_clause_text=clause_text,
            period_start=period_start,
            period_end=period_end,
            filters=filters,
            whole_company=whole_company,
            has_explicit_period=has_explicit_period,
            has_explicit_segment=has_explicit_segment,
        )
        score = (
            (2 if _REVENUE_NOUN_RE.search(denom_folded) else 0)
            + (2 if has_explicit_period else 0)
            + (1 if has_explicit_segment or whole_company else 0)
        )
        candidates.append((score, spec))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _parse_source_ref_scope(res: ToolResult) -> dict[str, Any] | None:
    if not res.evidence:
        return None
    raw_ref = res.evidence[0].source_ref.split("#", 1)[0].strip()
    if not raw_ref.startswith("{"):
        return None
    try:
        parsed = json.loads(raw_ref)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_period_from_dict(container: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    if not isinstance(container, Mapping):
        return None, None
    raw_period = container.get("period")
    if isinstance(raw_period, Mapping):
        raw_start = raw_period.get("start")
        raw_end = raw_period.get("end")
    else:
        raw_start = container.get("start")
        raw_end = container.get("end")
    start = raw_start.strip() if isinstance(raw_start, str) and raw_start.strip() else None
    end = raw_end.strip() if isinstance(raw_end, str) and raw_end.strip() else None
    return start, end


def _extract_bi_invocation_meta(
    tool: str,
    args: Mapping[str, Any],
    res: ToolResult,
) -> tuple[str, str | None, str | None, dict[str, list[str]], str | None]:
    """Return (tool_name, start, end, normalized_filters, metric_id) for a BI invocation."""
    resolved_tool = (
        tool.strip()
        if isinstance(tool, str) and tool.strip()
        else (res.evidence[0].tool if res.evidence else "")
    )
    data = res.data if isinstance(res.data, dict) else {}
    raw_scope = data.get("scope")
    data_scope: dict[str, Any] | None = raw_scope if isinstance(raw_scope, dict) else None
    ref_scope = _parse_source_ref_scope(res)

    start: str | None = None
    end: str | None = None
    for source in (data_scope, ref_scope, args):
        s, e = _extract_period_from_dict(source)
        if start is None and s is not None:
            start = s
        if end is None and e is not None:
            end = e
        if start is not None and end is not None:
            break

    filters_raw: Any = None
    for source in (data_scope, ref_scope, args):
        if isinstance(source, Mapping) and "filters" in source and source["filters"] is not None:
            filters_raw = source["filters"]
            break
    normalized_filters = _normalize_filters(filters_raw)

    metric_id: str | None = None
    for source in (data_scope, ref_scope, args):
        if isinstance(source, Mapping):
            raw_metric = source.get("metric_id")
            if isinstance(raw_metric, str) and raw_metric.strip():
                metric_id = raw_metric.strip()
                break

    return resolved_tool, start, end, normalized_filters, metric_id


def _parse_optional_decimal(raw: Any) -> Decimal | None:
    if raw is None or isinstance(raw, (bool, float)):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = Decimal(text)
        except InvalidOperation:
            return None
        return parsed if parsed.is_finite() else None
    return None


def _extract_bi_amount(res: ToolResult) -> Decimal | None:
    for ev in res.evidence:
        if ev.tool == "aggregate_metric" and isinstance(ev.value, Decimal):
            return ev.value
    for ev in res.evidence:
        if isinstance(ev.value, Decimal) and (ev.unit or "").upper() == "VND":
            return ev.value
    for ev in res.evidence:
        if isinstance(ev.value, Decimal) and ev.tool != "describe_dataset":
            return ev.value

    data = res.data if isinstance(res.data, dict) else {}
    raw_inner = data.get("data")
    inner: Mapping[str, Any] = raw_inner if isinstance(raw_inner, Mapping) else data
    return _parse_optional_decimal(inner.get("amount_minor"))


def _format_scope_label(
    period: tuple[str, str] | None,
    filters: Mapping[str, list[str]],
) -> str:
    parts: list[str] = []
    if filters:
        bits = [f"{k}={','.join(v)}" for k, v in sorted(filters.items())]
        parts.append("phân khúc " + ", ".join(bits))
    else:
        parts.append("toàn công ty")
    if period is not None:
        parts.append(f"giai đoạn [{period[0]}, {period[1]})")
    return " ".join(parts)


def _build_missing_period_question(filters: Mapping[str, list[str]]) -> str:
    if filters:
        scope_bits = ", ".join(f"{k}={','.join(v)}" for k, v in sorted(filters.items()))
        return (
            f"Vui lòng cho biết kỳ thời gian cụ thể (tháng, quý, hoặc năm) của doanh thu "
            f"phân khúc {scope_bits} cần dùng làm mẫu số để tính tỷ lệ phần trăm."
        )
    return (
        "Vui lòng cho biết kỳ thời gian cụ thể (tháng, quý, hoặc năm) của doanh thu "
        "cần dùng làm mẫu số để tính tỷ lệ phần trăm."
    )


def _build_ambiguous_scope_question(
    period: tuple[str, str],
    filters: Mapping[str, list[str]],
    *,
    conflict: bool,
) -> str:
    scope_label = _format_scope_label(period, filters)
    if conflict:
        return (
            f"Có nhiều kết quả doanh thu BI khác nhau cùng khớp phạm vi mẫu số ({scope_label}); "
            "vui lòng xác nhận đúng kỳ thời gian và phân khúc doanh thu cần dùng làm mẫu số."
        )
    return (
        f"Chưa có kết quả doanh thu BI khớp đúng phạm vi mẫu số ({scope_label}); "
        "vui lòng xác nhận kỳ thời gian và phân khúc doanh thu cần dùng làm mẫu số."
    )


def bind_ratio_denominator(
    query: str,
    bi_invocations: Sequence[tuple[str, Mapping[str, Any], ToolResult]],
    *,
    attached_receipt_total_vnd: Decimal | None = None,
) -> RatioBindingResult:
    """Strictly bind a ratio query's denominator clause to its exact matching BI aggregate."""
    _ = attached_receipt_total_vnd
    spec = extract_ratio_denominator_spec(query)
    if spec is None or not spec.has_ratio_clause:
        return RatioBindingResult(status="not_applicable")

    target_filters = _normalize_filters(spec.filters)
    if not spec.has_explicit_period or spec.period_start is None or spec.period_end is None:
        return RatioBindingResult(
            status="missing_period",
            spec=spec,
            selected_bi_result=None,
            target_period=None,
            target_filters=target_filters,
            missing_premises=("bi_denominator_period",),
            clarification_question=_build_missing_period_question(target_filters),
        )

    target_period = (spec.period_start, spec.period_end)
    exact_matches: list[ToolResult] = []
    for tool, args, res in bi_invocations:
        resolved_tool, start, end, inv_filters, metric_id = _extract_bi_invocation_meta(
            tool, args, res
        )
        if resolved_tool != "aggregate_metric":
            continue
        if metric_id is not None and metric_id.lower() != "revenue":
            continue
        if start == target_period[0] and end == target_period[1] and inv_filters == target_filters:
            exact_matches.append(res)

    ok_matches = [res for res in exact_matches if res.status == "ok"]
    if ok_matches:
        if len(ok_matches) == 1:
            return RatioBindingResult(
                status="bound",
                spec=spec,
                selected_bi_result=ok_matches[0],
                target_period=target_period,
                target_filters=target_filters,
            )

        amounts = [_extract_bi_amount(res) for res in ok_matches]
        if all(val is not None for val in amounts) and len(set(amounts)) == 1:
            return RatioBindingResult(
                status="bound",
                spec=spec,
                selected_bi_result=ok_matches[0],
                target_period=target_period,
                target_filters=target_filters,
            )

        return RatioBindingResult(
            status="ambiguous",
            spec=spec,
            selected_bi_result=None,
            target_period=target_period,
            target_filters=target_filters,
            missing_premises=("bi_denominator_scope",),
            clarification_question=_build_ambiguous_scope_question(
                target_period, target_filters, conflict=True
            ),
        )

    if exact_matches:
        preferred_non_ok = next(
            (res for res in exact_matches if res.status == "insufficient"),
            exact_matches[0],
        )
        return RatioBindingResult(
            status="bound",
            spec=spec,
            selected_bi_result=preferred_non_ok,
            target_period=target_period,
            target_filters=target_filters,
        )

    return RatioBindingResult(
        status="ambiguous",
        spec=spec,
        selected_bi_result=None,
        target_period=target_period,
        target_filters=target_filters,
        missing_premises=("bi_denominator_scope",),
        clarification_question=_build_ambiguous_scope_question(
            target_period, target_filters, conflict=False
        ),
    )


__all__ = [
    "RatioBindingResult",
    "RatioBindingStatus",
    "RatioDenominatorSpec",
    "bind_ratio_denominator",
    "extract_ratio_denominator_spec",
]
