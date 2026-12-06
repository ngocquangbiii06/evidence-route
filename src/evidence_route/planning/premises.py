"""Deterministic factual premise extraction from sanitized user queries."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from evidence_route.bi import RatioDenominatorSpec
from evidence_route.planning.models import (
    _BREAKDOWN_CUE_RE,
    _COMPARE_CUE_RE,
    _DESCRIBE_CUE_RE,
    _EWALLET_LIMIT_CUE_RE,
    _LEGAL_CITE_MASK_RE,
    _PENALTY_CUE_RE,
    _RATIO_CUE_RE,
    PaymentMethod,
)
from evidence_route.planning.premise_patterns import (
    _CASH_NEGATED_RE,
    _CLAUSE_BOUNDARY_RE,
    _COMMERCIAL_GOODS_RE,
    _ESSENTIAL_SERVICE_RE,
    _MERCHANT_EXEMPT_RE,
    _MERCHANT_NOT_EXEMPT_RE,
    _METHOD_QUESTIONED_AFTER_RE,
    _METHOD_SOFT_UNCERTAIN_BEFORE_RE,
    _METHOD_UNCERTAIN_BEFORE_RE,
    _NOT_ESSENTIAL_RE,
    _PAYMENT_BANK_TRANSFER_RE,
    _PAYMENT_CARD_ACCENTED_RE,
    _PAYMENT_CARD_RE,
    _PAYMENT_CASH_RE,
    _PAYMENT_EWALLET_RE,
    _PRIOR_SPEND_AMOUNT_RE,
    _QUESTION_TAIL_RE,
    _REVENUE_YEAR_MASK_RE,
    _VIOLATION_TIME_YEAR_RE,
    _VIOLATION_TRIGGER_RE,
    _VIOLATION_YEAR_AFTER_RE,
    _VIOLATION_YEAR_BEFORE_RE,
    _ZERO_PRIOR_SPEND_RE,
)
from evidence_route.shared.text_norm import fold_ascii

_PREV_SEG_NON_VIOLATION_RE = re.compile(
    r"\b(?:doanh\s+thu|revenue|r[0-9]{4}|hoa\s+don|bien\s+lai|da\s+chi|prior\s+spend)\b"
)


def _resolve_vnd_unit_scale(unit_str: str) -> tuple[Decimal, bool]:
    unit = " ".join(fold_ascii(unit_str).strip().split())
    if unit.startswith(("ty", "ti")):
        return Decimal("1000000000"), True
    if unit.startswith("trieu") or unit == "tr":
        return Decimal("1000000"), True
    if unit.startswith(("nghin", "ngan")) or unit == "k":
        return Decimal("1000"), True
    return Decimal("1"), False


def _normalize_vnd_digits(num_str: str, *, is_scaled: bool) -> str:
    cleaned_num = num_str.strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned_num):
        return cleaned_num.replace(".", "")
    if not is_scaled and re.fullmatch(r"\d{1,3}(?:,\d{3})+", cleaned_num):
        return cleaned_num.replace(",", "")
    return cleaned_num.replace(",", ".")


def _parse_vnd_amount(num_str: str, unit_str: str) -> Decimal | None:
    multiplier, is_scaled = _resolve_vnd_unit_scale(unit_str)
    normalized = _normalize_vnd_digits(num_str, is_scaled=is_scaled)
    try:
        value = Decimal(normalized) * multiplier
    except InvalidOperation:
        return None
    if not value.is_finite() or value < 0:
        return None
    if value == value.to_integral_value():
        return value.to_integral_value()
    return value


def _is_uncertain_method_mention(folded: str, match: re.Match[str]) -> bool:
    before = folded[: match.start()]
    boundaries = list(_CLAUSE_BOUNDARY_RE.finditer(before))
    clause_before = before[boundaries[-1].end() :] if boundaries else before
    if _METHOD_UNCERTAIN_BEFORE_RE.search(clause_before):
        return True
    after = folded[match.end() :]
    if _METHOD_QUESTIONED_AFTER_RE.match(after):
        return True
    if not _METHOD_SOFT_UNCERTAIN_BEFORE_RE.search(clause_before):
        return False
    end = _CLAUSE_BOUNDARY_RE.search(after)
    clause_after = after[: end.start()] if end else after
    clause_is_question = (end is not None and end.group() == "?") or bool(
        _QUESTION_TAIL_RE.search(clause_after)
    )
    return not clause_is_question


def _extract_payment_method(cleaned: str) -> PaymentMethod | None:
    """Payment method the user asserts; None when absent or when they say they are unsure."""
    folded = fold_ascii(cleaned)
    candidates: list[tuple[re.Pattern[str], PaymentMethod]] = [
        (_PAYMENT_CASH_RE, "cash"),
        (_PAYMENT_EWALLET_RE, "e_wallet"),
        (_PAYMENT_BANK_TRANSFER_RE, "bank_transfer"),
        (_PAYMENT_CARD_RE, "card"),
    ]
    for pattern, _method in candidates:
        if any(_is_uncertain_method_mention(folded, m) for m in pattern.finditer(folded)):
            return None
    if _PAYMENT_CASH_RE.search(folded) and not _CASH_NEGATED_RE.search(folded):
        return "cash"
    for pattern, method in candidates[1:]:
        if pattern.search(folded):
            return method
    if _PAYMENT_CARD_ACCENTED_RE.search(cleaned):
        return "card"
    return None


def _extract_merchant_exempt(cleaned: str) -> bool | None:
    folded = fold_ascii(cleaned)
    if _MERCHANT_NOT_EXEMPT_RE.search(folded):
        return False
    if _MERCHANT_EXEMPT_RE.search(folded):
        return True
    return None


def _extract_essential_service(cleaned: str) -> bool | None:
    folded = fold_ascii(cleaned)
    if _NOT_ESSENTIAL_RE.search(folded):
        return False
    if _ESSENTIAL_SERVICE_RE.search(folded):
        return True
    if _COMMERCIAL_GOODS_RE.search(folded):
        return False
    return None


def _extract_monthly_prior_spend(cleaned: str) -> Decimal | None:
    folded = fold_ascii(cleaned)
    match = _PRIOR_SPEND_AMOUNT_RE.search(folded)
    if match:
        parsed = _parse_vnd_amount(match.group("num"), match.group("unit"))
        if parsed is not None:
            return parsed
    if _ZERO_PRIOR_SPEND_RE.search(folded):
        return Decimal("0")
    return None


def _first_captured_year(match: re.Match[str] | None) -> int | None:
    if match is None:
        return None
    for group in match.groups():
        if group is not None:
            return int(group)
    return None


def _adjacent_segment_violation_year(masked: str) -> int | None:
    segments = [seg.strip() for seg in re.split(r"[.?!;\n]+", masked) if seg.strip()]
    for idx, seg in enumerate(segments):
        if not _VIOLATION_TRIGGER_RE.search(seg):
            continue
        year = _first_captured_year(_VIOLATION_TIME_YEAR_RE.search(seg))
        if year is not None:
            return year
        if idx > 0 and not _PREV_SEG_NON_VIOLATION_RE.search(segments[idx - 1]):
            prev_year = _first_captured_year(_VIOLATION_TIME_YEAR_RE.search(segments[idx - 1]))
            if prev_year is not None:
                return prev_year
    return None


def _extract_violation_year(cleaned: str) -> int | None:
    folded = fold_ascii(cleaned)
    masked = _LEGAL_CITE_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), folded)
    masked = _REVENUE_YEAR_MASK_RE.sub(lambda m: " " * (m.end() - m.start()), masked)
    for pattern in (_VIOLATION_YEAR_AFTER_RE, _VIOLATION_YEAR_BEFORE_RE):
        year = _first_captured_year(pattern.search(masked))
        if year is not None:
            return year
    return _adjacent_segment_violation_year(masked)


def _infer_scenario_hint(
    cleaned: str,
    *,
    cash_prohibition_ask: bool,
    violation_year: int | None,
    ratio_spec: RatioDenominatorSpec | None = None,
) -> str:
    folded = fold_ascii(cleaned)
    has_limit = bool(_EWALLET_LIMIT_CUE_RE.search(folded))
    has_penalty = bool(_PENALTY_CUE_RE.search(folded)) or violation_year is not None
    has_ratio = bool(
        (ratio_spec is not None and ratio_spec.has_ratio_clause) or _RATIO_CUE_RE.search(folded)
    )
    ordered_hints: tuple[tuple[bool, str], ...] = (
        (cash_prohibition_ask, "ewallet_cash_prohibition"),
        (has_limit and (has_ratio or has_penalty), "all_three_compliance_audit"),
        (has_limit, "ewallet_monthly_limit"),
        (has_penalty, "dpl_cross_border_penalty_cap"),
        (has_ratio, "receipt_to_segment_revenue_ratio"),
        (bool(_BREAKDOWN_CUE_RE.search(folded)), "bi_breakdown_change"),
        (bool(_COMPARE_CUE_RE.search(folded)), "bi_compare_periods"),
        (bool(_DESCRIBE_CUE_RE.search(folded)), "bi_describe_dataset"),
    )
    for matched, hint in ordered_hints:
        if matched:
            return hint
    return ""
