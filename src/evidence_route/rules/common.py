"""Shared models, premise parsers, formatters, and BI/legal helpers for domain rules."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field

from evidence_route.contracts import Claim, ContractModel, EvidenceItem, NonEmptyStr, ToolResult
from evidence_route.shared.text_norm import fold_ascii
from evidence_route.shared.untrusted_text import sanitize_untrusted_display

RULE_EWALLET_MONTHLY_LIMIT = "ewallet_monthly_limit"
RULE_DPL_CROSS_BORDER_PENALTY_CAP = "dpl_cross_border_penalty_cap"
RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO = "receipt_to_segment_revenue_ratio"

RULES_SOURCE_VERSION = "rules-v2"

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_COVERAGE_QUOTE_RE = re.compile(r"coverage=\[([^,\]]+),\s*(\d{4}-\d{2}-\d{2})\)")
_INVALID_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")

_PAYMENT_METHOD_ALIASES: dict[str, str] = {
    "e_wallet": "e_wallet",
    "ewallet": "e_wallet",
    "e-wallet": "e_wallet",
    "vi dien tu": "e_wallet",
    "bank_transfer": "bank_transfer",
    "bank transfer": "bank_transfer",
    "chuyen khoan": "bank_transfer",
    "cash": "cash",
    "tien mat": "cash",
    "card": "card",
    "the": "card",
    "the ngan hang": "card",
}

_PAYMENT_METHOD_LABELS: dict[str, str] = {
    "e_wallet": "ví điện tử (e_wallet)",
    "bank_transfer": "chuyển khoản (bank_transfer)",
    "cash": "tiền mặt (cash)",
    "card": "thẻ (card)",
}


class RuleOutcome(ContractModel):
    """Structured output from a deterministic domain rule evaluation."""

    status: Literal["ok", "needs_clarification", "abstained"]
    rule_id: str | None = None
    reason_code: NonEmptyStr
    calc_evidence: list[EvidenceItem] = Field(default_factory=list)
    derived_claims: list[Claim] = Field(default_factory=list)
    clarification_question: str | None = None
    missing_premises: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _ParsedPremises:
    payment_method_override: str | None = None
    is_merchant_exempt: bool | None = None
    is_essential_service: bool | None = None
    monthly_prior_spend_vnd: Decimal | None = None
    monthly_prior_spend_invalid: bool = False
    violation_year: int | None = None
    cash_prohibition_ask: bool = False


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")
    return run_id


_strip_diacritics = fold_ascii
_sanitize_untrusted_display = sanitize_untrusted_display


def _normalize_payment_method(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return None
    key = _strip_diacritics(cleaned)
    return _PAYMENT_METHOD_ALIASES.get(key, cleaned.lower())


def _parse_optional_bool(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    return None


def _parse_decimal_str(raw: str) -> tuple[Decimal | None, bool]:
    cleaned = raw.strip().replace(",", "").replace("_", "")
    if not cleaned:
        return None, False
    try:
        parsed = Decimal(cleaned)
    except InvalidOperation:
        return None, True
    return (parsed, False) if parsed.is_finite() else (None, True)


def _parse_optional_decimal(raw: Any) -> tuple[Decimal | None, bool]:
    """Return (value, is_invalid) for Decimal-compatible premise inputs."""
    if raw is None:
        return None, False
    if isinstance(raw, bool | float):
        return None, True
    if isinstance(raw, int):
        return Decimal(raw), False
    if isinstance(raw, Decimal):
        return (raw, False) if raw.is_finite() else (None, True)
    if isinstance(raw, str):
        return _parse_decimal_str(raw)
    return None, True


def _parse_optional_year(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.strip().isdigit():
        return int(raw.strip())
    return None


def _read_premise_field(
    raw_premises: Mapping[str, Any] | BaseModel | None,
    primary: str,
    *aliases: str,
) -> Any:
    if raw_premises is None:
        return None
    keys = (primary, *aliases)
    if isinstance(raw_premises, BaseModel):
        data = raw_premises.model_dump()
        for key in keys:
            if (val := data.get(key)) is not None:
                return val
        for key in keys:
            if (val := getattr(raw_premises, key, None)) is not None:
                return val
        return None
    if isinstance(raw_premises, Mapping):
        for key in keys:
            if (val := raw_premises.get(key)) is not None:
                return val
    return None


def _parse_premises(premises: Mapping[str, Any] | BaseModel | None) -> _ParsedPremises:
    if premises is None:
        return _ParsedPremises()
    payment_raw = _read_premise_field(premises, "payment_method_override")
    merchant_raw = _read_premise_field(
        premises, "is_merchant_exempt", "is_merchant_contract_exempt"
    )
    essential_raw = _read_premise_field(
        premises, "is_essential_service", "is_essential_service_category"
    )
    prior_raw = _read_premise_field(premises, "monthly_prior_spend_vnd")
    year_raw = _read_premise_field(premises, "violation_year")
    cash_raw = _read_premise_field(premises, "cash_prohibition_ask")

    prior_val, prior_invalid = _parse_optional_decimal(prior_raw)
    if prior_val is not None and prior_val < 0:
        prior_invalid = True

    return _ParsedPremises(
        payment_method_override=_normalize_payment_method(payment_raw),
        is_merchant_exempt=_parse_optional_bool(merchant_raw),
        is_essential_service=_parse_optional_bool(essential_raw),
        monthly_prior_spend_vnd=None if prior_invalid else prior_val,
        monthly_prior_spend_invalid=prior_invalid,
        violation_year=_parse_optional_year(year_raw),
        cash_prohibition_ask=bool(cash_raw) if isinstance(cash_raw, bool) else False,
    )


def _clean_decimal(value: Decimal) -> Decimal:
    """Normalize Decimal without trailing zeroes or scientific notation."""
    if value == 0:
        return Decimal(0)
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return Decimal(text)


def _format_decimal_plain(value: Decimal) -> str:
    cleaned = _clean_decimal(value)
    return format(cleaned, "f")


def _format_ratio_decimal(ratio: Decimal) -> Decimal:
    cleaned = _clean_decimal(ratio)
    exponent = cleaned.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -4:
        rounded = cleaned.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        return _clean_decimal(rounded)
    return cleaned


def _format_vnd(amount: Decimal) -> str:
    cleaned = _clean_decimal(amount)
    negative = cleaned < 0
    abs_val = abs(cleaned)
    plain = format(abs_val, "f")
    if "." in plain:
        int_part, frac_part = plain.split(".", 1)
    else:
        int_part, frac_part = plain, ""
    grouped = f"{int(int_part):,}".replace(",", ".")
    sign = "-" if negative else ""
    if frac_part:
        return f"{sign}{grouped},{frac_part} VND"
    return f"{sign}{grouped} VND"


def _format_month_from_iso(date_str: str | None) -> str | None:
    if not isinstance(date_str, str):
        return None
    match = _ISO_DATE_RE.fullmatch(date_str.strip())
    if not match:
        return None
    year, month, _day = match.groups()
    return f"{month}/{year}"


def _format_legal_ref(source_ref: str) -> str:
    cleaned = source_ref.strip()
    if ":" in cleaned:
        doc, rest = cleaned.split(":", 1)
        return f"{doc.strip()} {rest.strip()}".strip()
    return cleaned


def _make_calc_evidence_id(rule_tag: str, metric_key: str, digest_input: str) -> str:
    digest = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:10]
    raw_suffix = f"{rule_tag}_{metric_key}_{digest}"
    cleaned = _INVALID_ID_RE.sub("_", raw_suffix).strip("_")
    if len(cleaned) > 64:
        cleaned = f"{cleaned[:53]}_{digest}"
    if len(cleaned) < 4:
        cleaned = f"calc_{digest}"
    return f"EV_CALC_{cleaned}"


def _has_warning(result: ToolResult, target: str) -> bool:
    target_low = target.strip().lower()
    return any(w.strip().lower() == target_low for w in result.warnings)


_DOC_PREFIX_ALIASES: dict[str, tuple[str, ...]] = {
    "v76": ("v76", "76/vbhn-nhnn", "76/vbhn"),
    "l91": ("l91", "91/2025/qh15", "91/2025"),
}


def _select_legal_evidence(
    legal_result: ToolResult,
    *,
    doc_prefix: str,
    article: str,
    clauses: Sequence[str] = (),
    fallback_all: bool = True,
) -> list[EvidenceItem]:
    doc_low = doc_prefix.lower()
    aliases = _DOC_PREFIX_ALIASES.get(doc_low, (doc_low,))
    matched: list[EvidenceItem] = []
    for ev in legal_result.evidence:
        ref_folded = _strip_diacritics(ev.source_ref)
        if not any(alias in ref_folded for alias in aliases):
            continue
        if not re.search(rf"\bdieu\s+{re.escape(article)}\b", ref_folded):
            continue
        if clauses:
            if any(re.search(rf"\bkhoan\s+{re.escape(cl)}\b", ref_folded) for cl in clauses):
                matched.append(ev)
        else:
            matched.append(ev)
    if matched:
        return matched
    return list(legal_result.evidence) if fallback_all else []
