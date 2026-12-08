"""Shared models, premise parsers, formatters, and BI/legal helpers for domain rules."""

from __future__ import annotations

import hashlib
import json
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
    "e_wallet": "e_wallet", "ewallet": "e_wallet", "e-wallet": "e_wallet",
    "vi dien tu": "e_wallet", "bank_transfer": "bank_transfer", "bank transfer": "bank_transfer",
    "chuyen khoan": "bank_transfer", "cash": "cash", "tien mat": "cash",
    "card": "card", "the": "card", "the ngan hang": "card",
}  # fmt: skip

_PAYMENT_METHOD_LABELS: dict[str, str] = {
    "e_wallet": "ví điện tử (e_wallet)", "bank_transfer": "chuyển khoản (bank_transfer)",
    "cash": "tiền mặt (cash)", "card": "thẻ (card)",
}  # fmt: skip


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
    return raw if isinstance(raw, bool) else None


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


def _read_premise_field(raw_premises: Mapping[str, Any] | BaseModel | None, *keys: str) -> Any:
    if isinstance(raw_premises, BaseModel):
        data = raw_premises.model_dump()
        for key in keys:
            if (val := data.get(key)) is not None:
                return val
        return next((v for k in keys if (v := getattr(raw_premises, k, None)) is not None), None)
    if isinstance(raw_premises, Mapping):
        return next((v for k in keys if (v := raw_premises.get(k)) is not None), None)
    return None


def _parse_premises(premises: Mapping[str, Any] | BaseModel | None) -> _ParsedPremises:
    if premises is None:
        return _ParsedPremises()
    prior_val, prior_invalid = _parse_optional_decimal(
        _read_premise_field(premises, "monthly_prior_spend_vnd")
    )
    if prior_val is not None and prior_val < 0:
        prior_invalid = True
    cash_raw = _read_premise_field(premises, "cash_prohibition_ask")
    return _ParsedPremises(
        payment_method_override=_normalize_payment_method(
            _read_premise_field(premises, "payment_method_override")
        ),
        is_merchant_exempt=_parse_optional_bool(
            _read_premise_field(premises, "is_merchant_exempt", "is_merchant_contract_exempt")
        ),
        is_essential_service=_parse_optional_bool(
            _read_premise_field(premises, "is_essential_service", "is_essential_service_category")
        ),
        monthly_prior_spend_vnd=None if prior_invalid else prior_val,
        monthly_prior_spend_invalid=prior_invalid,
        violation_year=_parse_optional_year(_read_premise_field(premises, "violation_year")),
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
    return format(_clean_decimal(value), "f")


def _format_ratio_decimal(ratio: Decimal) -> Decimal:
    cleaned = _clean_decimal(ratio)
    exponent = cleaned.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -4:
        return _clean_decimal(cleaned.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    return cleaned


def _format_vnd(amount: Decimal) -> str:
    cleaned = _clean_decimal(amount)
    if cleaned.is_nan():
        raise InvalidOperation(f"Non-finite VND amount: {amount!r}")
    negative = cleaned < 0
    int_part, _, frac_part = format(abs(cleaned), "f").partition(".")
    grouped = f"{int(int_part):,}".replace(",", ".")
    sign = "-" if negative else ""
    return f"{sign}{grouped},{frac_part} VND" if frac_part else f"{sign}{grouped} VND"


def _format_month_from_iso(date_str: str | None) -> str | None:
    if not isinstance(date_str, str):
        return None
    match = _ISO_DATE_RE.fullmatch(date_str.strip())
    return f"{match.group(2)}/{match.group(1)}" if match else None


def _format_legal_ref(source_ref: str) -> str:
    cleaned = source_ref.strip()
    if ":" not in cleaned:
        return cleaned
    doc, rest = cleaned.split(":", 1)
    return f"{doc.strip()} {rest.strip()}".strip()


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


def _abstain_outcome(rule_id: str | None, reason_code: str) -> RuleOutcome:
    return RuleOutcome(status="abstained", rule_id=rule_id, reason_code=reason_code)


def _make_calc_evidence(
    run_id: str, rule_tag: str, metric_key: str, digest_input: str, tool_name: str,
    source_ref: str, value: Decimal | str | None, quote: str, *, unit: str | None = None,
) -> EvidenceItem:  # fmt: skip
    return EvidenceItem(
        evidence_id=_make_calc_evidence_id(rule_tag, metric_key, digest_input), run_id=run_id,
        agent="rules", tool=tool_name, source_ref=source_ref, source_version=RULES_SOURCE_VERSION,
        value=value, unit=unit, quote=quote,
    )  # fmt: skip


def _make_derived_claim(
    rule_id: str, text: str, evidence_ids: Sequence[str],
    *, deduplicate: bool = True, scope_key: str | None = None,
) -> Claim:  # fmt: skip
    eids = list(dict.fromkeys(evidence_ids)) if deduplicate else list(evidence_ids)
    digest_src = scope_key if scope_key else "|".join(eids)
    suffix = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:8] if digest_src else ""
    claim_id = f"claim_{rule_id}_{suffix}" if suffix else f"claim_{rule_id}"
    return Claim(claim_id=claim_id, kind="derived", text=text, evidence_ids=eids, rule_id=rule_id)


_DOC_PREFIX_ALIASES: dict[str, tuple[str, ...]] = {
    "v76": ("v76", "76/vbhn-nhnn", "76/vbhn"),
    "l91": ("l91", "91/2025/qh15", "91/2025"),
}


def _select_legal_evidence(
    legal_result: ToolResult, *, doc_prefix: str, article: str,
    clauses: Sequence[str] = (), fallback_all: bool = True, fallback_doc: bool = False,
) -> list[EvidenceItem]:  # fmt: skip
    doc_low = doc_prefix.lower()
    aliases = _DOC_PREFIX_ALIASES.get(doc_low, (doc_low,))
    art_pat = rf"\bdieu\s+{re.escape(article)}\b"
    matched, same_doc = list[EvidenceItem](), list[EvidenceItem]()
    for ev in legal_result.evidence:
        ref_folded = _strip_diacritics(ev.source_ref)
        if not any(a in ref_folded for a in aliases):
            continue
        same_doc.append(ev)
        if not re.search(art_pat, ref_folded):
            continue
        if not clauses or any(
            re.search(rf"\bkhoan\s+{re.escape(c)}\b", ref_folded) for c in clauses
        ):
            matched.append(ev)
    if matched:
        return matched
    if fallback_doc:
        return same_doc
    return list(legal_result.evidence) if fallback_all else []


def _select_statute_evidence(
    legal_result: ToolResult | None, run_id: str, *,
    doc_prefix: str, article: str, clauses: Sequence[str] = (),
) -> list[EvidenceItem]:  # fmt: skip
    if legal_result is None or legal_result.status != "ok" or not legal_result.evidence:
        return []
    evs = _select_legal_evidence(
        legal_result, doc_prefix=doc_prefix, article=article, clauses=clauses,
        fallback_all=False, fallback_doc=True,
    )  # fmt: skip
    return [ev for ev in evs if ev.run_id == run_id]


def _extract_bi_coverage_bound(
    bi_result: ToolResult, key: str, quote_group: int, *, require_nonempty: bool
) -> str | None:
    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    for container in (data, data.get("data")):
        cov = container.get("coverage") if isinstance(container, dict) else None
        if isinstance(cov, dict) and isinstance(cov.get(key), str):
            val = cov[key].strip()
            if val or not require_nonempty:
                return val
    for ev in bi_result.evidence:
        if ev.quote and (match := _COVERAGE_QUOTE_RE.search(ev.quote)):
            return match.group(quote_group).strip()
    return None


def _extract_bi_coverage_start(bi_result: ToolResult) -> str | None:
    """Return dataset_coverage_start ISO date from a BI ToolResult if present."""
    return _extract_bi_coverage_bound(bi_result, "start", 1, require_nonempty=True)


def _extract_confirmed_slice_end(bi_result: ToolResult) -> str | None:
    if bi_result.status != "ok" or not isinstance(bi_result.data, dict):
        return None
    inner, scope = bi_result.data.get("data"), bi_result.data.get("scope")
    if not (
        isinstance(inner, dict) and inner.get("coverage_confirmed") and isinstance(scope, dict)
    ):
        return None
    period = scope.get("period")
    if isinstance(period, dict) and isinstance(period.get("end"), str):
        return period["end"].strip()
    return scope["end"].strip() if isinstance(scope.get("end"), str) else None


def _extract_bi_coverage_end(bi_result: ToolResult) -> tuple[str | None, str | None]:
    """Return (dataset_coverage_end, confirmed_slice_end) from a BI ToolResult."""
    return (
        _extract_bi_coverage_bound(bi_result, "end", 2, require_nonempty=False),
        _extract_confirmed_slice_end(bi_result),
    )


def _extract_bi_revenue(bi_result: ToolResult) -> tuple[Decimal | None, list[EvidenceItem]]:
    for pred in (
        lambda ev: ev.tool == "aggregate_metric",
        lambda ev: (ev.unit or "").upper() == "VND",
        lambda ev: ev.tool != "describe_dataset",
    ):
        for ev in bi_result.evidence:
            if isinstance(ev.value, Decimal) and pred(ev):
                return ev.value, [ev]
    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    inner: dict[str, Any] = data["data"] if isinstance(data.get("data"), dict) else data
    val, invalid = _parse_optional_decimal(inner.get("amount_minor"))
    return (val, list(bi_result.evidence)) if (not invalid and val is not None) else (None, [])


def _extract_bi_scope(
    bi_result: ToolResult, *, strip_fragment: bool = True
) -> dict[str, Any] | None:
    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    if isinstance(scope := data.get("scope"), dict):
        return scope
    if not bi_result.evidence:
        return None
    raw_ref = bi_result.evidence[0].source_ref
    if strip_fragment:
        raw_ref = raw_ref.split("#", 1)[0]
    try:
        parsed_ref = json.loads(raw_ref)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed_ref if isinstance(parsed_ref, dict) else None


def _extract_bi_period_bounds(bi_result: ToolResult) -> tuple[str | None, str | None]:
    """Return (start, end) ISO bounds from a BI ToolResult scope or evidence source_ref."""
    scope = _extract_bi_scope(bi_result, strip_fragment=True)
    if scope is None:
        return None, None
    source = scope["period"] if isinstance(scope.get("period"), dict) else scope
    raw_start, raw_end = source.get("start"), source.get("end")
    start = raw_start.strip() if isinstance(raw_start, str) and raw_start.strip() else None
    end = raw_end.strip() if isinstance(raw_end, str) and raw_end.strip() else None
    return start, end


def _parse_iso_ymd(text: str | None) -> tuple[int, int, int] | None:
    if not text:
        return None
    match = _ISO_DATE_RE.fullmatch(text.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _full_calendar_year(start: str | None, end: str | None) -> int | None:
    """Return calendar year YYYY iff [start, end) equals [YYYY-01-01, (YYYY+1)-01-01)."""
    parsed_s, parsed_e = _parse_iso_ymd(start), _parse_iso_ymd(end)
    if parsed_s is None or parsed_e is None:
        return None
    sy, sm, sd = parsed_s
    ey, em, ed = parsed_e
    return sy if (sm == 1 and sd == 1 and em == 1 and ed == 1 and ey == sy + 1) else None


def _format_bi_period_label(period: Any) -> str | None:
    """Format a BI half-open period dict as 'tháng MM/YYYY', 'năm YYYY', or '[start, end)'."""
    if not isinstance(period, Mapping):
        return None
    raw_start, raw_end = period.get("start"), period.get("end")
    if not isinstance(raw_start, str) or not isinstance(raw_end, str):
        return None
    start_s, end_s = raw_start.strip(), raw_end.strip()
    if not start_s or not end_s:
        return None

    parsed_s, parsed_e = _parse_iso_ymd(start_s), _parse_iso_ymd(end_s)
    if parsed_s is not None and parsed_e is not None:
        sy, sm, sd = parsed_s
        ey, em, ed = parsed_e
        if sd == 1 and ed == 1:
            next_y, next_m = (sy + 1, 1) if sm == 12 else (sy, sm + 1)
            if (ey, em) == (next_y, next_m):
                return f"tháng {sm:02d}/{sy:04d}"
            if sm == 1 and em == 1 and ey == sy + 1:
                return f"năm {sy:04d}"
    return f"[{start_s}, {end_s})"


def _format_bi_scope_desc(bi_result: ToolResult) -> tuple[str, str]:
    """Return (human_description, short_ref_tag) for a BI aggregate scope."""
    scope = _extract_bi_scope(bi_result, strip_fragment=False)
    if scope is None:
        return "phân khúc BI", "segment"

    parts: list[str] = []
    tags: list[str] = []
    filters = scope.get("filters")
    if isinstance(filters, dict) and filters:
        filter_bits: list[str] = []
        for key in sorted(filters):
            raw_v = filters[key]
            val_str = (
                ",".join(str(item) for item in raw_v) if isinstance(raw_v, list) else str(raw_v)
            )
            filter_bits.append(f"{key}={val_str}")
            tags.append(f"{key}_{val_str}")
        parts.append("phân khúc " + ", ".join(filter_bits))

    period = scope.get("period")
    bounds = (
        period if isinstance(period, dict) and period.get("start") and period.get("end") else scope
    )
    if bounds.get("start") and bounds.get("end"):
        parts.append(f"giai đoạn [{bounds['start']}, {bounds['end']})")
        tags.append(f"{bounds['start']}_{bounds['end']}")

    return (" ".join(parts) if parts else "phân khúc BI"), ("_".join(tags) if tags else "segment")
