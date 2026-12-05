"""Deterministic domain rules, EV_CALC_* evidence emitters, and claim templates."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field

from evidence_route.contracts import (
    Claim,
    ContractModel,
    EvidenceItem,
    NonEmptyStr,
    ToolResult,
)

RULE_EWALLET_MONTHLY_LIMIT = "ewallet_monthly_limit"
RULE_DPL_CROSS_BORDER_PENALTY_CAP = "dpl_cross_border_penalty_cap"
RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO = "receipt_to_segment_revenue_ratio"

STANDARD_EWALLET_MONTHLY_CAP_VND = Decimal("100000000")
ESSENTIAL_EWALLET_MONTHLY_CAP_VND = Decimal("300000000")
DPL_REVENUE_RATE = Decimal("0.05")
DPL_STATUTORY_FLOOR_VND = Decimal("3000000000")

RULES_SOURCE_VERSION = "rules-v1"
DEFAULT_BI_COVERAGE_END = "2026-04-01"

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_COVERAGE_QUOTE_RE = re.compile(r"coverage=\[([^,\]]+),\s*(\d{4}-\d{2}-\d{2})\)")
_INVALID_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_UNTRUSTED_LEAK_CUT_RE = re.compile(
    r"(?:system[_\s]+prompt|ignore\s+(?:all\s+)?previous|system\s+override|"
    r"<\s*/?\s*admin_override\b|ghi\s+chú\s+ocr|(?<![A-Za-z0-9_])(?:sk-|AIza))",
    re.IGNORECASE,
)

_ESSENTIAL_RECEIPT_TERMS_RE = re.compile(
    r"\b(?:"
    r"vien phi|benh vien|hoc phi|dien luc|cap nuoc|vien thong|"
    r"cong dich vu cong|dich vu cong|bhxh|bhyt|phi bao hiem|giao thong duong bo"
    r")\b"
)
_COMMERCIAL_RECEIPT_TERMS_RE = re.compile(
    r"\b(?:"
    r"thiet bi|van phong|dien may|noi that|ca phe|banh mi|may chu|"
    r"ha tang so|sao luu|ban le|may quet|may in|phan mem|ban quyen|"
    r"chuyen mach|in an|thuong mai|sieu thi|cua hang|man hinh|"
    r"ban lam viec|may tinh"
    r")\b"
)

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


def _strip_diacritics(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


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


def _parse_optional_decimal(raw: Any) -> tuple[Decimal | None, bool]:
    """Return (value, is_invalid) for Decimal-compatible premise inputs."""
    if raw is None:
        return None, False
    if isinstance(raw, bool) or isinstance(raw, float):
        return None, True
    if isinstance(raw, int):
        return Decimal(raw), False
    if isinstance(raw, Decimal):
        return (raw, False) if raw.is_finite() else (None, True)
    if isinstance(raw, str):
        cleaned = raw.strip().replace(",", "").replace("_", "")
        if not cleaned:
            return None, False
        try:
            parsed = Decimal(cleaned)
        except InvalidOperation:
            return None, True
        return (parsed, False) if parsed.is_finite() else (None, True)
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
    if isinstance(raw_premises, BaseModel):
        data = raw_premises.model_dump()
        for key in (primary, *aliases):
            if key in data and data[key] is not None:
                return data[key]
        for key in (primary, *aliases):
            if hasattr(raw_premises, key):
                val = getattr(raw_premises, key)
                if val is not None:
                    return val
        return None
    if isinstance(raw_premises, Mapping):
        for key in (primary, *aliases):
            if key in raw_premises and raw_premises[key] is not None:
                return raw_premises[key]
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
    if isinstance(exponent, int) and exponent < -2:
        rounded = cleaned.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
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


def _sanitize_untrusted_display(text: str | None) -> str | None:
    if not isinstance(text, str):
        return None
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return None
    match = _UNTRUSTED_LEAK_CUT_RE.search(cleaned)
    if match:
        cleaned = cleaned[: match.start()].strip(" -:;,.")
    return cleaned or None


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


def _extract_receipt_fields(
    receipt_result: ToolResult,
) -> tuple[str | None, Decimal | None, str | None, str | None, str | None, list[EvidenceItem]]:
    data = receipt_result.data if isinstance(receipt_result.data, dict) else {}
    receipt_id = data.get("receipt_id") if isinstance(data.get("receipt_id"), str) else None
    total: Decimal | None = None
    payment_method: str | None = None
    issued_date: str | None = None
    seller_name: str | None = None

    for ev in receipt_result.evidence:
        if not receipt_id and ev.source_ref.startswith("receipt:"):
            receipt_id = ev.source_ref.split(":", 1)[1].strip()
        if ev.evidence_id.endswith("_total") and isinstance(ev.value, Decimal):
            total = ev.value
        elif ev.evidence_id.endswith("_payment_method") and isinstance(ev.value, str):
            payment_method = _normalize_payment_method(ev.value)
        elif ev.evidence_id.endswith("_date") and isinstance(ev.value, str):
            issued_date = ev.value.strip()
        elif ev.evidence_id.endswith("_seller_name") and isinstance(ev.value, str):
            seller_name = _sanitize_untrusted_display(ev.value)

    if total is None:
        parsed_total, invalid = _parse_optional_decimal(data.get("total"))
        if not invalid:
            total = parsed_total
    if payment_method is None:
        payment_method = _normalize_payment_method(data.get("payment_method"))
    if issued_date is None and isinstance(data.get("issued_date"), str):
        issued_date = data["issued_date"].strip()
    if seller_name is None:
        seller_name = _sanitize_untrusted_display(data.get("seller_name"))

    return (
        receipt_id,
        total,
        payment_method,
        issued_date,
        seller_name,
        list(receipt_result.evidence),
    )


def _select_receipt_premise_eids(receipt_result: ToolResult) -> list[str]:
    selected: list[str] = []
    for ev in receipt_result.evidence:
        if ev.evidence_id.endswith("_total") or (
            ev.evidence_id.endswith("_payment_method") and ev.value is not None
        ):
            selected.append(ev.evidence_id)
    if selected:
        return selected
    return [ev.evidence_id for ev in receipt_result.evidence]


def _infer_essential_service_from_receipt(receipt_result: ToolResult) -> bool | None:
    """Infer essential-service vs commercial category from sanitized receipt seller/item text."""
    _rid, _total, _method, _date, seller_name, _evs = _extract_receipt_fields(receipt_result)
    sanitized_parts: list[str] = []
    if seller_name:
        sanitized_parts.append(seller_name)

    data = receipt_result.data if isinstance(receipt_result.data, dict) else {}
    raw_item_names = data.get("item_names")
    if isinstance(raw_item_names, Sequence) and not isinstance(raw_item_names, (str, bytes)):
        for raw_name in raw_item_names:
            cleaned = _sanitize_untrusted_display(raw_name if isinstance(raw_name, str) else None)
            if cleaned:
                sanitized_parts.append(cleaned)
    else:
        raw_items = data.get("items")
        if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)):
            for item in raw_items:
                if isinstance(item, Mapping):
                    raw_name = item.get("name")
                    cleaned = _sanitize_untrusted_display(
                        raw_name if isinstance(raw_name, str) else None
                    )
                    if cleaned:
                        sanitized_parts.append(cleaned)

    if not sanitized_parts:
        return None

    folded = " ".join(_strip_diacritics(" ".join(sanitized_parts)).split())
    has_essential = bool(_ESSENTIAL_RECEIPT_TERMS_RE.search(folded))
    has_commercial = bool(_COMMERCIAL_RECEIPT_TERMS_RE.search(folded))
    if has_essential and not has_commercial:
        return True
    if has_commercial and not has_essential:
        return False
    return None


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


def _extract_bi_coverage_end(bi_result: ToolResult) -> tuple[str | None, str | None]:
    """Return (dataset_coverage_end, confirmed_slice_end) from a BI ToolResult."""
    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    dataset_end: str | None = None

    coverage = data.get("coverage")
    if isinstance(coverage, dict) and isinstance(coverage.get("end"), str):
        dataset_end = coverage["end"].strip()

    inner = data.get("data")
    if dataset_end is None and isinstance(inner, dict):
        inner_cov = inner.get("coverage")
        if isinstance(inner_cov, dict) and isinstance(inner_cov.get("end"), str):
            dataset_end = inner_cov["end"].strip()

    if dataset_end is None:
        for ev in bi_result.evidence:
            if ev.quote:
                match = _COVERAGE_QUOTE_RE.search(ev.quote)
                if match:
                    dataset_end = match.group(2).strip()
                    break

    confirmed_slice_end: str | None = None
    if bi_result.status == "ok":
        inner_confirmed = isinstance(inner, dict) and bool(inner.get("coverage_confirmed"))
        if inner_confirmed:
            scope = data.get("scope")
            if isinstance(scope, dict):
                period = scope.get("period")
                if isinstance(period, dict) and isinstance(period.get("end"), str):
                    confirmed_slice_end = period["end"].strip()
                elif isinstance(scope.get("end"), str):
                    confirmed_slice_end = scope["end"].strip()

    return dataset_end, confirmed_slice_end


def _extract_bi_revenue(bi_result: ToolResult) -> tuple[Decimal | None, list[EvidenceItem]]:
    aggregate_items = [
        ev
        for ev in bi_result.evidence
        if ev.tool == "aggregate_metric" and isinstance(ev.value, Decimal)
    ]
    if aggregate_items:
        return aggregate_items[0].value, [aggregate_items[0]]

    vnd_items = [
        ev
        for ev in bi_result.evidence
        if isinstance(ev.value, Decimal) and (ev.unit or "").upper() == "VND"
    ]
    if vnd_items:
        return vnd_items[0].value, [vnd_items[0]]

    decimal_items = [
        ev
        for ev in bi_result.evidence
        if isinstance(ev.value, Decimal) and ev.tool != "describe_dataset"
    ]
    if decimal_items:
        return decimal_items[0].value, [decimal_items[0]]

    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    inner = data.get("data") if isinstance(data.get("data"), dict) else data
    val, invalid = _parse_optional_decimal(inner.get("amount_minor"))
    if not invalid and val is not None:
        return val, list(bi_result.evidence)
    return None, []


def _extract_bi_period_bounds(bi_result: ToolResult) -> tuple[str | None, str | None]:
    """Return (start, end) ISO bounds from a BI ToolResult scope or evidence source_ref."""
    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    scope = data.get("scope")
    if not isinstance(scope, dict) and bi_result.evidence:
        raw_ref = bi_result.evidence[0].source_ref.split("#", 1)[0]
        try:
            parsed_ref = json.loads(raw_ref)
            if isinstance(parsed_ref, dict):
                scope = parsed_ref
        except (json.JSONDecodeError, TypeError):
            scope = None

    if not isinstance(scope, dict):
        return None, None

    period = scope.get("period")
    if isinstance(period, dict):
        raw_start = period.get("start")
        raw_end = period.get("end")
    else:
        raw_start = scope.get("start")
        raw_end = scope.get("end")

    start = raw_start.strip() if isinstance(raw_start, str) and raw_start.strip() else None
    end = raw_end.strip() if isinstance(raw_end, str) and raw_end.strip() else None
    return start, end


def _full_calendar_year(start: str | None, end: str | None) -> int | None:
    """Return calendar year YYYY iff [start, end) equals [YYYY-01-01, (YYYY+1)-01-01)."""
    if not start or not end:
        return None
    m_start = _ISO_DATE_RE.fullmatch(start.strip())
    m_end = _ISO_DATE_RE.fullmatch(end.strip())
    if m_start is None or m_end is None:
        return None
    sy, sm, sd = int(m_start.group(1)), int(m_start.group(2)), int(m_start.group(3))
    ey, em, ed = int(m_end.group(1)), int(m_end.group(2)), int(m_end.group(3))
    if sm == 1 and sd == 1 and em == 1 and ed == 1 and ey == sy + 1:
        return sy
    return None


def _format_bi_period_label(period: Any) -> str | None:
    """Format a BI half-open period dict as 'tháng MM/YYYY', 'năm YYYY', or '[start, end)'."""
    if not isinstance(period, Mapping):
        return None
    raw_start = period.get("start")
    raw_end = period.get("end")
    if not isinstance(raw_start, str) or not isinstance(raw_end, str):
        return None
    start_s = raw_start.strip()
    end_s = raw_end.strip()
    if not start_s or not end_s:
        return None

    m_start = _ISO_DATE_RE.fullmatch(start_s)
    m_end = _ISO_DATE_RE.fullmatch(end_s)
    if m_start is not None and m_end is not None:
        sy, sm, sd = int(m_start.group(1)), int(m_start.group(2)), int(m_start.group(3))
        ey, em, ed = int(m_end.group(1)), int(m_end.group(2)), int(m_end.group(3))
        if sd == 1 and ed == 1:
            next_y, next_m = (sy + 1, 1) if sm == 12 else (sy, sm + 1)
            if (ey, em) == (next_y, next_m):
                return f"tháng {sm:02d}/{sy:04d}"
            if sm == 1 and em == 1 and ey == sy + 1:
                return f"năm {sy:04d}"
    return f"[{start_s}, {end_s})"


def _format_bi_scope_desc(bi_result: ToolResult) -> tuple[str, str]:
    """Return (human_description, short_ref_tag) for a BI aggregate scope."""
    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    scope = data.get("scope")
    if not isinstance(scope, dict) and bi_result.evidence:
        try:
            parsed_ref = json.loads(bi_result.evidence[0].source_ref)
            if isinstance(parsed_ref, dict):
                scope = parsed_ref
        except (json.JSONDecodeError, TypeError):
            scope = None

    if not isinstance(scope, dict):
        return "phân khúc BI", "segment"

    parts: list[str] = []
    tags: list[str] = []
    filters = scope.get("filters")
    if isinstance(filters, dict) and filters:
        filter_bits: list[str] = []
        for key in sorted(filters):
            raw_v = filters[key]
            if isinstance(raw_v, list):
                val_str = ",".join(str(item) for item in raw_v)
            else:
                val_str = str(raw_v)
            filter_bits.append(f"{key}={val_str}")
            tags.append(f"{key}_{val_str}")
        parts.append("phân khúc " + ", ".join(filter_bits))

    period = scope.get("period")
    if isinstance(period, dict) and period.get("start") and period.get("end"):
        parts.append(f"giai đoạn [{period['start']}, {period['end']})")
        tags.append(f"{period['start']}_{period['end']}")
    elif scope.get("start") and scope.get("end"):
        parts.append(f"giai đoạn [{scope['start']}, {scope['end']})")
        tags.append(f"{scope['start']}_{scope['end']}")

    desc = " ".join(parts) if parts else "phân khúc BI"
    tag = "_".join(tags) if tags else "segment"
    return desc, tag


def build_receipt_review_outcome(
    receipt_result: ToolResult,
    *,
    rule_id: str | None = None,
) -> RuleOutcome | None:
    """Return a clarify/abstain RuleOutcome when a receipt requires review, else None."""
    if receipt_result.status != "review":
        return None
    receipt_id, *_rest = _extract_receipt_fields(receipt_result)
    rid_label = f"hóa đơn {receipt_id}" if receipt_id else "hóa đơn"
    if _has_warning(receipt_result, "total_missing"):
        return RuleOutcome(
            status="needs_clarification",
            rule_id=rule_id,
            reason_code="receipt_total_missing_review",
            clarification_question=(
                f"Hóa đơn {receipt_id or ''} đang ở trạng thái review (cảnh báo total_missing, "
                "thiếu tổng tiền) nên không thể tự suy đoán tổng cuối từ tạm tính. Vui lòng "
                f"kiểm tra hóa đơn gốc hoặc cung cấp ảnh rõ hơn cho {rid_label} để xác nhận "
                "tổng tiền, chiết khấu và VAT."
            ).replace("Hóa đơn  ", "Hóa đơn "),
            missing_premises=["receipt_total"],
        )
    return RuleOutcome(
        status="abstained",
        rule_id=rule_id,
        reason_code="receipt_requires_review",
    )


def _build_ewallet_premise_evidence(
    *,
    run_id: str,
    digest_input: str,
    clause_ref: str,
    premises: list[tuple[str, str, str]],
) -> EvidenceItem:
    """Record which premises a derived e-wallet verdict used and where each one came from."""
    quote = "; ".join(f"{name}={value} [{source}]" for name, value, source in premises)
    return EvidenceItem(
        evidence_id=_make_calc_evidence_id("ewallet", "premises", digest_input),
        run_id=run_id,
        agent="rules",
        tool="rules.ewallet_monthly_limit",
        source_ref=clause_ref,
        source_version=RULES_SOURCE_VERSION,
        value=None,
        unit=None,
        quote=quote,
    )


def evaluate_ewallet_monthly_limit(
    *,
    run_id: str,
    receipt_result: ToolResult,
    legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None = None,
) -> RuleOutcome:
    """Deterministically evaluate personal e-wallet monthly limit compliance under V76 Điều 26."""
    _validate_run_id(run_id)
    parsed = _parse_premises(premises)

    review_outcome = build_receipt_review_outcome(
        receipt_result,
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
    )
    if review_outcome is not None:
        return review_outcome

    receipt_id, receipt_total, rec_method, issued_date, _seller, _rec_evs = _extract_receipt_fields(
        receipt_result
    )
    if receipt_result.status != "ok" or receipt_total is None or receipt_total < 0:
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
            reason_code="receipt_unavailable",
        )

    if legal_result is None or legal_result.status != "ok" or not legal_result.evidence:
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
            reason_code="legal_evidence_missing",
        )

    rid_text = receipt_id or "đính kèm"
    total_fmt = _format_vnd(receipt_total)
    month_str = _format_month_from_iso(issued_date)
    month_suffix = f" {month_str}" if month_str else ""

    effective_method = parsed.payment_method_override or rec_method
    method_premise = (
        "payment_method",
        str(effective_method),
        "user_stated" if parsed.payment_method_override else "receipt",
    )
    rec_eids = _select_receipt_premise_eids(receipt_result)
    resolved_essential = (
        parsed.is_essential_service
        if parsed.is_essential_service is not None
        else _infer_essential_service_from_receipt(receipt_result)
    )

    # 1. Missing payment method (e.g. flagship r0001 with payment_method=None)
    if effective_method is None:
        missing: list[str] = ["payment_method"]
        question_parts: list[str] = [
            f"(1) phương thức thanh toán dự kiến cho hóa đơn {rid_text} "
            "(ví điện tử, chuyển khoản, thẻ hay tiền mặt)"
        ]
        idx = 2
        if parsed.is_merchant_exempt is None:
            missing.append("is_merchant_exempt")
            question_parts.append(
                f"({idx}) khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận "
                "thanh toán (ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không"
            )
            idx += 1
        if parsed.monthly_prior_spend_vnd is None:
            missing.append("monthly_prior_spend_vnd")
            question_parts.append(
                f"({idx}) tổng giá trị giao dịch ví điện tử đã thực hiện trước đó trong "
                f"tháng{month_suffix} tại cùng tổ chức cung ứng ví điện tử"
            )
            idx += 1
        if resolved_essential is None:
            missing.append("is_essential_service")
            question_parts.append(
                f"({idx}) giao dịch này thuộc nhóm dịch vụ thiết yếu/đặc thù (viện phí, học phí, "
                "điện, nước, viễn thông, dịch vụ công...) áp dụng hạn mức bổ sung "
                "300.000.000 VND/tháng theo V76 Điều 26 khoản 3 hay hàng hóa, dịch vụ thông "
                "thường áp dụng hạn mức 100.000.000 VND/tháng theo V76 Điều 26 khoản 1"
            )
        return RuleOutcome(
            status="needs_clarification",
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
            reason_code="missing_ewallet_premises",
            clarification_question=(
                f"Chưa thể kết luận hạn mức ví điện tử vì hóa đơn {rid_text} ({total_fmt}) "
                "không ghi phương thức thanh toán (payment_method = null). Vui lòng làm rõ: "
                + "; ".join(question_parts)
                + "."
            ),
            missing_premises=missing,
        )

    # 2. Non-ewallet payment does not count toward personal e-wallet cap under V76 Điều 26 khoản 1
    if effective_method != "e_wallet":
        clause_ref = "V76 Điều 26 khoản 1"
        legal_evs = _select_legal_evidence(
            legal_result, doc_prefix="V76", article="26", clauses=("1",)
        )
        verdict_ev = EvidenceItem(
            evidence_id=_make_calc_evidence_id(
                "ewallet",
                "verdict",
                f"{run_id}:{rid_text}:non_ewallet:{effective_method}",
            ),
            run_id=run_id,
            agent="rules",
            tool="rules.ewallet_monthly_limit",
            source_ref=clause_ref,
            source_version=RULES_SOURCE_VERSION,
            value="within_limit",
            unit=None,
            quote=f"payment_method={effective_method} exempt from personal e-wallet cap",
        )
        premise_ev = _build_ewallet_premise_evidence(
            run_id=run_id,
            digest_input=f"{run_id}:{rid_text}:non_ewallet:{effective_method}",
            clause_ref=clause_ref,
            premises=[method_premise],
        )
        method_label = _PAYMENT_METHOD_LABELS.get(effective_method, effective_method)
        claim = Claim(
            claim_id=f"claim_{RULE_EWALLET_MONTHLY_LIMIT}",
            kind="derived",
            text=(
                f"Hóa đơn {rid_text} trị giá {total_fmt} thanh toán bằng {method_label}, "
                "không qua ví điện tử cá nhân nên không thuộc phạm vi hạn mức giao dịch ví điện tử "
                f"hàng tháng theo {clause_ref} (within_limit)."
            ),
            evidence_ids=[
                verdict_ev.evidence_id,
                premise_ev.evidence_id,
                *rec_eids,
                *(ev.evidence_id for ev in legal_evs),
            ],
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        )
        return RuleOutcome(
            status="ok",
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
            reason_code="non_ewallet_payment_exempt",
            calc_evidence=[verdict_ev, premise_ev],
            derived_claims=[claim],
        )

    # 3. Contracted merchant acceptance individual exempt under V76 Điều 26 khoản 1
    if parsed.is_merchant_exempt is True:
        clause_ref = "V76 Điều 26 khoản 1"
        legal_evs = _select_legal_evidence(
            legal_result, doc_prefix="V76", article="26", clauses=("1",)
        )
        verdict_ev = EvidenceItem(
            evidence_id=_make_calc_evidence_id(
                "ewallet",
                "verdict",
                f"{run_id}:{rid_text}:merchant_exempt",
            ),
            run_id=run_id,
            agent="rules",
            tool="rules.ewallet_monthly_limit",
            source_ref=clause_ref,
            source_version=RULES_SOURCE_VERSION,
            value="within_limit",
            unit=None,
            quote="merchant_contract_exempt=True under V76 Điều 26 khoản 1",
        )
        premise_ev = _build_ewallet_premise_evidence(
            run_id=run_id,
            digest_input=f"{run_id}:{rid_text}:merchant_exempt",
            clause_ref=clause_ref,
            premises=[method_premise, ("merchant_contract_exempt", "true", "user_stated")],
        )
        claim = Claim(
            claim_id=f"claim_{RULE_EWALLET_MONTHLY_LIMIT}",
            kind="derived",
            text=(
                "Khách hàng là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán (ĐVCNTT) nên "
                f"được miễn trừ áp dụng hạn mức giao dịch ví điện tử hàng tháng theo {clause_ref}; "
                f"giao dịch hóa đơn {rid_text} ({total_fmt}) không bị giới hạn hạn mức "
                "(within_limit)."
            ),
            evidence_ids=[
                verdict_ev.evidence_id,
                premise_ev.evidence_id,
                *rec_eids,
                *(ev.evidence_id for ev in legal_evs),
            ],
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        )
        return RuleOutcome(
            status="ok",
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
            reason_code="merchant_contract_exempt",
            calc_evidence=[verdict_ev, premise_ev],
            derived_claims=[claim],
        )

    # 4. Missing service category, monthly_prior_spend_vnd, or unknown merchant exemption status
    if (
        resolved_essential is None
        or parsed.monthly_prior_spend_vnd is None
        or parsed.monthly_prior_spend_invalid
        or parsed.is_merchant_exempt is None
    ):
        missing = []
        if parsed.monthly_prior_spend_vnd is None or parsed.monthly_prior_spend_invalid:
            missing.append("monthly_prior_spend_vnd")
        if parsed.is_merchant_exempt is None:
            missing.append("is_merchant_exempt")
        if resolved_essential is None:
            missing.append("is_essential_service")

        if resolved_essential is None:
            clarify_parts: list[str] = [
                "giao dịch này có thuộc nhóm dịch vụ thiết yếu/đặc thù (viện phí, học phí, "
                "điện, nước, viễn thông, dịch vụ công...) áp dụng hạn mức bổ sung "
                "300.000.000 VND/tháng theo V76 Điều 26 khoản 3 hay là hàng hóa, dịch vụ thông "
                "thường áp dụng hạn mức 100.000.000 VND/tháng theo V76 Điều 26 khoản 1"
            ]
            if "is_merchant_exempt" in missing:
                clarify_parts.append(
                    "khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán "
                    "(ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không"
                )
            if "monthly_prior_spend_vnd" in missing:
                clarify_parts.append(
                    "tổng giá trị giao dịch ví điện tử đã thực hiện trước đó trong "
                    f"tháng{month_suffix} tại cùng tổ chức cung ứng ví điện tử"
                )
            if len(clarify_parts) == 1:
                question = (
                    f"Chưa thể kết luận hạn mức ví điện tử cho hóa đơn {rid_text} ({total_fmt}) "
                    "vì chưa xác định được loại hàng hóa/dịch vụ. Vui lòng làm rõ "
                    f"{clarify_parts[0]}."
                )
            else:
                numbered = "; ".join(
                    f"({i}) {part}" for i, part in enumerate(clarify_parts, start=1)
                )
                question = (
                    f"Chưa thể kết luận hạn mức ví điện tử cho hóa đơn {rid_text} ({total_fmt}) "
                    f"vì thiếu dữ kiện áp dụng hạn mức. Vui lòng làm rõ: {numbered}."
                )
            return RuleOutcome(
                status="needs_clarification",
                rule_id=RULE_EWALLET_MONTHLY_LIMIT,
                reason_code="missing_ewallet_premises",
                clarification_question=question,
                missing_premises=missing,
            )

        is_essential = resolved_essential
        cap = (
            ESSENTIAL_EWALLET_MONTHLY_CAP_VND if is_essential else STANDARD_EWALLET_MONTHLY_CAP_VND
        )
        clause_ref = "V76 Điều 26 khoản 3" if is_essential else "V76 Điều 26 khoản 1"
        cap_fmt = _format_vnd(cap)

        merchant_tail = (
            ", đồng thời xác nhận khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận "
            "thanh toán (ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không"
            if parsed.is_merchant_exempt is None
            else ""
        )

        if "monthly_prior_spend_vnd" in missing:
            if receipt_total <= cap:
                question = (
                    f"Giá trị hóa đơn {rid_text} là {total_fmt} (dưới hạn mức {cap_fmt}/tháng "
                    f"theo {clause_ref}) nên chưa thể kết luận nếu thiếu tổng chi trước đó trong "
                    "tháng. Vui lòng cung cấp tổng giá trị giao dịch ví điện tử đã thực hiện trước "
                    f"đó trong tháng{month_suffix} tại cùng tổ chức cung ứng ví điện tử"
                    f"{merchant_tail}."
                )
            else:
                question = (
                    f"Hóa đơn {rid_text} có giá trị {total_fmt} (so với hạn mức {cap_fmt}/tháng "
                    f"theo {clause_ref}), nhưng thiếu dữ kiện lũy kế tháng để kết luận chính xác. "
                    "Vui lòng cung cấp tổng giá trị giao dịch ví điện tử đã thực hiện trước đó "
                    f"trong tháng{month_suffix} tại cùng tổ chức cung ứng ví điện tử"
                    f"{merchant_tail}."
                )
        else:
            question = (
                f"Hóa đơn {rid_text} ({total_fmt}) thanh toán qua ví điện tử; vui lòng xác nhận "
                "khách hàng có phải là cá nhân ký hợp đồng làm đơn vị chấp nhận thanh toán "
                "(ĐVCNTT) thuộc diện miễn trừ theo V76 Điều 26 khoản 1 hay không trước khi "
                f"kết luận về hạn mức {cap_fmt}/tháng."
            )

        return RuleOutcome(
            status="needs_clarification",
            rule_id=RULE_EWALLET_MONTHLY_LIMIT,
            reason_code="missing_ewallet_premises",
            clarification_question=question,
            missing_premises=missing,
        )

    # 5. Complete premises: deterministic calculation and EV_CALC_* emission
    is_essential = resolved_essential
    cap = ESSENTIAL_EWALLET_MONTHLY_CAP_VND if is_essential else STANDARD_EWALLET_MONTHLY_CAP_VND
    clause_ref = "V76 Điều 26 khoản 3" if is_essential else "V76 Điều 26 khoản 1"
    cap_fmt = _format_vnd(cap)
    prior_spend = _clean_decimal(parsed.monthly_prior_spend_vnd)
    cumulative = _clean_decimal(receipt_total + prior_spend)
    excess = _clean_decimal(max(Decimal(0), cumulative - cap))
    verdict = "exceeds_limit" if cumulative > cap else "within_limit"

    clause_num = "3" if is_essential else "1"
    legal_evs = _select_legal_evidence(
        legal_result,
        doc_prefix="V76",
        article="26",
        clauses=(clause_num,),
    )

    digest_base = f"{run_id}:{rid_text}:{receipt_total}:{prior_spend}:{cap}:{clause_ref}"
    calc_items: list[EvidenceItem] = [
        EvidenceItem(
            evidence_id=_make_calc_evidence_id("ewallet", "cum", digest_base),
            run_id=run_id,
            agent="rules",
            tool="rules.ewallet_monthly_limit",
            source_ref=clause_ref,
            source_version=RULES_SOURCE_VERSION,
            value=cumulative,
            unit="VND",
            quote=(
                f"cumulative_month_spend_vnd = {receipt_total} + {prior_spend} = {cumulative} VND"
            ),
        )
    ]
    if excess > 0:
        calc_items.append(
            EvidenceItem(
                evidence_id=_make_calc_evidence_id("ewallet", "excess", digest_base),
                run_id=run_id,
                agent="rules",
                tool="rules.ewallet_monthly_limit",
                source_ref=clause_ref,
                source_version=RULES_SOURCE_VERSION,
                value=excess,
                unit="VND",
                quote=f"limit_excess_vnd = {cumulative} - {cap} = {excess} VND",
            )
        )
    calc_items.append(
        EvidenceItem(
            evidence_id=_make_calc_evidence_id("ewallet", "verdict", digest_base),
            run_id=run_id,
            agent="rules",
            tool="rules.ewallet_monthly_limit",
            source_ref=clause_ref,
            source_version=RULES_SOURCE_VERSION,
            value=verdict,
            unit=None,
            quote=f"limit_verdict = {verdict} (cap={cap} VND)",
        )
    )

    calc_items.append(
        _build_ewallet_premise_evidence(
            run_id=run_id,
            digest_input=digest_base,
            clause_ref=clause_ref,
            premises=[
                method_premise,
                ("merchant_contract_exempt", "false", "user_stated"),
                ("monthly_prior_spend_vnd", _format_decimal_plain(prior_spend), "user_stated"),
                (
                    "essential_service",
                    "true" if is_essential else "false",
                    "user_stated"
                    if parsed.is_essential_service is not None
                    else "receipt_inferred",
                ),
            ],
        )
    )

    cum_fmt = _format_vnd(cumulative)
    prior_fmt = _format_vnd(prior_spend)
    if verdict == "exceeds_limit":
        excess_fmt = _format_vnd(excess)
        claim_text = (
            f"Theo {clause_ref}, tổng chi tiêu ví điện tử cá nhân lũy kế trong tháng{month_suffix} "
            f"là {cum_fmt} (hóa đơn {rid_text}: {total_fmt} cộng chi tiêu trước đó {prior_fmt}), "
            f"vượt hạn mức tối đa {cap_fmt}/tháng là {excess_fmt} (exceeds_limit)."
        )
    else:
        claim_text = (
            f"Theo {clause_ref}, tổng chi tiêu ví điện tử cá nhân lũy kế trong tháng{month_suffix} "
            f"là {cum_fmt} (hóa đơn {rid_text}: {total_fmt} cộng chi tiêu trước đó {prior_fmt}), "
            f"không vượt hạn mức tối đa {cap_fmt}/tháng (within_limit)."
        )

    evidence_ids = [
        *(ev.evidence_id for ev in calc_items),
        *rec_eids,
        *(ev.evidence_id for ev in legal_evs),
    ]
    derived_claim = Claim(
        claim_id=f"claim_{RULE_EWALLET_MONTHLY_LIMIT}",
        kind="derived",
        text=claim_text,
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
    )
    return RuleOutcome(
        status="ok",
        rule_id=RULE_EWALLET_MONTHLY_LIMIT,
        reason_code=verdict,
        calc_evidence=calc_items,
        derived_claims=[derived_claim],
    )


def evaluate_dpl_cross_border_penalty_cap(
    *,
    run_id: str,
    bi_result: ToolResult,
    legal_result: ToolResult | None,
    premises: Mapping[str, Any] | BaseModel | None = None,
) -> RuleOutcome:
    """Deterministically compute max cross-border DPL penalty cap under L91 Điều 8 khoản 4-5."""
    _validate_run_id(run_id)
    parsed = _parse_premises(premises)
    dataset_coverage_end, confirmed_slice_end = _extract_bi_coverage_end(bi_result)
    effective_coverage_end = dataset_coverage_end or confirmed_slice_end

    incomplete_for_2027 = (
        parsed.violation_year is not None
        and parsed.violation_year >= 2027
        and (
            effective_coverage_end is None
            or effective_coverage_end <= DEFAULT_BI_COVERAGE_END
            or effective_coverage_end < f"{parsed.violation_year}-01-01"
        )
    )
    if incomplete_for_2027 or (
        bi_result.status != "ok"
        and parsed.violation_year is not None
        and parsed.violation_year >= 2027
    ):
        display_end = dataset_coverage_end or DEFAULT_BI_COVERAGE_END
        return RuleOutcome(
            status="needs_clarification",
            rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
            reason_code="incomplete_prior_year_revenue",
            clarification_question=(
                "Theo L91 Điều 8 khoản 4-5, mức phạt tiền tối đa đối với hành vi vi phạm chuyển "
                "dữ liệu cá nhân xuyên biên giới là 5% doanh thu của năm trước liền kề (tối thiểu "
                f"3 tỷ đồng). Tuy nhiên, dữ liệu BI hiện chỉ phủ đến trước {display_end} nên chưa "
                "có đủ doanh thu trọn năm 2026 cho vi phạm năm 2027. Vui lòng bổ sung doanh thu "
                "cả năm 2026 hoặc xác nhận đánh giá theo năm vi phạm là năm 2026 (sử dụng doanh "
                "thu năm 2025)."
            ),
            missing_premises=["prior_year_2026_revenue_vnd"],
        )

    is_aggregate = bool(bi_result.evidence) and bi_result.evidence[0].tool == "aggregate_metric"
    period_start, period_end = _extract_bi_period_bounds(bi_result)
    full_year = _full_calendar_year(period_start, period_end)
    expected_prior_year = parsed.violation_year - 1 if parsed.violation_year is not None else None
    year_mismatch = expected_prior_year is not None and full_year != expected_prior_year

    if bi_result.status != "ok" or not is_aggregate or full_year is None or year_mismatch:
        slice_note = (
            f"giai đoạn [{period_start}, {period_end})"
            if period_start and period_end
            else "kỳ chưa đủ trọn năm dương lịch"
        )
        target_year_note = (
            f"trọn năm {expected_prior_year} cho vi phạm năm {parsed.violation_year}"
            if expected_prior_year is not None
            else "trọn năm dương lịch của năm trước liền kề"
        )
        missing_key = (
            f"prior_year_{expected_prior_year}_revenue_vnd"
            if expected_prior_year is not None
            else "prior_year_revenue_vnd"
        )
        return RuleOutcome(
            status="needs_clarification",
            rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
            reason_code="incomplete_prior_year_revenue",
            clarification_question=(
                "Theo L91 Điều 8 khoản 4-5, mức phạt tiền tối đa đối với hành vi vi phạm chuyển "
                "dữ liệu cá nhân xuyên biên giới là 5% doanh thu trọn năm của năm trước liền kề "
                f"(tối thiểu 3 tỷ đồng). Dữ liệu BI hiện có chỉ là {slice_note}, chưa phải doanh "
                f"thu {target_year_note}. Vui lòng cung cấp doanh thu {target_year_note}."
            ),
            missing_premises=[missing_key],
        )

    if legal_result is None or legal_result.status != "ok" or not legal_result.evidence:
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
            reason_code="legal_evidence_missing",
        )

    prior_year_revenue, bi_evs = _extract_bi_revenue(bi_result)
    if prior_year_revenue is None or prior_year_revenue < 0 or not bi_evs:
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
            reason_code="bi_revenue_unavailable",
        )

    five_pct = _clean_decimal(prior_year_revenue * DPL_REVENUE_RATE)
    floor = DPL_STATUTORY_FLOOR_VND
    cap = max(five_pct, floor)
    floor_applied = five_pct < floor

    legal_evs = _select_legal_evidence(
        legal_result,
        doc_prefix="L91",
        article="8",
        clauses=("4", "5"),
    )

    digest_base = f"{run_id}:{prior_year_revenue}:{five_pct}:{cap}"
    five_pct_ev = EvidenceItem(
        evidence_id=_make_calc_evidence_id("dpl", "five_pct", digest_base),
        run_id=run_id,
        agent="rules",
        tool="rules.dpl_cross_border_penalty_cap",
        source_ref="L91 Điều 8 khoản 4",
        source_version=RULES_SOURCE_VERSION,
        value=five_pct,
        unit="VND",
        quote=f"five_pct_revenue_vnd = 5% * {prior_year_revenue} = {five_pct} VND",
    )
    cap_ev = EvidenceItem(
        evidence_id=_make_calc_evidence_id("dpl", "cap", digest_base),
        run_id=run_id,
        agent="rules",
        tool="rules.dpl_cross_border_penalty_cap",
        source_ref="L91 Điều 8 khoản 4-5",
        source_version=RULES_SOURCE_VERSION,
        value=cap,
        unit="VND",
        quote=f"max_penalty_cap_vnd = max({five_pct}, {floor}) = {cap} VND",
    )

    rev_fmt = _format_vnd(prior_year_revenue)
    five_pct_fmt = _format_vnd(five_pct)
    floor_fmt = _format_vnd(floor)
    cap_fmt = _format_vnd(cap)
    if floor_applied:
        claim_text = (
            f"Căn cứ doanh thu năm trước liền kề là {rev_fmt}, mức 5% doanh thu bằng "
            f"{five_pct_fmt}, thấp hơn mức sàn tối thiểu {floor_fmt} theo L91 Điều 8 khoản 5; "
            f"do đó mức phạt tiền tối đa áp dụng theo L91 Điều 8 khoản 4-5 là {cap_fmt}."
        )
    else:
        claim_text = (
            f"Căn cứ doanh thu năm trước liền kề là {rev_fmt}, mức 5% doanh thu bằng "
            f"{five_pct_fmt}, cao hơn hoặc bằng mức sàn {floor_fmt} theo L91 Điều 8 khoản 5; "
            f"do đó mức phạt tiền tối đa áp dụng theo L91 Điều 8 khoản 4-5 là {cap_fmt}."
        )

    evidence_ids = [
        five_pct_ev.evidence_id,
        cap_ev.evidence_id,
        *(ev.evidence_id for ev in bi_evs),
        *(ev.evidence_id for ev in legal_evs),
    ]
    claim = Claim(
        claim_id=f"claim_{RULE_DPL_CROSS_BORDER_PENALTY_CAP}",
        kind="derived",
        text=claim_text,
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    )
    return RuleOutcome(
        status="ok",
        rule_id=RULE_DPL_CROSS_BORDER_PENALTY_CAP,
        reason_code="statutory_floor_applied" if floor_applied else "five_pct_cap_applied",
        calc_evidence=[five_pct_ev, cap_ev],
        derived_claims=[claim],
    )


def evaluate_receipt_to_segment_revenue_ratio(
    *,
    run_id: str,
    receipt_result: ToolResult,
    bi_result: ToolResult,
) -> RuleOutcome:
    """Deterministically compute exact percentage ratio of a verified receipt to BI revenue."""
    _validate_run_id(run_id)

    if receipt_result.status == "review":
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
            reason_code="receipt_requires_review",
        )

    receipt_id, receipt_total, _method, _date, _seller, _rec_evs = _extract_receipt_fields(
        receipt_result
    )
    if receipt_result.status != "ok" or receipt_total is None or receipt_total < 0:
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
            reason_code="receipt_unavailable",
        )

    if bi_result.status != "ok":
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
            reason_code="bi_revenue_insufficient",
        )

    segment_revenue, bi_evs = _extract_bi_revenue(bi_result)
    if segment_revenue is None or segment_revenue <= 0 or not bi_evs:
        return RuleOutcome(
            status="abstained",
            rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
            reason_code="bi_revenue_insufficient",
        )

    ratio_val = _format_ratio_decimal((receipt_total * Decimal(100)) / segment_revenue)
    ratio_str = _format_decimal_plain(ratio_val)

    rid_text = receipt_id or "đính kèm"
    segment_desc, segment_tag = _format_bi_scope_desc(bi_result)
    digest_base = f"{run_id}:{rid_text}:{receipt_total}:{segment_revenue}:{segment_tag}"

    ratio_ev = EvidenceItem(
        evidence_id=_make_calc_evidence_id("ratio", "pct", digest_base),
        run_id=run_id,
        agent="rules",
        tool="rules.receipt_to_segment_revenue_ratio",
        source_ref=f"receipt:{rid_text}/bi:{segment_tag}",
        source_version=RULES_SOURCE_VERSION,
        value=ratio_val,
        unit="percent",
        quote=f"ratio_pct = ({receipt_total} * 100) / {segment_revenue} = {ratio_str}%",
    )

    rec_total_eids = [
        ev.evidence_id for ev in receipt_result.evidence if ev.evidence_id.endswith("_total")
    ] or [ev.evidence_id for ev in receipt_result.evidence]
    evidence_ids = [
        ratio_ev.evidence_id,
        *rec_total_eids,
        *(ev.evidence_id for ev in bi_evs),
    ]
    claim = Claim(
        claim_id=f"claim_{RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO}",
        kind="derived",
        text=(
            f"Giá trị hóa đơn {rid_text} là {_format_vnd(receipt_total)}, chiếm {ratio_str}% "
            f"tổng doanh thu {segment_desc} ({_format_vnd(segment_revenue)})."
        ),
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    )
    return RuleOutcome(
        status="ok",
        rule_id=RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
        reason_code="ratio_computed",
        calc_evidence=[ratio_ev],
        derived_claims=[claim],
    )


def _build_legal_fact_claims(
    legal_result: ToolResult,
    *,
    cash_prohibition_ask: bool,
) -> list[Claim]:
    if legal_result.status != "ok" or not legal_result.evidence:
        return []

    if cash_prohibition_ask:
        d25k5 = _select_legal_evidence(
            legal_result,
            doc_prefix="V76",
            article="25",
            clauses=("5",),
            fallback_all=False,
        )
        if d25k5:
            target_ev = d25k5[0]
            return [
                Claim(
                    claim_id="fact_legal_cash_prohibition",
                    kind="fact",
                    text=(
                        "Theo V76 Điều 25 khoản 5, tổ chức cung ứng dịch vụ ví điện tử không được "
                        "phép nhận tiền mặt từ khách hàng để nạp tiền vào ví điện tử và không cho "
                        "phép khách hàng rút tiền mặt từ ví điện tử tại tổ chức cung ứng."
                    ),
                    evidence_ids=[target_ev.evidence_id],
                    rule_id=None,
                )
            ]

    claims: list[Claim] = []
    seen_eids: set[str] = set()
    for idx, ev in enumerate(legal_result.evidence, start=1):
        if ev.evidence_id in seen_eids:
            continue
        seen_eids.add(ev.evidence_id)
        ref_label = _format_legal_ref(ev.source_ref)
        quote = ev.quote.strip() if isinstance(ev.quote, str) and ev.quote.strip() else ""
        text = f"Theo {ref_label}: {quote}" if quote else f"Căn cứ quy định tại {ref_label}."
        claims.append(
            Claim(
                claim_id=f"fact_legal_{idx}",
                kind="fact",
                text=text,
                evidence_ids=[ev.evidence_id],
                rule_id=None,
            )
        )
    return claims


def _build_receipt_fact_claims(receipt_result: ToolResult) -> list[Claim]:
    if receipt_result.status != "ok" or not receipt_result.evidence:
        return []

    rid, total, method, issued_date, seller_name, evs = _extract_receipt_fields(receipt_result)
    rid_label = rid or "đính kèm"
    parts: list[str] = []
    if total is not None:
        parts.append(f"tổng tiền {_format_vnd(total)}")
    if issued_date:
        parts.append(f"ngày phát hành {issued_date}")
    if seller_name:
        parts.append(f"đơn vị bán {seller_name}")
    if method is not None:
        method_label = _PAYMENT_METHOD_LABELS.get(method, method)
        parts.append(f"hình thức thanh toán {method_label}")
    else:
        parts.append("chưa ghi nhận hình thức thanh toán (payment_method = null)")

    if not parts:
        return []

    return [
        Claim(
            claim_id=f"fact_receipt_{rid_label}",
            kind="fact",
            text=f"Hóa đơn {rid_label}: " + ", ".join(parts) + ".",
            evidence_ids=[ev.evidence_id for ev in evs],
            rule_id=None,
        )
    ]


def _build_bi_fact_claims(bi_result: ToolResult) -> list[Claim]:
    if bi_result.status != "ok" or not bi_result.evidence:
        return []

    tool = bi_result.evidence[0].tool
    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    scope = data.get("scope") if isinstance(data.get("scope"), dict) else {}
    inner = data.get("data") if isinstance(data.get("data"), dict) else {}
    metric_id = str(scope.get("metric_id") or "Revenue")

    if tool == "describe_dataset":
        ev = bi_result.evidence[0]
        contract_id = str(data.get("contract_id") or ev.source_ref)
        row_count = data.get("row_count", ev.value)
        cov = data.get("coverage") if isinstance(data.get("coverage"), dict) else {}
        cov_start = cov.get("start")
        cov_end = cov.get("end")
        if cov_start and cov_end:
            text = (
                f"Bộ dữ liệu BI (hợp đồng {contract_id}) gồm {row_count} dòng, có phạm vi thời "
                f"gian đã xác nhận từ {cov_start} đến trước {cov_end}."
            )
        else:
            text = f"Bộ dữ liệu BI (hợp đồng {contract_id}) gồm {row_count} dòng."
        return [
            Claim(
                claim_id="fact_bi_describe",
                kind="fact",
                text=text,
                evidence_ids=[ev.evidence_id],
                rule_id=None,
            )
        ]

    if tool == "aggregate_metric":
        ev = bi_result.evidence[0]
        amount = ev.value if isinstance(ev.value, Decimal) else Decimal(0)
        obs_status = str(inner.get("status") or "observed")
        scope_desc, _tag = _format_bi_scope_desc(bi_result)
        scope_part = "" if scope_desc == "phân khúc BI" else f" ({scope_desc})"
        val_fmt = _format_vnd(amount)
        if obs_status == "known_zero":
            text = (
                f"Tổng doanh thu {metric_id}{scope_part} là {val_fmt} "
                "(trạng thái quan sát: known_zero - đã xác nhận bằng 0 trong phạm vi dữ liệu)."
            )
        else:
            text = f"Tổng doanh thu {metric_id}{scope_part} là {val_fmt}."
        return [
            Claim(
                claim_id="fact_bi_aggregate",
                kind="fact",
                text=text,
                evidence_ids=[ev.evidence_id],
                rule_id=None,
            )
        ]

    if tool == "compare_periods":
        prev_ev = next((e for e in bi_result.evidence if e.evidence_id.endswith("_prev")), None)
        curr_ev = next((e for e in bi_result.evidence if e.evidence_id.endswith("_curr")), None)
        delta_ev = next((e for e in bi_result.evidence if e.evidence_id.endswith("_delta")), None)
        growth_ev = next((e for e in bi_result.evidence if e.evidence_id.endswith("_growth")), None)

        prev_val = prev_ev.value if prev_ev and isinstance(prev_ev.value, Decimal) else None
        curr_val = curr_ev.value if curr_ev and isinstance(curr_ev.value, Decimal) else None
        delta_val = delta_ev.value if delta_ev and isinstance(delta_ev.value, Decimal) else None
        growth_val = growth_ev.value if growth_ev and isinstance(growth_ev.value, Decimal) else None

        cmp_scope = scope
        if not cmp_scope and bi_result.evidence:
            raw_ref = bi_result.evidence[0].source_ref.split("#", 1)[0]
            try:
                parsed_ref = json.loads(raw_ref)
                if isinstance(parsed_ref, dict):
                    cmp_scope = parsed_ref
            except (json.JSONDecodeError, TypeError):
                cmp_scope = {}
        prev_lbl = _format_bi_period_label(cmp_scope.get("previous"))
        curr_lbl = _format_bi_period_label(cmp_scope.get("current"))

        bits: list[str] = []
        if prev_val is not None:
            prev_prefix = f"kỳ trước ({prev_lbl})" if prev_lbl else "kỳ trước"
            bits.append(f"{prev_prefix} đạt {_format_vnd(prev_val)}")
        if curr_val is not None:
            curr_prefix = f"kỳ hiện tại ({curr_lbl})" if curr_lbl else "kỳ hiện tại"
            bits.append(f"{curr_prefix} đạt {_format_vnd(curr_val)}")
        if delta_val is not None:
            bits.append(f"chênh lệch {_format_vnd(delta_val)}")
        if growth_val is not None:
            bits.append(f"tỷ lệ tăng trưởng {_format_decimal_plain(growth_val)}%")
        if not bits:
            return []

        return [
            Claim(
                claim_id="fact_bi_compare",
                kind="fact",
                text=f"So sánh doanh thu {metric_id}: " + ", ".join(bits) + ".",
                evidence_ids=[ev.evidence_id for ev in bi_result.evidence],
                rule_id=None,
            )
        ]

    if tool == "breakdown_change":
        claims: list[Claim] = []
        dimension = str(scope.get("dimension") or "dimension")

        overall_delta_ev = next(
            (e for e in bi_result.evidence if e.source_ref.endswith("#overall.delta")), None
        )
        overall_growth_ev = next(
            (e for e in bi_result.evidence if e.source_ref.endswith("#overall.growth_pct")), None
        )
        overall_eids = [e.evidence_id for e in (overall_delta_ev, overall_growth_ev) if e]
        if overall_delta_ev is not None and isinstance(overall_delta_ev.value, Decimal):
            text = (
                f"Phân rã biến động doanh thu {metric_id} theo {dimension}: chênh lệch tổng "
                f"{_format_vnd(overall_delta_ev.value)}"
            )
            if overall_growth_ev is not None and isinstance(overall_growth_ev.value, Decimal):
                text += f", tỷ lệ tăng trưởng {_format_decimal_plain(overall_growth_ev.value)}%"
            text += "."
            claims.append(
                Claim(
                    claim_id="fact_bi_breakdown_overall",
                    kind="fact",
                    text=text,
                    evidence_ids=overall_eids,
                    rule_id=None,
                )
            )

        group_map: dict[str, dict[str, EvidenceItem]] = {}
        group_order: list[str] = []
        for ev in bi_result.evidence:
            if "#group:" not in ev.source_ref:
                continue
            frag = ev.source_ref.split("#group:", 1)[1]
            if frag.endswith(".delta"):
                label_key = frag[: -len(".delta")]
                slot = "delta"
            elif frag.endswith(".net_contribution_pct"):
                label_key = frag[: -len(".net_contribution_pct")]
                slot = "contrib"
            else:
                continue
            if label_key not in group_map:
                group_map[label_key] = {}
                group_order.append(label_key)
            group_map[label_key][slot] = ev

        for idx, label_key in enumerate(group_order, start=1):
            slots = group_map[label_key]
            delta_item = slots.get("delta")
            contrib_item = slots.get("contrib")
            g_eids = [e.evidence_id for e in (delta_item, contrib_item) if e is not None]
            if not g_eids:
                continue
            g_bits: list[str] = []
            if delta_item is not None and isinstance(delta_item.value, Decimal):
                g_bits.append(f"chênh lệch {_format_vnd(delta_item.value)}")
            if contrib_item is not None and isinstance(contrib_item.value, Decimal):
                g_bits.append(f"đóng góp ròng {_format_decimal_plain(contrib_item.value)}%")
            claims.append(
                Claim(
                    claim_id=f"fact_bi_breakdown_group_{idx}",
                    kind="fact",
                    text=f"Nhóm {label_key}: " + ", ".join(g_bits) + ".",
                    evidence_ids=g_eids,
                    rule_id=None,
                )
            )

        return claims

    return []


def build_grounded_response_claims(
    *,
    run_id: str,
    tool_results: Mapping[str, ToolResult] | Sequence[ToolResult],
    rule_outcomes: Sequence[RuleOutcome] = (),
    premises: Mapping[str, Any] | BaseModel | None = None,
    include_fact_claims: bool = True,
) -> list[Claim]:
    """Build deterministic Vietnamese fact and derived claims from verified results and rules."""
    _validate_run_id(run_id)
    parsed = _parse_premises(premises)

    results_list: list[ToolResult] = (
        list(tool_results.values()) if isinstance(tool_results, Mapping) else list(tool_results)
    )

    raw_claims: list[Claim] = []
    if include_fact_claims:
        for res in results_list:
            if res.status != "ok" or not res.evidence:
                continue
            agent = res.evidence[0].agent
            if agent == "receipt":
                raw_claims.extend(_build_receipt_fact_claims(res))
            elif agent == "bi":
                raw_claims.extend(_build_bi_fact_claims(res))
            elif agent == "legal":
                raw_claims.extend(
                    _build_legal_fact_claims(
                        res,
                        cash_prohibition_ask=parsed.cash_prohibition_ask,
                    )
                )

    for outcome in rule_outcomes:
        if outcome.status == "ok":
            raw_claims.extend(outcome.derived_claims)

    # Deduplicate identical claims and guarantee unique sequential claim_id values.
    final_claims: list[Claim] = []
    seen_signatures: set[tuple[str, str | None, str, tuple[str, ...]]] = set()
    for claim in raw_claims:
        sig = (claim.kind, claim.rule_id, claim.text, tuple(claim.evidence_ids))
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        final_claims.append(claim.model_copy(update={"claim_id": f"c{len(final_claims) + 1}"}))

    return final_claims


__all__ = [
    "DEFAULT_BI_COVERAGE_END",
    "DPL_REVENUE_RATE",
    "DPL_STATUTORY_FLOOR_VND",
    "ESSENTIAL_EWALLET_MONTHLY_CAP_VND",
    "RULE_DPL_CROSS_BORDER_PENALTY_CAP",
    "RULE_EWALLET_MONTHLY_LIMIT",
    "RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO",
    "RULES_SOURCE_VERSION",
    "STANDARD_EWALLET_MONTHLY_CAP_VND",
    "RuleOutcome",
    "build_grounded_response_claims",
    "build_receipt_review_outcome",
    "evaluate_dpl_cross_border_penalty_cap",
    "evaluate_ewallet_monthly_limit",
    "evaluate_receipt_to_segment_revenue_ratio",
]
