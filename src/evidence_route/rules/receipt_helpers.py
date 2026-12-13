"""Receipt field extraction, category inference, and review outcome helpers for rules."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.rules.common import (
    RuleOutcome,
    _abstain_outcome,
    _format_decimal_plain,
    _has_warning,
    _normalize_payment_method,
    _parse_optional_decimal,
    _sanitize_untrusted_display,
    _strip_diacritics,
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
    r"ban lam viec|may tinh|"
    r"giai phap mang|an toan thong tin|kiem thu|tu van|vat tu y te|"
    r"may do|may chieu|may tram|do hoa|may huy|may ep|"
    r"cong ty(?:\s+(?:tnhh|co phan))?\s+cong nghe"
    r")\b"
)

_DECIMAL_RECEIPT_FIELDS: tuple[str, ...] = ("total", "subtotal", "discount", "vat")


@dataclass(frozen=True)
class _ReceiptFields:
    receipt_id: str | None
    total: Decimal | None
    subtotal: Decimal | None
    discount: Decimal | None
    vat: Decimal | None
    payment_method: str | None
    issued_date: str | None
    seller_name: str | None
    tax_code: str | None
    evidence: list[EvidenceItem]


def _normalize_tax_code(raw: Any) -> str | None:
    if isinstance(raw, str):
        cleaned = _sanitize_untrusted_display(raw)
        return cleaned.strip() if cleaned else None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, Decimal) and raw.is_finite():
        return _format_decimal_plain(raw)
    return None


def _apply_evidence_receipt_field(vals: dict[str, Any], ev: EvidenceItem) -> None:
    for field_name in _DECIMAL_RECEIPT_FIELDS:
        if ev.evidence_id.endswith(f"_{field_name}") and isinstance(ev.value, Decimal):
            vals[field_name] = ev.value
            return
    if ev.evidence_id.endswith("_payment_method") and isinstance(ev.value, str):
        vals["payment_method"] = _normalize_payment_method(ev.value)
    elif ev.evidence_id.endswith("_date") and isinstance(ev.value, str):
        vals["issued_date"] = ev.value.strip()
    elif ev.evidence_id.endswith("_seller_name") and isinstance(ev.value, str):
        vals["seller_name"] = _sanitize_untrusted_display(ev.value)
    elif ev.evidence_id.endswith("_tax_code") and ev.value is not None:
        vals["tax_code"] = _normalize_tax_code(ev.value)


def _fill_receipt_fields_from_data(vals: dict[str, Any], data: dict[str, Any]) -> None:
    for field_name in _DECIMAL_RECEIPT_FIELDS:
        if vals[field_name] is None:
            parsed, invalid = _parse_optional_decimal(data.get(field_name))
            if not invalid:
                vals[field_name] = parsed
    if vals["payment_method"] is None:
        vals["payment_method"] = _normalize_payment_method(data.get("payment_method"))
    if vals["issued_date"] is None and isinstance(data.get("issued_date"), str):
        vals["issued_date"] = data["issued_date"].strip()
    if vals["seller_name"] is None:
        vals["seller_name"] = _sanitize_untrusted_display(data.get("seller_name"))
    if vals["tax_code"] is None:
        raw_tax = data.get("seller_tax_code")
        if raw_tax is None:
            raw_tax = data.get("tax_code")
        vals["tax_code"] = _normalize_tax_code(raw_tax)


def _extract_receipt_fields(receipt_result: ToolResult) -> _ReceiptFields:
    data = receipt_result.data if isinstance(receipt_result.data, dict) else {}
    receipt_id = data.get("receipt_id") if isinstance(data.get("receipt_id"), str) else None
    vals: dict[str, Any] = dict.fromkeys(
        (*_DECIMAL_RECEIPT_FIELDS, "payment_method", "issued_date", "seller_name", "tax_code")
    )
    for ev in receipt_result.evidence:
        if not receipt_id and ev.source_ref.startswith("receipt:"):
            receipt_id = ev.source_ref.split(":", 1)[1].strip()
        _apply_evidence_receipt_field(vals, ev)
    _fill_receipt_fields_from_data(vals, data)
    return _ReceiptFields(receipt_id=receipt_id, evidence=list(receipt_result.evidence), **vals)


def _has_total_evidence(rec: ToolResult, run_id: str, rf: _ReceiptFields) -> bool:
    if not rf.receipt_id or rf.total is None or not rf.total.is_finite():
        return False
    data = rec.data if isinstance(rec.data, Mapping) else {}
    for source in (data, data.get("receipt")):
        if isinstance(source, Mapping) and (raw := source.get("total")) is not None:
            if _parse_optional_decimal(raw)[0] != rf.total:
                return False
    return any(
        e.run_id == run_id
        and e.agent == "receipt"
        and e.evidence_id == f"EV_REC_{rf.receipt_id}_total"
        and isinstance(e.value, Decimal)
        and e.unit == "VND"
        and e.value == rf.total
        for e in rec.evidence
    )


def _select_receipt_premise_eids(receipt_result: ToolResult, *, dates: bool = False) -> list[str]:
    selected: list[str] = []
    for ev in receipt_result.evidence:
        if ev.evidence_id.endswith("_total") or (
            ev.evidence_id.endswith("_payment_method") and ev.value is not None
        ):
            selected.append(ev.evidence_id)
    if dates:
        selected.extend(
            e.evidence_id for e in receipt_result.evidence if e.evidence_id.endswith("_date")
        )
    if selected:
        return selected
    return [ev.evidence_id for ev in receipt_result.evidence]


def _collect_sanitized_receipt_item_names(data: dict[str, Any]) -> list[str]:
    names: list[str] = []
    raw_item_names = data.get("item_names")
    if isinstance(raw_item_names, Sequence) and not isinstance(raw_item_names, str | bytes):
        for raw_name in raw_item_names:
            cleaned = _sanitize_untrusted_display(raw_name if isinstance(raw_name, str) else None)
            if cleaned:
                names.append(cleaned)
        return names

    raw_items = data.get("items")
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, str | bytes):
        for item in raw_items:
            if isinstance(item, Mapping):
                raw_name = item.get("name")
                cleaned = _sanitize_untrusted_display(
                    raw_name if isinstance(raw_name, str) else None
                )
                if cleaned:
                    names.append(cleaned)
    return names


def _infer_essential_service_from_receipt(receipt_result: ToolResult) -> bool | None:
    """Infer essential-service vs commercial category from sanitized receipt seller/item text."""
    fields = _extract_receipt_fields(receipt_result)
    sanitized_parts: list[str] = []
    if fields.seller_name:
        sanitized_parts.append(fields.seller_name)

    data = receipt_result.data if isinstance(receipt_result.data, dict) else {}
    sanitized_parts.extend(_collect_sanitized_receipt_item_names(data))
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


def build_receipt_review_outcome(
    receipt_result: ToolResult,
    *,
    rule_id: str | None = None,
) -> RuleOutcome | None:
    """Return a clarify/abstain RuleOutcome when a receipt requires review, else None."""
    if receipt_result.status != "review":
        return None
    receipt_id = _extract_receipt_fields(receipt_result).receipt_id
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
    return _abstain_outcome(rule_id, "receipt_requires_review")
