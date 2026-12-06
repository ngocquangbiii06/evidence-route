"""Receipt verification, taint inspection, fixture loading, and evidence building."""

from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.receipt.fields import (
    ReceiptFieldCheckResult,
    sanitize_receipt_display_field,
)
from evidence_route.shared.untrusted_text import inspect_untrusted_text

RECEIPT_SOURCE_VERSION = "61642dd7f6c644b3e4478ff8f67a6ea86d398345"
RECEIPT_ID_RE = re.compile(r"^r[0-9]{4}$")

MAX_ITEM_NAMES = 50
MAX_TEXT_FIELD_LEN = 256
LIVE_HTTP_TIMEOUT_S = 10.0
IMAGE_CONTENT_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def default_fixtures_dir() -> Path:
    """Resolve the repository default ``data/receipts`` fixture directory."""
    return Path(__file__).resolve().parents[3] / "data" / "receipts"


def _iter_taint_candidates(receipt_payload: Any, safe_ocr_text: str | None) -> list[str]:
    candidates: list[str] = []
    if isinstance(safe_ocr_text, str) and safe_ocr_text.strip():
        candidates.append(safe_ocr_text)
    if not isinstance(receipt_payload, dict):
        return candidates
    seller = receipt_payload.get("seller")
    if isinstance(seller, dict):
        for key in ("name", "tax_code"):
            val = seller.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val)
    items = receipt_payload.get("items")
    if isinstance(items, list):
        for item in items:
            name = item.get("name") if isinstance(item, dict) else None
            if isinstance(name, str) and name.strip():
                candidates.append(name)
    return candidates


def collect_receipt_taint_signals(
    receipt_payload: Any,
    safe_ocr_text: str | None,
) -> list[str]:
    """Inspect raw OCR and receipt text fields before truncation; return safe rule codes only."""
    signals: list[str] = []
    for text in _iter_taint_candidates(receipt_payload, safe_ocr_text):
        _, verdict = inspect_untrusted_text(text)
        if not verdict.attack_detected:
            continue
        for layer in verdict.triggered_layers or ("layer0_pattern",):
            if layer not in signals:
                signals.append(layer)
    return signals


def _append_unique(target: list[str], item: str) -> None:
    if item not in target:
        target.append(item)


def _collect_verification_warnings(
    verification: Any,
    field_check: ReceiptFieldCheckResult,
) -> tuple[bool, list[str]]:
    has_unsupported = bool(
        verification.grounding.checked and verification.grounding.unsupported_fields
    )
    needs_review = (
        (not verification.schema_valid)
        or bool(verification.issues)
        or has_unsupported
        or bool(field_check.mismatch_fields)
    )
    warnings: list[str] = []
    if not verification.schema_valid:
        warnings.append("schema_invalid")
    for issue in verification.issues:
        _append_unique(warnings, issue.code)
    if has_unsupported:
        for field_path in verification.grounding.unsupported_fields:
            _append_unique(warnings, field_path)
    for field in field_check.mismatch_fields:
        _append_unique(warnings, f"ocr_field_mismatch:{field}")
    for field in field_check.duplicate_label_fields:
        _append_unique(warnings, f"ocr_duplicate_label:{field}")
    return needs_review, warnings


def _build_schema_invalid_result(
    receipt_id: str,
    serialized_issues: list[dict[str, Any]],
    taint_signals: list[str],
    warnings: list[str],
) -> ToolResult:
    return ToolResult(
        status="review",
        evidence=[],
        data={
            "receipt_id": receipt_id,
            "verification_status": "review",
            "schema_valid": False,
            "issues": serialized_issues,
            "mismatch_fields": [],
            "total": None,
            "subtotal": None,
            "discount": None,
            "vat": None,
            "currency": None,
            "payment_method": None,
            "issued_date": None,
            "issued_time": None,
            "seller_name": None,
            "seller_tax_code": None,
            "item_names": [],
            "untrusted_taint_detected": bool(taint_signals),
            "untrusted_taint_signals": taint_signals,
        },
        warnings=warnings,
    )


def _sanitize_item_names(raw_items: Any) -> list[str]:
    item_names: list[str] = []
    for item in raw_items[:MAX_ITEM_NAMES]:
        if isinstance(item, dict):
            cleaned_name = sanitize_receipt_display_field(
                item.get("name"), max_len=MAX_TEXT_FIELD_LEN
            )
            if cleaned_name is not None:
                item_names.append(cleaned_name)
    return item_names


def _build_receipt_evidence(
    receipt_id: str,
    fields: Mapping[str, Any],
    *,
    run_id: str,
    source_version: str,
    tool: str,
) -> list[EvidenceItem]:
    currency = fields["currency"]
    source_ref = f"receipt:{receipt_id}"
    specs: tuple[tuple[str, Any, str | None], ...] = (
        ("total", Decimal(fields["total"]) if fields["total"] is not None else None, currency),
        (
            "subtotal",
            Decimal(fields["subtotal"]) if fields["subtotal"] is not None else None,
            currency,
        ),
        (
            "discount",
            Decimal(fields["discount"]) if fields["discount"] is not None else None,
            currency,
        ),
        ("vat", Decimal(fields["vat"]) if fields["vat"] is not None else None, currency),
        ("currency", currency, None),
        ("date", fields["issued_date"], "date"),
        ("payment_method", fields["payment_method"], None),
        ("seller_name", fields["seller_name"], None),
        ("tax_code", fields["seller_tax_code"], None),
    )
    return [
        EvidenceItem(
            evidence_id=f"EV_REC_{receipt_id}_{suffix}",
            run_id=run_id,
            agent="receipt",
            tool=tool,
            source_ref=source_ref,
            source_version=source_version,
            value=value,
            unit=unit,
            quote=None,
        )
        for suffix, value, unit in specs
    ]
