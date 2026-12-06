"""Leaf domain package for deterministic receipt OCR cross-checks and verification."""

from __future__ import annotations

from evidence_route.receipt.fields import (
    ReceiptFieldCheckResult,
    check_receipt_ocr_fields,
    sanitize_receipt_display_field,
)

__all__ = [
    "ReceiptFieldCheckResult",
    "check_receipt_ocr_fields",
    "sanitize_receipt_display_field",
]
