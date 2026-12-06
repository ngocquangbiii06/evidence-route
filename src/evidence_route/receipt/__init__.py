"""Leaf domain package for deterministic receipt OCR cross-checks and verification."""

from __future__ import annotations

from evidence_route.receipt.fields import (
    ReceiptFieldCheckResult,
    sanitize_receipt_display_field,
)

__all__ = [
    "ReceiptFieldCheckResult",
    "sanitize_receipt_display_field",
]
