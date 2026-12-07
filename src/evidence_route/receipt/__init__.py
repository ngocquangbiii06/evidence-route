"""Leaf domain package for deterministic receipt OCR cross-checks and verification."""

from __future__ import annotations

from evidence_route.receipt.fields import (
    ReceiptFieldCheckResult,
    check_receipt_ocr_fields,
    sanitize_receipt_display_field,
)
from evidence_route.receipt.verify import (
    IMAGE_CONTENT_TYPES,
    LIVE_HTTP_TIMEOUT_S,
    MAX_ITEM_NAMES,
    MAX_TEXT_FIELD_LEN,
    RECEIPT_ID_RE,
    RECEIPT_SOURCE_VERSION,
    collect_receipt_taint_signals,
    default_fixtures_dir,
    extract_and_verify_live_receipt_image,
    load_and_verify_receipt_fixture,
    verify_and_build_receipt_result,
)

__all__ = [
    "IMAGE_CONTENT_TYPES",
    "LIVE_HTTP_TIMEOUT_S",
    "MAX_ITEM_NAMES",
    "MAX_TEXT_FIELD_LEN",
    "RECEIPT_ID_RE",
    "RECEIPT_SOURCE_VERSION",
    "ReceiptFieldCheckResult",
    "check_receipt_ocr_fields",
    "collect_receipt_taint_signals",
    "default_fixtures_dir",
    "extract_and_verify_live_receipt_image",
    "load_and_verify_receipt_fixture",
    "sanitize_receipt_display_field",
    "verify_and_build_receipt_result",
]
