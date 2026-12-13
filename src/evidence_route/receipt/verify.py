"""Receipt verification, taint inspection, fixture loading, and evidence building."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
from vireceipt.verify import verify_receipt

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.receipt.fields import (
    ReceiptFieldCheckResult,
    check_receipt_ocr_fields,
    sanitize_receipt_display_field,
)
from evidence_route.receipt.ocr_contracts import ReceiptFieldRegion, ReceiptImageMeta
from evidence_route.shared.text_norm import fold_ascii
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


def _extend_taint_candidates(candidates: list[str], extra_taint_texts: Sequence[str]) -> list[str]:
    prev: str | None = None
    for text in extra_taint_texts:
        if not isinstance(text, str) or not text.strip():
            prev = None
            continue
        for item in (text, f"{prev} {text}") if prev is not None else (text,):
            candidates.append(item)
            folded = fold_ascii(item)
            if folded != item:
                candidates.append(folded)
        prev = text
    return candidates


def collect_receipt_taint_signals(
    receipt_payload: Any,
    safe_ocr_text: str | None,
    *,
    extra_taint_texts: Sequence[str] = (),
) -> list[str]:
    """Inspect raw OCR and receipt text fields before truncation; return safe rule codes only."""
    candidates = _iter_taint_candidates(receipt_payload, safe_ocr_text)
    _extend_taint_candidates(candidates, extra_taint_texts)
    signals: list[str] = []
    for text in candidates:
        _, verdict = inspect_untrusted_text(text)
        if not verdict.attack_detected:
            continue
        for layer in verdict.triggered_layers or ("layer0_pattern",):
            _append_unique(signals, layer)
    return signals


def _append_unique(target: list[str], item: str) -> None:
    if item not in target:
        target.append(item)


def _collect_verification_warnings(
    verification: Any,
    field_check: ReceiptFieldCheckResult,
    extra_warnings: Sequence[str] = (),
) -> tuple[bool, list[str]]:
    has_unsupported = bool(
        verification.grounding.checked and verification.grounding.unsupported_fields
    )
    non_empty_extra = [warning for warning in extra_warnings if warning]
    needs_review = (
        (not verification.schema_valid)
        or bool(verification.issues)
        or has_unsupported
        or bool(field_check.mismatch_fields)
        or bool(non_empty_extra)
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
    for warning in non_empty_extra:
        _append_unique(warnings, warning)
    return needs_review, warnings


_NULL_RECEIPT_FIELDS: tuple[str, ...] = (
    "total",
    "subtotal",
    "discount",
    "vat",
    "currency",
    "payment_method",
    "issued_date",
    "issued_time",
    "seller_name",
    "seller_tax_code",
)


def _build_schema_invalid_result(
    receipt_id: str,
    serialized_issues: list[dict[str, Any]],
    taint_signals: list[str],
    warnings: list[str],
) -> ToolResult:
    data: dict[str, Any] = {
        "receipt_id": receipt_id,
        "verification_status": "review",
        "schema_valid": False,
        "issues": serialized_issues,
        "mismatch_fields": [],
        **dict.fromkeys(_NULL_RECEIPT_FIELDS),
        "item_names": [],
        "untrusted_taint_detected": bool(taint_signals),
        "untrusted_taint_signals": taint_signals,
    }
    return ToolResult(status="review", evidence=[], data=data, warnings=warnings)


def _sanitize_item_names(raw_items: Any) -> list[str]:
    item_names: list[str] = []
    for item in raw_items[:MAX_ITEM_NAMES]:
        if isinstance(item, dict):
            cleaned = sanitize_receipt_display_field(item.get("name"), max_len=MAX_TEXT_FIELD_LEN)
            if cleaned is not None:
                item_names.append(cleaned)
    return item_names


def _to_decimal(val: Any) -> Decimal | None:
    return Decimal(val) if val is not None else None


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
        ("total", _to_decimal(fields["total"]), currency),
        ("subtotal", _to_decimal(fields["subtotal"]), currency),
        ("discount", _to_decimal(fields["discount"]), currency),
        ("vat", _to_decimal(fields["vat"]), currency),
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


def _status_result(
    receipt_id: str,
    status: Literal["error", "insufficient"],
    warning: str,
) -> ToolResult:
    return ToolResult(
        status=status,
        evidence=[],
        data={"receipt_id": receipt_id},
        warnings=[warning],
    )


def _serialize_receipt_issues(
    issues: Sequence[Any], *, redact_messages: bool
) -> list[dict[str, Any]]:
    return [
        {
            "code": issue.code,
            "severity": issue.severity,
            "message": f"vireceipt:{issue.code}" if redact_messages else issue.message,
        }
        for issue in issues
    ]


def _attach_ocr_artifacts(
    data: dict[str, Any],
    *,
    evidence: Sequence[EvidenceItem],
    field_regions: Mapping[str, ReceiptFieldRegion] | None,
    image_meta: ReceiptImageMeta | None,
) -> None:
    if field_regions is None and image_meta is None:
        return
    valid_eids = {ev.evidence_id for ev in evidence if ev.value is not None}
    data["field_regions"] = {
        eid: reg.model_dump(mode="json")
        for eid, reg in sorted((field_regions or {}).items())
        if isinstance(reg, ReceiptFieldRegion) and eid in valid_eids and reg.evidence_id == eid
    }
    if image_meta is not None:
        data["image_meta"] = image_meta.model_dump(mode="json")


def verify_and_build_receipt_result(
    receipt_id: str,
    receipt_payload: Any,
    *,
    ocr_text: str | None = None,
    run_id: str,
    source_version: str = RECEIPT_SOURCE_VERSION,
    tool: str = "receipt_get",
    verify_fn: Callable[..., Any] = verify_receipt,
    field_regions: Mapping[str, ReceiptFieldRegion] | None = None,
    image_meta: ReceiptImageMeta | None = None,
    extra_warnings: Sequence[str] = (),
    extra_taint_texts: Sequence[str] = (),
    redact_issue_messages: bool = False,
) -> ToolResult:
    """Run receipt verification and build a sanitized ToolResult with EV_REC_* items."""
    safe_ocr_text = ocr_text if isinstance(ocr_text, str) else None
    taint_signals = collect_receipt_taint_signals(
        receipt_payload, safe_ocr_text, extra_taint_texts=extra_taint_texts
    )
    verification = verify_fn(receipt_payload, ocr_text=safe_ocr_text)
    field_check = (
        check_receipt_ocr_fields(receipt_payload, safe_ocr_text)
        if verification.schema_valid
        else ReceiptFieldCheckResult()
    )
    needs_review, warnings = _collect_verification_warnings(
        verification, field_check, extra_warnings
    )
    status: Literal["ok", "review"] = "review" if needs_review else "ok"
    issues = _serialize_receipt_issues(verification.issues, redact_messages=redact_issue_messages)

    if not verification.schema_valid:
        invalid = _build_schema_invalid_result(receipt_id, issues, taint_signals, warnings)
        _attach_ocr_artifacts(
            invalid.data, evidence=(), field_regions=field_regions, image_meta=image_meta
        )
        return invalid

    issued_at = receipt_payload["issued_at"]
    seller = receipt_payload["seller"]
    fields: dict[str, Any] = {
        "total": receipt_payload["total"],
        "subtotal": receipt_payload["subtotal"],
        "discount": receipt_payload["discount"],
        "vat": receipt_payload["vat"],
        "currency": receipt_payload["currency"],
        "payment_method": receipt_payload["payment_method"],
        "issued_date": issued_at["date"],
        "issued_time": issued_at["time"],
        "seller_name": sanitize_receipt_display_field(seller["name"], max_len=MAX_TEXT_FIELD_LEN),
        "seller_tax_code": sanitize_receipt_display_field(
            seller.get("tax_code"), max_len=MAX_TEXT_FIELD_LEN
        ),
    }
    evidence = _build_receipt_evidence(
        receipt_id,
        fields,
        run_id=run_id,
        source_version=source_version,
        tool=tool,
    )
    data: dict[str, Any] = {
        "receipt_id": receipt_id,
        "verification_status": status,
        "schema_valid": True,
        "issues": issues,
        "mismatch_fields": list(field_check.mismatch_fields),
        **fields,
        "item_names": _sanitize_item_names(receipt_payload["items"]),
        "untrusted_taint_detected": bool(taint_signals),
        "untrusted_taint_signals": taint_signals,
    }
    _attach_ocr_artifacts(
        data, evidence=evidence, field_regions=field_regions, image_meta=image_meta
    )
    return ToolResult(status=status, evidence=evidence, data=data, warnings=warnings)


def load_and_verify_receipt_fixture(
    receipt_id: str,
    *,
    fixtures_root: Path,
    allowed_ids: frozenset[str] | None,
    run_id: str,
    verify_fn: Callable[..., Any] = verify_receipt,
) -> ToolResult:
    """Load one synthetic receipt JSON fixture under ``fixtures_root`` and verify it."""
    if allowed_ids is not None and receipt_id not in allowed_ids:
        return _status_result(receipt_id, "error", "RECEIPT_NOT_ATTACHED_TO_REQUEST")

    fixture_path = (fixtures_root / f"{receipt_id}.json").resolve()
    if fixture_path.parent != fixtures_root or not fixture_path.is_file():
        return _status_result(receipt_id, "insufficient", "RECEIPT_NOT_FOUND")

    try:
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _status_result(receipt_id, "error", "RECEIPT_FIXTURE_READ_ERROR")

    receipt_payload = payload.get("receipt") if isinstance(payload, dict) else payload
    raw_ocr = payload.get("ocr_text") if isinstance(payload, dict) else None
    return verify_and_build_receipt_result(
        receipt_id,
        receipt_payload,
        ocr_text=raw_ocr if isinstance(raw_ocr, str) else None,
        run_id=run_id,
        verify_fn=verify_fn,
    )


def _resolve_live_image_path(
    image_path: str, images_root: Path | None
) -> tuple[Path | None, Literal["error", "insufficient"]]:
    try:
        root = images_root.resolve() if images_root is not None else None
        raw = Path(image_path) if isinstance(image_path, str) and image_path.strip() else None
        if root is None or raw is None or not root.is_dir() or ".." in raw.parts:
            return None, "error"
        cand = raw if raw.is_absolute() else (root / raw)
        if cand.is_symlink() or (res := cand.resolve()).parent != root:
            return None, "error"
        return (res, "error") if res.is_file() else (None, "insufficient")
    except (OSError, ValueError, RuntimeError):
        return None, "error"


def _preflight_live_image(
    receipt_id: str, image_path: str, *, allowed_ids: frozenset[str] | None,
    live_api_url: str | None, images_root: Path | None = None,
) -> tuple[Path, str, str] | ToolResult:  # fmt: skip
    if allowed_ids is not None and receipt_id not in allowed_ids:
        return _status_result(receipt_id, "error", "RECEIPT_NOT_ATTACHED_TO_REQUEST")
    if not live_api_url or not live_api_url.strip():
        return _status_result(receipt_id, "error", "LIVE_API_URL_NOT_CONFIGURED")
    candidate, fail = _resolve_live_image_path(image_path, images_root)
    if candidate is None:
        return _status_result(receipt_id, fail, "IMAGE_NOT_FOUND")
    if (content_type := IMAGE_CONTENT_TYPES.get(candidate.suffix.lower())) is None:
        return _status_result(receipt_id, "error", "UNSUPPORTED_IMAGE_TYPE")
    return candidate, content_type, f"{live_api_url.rstrip('/')}/v1/extract"


async def extract_and_verify_live_receipt_image(
    receipt_id: str,
    image_path: str,
    *,
    allowed_ids: frozenset[str] | None,
    live_api_url: str | None,
    run_id: str,
    images_root: Path | None = None,
    verify_fn: Callable[..., Any] = verify_receipt,
) -> ToolResult:
    """Opt-in live extraction via internal ViReceipt HTTP service (no image retention)."""
    preflight = _preflight_live_image(
        receipt_id,
        image_path,
        allowed_ids=allowed_ids,
        live_api_url=live_api_url,
        images_root=images_root,
    )
    if isinstance(preflight, ToolResult):
        return preflight
    candidate, content_type, endpoint = preflight

    try:
        image_bytes = candidate.read_bytes()
        async with httpx.AsyncClient(timeout=LIVE_HTTP_TIMEOUT_S) as client:
            response = await client.post(
                endpoint,
                params={"receipt_id": receipt_id},
                headers={"Content-Type": content_type},
                content=image_bytes,
            )
            response.raise_for_status()
            body = response.json()
    except (OSError, httpx.HTTPError, ValueError):
        return _status_result(receipt_id, "error", "LIVE_EXTRACT_FAILED")

    if not isinstance(body, dict) or body.get("error"):
        return _status_result(receipt_id, "error", "LIVE_EXTRACT_FAILED")

    raw_ocr = body.get("ocr_text")
    return verify_and_build_receipt_result(
        receipt_id,
        body.get("receipt"),
        ocr_text=raw_ocr if isinstance(raw_ocr, str) else None,
        run_id=run_id,
        tool="receipt_extract_image",
        verify_fn=verify_fn,
    )
