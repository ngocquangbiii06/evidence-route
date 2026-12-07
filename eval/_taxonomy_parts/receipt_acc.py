"""Receipt per-field and mismatch-detection accuracy sub-metric for ``eval.taxonomy``."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

from vireceipt.verify import verify_receipt

from eval._taxonomy_parts.models import (
    ReceiptFieldAccuracy,
    TaxonomyCaseRecord,
    _dedupe_preserve_order,
    _is_review_status,
    _normalize_date_str,
    _normalize_text,
    _to_decimal_safe,
    assert_allowed_taxonomy_case,
)
from eval.datasets.schema import EvalCase
from evidence_route.contracts import EvidenceItem, TraceStep

_RECEIPT_EVIDENCE_ID_RE = re.compile(r"^EV_REC_(r\d{4})_([a-z0-9_]+)\Z", re.IGNORECASE)
_RECEIPT_FIELD_ALIASES: dict[str, str] = {
    "total": "total",
    "subtotal": "subtotal",
    "discount": "discount",
    "vat": "vat",
    "currency": "currency",
    "date": "date",
    "issued_date": "date",
    "issued_at.date": "date",
    "payment_method": "payment_method",
    "seller_name": "seller_name",
    "seller.name": "seller_name",
    "tax_code": "tax_code",
    "seller_tax_code": "tax_code",
    "seller.tax_code": "tax_code",
    "mst": "tax_code",
}
_CORE_RECEIPT_FIELDS: tuple[str, ...] = (
    "total",
    "currency",
    "date",
    "payment_method",
    "seller_name",
)
_ALL_RECEIPT_FIELDS: tuple[str, ...] = (
    "total",
    "subtotal",
    "discount",
    "vat",
    "currency",
    "date",
    "payment_method",
    "seller_name",
    "tax_code",
)
_NUMERIC_RECEIPT_FIELDS: frozenset[str] = frozenset({"total", "subtotal", "discount", "vat"})


def _normalize_receipt_field_key(raw: str) -> str:
    low = _normalize_text(raw)
    return _RECEIPT_FIELD_ALIASES.get(low, low)


def _parse_receipt_ev_id(ev: EvidenceItem) -> tuple[str, str] | None:
    match = _RECEIPT_EVIDENCE_ID_RE.fullmatch(ev.evidence_id)
    if match is not None:
        return match.group(1).lower(), _normalize_receipt_field_key(match.group(2))
    if ev.source_ref.startswith("receipt:"):
        rest = ev.source_ref[len("receipt:") :]
        rid, sep, field_part = rest.partition("#")
        if sep and rid.strip() and field_part.strip():
            return rid.strip().lower(), _normalize_receipt_field_key(field_part)
    return None


def _decimal_to_plain_str(val: Decimal) -> str:
    if val == val.to_integral_value():
        return str(val.to_integral_value())
    return format(val.normalize(), "f")


def _receipt_field_value_matches(
    field_name: str,
    expected: Any,
    actual: Decimal | str | None,
) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False

    if field_name in _NUMERIC_RECEIPT_FIELDS:
        exp_dec = _to_decimal_safe(expected)
        act_dec = _to_decimal_safe(actual)
        return exp_dec is not None and act_dec is not None and exp_dec == act_dec

    if field_name == "date":
        exp_date = _normalize_date_str(str(expected))
        act_date = _normalize_date_str(str(actual))
        return exp_date is not None and act_date is not None and exp_date == act_date

    act_str = _decimal_to_plain_str(actual) if isinstance(actual, Decimal) else str(actual)
    if field_name == "tax_code":
        return re.sub(r"\s+", "", str(expected)) == re.sub(r"\s+", "", act_str)

    return _normalize_text(str(expected)) == _normalize_text(act_str)


def _compute_fallback_vireceipt_issues(
    fixture_payload: Mapping[str, Any],
    receipt: Mapping[str, Any],
) -> list[str]:
    ocr_text = fixture_payload.get("ocr_text")
    verification = verify_receipt(
        dict(receipt),
        ocr_text=ocr_text if isinstance(ocr_text, str) else None,
    )
    raw_allow = fixture_payload.get("allow_ungrounded_fields", [])
    allow_ungrounded = (
        {str(f).strip() for f in raw_allow if str(f).strip()}
        if isinstance(raw_allow, list)
        else set()
    )
    vireceipt_codes: list[str] = []
    for issue in verification.issues:
        code = _normalize_text(issue.code)
        if code == "not_grounded" and allow_ungrounded:
            unsupported = set(verification.grounding.unsupported_fields)
            if unsupported.issubset(allow_ungrounded):
                continue
        vireceipt_codes.append(code)
    return _dedupe_preserve_order(vireceipt_codes)


def _extract_fixture_ground_truth(
    fixture_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], list[str], bool]:
    """Extract (field_values, field_mismatches, vireceipt_issues, expected_review) from fixture."""
    receipt = fixture_payload.get("receipt")
    if not isinstance(receipt, Mapping):
        return {}, [], [], False

    seller = receipt.get("seller") if isinstance(receipt.get("seller"), Mapping) else {}
    issued_at = receipt.get("issued_at") if isinstance(receipt.get("issued_at"), Mapping) else {}

    field_values: dict[str, Any] = {
        "total": receipt.get("total"),
        "subtotal": receipt.get("subtotal"),
        "discount": receipt.get("discount"),
        "vat": receipt.get("vat"),
        "currency": receipt.get("currency"),
        "date": issued_at.get("date") if isinstance(issued_at, Mapping) else None,
        "payment_method": receipt.get("payment_method"),
        "seller_name": seller.get("name") if isinstance(seller, Mapping) else None,
        "tax_code": seller.get("tax_code") if isinstance(seller, Mapping) else None,
    }

    raw_mismatches = fixture_payload.get("expected_field_mismatches", [])
    expected_mismatches = (
        [_normalize_receipt_field_key(str(f)) for f in raw_mismatches if str(f).strip()]
        if isinstance(raw_mismatches, list)
        else []
    )

    raw_issues = fixture_payload.get("expected_vireceipt_issues", [])
    expected_issues = (
        [_normalize_text(str(code)) for code in raw_issues if str(code).strip()]
        if isinstance(raw_issues, list)
        else []
    )

    if not expected_issues and not expected_mismatches:
        expected_issues = _compute_fallback_vireceipt_issues(fixture_payload, receipt)

    expected_review = bool(expected_mismatches or expected_issues)
    return (
        field_values,
        _dedupe_preserve_order(expected_mismatches),
        expected_issues,
        expected_review,
    )


def _warning_mentions_key(key: str, signals: Sequence[str]) -> bool:
    norm_key = _normalize_receipt_field_key(key)
    key_variants = {norm_key}
    for alias, target in _RECEIPT_FIELD_ALIASES.items():
        if target == norm_key:
            key_variants.add(alias)

    for raw in signals:
        low = _normalize_text(raw)
        if not low:
            continue
        tokens = set(re.split(r"[^a-z0-9_.]+", low))
        if any(var == low or var in tokens for var in key_variants):
            return True
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(var)}(?![a-z0-9])", low) for var in key_variants
        ):
            return True
    return False


def _unpack_receipt_tuple(
    item: tuple[Any, ...],
) -> tuple[EvalCase, Sequence[EvidenceItem], Sequence[TraceStep], Sequence[str]]:
    if len(item) == 2:
        case, evidence = item
        return cast(EvalCase, case), cast(Sequence[EvidenceItem], evidence), (), ()
    if len(item) == 3:
        case, evidence, third = item
        trace: Sequence[TraceStep] = ()
        warnings: Sequence[str] = ()
        if isinstance(third, Sequence) and not isinstance(third, str):
            if third and isinstance(third[0], TraceStep):
                trace = cast(Sequence[TraceStep], third)
            else:
                warnings = [str(w) for w in third]
        return cast(EvalCase, case), cast(Sequence[EvidenceItem], evidence), trace, warnings
    if len(item) in {4, 5}:
        case, _response, trace_raw, evidence = item[:4]
        return (
            cast(EvalCase, case),
            cast(Sequence[EvidenceItem], evidence),
            cast(Sequence[TraceStep], trace_raw),
            (),
        )
    if len(item) == 6:
        case, _response, trace_raw, evidence, _grade, warnings_raw = item
        return (
            cast(EvalCase, case),
            cast(Sequence[EvidenceItem], evidence),
            cast(Sequence[TraceStep], trace_raw),
            cast(Sequence[str], warnings_raw),
        )
    raise TypeError(
        f"Unsupported record shape for compute_receipt_field_accuracy: {type(item).__name__}."
    )


def _unpack_receipt_eval_item(
    item: TaxonomyCaseRecord | tuple[Any, ...],
) -> tuple[EvalCase, Sequence[EvidenceItem], Sequence[TraceStep], Sequence[str]]:
    if isinstance(item, TaxonomyCaseRecord):
        return item.case, item.evidence, item.trace, item.tool_warnings
    if isinstance(item, tuple):
        return _unpack_receipt_tuple(item)
    raise TypeError(
        f"Unsupported record shape for compute_receipt_field_accuracy: {type(item).__name__}."
    )


def _index_receipt_evidence(
    evidence_store: Sequence[EvidenceItem],
) -> dict[str, dict[str, EvidenceItem]]:
    ev_by_receipt: dict[str, dict[str, EvidenceItem]] = defaultdict(dict)
    for ev in evidence_store:
        if not (ev.evidence_id.startswith("EV_REC_") or ev.agent == "receipt"):
            continue
        parsed = _parse_receipt_ev_id(ev)
        if parsed is not None:
            rid, field_key = parsed
            ev_by_receipt[rid][field_key] = ev
    return ev_by_receipt


def _load_fixture_cached(
    resolved_dir: Path,
    receipt_id: str,
    fixture_cache: dict[str, dict[str, Any] | None],
) -> dict[str, Any] | None:
    rid_key = receipt_id.lower()
    if rid_key not in fixture_cache:
        fixture_path = resolved_dir / f"{receipt_id}.json"
        fixture_cache[rid_key] = (
            json.loads(fixture_path.read_text(encoding="utf-8")) if fixture_path.is_file() else None
        )
    return fixture_cache[rid_key]


def _score_receipt_fixture(
    payload: Mapping[str, Any],
    extracted_fields: Mapping[str, EvidenceItem],
    *,
    has_review_signal_source: bool,
    observed_review: bool,
    all_warning_signals: Sequence[str],
    totals: dict[str, int],
    matched: dict[str, int],
) -> None:
    field_values, expected_mismatches, expected_issues, expected_review = (
        _extract_fixture_ground_truth(payload)
    )
    for field_name in _ALL_RECEIPT_FIELDS:
        gt_val = field_values.get(field_name)
        ev_item = extracted_fields.get(field_name)
        if gt_val is None and field_name not in _CORE_RECEIPT_FIELDS and ev_item is None:
            continue
        totals[field_name] += 1
        if ev_item is not None and _receipt_field_value_matches(field_name, gt_val, ev_item.value):
            matched[field_name] += 1

    if has_review_signal_source:
        totals["review_status"] += 1
        if observed_review == expected_review:
            matched["review_status"] += 1

    for mkey in _dedupe_preserve_order([*expected_mismatches, *expected_issues]):
        metric_key = f"mismatch:{mkey}"
        totals[metric_key] += 1
        if _warning_mentions_key(mkey, all_warning_signals):
            matched[metric_key] += 1


def _accumulate_receipt_case(
    item: TaxonomyCaseRecord | tuple[Any, ...],
    resolved_dir: Path,
    fixture_cache: dict[str, dict[str, Any] | None],
    totals: dict[str, int],
    matched: dict[str, int],
) -> None:
    case, evidence_store, trace, tool_warnings = _unpack_receipt_eval_item(item)
    assert_allowed_taxonomy_case(case)
    if not case.attached_receipt_ids:
        return

    ev_by_receipt = _index_receipt_evidence(evidence_store)
    receipt_steps = [
        s
        for s in trace
        if s.agent == "receipt" or s.tool in {"receipt_get", "receipt_extract_image"}
    ]
    all_warning_signals = [*tool_warnings, *(s.status for s in receipt_steps)]
    observed_review = any(_is_review_status(s.status) for s in receipt_steps) or bool(tool_warnings)
    has_review_signal_source = bool(receipt_steps) or bool(tool_warnings)

    for receipt_id in case.attached_receipt_ids:
        payload = _load_fixture_cached(resolved_dir, receipt_id, fixture_cache)
        if payload is None:
            continue
        _score_receipt_fixture(
            payload,
            ev_by_receipt.get(receipt_id.lower(), {}),
            has_review_signal_source=has_review_signal_source,
            observed_review=observed_review,
            all_warning_signals=all_warning_signals,
            totals=totals,
            matched=matched,
        )


def compute_receipt_field_accuracy(
    cases_and_results: Sequence[TaxonomyCaseRecord | tuple[Any, ...]],
    receipts_dir: Path,
) -> dict[str, ReceiptFieldAccuracy]:
    """Compare receipt fixture ground truth against ``EV_REC_*`` items and tool warnings."""
    resolved_dir = Path(receipts_dir)
    totals: dict[str, int] = defaultdict(int)
    matched: dict[str, int] = defaultdict(int)
    fixture_cache: dict[str, dict[str, Any] | None] = {}

    for item in cases_and_results:
        _accumulate_receipt_case(item, resolved_dir, fixture_cache, totals, matched)

    ordered_keys = [k for k in _ALL_RECEIPT_FIELDS if k in totals]
    if "review_status" in totals:
        ordered_keys.append("review_status")
    ordered_keys.extend(sorted(k for k in totals if k not in set(ordered_keys)))

    return {
        key: ReceiptFieldAccuracy(
            field_name=key,
            total=totals[key],
            matched=matched[key],
            accuracy=(matched[key] / totals[key]) if totals[key] > 0 else 0.0,
        )
        for key in ordered_keys
    }
