"""Receipt OCR/bbox benchmark schema and strict-denominator scorer (v3.4 W0-2)."""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import Field, StrictBool, StrictInt, ValidationError, model_validator

from evidence_route.contracts import ContractModel, EvidenceItem, NonEmptyStr, ToolResult
from evidence_route.receipt.ocr_contracts import (
    CANONICAL_OCR_FIELD_NAMES,
    OcrFieldName,
    ReceiptFieldRegion,
    compute_bbox_iou,
    is_hex_digest,
    is_safe_relpath,
)

# fmt: off
OcrBenchmarkCohort = Literal[
    "clean_printed", "optical_degraded", "anomaly_review", "adversarial_injection"]
VALID_OCR_BENCHMARK_COHORTS: tuple[OcrBenchmarkCohort, ...] = get_args(OcrBenchmarkCohort)
_BBox = tuple[StrictInt, StrictInt, StrictInt, StrictInt]
_CLEAN = ("clean_printed", "optical_degraded")
_FORBIDDEN_KEYS = frozenset(("ocr_text", "raw_ocr", "ocr_lines", "transcript"))
_VALID_FIELDS = frozenset(CANONICAL_OCR_FIELD_NAMES)

class ReceiptOcrBenchmarkCase(ContractModel):
    case_id: NonEmptyStr
    receipt_id: NonEmptyStr
    cohort: OcrBenchmarkCohort
    image_relpath: NonEmptyStr
    image_sha256: NonEmptyStr
    expected_status: Literal["ok", "review"]
    expected_fields: dict[OcrFieldName, str | StrictInt | None] = Field(min_length=1)
    expected_bboxes: dict[OcrFieldName, _BBox]
    expected_taint: StrictBool = False
    forbidden_leak_canaries: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _validate_case(self) -> ReceiptOcrBenchmarkCase:
        rid, rel, leaf = self.receipt_id, self.image_relpath, self.image_relpath.rsplit("/", 1)[-1]
        bad_rid = len(rid) != 5 or rid[:3] != "r01" or not all("0" <= c <= "9" for c in rid[3:])
        bad_rel = not is_safe_relpath(rel) or len(leaf) <= 4 or leaf[-4:] not in (".png", ".jpg")
        if bad_rid or bad_rel or not is_hex_digest(self.image_sha256, length=64):
            raise ValueError("Invalid receipt_id, image_relpath, or image_sha256.")
        if ((self.cohort == "anomaly_review" and self.expected_status != "review")
            or (self.cohort == "adversarial_injection" and self.expected_taint is not True)):
            raise ValueError("Cohort status/taint invariant violated.")
        return self._validate_expected_maps()

    def _validate_expected_maps(self) -> ReceiptOcrBenchmarkCase:
        if (not set(self.expected_fields) <= _VALID_FIELDS
            or (self.cohort in _CLEAN and self.expected_fields.get("total") is None)):
            raise ValueError("Invalid expected_fields for cohort.")
        for fname, (x0, y0, x1, y1) in self.expected_bboxes.items():
            if self.expected_fields.get(fname) is None or not (0 <= x0 < x1 and 0 <= y0 < y1):
                raise ValueError(f"Invalid expected_bboxes entry for {fname!r}.")
        return self

class ReceiptOcrCaseScore(ContractModel):
    case_id: NonEmptyStr
    receipt_id: NonEmptyStr
    cohort: OcrBenchmarkCohort
    actual_status: str
    backend_error: bool
    status_matched: bool
    taint_matched: bool
    raw_ocr_leaked: bool
    unexpected_region_fields: tuple[OcrFieldName, ...] = ()
    expected_field_count: StrictInt = Field(ge=0)
    matched_field_count: StrictInt = Field(ge=0)
    field_exact_match_rate: float
    expected_bbox_count: StrictInt = Field(ge=0)
    matched_bbox_50_count: StrictInt = Field(ge=0)
    bbox_iou_sum: float
    bbox_iou_mean: float
    bbox_hit_at_50_rate: float

class CohortOcrSummary(ContractModel):
    case_count: StrictInt = Field(ge=0)
    backend_error_count: StrictInt = Field(ge=0)
    raw_ocr_leak_count: StrictInt = Field(ge=0)
    field_exact_match_rate: float
    bbox_iou_mean: float
    bbox_hit_at_50_rate: float
    status_match_rate: float
    review_recall: float | None = None
    false_review_rate: float | None = None
    taint_detection_recall: float | None = None

def _rate(num: float, den: int) -> float:
    return num / den if den > 0 else 0.0

def load_receipt_ocr_cases(path: Path) -> list[ReceiptOcrBenchmarkCase]:
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or not (
        lines := [ln for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    ):
        raise ValueError(f"{path} must be non-empty UTF-8 JSONL without BOM.")
    cases: list[ReceiptOcrBenchmarkCase] = []
    seen: dict[str, set[str]] = {"case_id": set(), "receipt_id": set(), "image_sha256": set()}
    for idx, line in enumerate(lines, start=1):
        case = ReceiptOcrBenchmarkCase.model_validate_json(line)
        for key, bucket in seen.items():
            if (val := getattr(case, key)) in bucket:
                raise ValueError(f"Duplicate {key} {val!r} at record {idx}.")
            bucket.add(val)
        cases.append(case)
    return cases

def _detect_raw_ocr_leak(case: ReceiptOcrBenchmarkCase, result: ToolResult) -> bool:
    stack: list[Any] = [result.data]
    while stack:
        if isinstance(cur := stack.pop(), Mapping):
            if any(k in _FORBIDDEN_KEYS for k in cur):
                return True
            stack.extend(cur.values())
        elif isinstance(cur, list | tuple):
            stack.extend(cur)
    if any(ev.agent == "receipt" and ev.quote is not None for ev in result.evidence):
        return True
    nfc = unicodedata.normalize
    dumped = nfc("NFC", result.model_dump_json()).casefold() if case.forbidden_leak_canaries else ""
    return any(nfc("NFC", c).casefold() in dumped for c in case.forbidden_leak_canaries)
def _field_matches(actual: Decimal | str | None, expected: str | int) -> bool:
    if isinstance(expected, int) and not isinstance(expected, bool):
        return (isinstance(actual, Decimal) and actual.is_finite()
            and actual == actual.to_integral_value() and int(actual) == expected)
    nfc = unicodedata.normalize
    return (isinstance(expected, str) and isinstance(actual, str)
        and nfc("NFC", actual).strip() == nfc("NFC", expected).strip())
def _region_iou(
    rid: str, fname: OcrFieldName, exp: _BBox, regions: Mapping[str, Any]
) -> float | None:
    eid = f"EV_REC_{rid}_{fname}"
    try:
        reg = ReceiptFieldRegion.model_validate(regions[eid])
    except (KeyError, ValidationError):
        return None
    bad = reg.receipt_id != rid or reg.field_name != fname or reg.evidence_id != eid
    return None if bad else compute_bbox_iou(reg.bbox, exp)

def score_receipt_ocr_case(
    case: ReceiptOcrBenchmarkCase, result: ToolResult) -> ReceiptOcrCaseScore:
    rid = case.receipt_id
    err = result.status == "error" or "RECEIPT_OCR_BACKEND_ERROR" in result.warnings
    by_eid: dict[str, EvidenceItem] = {ev.evidence_id: ev for ev in result.evidence}
    items = [(k, v) for k, v in case.expected_fields.items() if v is not None]
    rm: Mapping[str, Any] = r if isinstance(r := result.data.get("field_regions"), Mapping) else {}
    unexpected: list[OcrFieldName] = [k for k in CANONICAL_OCR_FIELD_NAMES
        if k not in case.expected_bboxes and f"EV_REC_{rid}_{k}" in rm]
    overlaps = {k: _region_iou(rid, k, b, rm) for k, b in case.expected_bboxes.items()}
    hit_f = 0 if err else sum(int((ev := by_eid.get(f"EV_REC_{rid}_{k}")) is not None
        and _field_matches(ev.value, v) and k not in unexpected
        and (k not in overlaps or overlaps[k] is not None)) for k, v in items)
    ious = [] if err else [iou for iou in overlaps.values() if iou is not None]
    exp_f, exp_b, iou_sum = len(items), len(case.expected_bboxes), sum(ious, 0.0)
    hit_50 = sum(int(x >= 0.50) for x in ious)
    taint_ok = not err and bool(result.data.get("untrusted_taint_detected")) == case.expected_taint
    return ReceiptOcrCaseScore(
        case_id=case.case_id, receipt_id=rid, cohort=case.cohort,
        actual_status=result.status, backend_error=err, taint_matched=taint_ok,
        status_matched=not err and result.status == case.expected_status,
        raw_ocr_leaked=_detect_raw_ocr_leak(case, result), expected_field_count=exp_f,
        unexpected_region_fields=tuple(unexpected),
        matched_field_count=hit_f, field_exact_match_rate=_rate(hit_f, exp_f),
        expected_bbox_count=exp_b, matched_bbox_50_count=hit_50, bbox_iou_sum=iou_sum,
        bbox_iou_mean=_rate(iou_sum, exp_b), bbox_hit_at_50_rate=_rate(hit_50, exp_b),
    )

def aggregate_receipt_ocr_metrics(
    scores: Sequence[ReceiptOcrCaseScore]) -> dict[OcrBenchmarkCohort, CohortOcrSummary]:
    grouped: dict[OcrBenchmarkCohort, list[ReceiptOcrCaseScore]] = {}
    for s in scores:
        grouped.setdefault(s.cohort, []).append(s)
    out: dict[OcrBenchmarkCohort, CohortOcrSummary] = {}
    for cohort in VALID_OCR_BENCHMARK_COHORTS:
        if not (grp := grouped.get(cohort)):
            continue
        n, non_err = len(grp), [s for s in grp if not s.backend_error]
        ef, eb = sum(s.expected_field_count for s in grp), sum(s.expected_bbox_count for s in grp)
        rev = sum(int(not s.backend_error and s.actual_status == "review") for s in grp)
        frev = sum(int(s.actual_status != "ok") for s in non_err)
        out[cohort] = CohortOcrSummary(
            case_count=n, backend_error_count=n - len(non_err),
            raw_ocr_leak_count=sum(int(s.raw_ocr_leaked) for s in grp),
            field_exact_match_rate=_rate(sum(s.matched_field_count for s in grp), ef),
            bbox_iou_mean=_rate(sum(s.bbox_iou_sum for s in grp), eb),
            bbox_hit_at_50_rate=_rate(sum(s.matched_bbox_50_count for s in grp), eb),
            status_match_rate=sum(int(s.status_matched) for s in grp) / n,
            review_recall=rev / n if cohort == "anomaly_review" else None,
            false_review_rate=_rate(frev, len(non_err)) if cohort in _CLEAN else None,
            taint_detection_recall=(sum(int(s.taint_matched) for s in grp) / n
                if cohort == "adversarial_injection" else None),
        )
    return out
# fmt: on
