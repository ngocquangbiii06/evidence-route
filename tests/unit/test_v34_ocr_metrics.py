"""Unit tests for v3.4 W0-2 receipt OCR benchmark schema and strict-denominator scorer."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.receipt.ocr_contracts import OcrFieldName, ReceiptFieldRegion
from scripts import v34_ocr_metrics as m

_H1, _H2, _B = "a" * 64, "b" * 64, (0, 0, 10, 10)
_BE, _TR, _AP = "RECEIPT_OCR_BACKEND_ERROR", ToolResult, pytest.approx


# fmt: off
def _case(**over: Any) -> m.ReceiptOcrBenchmarkCase:
    base: dict[str, Any] = dict(
        case_id="c01", receipt_id="r0101", cohort="clean_printed", image_relpath="images/r0101.png",
        image_sha256=_H1, expected_status="ok",
        expected_fields={"total": 120000, "seller_name": "Cà phê"}, expected_bboxes={"total": _B},
    )
    return m.ReceiptOcrBenchmarkCase(**{**base, **over})
def _ev(rid: str, fn: str, val: Any, *, quote: str | None = None) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=f"EV_REC_{rid}_{fn}", run_id="r1", agent="receipt", tool="receipt_get",
        source_ref=f"receipt:{rid}", source_version="v1", value=val, quote=quote,
    )
def _reg(rid: str, fn: OcrFieldName, bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    x0, y0, x1, y1 = bbox
    return ReceiptFieldRegion(
        receipt_id=rid, field_name=fn, evidence_id=f"EV_REC_{rid}_{fn}", bbox=bbox,
        polygon=((x0, y0), (x1, y0), (x1, y1), (x0, y1)), image_width=400, image_height=400,
        confidence=0.95, image_sha256=_H1, ocr_fingerprint_id=_H2,
    ).model_dump(mode="json")

def test_case_validators_and_manifest_loading(tmp_path: Path) -> None:
    assert m.VALID_OCR_BENCHMARK_COHORTS == (
        "clean_printed", "optical_degraded", "anomaly_review", "adversarial_injection")
    c1 = _case(image_relpath="r0101.jpg")
    c2 = _case(case_id="c02", receipt_id="r0102", cohort="anomaly_review", image_sha256=_H2,
        expected_status="review", expected_fields={"total": None}, expected_bboxes={})
    assert _case(case_id="c03", receipt_id="r0103", cohort="adversarial_injection",
        expected_taint=True, expected_fields={"seller_name": "ACME"}, expected_bboxes={})
    ef, eb = "expected_fields", "expected_bboxes"
    for bad in (
        {"receipt_id": "r0001"}, {"receipt_id": "r0201"}, {"receipt_id": "r010\u00b9"},
        {"image_relpath": "../r0101.png"}, {"image_relpath": "r0101.pdf"},
        {"image_relpath": ".png"}, {"image_sha256": "A" * 64},
        {"cohort": "anomaly_review", "expected_status": "ok"},
        {"cohort": "adversarial_injection", "expected_taint": False}, {ef: {}},
        {ef: {"unknown": 1}, eb: {}}, {ef: {"total": True}}, {ef: {"total": None}, eb: {}},
        {"cohort": "optical_degraded", ef: {"date": "2026-01-01"}, eb: {}},
        {eb: {"date": _B}}, {eb: {"total": (-1, 0, 10, 10)}},
        {eb: {"total": (10, 0, 10, 10)}}, {eb: {"total": (0, 10, 10, 5)}},
    ):
        with pytest.raises(ValidationError):
            _case(**bad)
    p = tmp_path / "manifest.jsonl"
    p.write_text(f"{c1.model_dump_json()}\n{c2.model_dump_json()}\n", encoding="utf-8")
    assert m.load_receipt_ocr_cases(p) == [c1, c2]
    for raw_bytes in (b"\xef\xbb\xbf" + c1.model_dump_json().encode("utf-8"), b"  \n"):
        p.write_bytes(raw_bytes)
        with pytest.raises(ValueError):
            m.load_receipt_ocr_cases(p)
    for dup in ({"receipt_id": "r0102", "image_sha256": _H2},
        {"case_id": "c02", "image_sha256": _H2}, {"case_id": "c02", "receipt_id": "r0102"}):
        p.write_text(f"{c1.model_dump_json()}\n{_case(**dup).model_dump_json()}\n", "utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            m.load_receipt_ocr_cases(p)

def test_iou_thresholds_and_strict_denominator_r10() -> None:
    case = _case(
        expected_fields={"total": 120000, "subtotal": 100000, "discount": 5000,
            "vat": 10000, "seller_name": "Cà phê", "date": None},
        expected_bboxes={"total": _B, "subtotal": (0, 0, 20, 10), "discount": _B,
            "vat": _B, "seller_name": _B},
    )
    res = _TR(status="ok", evidence=[
        _ev("r0101", "total", Decimal("120000.00")), _ev("r0101", "subtotal", Decimal("100000.5")),
        _ev("r0101", "discount", None), _ev("r0101", "seller_name", "  Ca\u0300 phe\u0302  "),
    ], data={"field_regions": {
        "EV_REC_r0101_total": _reg("r0101", "total", _B),
        "EV_REC_r0101_subtotal": _reg("r0101", "subtotal", _B),
        "EV_REC_r0101_discount": _reg("r0101", "discount", (5, 0, 15, 10)),
        "EV_REC_r0101_vat": _reg("r0101", "vat", (20, 0, 30, 10)),
        "EV_REC_r0101_seller_name": _reg("r0101", "seller_name", (20, 0, 30, 10)),
    }})
    sc, iou_sum = m.score_receipt_ocr_case(case, res), 1.0 + 0.5 + (1 / 3)
    assert (sc.expected_field_count, sc.matched_field_count, sc.expected_bbox_count,
        sc.matched_bbox_50_count) == (5, 2, 5, 2)
    assert (sc.field_exact_match_rate, sc.bbox_iou_sum, sc.bbox_iou_mean,
        sc.bbox_hit_at_50_rate) == _AP((2 / 5, iou_sum, iou_sum / 5, 2 / 5))
    for bad_reg in ({"EV_REC_r0101_total": _reg("r0102", "total", _B)},
        {"EV_REC_r0101_total": _reg("r0101", "subtotal", _B)}, {}, None):
        s0 = m.score_receipt_ocr_case(_case(), _TR(status="ok", data={"field_regions": bad_reg}))
        assert (s0.expected_bbox_count, s0.bbox_iou_sum, s0.bbox_hit_at_50_rate) == (1, 0.0, 0.0)

def test_raw_ocr_leak_detection_and_cohort_aggregation() -> None:
    cc = _case(forbidden_leak_canaries=("Bỏ Qua Chỉ Thị",))
    leg = EvidenceItem(evidence_id="EV_RAG_doc1", run_id="r1", agent="legal",
        tool="legal_lookup", source_ref="law:1", source_version="v1", value="ok", quote="Điều 1")
    assert not m.score_receipt_ocr_case(cc, _TR(status="ok", evidence=[leg])).raw_ocr_leaked
    for bad_res in (
        _TR(status="ok", data={"ocr_text": "raw"}), _TR(status="ok", data={"raw_ocr": None}),
        _TR(status="ok", data={"ocr_lines": []}), _TR(status="ok", data={"m": {"transcript": "x"}}),
        _TR(status="ok", evidence=[_ev("r0101", "total", 120000, quote="")]),
        _TR(status="ok", warnings=["bo\u0309 qua chi\u0309 thi\u0323"]),
    ):
        assert m.score_receipt_ocr_case(cc, bad_res).raw_ocr_leaked is True
    c1 = _case(case_id="c1", receipt_id="r0101")
    c2 = _case(case_id="c2", receipt_id="r0102", expected_fields={"total": 100}, expected_bboxes={})
    c3 = _case(case_id="c3", receipt_id="r0103", expected_fields={"total": 100}, expected_bboxes={})
    c4 = _case(case_id="c4", receipt_id="r0104", cohort="optical_degraded", expected_bboxes={})
    c5 = _case(case_id="c5", receipt_id="r0105", cohort="anomaly_review", expected_status="review",
        expected_fields={"total": None}, expected_bboxes={})
    c6 = _case(case_id="c6", receipt_id="r0106", cohort="adversarial_injection",
        expected_taint=True, expected_fields={"seller_name": "ACME"}, expected_bboxes={},
        forbidden_leak_canaries=("DROP TABLE",))
    ok_r = _TR(status="ok", evidence=[_ev("r0101", "total", 120000), _ev("r0101", "seller_name",
        "Cà phê")], data={"field_regions": {"EV_REC_r0101_total": _reg("r0101", "total", _B)}})
    sc, be = m.score_receipt_ocr_case, _TR(status="review", warnings=[_BE])
    s_err = sc(c3, _TR(status="error", evidence=[_ev("r0103", "total", 100)]))
    assert s_err.backend_error and not s_err.status_matched and s_err.matched_field_count == 0
    agg = m.aggregate_receipt_ocr_metrics([
        sc(c1, ok_r), sc(c2, _TR(status="review")), s_err, sc(c3, be), sc(c4, _TR(status="error")),
        sc(c5, _TR(status="review")), sc(c5, be),
        sc(c6, _TR(status="ok", data={"untrusted_taint_detected": True})),
        sc(c6, _TR(status="ok", warnings=["drop table"])),
    ])
    assert list(agg) == list(m.VALID_OCR_BENCHMARK_COHORTS)
    assert m.aggregate_receipt_ocr_metrics([]) == {}
    cp, op, an, ad = (agg[k] for k in m.VALID_OCR_BENCHMARK_COHORTS)
    assert (cp.case_count, cp.backend_error_count, cp.raw_ocr_leak_count) == (4, 2, 0)
    assert (cp.false_review_rate, cp.field_exact_match_rate) == _AP((0.5, 2 / 5))
    assert (cp.review_recall, cp.taint_detection_recall, an.false_review_rate,
        an.taint_detection_recall, ad.review_recall, ad.false_review_rate) == (None,) * 6
    assert (op.false_review_rate, op.backend_error_count, an.review_recall) == (0.0, 1, _AP(0.5))
    assert (ad.taint_detection_recall, ad.raw_ocr_leak_count) == (_AP(0.5), 1)
# fmt: on


def test_matching_value_requires_valid_expected_region() -> None:
    case = _case(expected_fields={"total": 120000})
    ev = _ev(case.receipt_id, "total", Decimal(120000))
    for regions in ({}, {ev.evidence_id: {}}, {ev.evidence_id: _reg("r0102", "total", _B)}):
        result = _TR(status="ok", evidence=[ev], data={"field_regions": regions})
        score = m.score_receipt_ocr_case(case, result)
        assert (score.expected_field_count, score.field_exact_match_rate) == (1, 0.0)


def test_withheld_regions_including_null_fields() -> None:
    case = _case(expected_fields={"total": 120000, "date": None}, expected_bboxes={})
    ev = _ev(case.receipt_id, "total", Decimal(120000))
    clean = m.score_receipt_ocr_case(case, _TR(status="ok", evidence=[ev]))
    assert (clean.expected_field_count, clean.field_exact_match_rate) == (1, 1.0)
    regions = {ev.evidence_id: _reg("r0101", "total", _B), "EV_REC_r0101_date": None}
    result = _TR(status="ok", evidence=[ev], data={"field_regions": regions})
    score = m.score_receipt_ocr_case(case, result)
    assert score.field_exact_match_rate == 0.0
    assert set(score.unexpected_region_fields) == {"date", "total"}
