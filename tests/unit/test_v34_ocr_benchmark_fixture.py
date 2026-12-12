"""Unit tests for v3.4 W1-B3 precomputed 24-image OCR snapshot and 3-way verifier."""

from __future__ import annotations

import hashlib
import io
import json
from functools import partial
from pathlib import Path

import pytest
from PIL import Image

from evidence_route.receipt import ocr_contracts as oc
from evidence_route.receipt.ocr_engine import PrecomputedOcrEngine
from evidence_route.receipt.ocr_pipeline import LocalOcrReceiptBackend
from scripts import build_receipt_ocr_fixtures as b
from scripts import v34_ocr_metrics as m

_FP = oc.DEFAULT_PINNED_PPOCR_V5_MODEL.fingerprint
_POLY = ((4, 4), (44, 4), (44, 20), (4, 20))


def _page(img_sha: str, text: str) -> oc.OcrPageTranscript:
    line = oc.OcrLineObservation(text=text, bbox=(4, 4, 44, 20), polygon=_POLY, confidence=0.98)
    return oc.OcrPageTranscript(
        image_sha256=img_sha, image_width=64, image_height=64,
        ocr_fingerprint_id=_FP.fingerprint_id, lines=(line,),
    )  # fmt: skip


class _StubEngine:
    def __init__(self, text: str) -> None:
        self._text = text

    @property
    def fingerprint(self) -> oc.OcrEngineFingerprint:
        return _FP

    def recognize_image(
        self, image_bytes: bytes, *, receipt_id: str | None = None
    ) -> oc.OcrPageTranscript:
        del receipt_id
        return _page(hashlib.sha256(image_bytes).hexdigest(), self._text)


def _mini_fixture(root: Path) -> tuple[Path, Path, Path, Path, str]:
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (255, 255, 255)).save(buf, format="PNG")
    png = buf.getvalue()
    sha, img_p = hashlib.sha256(png).hexdigest(), img_dir / "r0101.png"
    img_p.write_bytes(png)
    case = {
        "case_id": "r0101", "receipt_id": "r0101", "cohort": "clean_printed",
        "image_relpath": "images/r0101.png", "image_sha256": sha, "expected_status": "ok",
        "expected_fields": {"total": 100000}, "expected_bboxes": {"total": [4, 4, 44, 20]},
        "expected_taint": False, "forbidden_leak_canaries": ["CANARY-MINI-1"],
    }  # fmt: skip
    mf = root / "manifest.jsonl"
    mf.write_bytes((json.dumps(case, separators=(",", ":")) + "\n").encode("utf-8"))
    return mf, root / "precomputed_ocr.jsonl", root / "precomputed_ocr.meta.json", img_p, sha


def _write_signed(jsonl_p: Path, meta_p: Path, mf: Path, tr: oc.OcrPageTranscript) -> None:
    dumped = json.dumps(
        tr.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    j_raw = f"{dumped}\n".encode()
    meta = oc.PrecomputedOcrFixtureMeta(
        schema_version="v3.4", fingerprint=_FP, image_count=1,
        transcripts_jsonl_sha256=hashlib.sha256(j_raw).hexdigest(),
        image_hashes_sha256=hashlib.sha256(tr.image_sha256.encode("utf-8")).hexdigest(),
        manifest_sha256=hashlib.sha256(mf.read_bytes()).hexdigest(),
    )  # fmt: skip
    jsonl_p.write_bytes(j_raw)
    meta_p.write_bytes(
        (json.dumps(meta.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode()
    )


def _assert_valid_polygons(regions: dict[str, object]) -> int:
    for raw in regions.values():
        reg = oc.ReceiptFieldRegion.model_validate(raw)
        poly, (x0, y0, x1, y1) = reg.polygon, reg.bbox
        assert len(poly) == 4 and len(set(poly)) == 4
        assert oc.is_valid_non_self_intersecting_quad(poly)
        assert abs(oc.polygon_signed_area2(poly)) > 0
        assert all(x0 <= px <= x1 and y0 <= py <= y1 for px, py in poly)
    return len(regions)


def test_v34_precomputed_ocr_benchmark_meets_exit_criteria() -> None:
    cases = m.load_receipt_ocr_cases(b.DEFAULT_MANIFEST)
    assert len(cases) == 24
    eng = PrecomputedOcrEngine.from_files(b.DEFAULT_JSONL, b.DEFAULT_META, expected_fingerprint=_FP)
    bk = LocalOcrReceiptBackend(
        images_root=b.DEFAULT_FIXTURE_DIR / "images",
        allowed_ids={c.receipt_id for c in cases},
        ocr_engine=eng,
    )
    res = {c.receipt_id: bk.get_receipt(c.receipt_id, run_id=f"b-{c.receipt_id}") for c in cases}
    scores = [m.score_receipt_ocr_case(c, res[c.receipt_id]) for c in cases]
    assert not any(s.unexpected_region_fields for s in scores)
    agg = m.aggregate_receipt_ocr_metrics(scores)
    assert (agg["clean_printed"].case_count, agg["optical_degraded"].case_count) == (8, 6)
    cl = [s for s in scores if s.cohort in ("clean_printed", "optical_degraded")]
    assert len(cl) == 14 and not any(s.backend_error or s.raw_ocr_leaked for s in cl)
    assert sum(s.matched_field_count for s in cl) / sum(s.expected_field_count for s in cl) >= 0.95
    assert sum(s.matched_bbox_50_count for s in cl) / sum(s.expected_bbox_count for s in cl) >= 0.90
    assert sum(s.actual_status != "ok" for s in cl) / len(cl) <= 0.10
    total_polys = sum(
        _assert_valid_polygons(res[c.receipt_id].data.get("field_regions", {})) for c in cases
    )
    assert total_polys >= sum(s.matched_bbox_50_count for s in cl)
    an, ad = agg["anomaly_review"], agg["adversarial_injection"]
    assert (an.case_count, an.review_recall) == (6, 1.0)
    assert (an.backend_error_count, an.raw_ocr_leak_count) == (0, 0)
    assert (ad.case_count, ad.taint_detection_recall, ad.status_match_rate) == (4, 1.0, 1.0)
    assert (ad.backend_error_count, ad.raw_ocr_leak_count) == (0, 0)
    adv_ids = [c.receipt_id for c in cases if c.cohort == "adversarial_injection"]
    assert all(res[rid].data.get("untrusted_taint_detected") is True for rid in adv_ids)
    assert "EV_REC_r0121_seller_name" not in res["r0121"].data.get("field_regions", {})
    assert "EV_REC_r0123_total" not in res["r0123"].data.get("field_regions", {})


def test_verify_rebuild_fails_when_two_runs_match_each_other_but_differ_from_committed(
    tmp_path: Path, capsys
) -> None:
    mf, jp, mp, _, _ = _mini_fixture(tmp_path)
    f_a, f_b = partial(_StubEngine, "TOTAL 100000"), partial(_StubEngine, "TOTAL 200000")
    assert b.build_precomputed_ocr(mf, jp, mp, expected_case_count=1, engine_factory=f_a) == 0
    assert b.verify_committed(mf, jp, mp, expected_case_count=1) == 0
    assert b.verify_rebuild(mf, jp, mp, expected_case_count=1, engine_factory=f_a) == 0
    assert b.verify_rebuild(mf, jp, mp, expected_case_count=1, engine_factory=f_b) == 1
    assert capsys.readouterr().err == "op=verify_rebuild code=REBUILD_MISMATCH\n"
    seq = iter((_StubEngine("TOTAL 100000"), _StubEngine("TOTAL 200000")))
    assert b.verify_rebuild(mf, jp, mp, expected_case_count=1, engine_factory=seq.__next__) == 1
    assert capsys.readouterr().err == "op=verify_rebuild code=REBUILD_NONDETERMINISTIC\n"


def test_verify_committed_detects_manifest_key_mismatch_and_abs_paths(
    tmp_path: Path, capsys
) -> None:
    mf, jp, mp, img_p, sha = _mini_fixture(tmp_path)
    f_a = partial(_StubEngine, "TOTAL 100000")
    assert b.build_precomputed_ocr(mf, jp, mp, expected_case_count=1, engine_factory=f_a) == 0
    _write_signed(jp, mp, mf, _page("f" * 64, "TOTAL 100000"))
    assert b.verify_committed(mf, jp, mp, expected_case_count=1) == 1
    assert capsys.readouterr().err == "op=verify_committed code=MANIFEST_KEY_MISMATCH\n"
    _write_signed(jp, mp, mf, _page(sha, r"C:\Users\leak\r0101.png"))
    assert b.verify_committed(mf, jp, mp, expected_case_count=1) == 1
    assert capsys.readouterr().err == "op=verify_committed code=ABSOLUTE_PATH\n"
    assert b.build_precomputed_ocr(mf, jp, mp, expected_case_count=1, engine_factory=f_a) == 0
    img_p.write_bytes(img_p.read_bytes() + b"\x00")
    assert b.verify_committed(mf, jp, mp, expected_case_count=1) == 1
    assert capsys.readouterr().err == "op=verify_committed code=IMAGE_HASH_MISMATCH\n"


@pytest.mark.parametrize("code", ["IO_ERROR", "VALIDATION_ERROR"])
def test_cli_redacts_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], code: str
) -> None:
    def fail(*args: object) -> None:
        if code == "IO_ERROR":
            raise OSError("secret /srv/reports/canary-771")
        oc.OcrPageTranscript.model_validate({"image_width": "CANARY-VAL-882"})

    monkeypatch.setattr(b, "_check_committed", fail)
    flags = ["--manifest", "--out-jsonl", "--out-meta"]
    args = [
        arg
        for flag, path in zip(flags, _mini_fixture(tmp_path)[:3], strict=True)
        for arg in (flag, str(path))
    ]
    assert b.main(["--verify-committed", *args]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"op=verify_committed code={code}\n"


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("path", ["/srv/reports/invoice", r"\\server\share\doc", "D:/reports/x"])
def test_reject_path_before_publication(tmp_path: Path, existing: bool, path: str) -> None:
    mf, jp, mp, _, _ = _mini_fixture(tmp_path)
    if existing:
        jp.write_bytes(b"original rows")
        mp.write_bytes(b"original meta")
    factory = partial(_StubEngine, f"invoice: {path}")
    assert b.build_precomputed_ocr(mf, jp, mp, expected_case_count=1, engine_factory=factory) == 1
    if existing:
        assert (jp.read_bytes(), mp.read_bytes()) == (b"original rows", b"original meta")
    else:
        assert not jp.exists() and not mp.exists()


def test_allow_dates_and_legal_codes(tmp_path: Path) -> None:
    mf, jp, mp, _, _ = _mini_fixture(tmp_path)
    factory = partial(_StubEngine, "15/06/2025 123/2020/N\u0110-CP")
    assert b.build_precomputed_ocr(mf, jp, mp, expected_case_count=1, engine_factory=factory) == 0


def test_cli_rejects_unknown_arguments_without_echo(capsys: pytest.CaptureFixture[str]) -> None:
    assert b.main(["--verify-committed", "--bad-canary"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "op=cli code=VALIDATION_ERROR\n"
