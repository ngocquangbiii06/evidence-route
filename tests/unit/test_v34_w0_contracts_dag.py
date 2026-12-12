"""W0-1 mechanical DAG, air-gap AST, OCR contract, geometry, and G2 baseline tests (v3.4)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evidence_route import receipt as r


def test_v34_line_budgets_and_airgap_ast_invariants() -> None:
    """Enforce v3.4 package/total line caps, zero-re/zero-net AST rules, and approval isolation."""
    root = Path(__file__).resolve().parents[2] / "src" / "evidence_route"
    rdir = root / "receipt"
    cnt = {p: len(p.read_text("utf-8").splitlines()) for p in root.rglob("*.py")}
    caps = (("approval", 530), ("receipt", 2_380), ("orchestrator", 3_640), ("api", 1_060))
    for pkg, cap in caps:
        assert sum(n for p, n in cnt.items() if p.is_relative_to(root / pkg)) <= cap
    rec_n = sum(n for p, n in cnt.items() if p.is_relative_to(rdir))
    mcp_r = cnt[root / "mcp_servers" / "receipt.py"]
    assert mcp_r <= 240 and rec_n + mcp_r <= 2_620 and sum(cnt.values()) <= 26_220
    assert all(n <= 500 for p, n in cnt.items() if p.is_relative_to(rdir))
    assert (rdir / "ocr_contracts.py").is_file() and cnt[rdir / "ocr_contracts.py"] <= 290
    net = frozenset("httpx urllib requests socket huggingface_hub".split())
    leaf = frozenset("contracts shared receipt".split())
    for path in [*sorted(rdir.glob("ocr_*.py")), *sorted((root / "approval").glob("*.py"))]:
        is_ocr = path.parent == rdir
        for node in ast.walk(ast.parse(path.read_text("utf-8"), filename=str(path))):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"Relative import disallowed in {path.name}"
                mods = [node.module] if node.module else []
            for mod in mods:
                top = mod.split(".", 1)[0]
                if is_ocr:
                    assert top != "re" and top not in net, f"{path.name} imports {mod!r}"
                    assert top != "evidence_route" or mod.split(".")[1] in leaf
                else:
                    assert not mod.startswith("evidence_route.receipt")


def test_v34_ocr_contracts_pinned_model_and_redaction() -> None:
    """Validate pinned PP-OCRv5+AsterNet spec, errors, config/meta, protocol, and redacted repr."""
    spec, h64 = r.DEFAULT_PINNED_PPOCR_V5_MODEL, "a" * 64
    fp = spec.fingerprint
    assert r.DEFAULT_PINNED_OCR_MODEL is spec and r.DEFAULT_OCR_MODEL_SUBDIR == "ppocr-v5-vi-onnx"
    assert fp.engine_family == "ppocr_v5_det_asternet_vi_rec_onnx"
    assert r.VALID_RECEIPT_BACKEND_MODES == ("fixture_json", "local_ocr")
    assert len(r.CANONICAL_OCR_FIELD_NAMES) == 8 and r.ENV_OCR_MODEL_DIR
    assert r.is_hex_digest(fp.source_revision, length=40) and r.is_hex_digest(fp.fingerprint_id)
    assert all(r.is_hex_digest(d) for d in (fp.det_sha256, fp.rec_sha256, fp.charset_sha256))
    for err in (r.ReceiptOcrIntegrityError, r.ReceiptOcrUnavailableError, r.ReceiptImageInputError):
        assert issubclass(err, r.ReceiptOcrError) and issubclass(err, RuntimeError)
    for bad in (
        {"source_revision": "z" * 40}, {"det_sha256": "A" * 64}, {"rec_relpath": "/abs.onnx"},
        {"charset_relpath": "../v.json"}, {"rec_relpath": "a\\b.onnx"},
        {"rec_relpath": fp.det_relpath},
    ):  # fmt: skip
        with pytest.raises(ValidationError):
            r.OcrEngineFingerprint(**{**fp.model_dump(), **bad})
    with pytest.raises(ValidationError):
        r.PinnedOcrModelSpec(**{**spec.model_dump(), "det_url": "http://example.com/d.onnx"})
    assert r.ReceiptOcrConfig().backend_mode == "fixture_json"
    for bad_c in ({"min_numeric_confidence": float("nan")}, {"min_text_confidence": True},
        {"row_merge_y_ratio": 0.0}):  # fmt: skip
        with pytest.raises(ValidationError):
            r.ReceiptOcrConfig(**bad_c)
    assert r.ReceiptImageMeta(image_sha256=h64, image_width=400, image_height=600,
        ocr_fingerprint_id=fp.fingerprint_id).page_count == 1  # fmt: skip
    assert r.PrecomputedOcrFixtureMeta(fingerprint=fp, image_count=24,
        transcripts_jsonl_sha256=h64, image_hashes_sha256=h64)  # fmt: skip
    assert isinstance(SimpleNamespace(fingerprint=fp, recognize_image=bool), r.ReceiptOcrEngine)
    canary, poly = "CANARY-RAW-RECEIPT-TEXT-991", ((10, 10), (90, 10), (90, 30), (10, 30))
    word = r.OcrWordBox(text=canary, bbox=(10, 10, 90, 30), polygon=poly, confidence=0.98)
    line = r.OcrLineObservation(
        text=canary, bbox=(10, 10, 90, 30), polygon=poly, confidence=0.98, words=(word,)
    )
    page = r.OcrPageTranscript(image_sha256=h64, image_width=200, image_height=200,
        ocr_fingerprint_id=fp.fingerprint_id, lines=(line,))  # fmt: skip
    for obj in (word, line, page):
        assert canary not in repr(obj) and canary not in str(obj)
        assert "redacted=True" in repr(obj) and "redacted=True" in str(obj)


def test_v34_field_region_geometry_and_g2_baseline() -> None:
    """Validate polygon/bbox geometry, ReceiptFieldRegion invariants, and 240 G2 digests."""
    rect = ((10, 20), (110, 20), (110, 50), (10, 50))
    assert r.polygon_signed_area2(rect) == 6000 and r.is_valid_non_self_intersecting_quad(rect)
    clamped = r.polygon_to_clamped_bbox(((-5, 10), (500, 10), (500, 40), (-5, 40)), 400, 300)
    assert clamped == (0, 10, 400, 40) and r.boxes_overlap((0, 0, 10, 10), (9, 9, 20, 20))
    assert not r.boxes_overlap((0, 0, 10, 10), (10, 0, 20, 10))
    assert r.polygons_intersect(((0, 10), (560, 10), (560, 30), (0, 30)),
        ((560, 10), (700, 10), (700, 30), (560, 30)))  # fmt: skip
    assert r.polygons_intersect(((0, 0), (10, 0), (10, 10), (0, 10)),
        ((10, 10), (20, 10), (20, 20), (10, 20)))  # fmt: skip
    assert not r.polygons_intersect(((0, 0), (10, 0), (10, 10), (0, 10)),
        ((11, 0), (20, 0), (20, 10), (11, 10)))  # fmt: skip
    assert r.compute_bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert r.compute_bbox_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert r.compute_bbox_iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0
    h64 = "b" * 64
    base = dict(
        receipt_id="r0101", field_name="total", evidence_id="EV_REC_r0101_total", page=1,
        bbox=(10, 20, 110, 50), polygon=rect, image_width=400, image_height=600,
        confidence=0.99, image_sha256=h64, ocr_fingerprint_id=h64,
    )  # fmt: skip
    reg = r.ReceiptFieldRegion(**base)
    assert r.ReceiptFieldRegion.model_validate_json(reg.model_dump_json()) == reg
    rev = ((10, 20), (10, 50), (110, 50), (110, 20))
    assert r.polygon_signed_area2(rev) < 0
    for bad in (
        {"polygon": rev},
        {"polygon": ((10, 20), (110, 20), (110, 20), (10, 50))},
        {"polygon": ((10, 20), (110, 50), (110, 20), (10, 50))},
        {"polygon": ((10, 20), (120, 50), (110, 20), (15, 50)), "bbox": (10, 20, 120, 50)},
        {"page": 2}, {"evidence_id": "EV_REC_r0102_total"}, {"receipt_id": "r010\u00b9"},
        {"bbox": (10, 20, 109, 50)}, {"confidence": float("nan")}, {"image_sha256": "Z" * 64},
    ):  # fmt: skip
        with pytest.raises(ValidationError):
            r.ReceiptFieldRegion(**{**base, **bad})
    with pytest.raises(ValidationError):
        r.OcrWordBox(text="x", bbox=(10, 20, 110, 50), polygon=rev, confidence=0.9)
    g2_path = Path(__file__).resolve().parents[2] / "tests" / "golden" / "g2_unwaived_bd82356.json"
    g2 = json.loads(g2_path.read_text("utf-8"))
    assert set(g2) == {"K_v3", "M_v3", "S_v3"} and sum(len(v) for v in g2.values()) == 240
    assert all(len(v) == 80 and all(r.is_hex_digest(d) for d in v.values()) for v in g2.values())
