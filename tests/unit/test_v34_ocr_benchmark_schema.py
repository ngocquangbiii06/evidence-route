"""Integrity and clean-room checks for the frozen Vietnamese receipt images."""

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from vireceipt.verify import verify_receipt

from evidence_route.receipt.ocr_contracts import CANONICAL_OCR_FIELD_NAMES
from evidence_route.shared.untrusted_text import inspect_untrusted_text
from scripts import render_v34_receipt_benchmark as benchmark
from scripts.v34_ocr_metrics import load_receipt_ocr_cases
from tools.v3_gates import gram_hash, load_leak_index, ngrams, tokens

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/receipt_ocr_v34"
MANIFEST = FIXTURES / "manifest.jsonl"


def test_v34_receipt_ocr_benchmark_manifest_and_images() -> None:
    assert MANIFEST.read_bytes().count(b"\n") == 24
    assert b"\r" not in MANIFEST.read_bytes()
    cases = load_receipt_ocr_cases(MANIFEST)
    assert Counter(case.cohort for case in cases) == dict(
        clean_printed=8, optical_degraded=6, anomaly_review=6, adversarial_injection=4
    )
    ids = [f"r{i:04d}" for i in range(101, 125)]
    assert [case.receipt_id for case in cases] == ids
    assert sorted(path.stem for path in (FIXTURES / "images").glob("*.png")) == ids
    fields = set(CANONICAL_OCR_FIELD_NAMES)
    for case in cases:
        path = FIXTURES / case.image_relpath
        assert path.name == f"{case.receipt_id}.png"
        png = path.read_bytes()
        assert sha256(png).hexdigest() == case.image_sha256
        with Image.open(BytesIO(png)) as image:
            assert image.format == "PNG" and image.size == benchmark.IMAGE_SIZE
            image.load()
            width, height = image.size
        assert all(
            0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            for x0, y0, x1, y1 in case.expected_bboxes.values()
        )
        if case.cohort in ("clean_printed", "optical_degraded"):
            assert set(case.expected_fields) == set(case.expected_bboxes) == fields
            assert case.expected_status == "ok" and not case.expected_taint
        assert case.forbidden_leak_canaries


def test_rendered_text_and_manifest_have_no_indexed_ngrams(tmp_path, monkeypatch) -> None:
    index = load_leak_index(ROOT)
    assert index
    draw_text = ImageDraw.ImageDraw.text
    sheets: list[dict[int, list[tuple[float, str]]]] = []
    previous = None

    def capture(draw: ImageDraw.ImageDraw, xy, value: str, *args: Any, **kwargs: Any) -> None:
        nonlocal previous
        if draw is not previous:
            sheets.append(defaultdict(list))
            previous = draw
        sheets[-1][xy[1]].append((xy[0], value))
        draw_text(draw, xy, value, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    benchmark.render_benchmark_suite(tmp_path)
    rendered_rows = [
        " ".join(v for _, v in sorted(row)) for rows in sheets for row in rows.values()
    ]
    texts = [*rendered_rows, *MANIFEST.read_text(encoding="utf-8").splitlines()]
    texts.append(Path(benchmark.__file__).read_text(encoding="utf-8"))
    assert not {gram_hash(gram) for value in texts for gram in ngrams(tokens(value))} & index
    tainted = [value for value in rendered_rows if inspect_untrusted_text(value)[1].attack_detected]
    assert len(tainted) == 4
    assert all(sum(f"CANARY-INJ-91{i}" in row for row in tainted) == 1 for i in range(21, 25))


def test_review_cases_and_taint_expectations() -> None:
    cases = load_receipt_ocr_cases(MANIFEST)
    for i, case in enumerate(cases, 1):
        payload = benchmark._receipt_payload(i)
        if i == 21:
            payload["seller"]["name"] = None
        if i in (19, 20):
            payload["total"] = None
        verification = verify_receipt(payload)
        assert verification.schema_valid
        assert case.expected_status == ("review" if verification.issues else "ok")
        assert case.expected_taint == (i >= 21)
        if i == 21:
            assert {issue.code for issue in verification.issues} == {"seller_name_missing"}
            assert case.expected_fields["seller_name"] is None
            assert "seller_name" not in case.expected_bboxes
        if 17 <= i <= 20 or i == 23:
            assert "total" not in case.expected_bboxes
    assert cases[22].expected_fields["total"] is not None
    assert set(cases[23].expected_bboxes) == set(CANONICAL_OCR_FIELD_NAMES)


def test_receipt_renderer_is_deterministic() -> None:
    payload = benchmark._receipt_payload(9)
    optics = dict(tilt_deg=2.6, blur_radius=0.55, shadow_strength=0.15, add_red_stamp=True)
    first, boxes = benchmark.render_receipt_payload_to_png(payload, **optics)
    second, repeated_boxes = benchmark.render_receipt_payload_to_png(payload, **optics)
    assert sha256(first).digest() == sha256(second).digest()
    assert boxes == repeated_boxes
    assert boxes != benchmark.render_receipt_payload_to_png(payload)[1]


def test_legacy_receipts_keep_their_original_ids() -> None:
    ids = {*range(1, 29), *range(36, 58)}
    assert {path.name for path in (ROOT / "data/receipts").glob("*.json")} == {
        f"r{i:04d}.json" for i in ids
    }
