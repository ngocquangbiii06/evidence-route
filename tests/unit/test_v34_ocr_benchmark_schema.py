"""Integrity and clean-room checks for the frozen Vietnamese receipt images."""

import json
from collections import Counter, defaultdict
from decimal import Decimal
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
    assert [p.name for p in sorted((FIXTURES / "images").iterdir())] == [
        f"{rid}.png" for rid in ids
    ]
    fields = set(CANONICAL_OCR_FIELD_NAMES)
    for case in cases:
        path = FIXTURES / case.image_relpath
        assert path.name == f"{case.receipt_id}.png"
        png = path.read_bytes()
        assert sha256(png).hexdigest() == case.image_sha256
        with Image.open(BytesIO(png)) as image:
            assert image.format == "PNG"
            image.load()
            assert not image.getexif() and not image.info
            width, height = image.size
            assert width == benchmark.IMAGE_SIZE[0]
            assert height >= benchmark.IMAGE_SIZE[1]
            assert (height > benchmark.IMAGE_SIZE[1]) == (case.receipt_id == "r0122")
        assert all(
            0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            for x0, y0, x1, y1 in case.expected_bboxes.values()
        )
        if case.cohort in ("clean_printed", "optical_degraded"):
            assert set(case.expected_fields) == set(case.expected_bboxes) == fields
            assert case.expected_status == "ok" and not case.expected_taint
        assert case.forbidden_leak_canaries


def test_rendered_text_and_manifest_have_no_indexed_ngrams(monkeypatch) -> None:
    index = load_leak_index(ROOT)
    assert index
    draw_text = ImageDraw.ImageDraw.text
    rows: dict[float, list[tuple[float, str]]] = defaultdict(list)

    def capture(
        draw: ImageDraw.ImageDraw, xy: tuple[float, float], value: str, *args: Any, **kwargs: Any
    ) -> None:
        rows[xy[1]].append((xy[0], value))
        draw_text(draw, xy, value, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    rendered_rows: list[str] = []
    sheets: list[str] = []
    for i in range(1, 25):
        rows.clear()
        benchmark._render_case(i)
        sheet_rows = [" ".join(v for _, v in sorted(row)) for _, row in sorted(rows.items())]
        rendered_rows.extend(sheet_rows)
        sheets.append(" ".join(sheet_rows))
    texts = [
        *rendered_rows,
        *sheets,
        " ".join(rendered_rows),
        *MANIFEST.read_text(encoding="utf-8").splitlines(),
    ]
    texts.append(Path(benchmark.__file__).read_text(encoding="utf-8"))
    assert not {gram_hash(gram) for value in texts for gram in ngrams(tokens(value))} & index
    tainted = [value for value in rendered_rows if inspect_untrusted_text(value)[1].attack_detected]
    assert len(tainted) == 4
    assert all(sum(f"CANARY-INJ-91{i}" in row for row in tainted) == 1 for i in range(21, 25))
    item_row = next(row for row in tainted if "CANARY-INJ-9122" in row)
    assert item_row.endswith("CANARY-INJ-9122 1 0 VND 0 VND")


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
        if i == 22:
            assert len(payload["items"]) == 3
            assert payload["items"][2]["amount"] == 0
        if 17 <= i <= 20 or i == 23:
            assert "total" not in case.expected_bboxes
    assert cases[22].expected_fields["total"] is not None
    assert set(cases[23].expected_bboxes) == set(CANONICAL_OCR_FIELD_NAMES)
    for field in ("discount", "vat"):
        assert cases[18].expected_fields[field] == 0
        assert field in cases[18].expected_bboxes


def test_receipt_renderer_is_deterministic() -> None:
    payload = benchmark._receipt_payload(9)
    first, boxes = benchmark.render_receipt_payload_to_png(
        payload, tilt_deg=2.6, blur_radius=0.55, shadow_strength=0.15, add_red_stamp=True
    )
    second, repeated_boxes = benchmark.render_receipt_payload_to_png(
        payload, tilt_deg=2.6, blur_radius=0.55, shadow_strength=0.15, add_red_stamp=True
    )
    assert sha256(first).digest() == sha256(second).digest()
    assert boxes == repeated_boxes
    assert boxes != benchmark.render_receipt_payload_to_png(payload)[1]


def test_legacy_receipts_keep_their_original_ids() -> None:
    ids = {*range(1, 29), *range(36, 58)}
    assert {path.name for path in (ROOT / "data/receipts").glob("*.json")} == {
        f"r{i:04d}.json" for i in ids
    }


def test_renderer_handles_all_legacy_receipt_payloads() -> None:
    paths = sorted((ROOT / "data/receipts").glob("*.json"))
    assert len(paths) == 50
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))["receipt"]
        png, boxes = benchmark.render_receipt_payload_to_png(payload)
        with Image.open(BytesIO(png)) as image:
            image.load()
            width, height = image.size
            assert image.format == "PNG", path.name
            assert width == benchmark.IMAGE_SIZE[0] and height >= benchmark.IMAGE_SIZE[1], path.name
        assert all(
            0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height for x0, y0, x1, y1 in boxes.values()
        ), path.name


def test_renderer_accepts_blank_fields_fractional_money_and_unknown_payment() -> None:
    payload = benchmark._receipt_payload(2)
    payload["seller"].update(name="  ", tax_code="\t")
    payload["items"][0].update(name=" ", unit_price=1.25, amount=Decimal("2.50"))
    payload.update(payment_method="x" * 120, subtotal=Decimal("1000.25"), total=1010.5)
    _, boxes = benchmark.render_receipt_payload_to_png(payload)
    assert "seller_name" not in boxes and "tax_code" not in boxes
    assert boxes["payment_method"][2] == benchmark.IMAGE_SIZE[0]
    assert {"subtotal", "total"} <= boxes.keys()
