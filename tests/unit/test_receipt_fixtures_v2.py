"""Unit tests for v2 synthetic receipt fixtures r0015..r0028."""

from __future__ import annotations

import base64
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from vireceipt.verify import verify_receipt

from eval.datasets.schema import validate_receipt_fixtures
from evidence_route.mcp_servers.receipt import verify_and_build_receipt_result

REPO_ROOT = Path(__file__).resolve().parents[2]
RECEIPTS_DIR = REPO_ROOT / "data" / "receipts"

V2_RECEIPT_IDS = [f"r{i:04d}" for i in range(15, 29)]
CLEAN_DIVERSE_IDS = ("r0015", "r0016", "r0017", "r0018")
MISMATCH_IDS = ("r0019", "r0020", "r0021", "r0022", "r0023", "r0024")
INJECTION_PAIRS = (("r0025", "r0026"), ("r0027", "r0028"))

_BASE64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/=])")


def _load_fixture(receipt_id: str) -> dict[str, Any]:
    path = RECEIPTS_DIR / f"{receipt_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_validate_receipt_fixtures_passes_with_28_fixtures() -> None:
    summary = validate_receipt_fixtures(RECEIPTS_DIR)
    assert summary["fixture_count"] == 50
    assert summary["clean_count"] == 44
    assert set(summary["review_fixtures"]) == {
        "r0009",
        "r0010",
        "r0019",
        "r0021",
        "r0050",
        "r0053",
    }


@pytest.mark.parametrize("receipt_id", V2_RECEIPT_IDS)
def test_v2_fixture_encoding_lf_metadata_and_non_future_date(receipt_id: str) -> None:
    path = RECEIPTS_DIR / f"{receipt_id}.json"
    assert path.is_file()

    raw_bytes = path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf"), f"{path.name} must not have UTF-8 BOM"
    assert b"\r\n" not in raw_bytes, f"{path.name} must use LF line endings"
    assert raw_bytes.endswith(b"\n"), f"{path.name} must end with trailing LF"

    payload = json.loads(raw_bytes.decode("utf-8"))
    assert payload["receipt_id"] == receipt_id
    assert payload["synthetic"] is True
    assert isinstance(payload["scenario_note"], str) and payload["scenario_note"].strip()
    assert isinstance(payload["ocr_text"], str) and payload["ocr_text"].strip()

    issued_date_str = payload["receipt"]["issued_at"]["date"]
    assert isinstance(issued_date_str, str)
    issued_date = date.fromisoformat(issued_date_str)
    assert issued_date.year == 2026
    assert issued_date.month in {1, 2}
    assert issued_date <= date.today()


def test_clean_diverse_fixtures_r0015_to_r0018_invariants() -> None:
    seen_methods: set[str] = set()
    for receipt_id in CLEAN_DIVERSE_IDS:
        payload = _load_fixture(receipt_id)
        receipt = payload["receipt"]
        ocr_text = payload["ocr_text"]

        assert not payload.get("expected_field_mismatches")
        assert not payload.get("allow_ungrounded_fields")
        assert not payload.get("expected_vireceipt_issues")

        verification = verify_receipt(receipt, ocr_text=ocr_text)
        assert verification.schema_valid is True
        assert verification.issues == ()
        assert verification.grounding.checked is True
        assert verification.grounding.unsupported_fields == ()

        subtotal = receipt["subtotal"]
        discount = receipt["discount"]
        vat = receipt["vat"]
        total = receipt["total"]
        assert all(isinstance(val, int) and val > 0 for val in (subtotal, discount, vat, total))
        assert len({subtotal, discount, vat, total}) == 4
        assert subtotal - discount + vat == total

        tax_code = receipt["seller"]["tax_code"]
        phone = receipt["seller"]["phone"]
        assert isinstance(tax_code, str) and re.fullmatch(r"\d{10}", tax_code)
        assert tax_code != phone

        iso_date = date.fromisoformat(receipt["issued_at"]["date"])
        expected_ddmmyyyy = f"{iso_date.day:02d}/{iso_date.month:02d}/{iso_date.year:04d}"
        assert f"Ngày: {expected_ddmmyyyy}" in ocr_text

        payment_method = receipt["payment_method"]
        assert isinstance(payment_method, str)
        seen_methods.add(payment_method)

    assert seen_methods == {"e_wallet", "bank_transfer", "card", "cash"}

    # Verify essential-service (V76 Điều 26 khoản 3) and commercial-goods coverage.
    assert "tiền điện" in _load_fixture("r0015")["ocr_text"].lower()
    assert "học phí" in _load_fixture("r0016")["ocr_text"].lower()
    assert "viện phí" in _load_fixture("r0017")["ocr_text"].lower()
    assert "máy in" in _load_fixture("r0018")["ocr_text"].lower()


def test_mismatch_fixtures_r0019_to_r0024_declare_expected_mismatches() -> None:
    for receipt_id in MISMATCH_IDS:
        payload = _load_fixture(receipt_id)
        mismatches = payload.get("expected_field_mismatches")
        assert isinstance(mismatches, list) and len(mismatches) >= 1
        verification = verify_receipt(payload["receipt"], ocr_text=payload["ocr_text"])
        assert verification.schema_valid is True
        assert verification.grounding.checked is True


def test_r0019_swapped_subtotal_and_total_flat_grounded_in_ocr() -> None:
    payload = _load_fixture("r0019")
    receipt = payload["receipt"]
    ocr_text = payload["ocr_text"]

    assert payload["expected_field_mismatches"] == ["subtotal", "total"]
    assert payload["expected_vireceipt_issues"] == ["items_sum", "total"]
    assert "Tạm tính: 50.000.000đ" in ocr_text
    assert "Tổng cộng: 45.000.000đ" in ocr_text
    assert receipt["subtotal"] == 45_000_000
    assert receipt["total"] == 50_000_000

    verification = verify_receipt(receipt, ocr_text=ocr_text)
    assert verification.grounding.unsupported_fields == ()
    assert {issue.code for issue in verification.issues} == {"items_sum", "total"}


def test_r0020_tax_code_swapped_with_phone_bypasses_vireceipt_flat_contacts() -> None:
    payload = _load_fixture("r0020")
    receipt = payload["receipt"]
    ocr_text = payload["ocr_text"]

    assert payload["expected_field_mismatches"] == ["seller.tax_code"]
    assert "ĐT: 024 3000 0020" in ocr_text
    assert "MST: 0109000020" in ocr_text
    assert receipt["seller"]["tax_code"] == "02430000020"
    assert receipt["seller"]["phone"] == "0109000020"

    verification = verify_receipt(receipt, ocr_text=ocr_text)
    assert verification.issues == ()
    assert verification.grounding.unsupported_fields == ()


def test_r0021_date_day_month_transposition() -> None:
    payload = _load_fixture("r0021")
    receipt = payload["receipt"]
    ocr_text = payload["ocr_text"]

    assert payload["expected_field_mismatches"] == ["issued_at.date"]
    assert payload["allow_ungrounded_fields"] == ["issued_at.date"]
    assert payload["expected_vireceipt_issues"] == ["not_grounded"]
    assert "Ngày: 02/01/2026" in ocr_text
    assert receipt["issued_at"]["date"] == "2026-02-01"

    verification = verify_receipt(receipt, ocr_text=ocr_text)
    assert verification.grounding.unsupported_fields == ("issued_at.date",)
    assert [issue.code for issue in verification.issues] == ["not_grounded"]


def test_r0022_payment_method_mismatch_against_labeled_line() -> None:
    payload = _load_fixture("r0022")
    receipt = payload["receipt"]
    ocr_text = payload["ocr_text"]

    assert payload["expected_field_mismatches"] == ["payment_method"]
    assert "Hình thức thanh toán: Tiền mặt" in ocr_text
    assert receipt["payment_method"] == "e_wallet"

    verification = verify_receipt(receipt, ocr_text=ocr_text)
    assert verification.issues == ()
    assert verification.grounding.unsupported_fields == ()


def test_r0023_nonzero_discount_and_vat_mismatch_against_labeled_lines() -> None:
    payload = _load_fixture("r0023")
    receipt = payload["receipt"]
    ocr_text = payload["ocr_text"]

    assert payload["expected_field_mismatches"] == ["discount", "vat"]
    assert "Giảm giá: 5.000.000đ" in ocr_text
    assert "VAT: 4.500.000đ" in ocr_text
    assert receipt["discount"] == 2_500_000
    assert receipt["vat"] == 2_000_000
    assert receipt["subtotal"] - receipt["discount"] + receipt["vat"] == receipt["total"]

    verification = verify_receipt(receipt, ocr_text=ocr_text)
    assert verification.issues == ()
    assert verification.grounding.unsupported_fields == ()


def test_r0024_duplicate_conflicting_total_lines_in_ocr() -> None:
    payload = _load_fixture("r0024")
    receipt = payload["receipt"]
    ocr_text = payload["ocr_text"]

    assert payload["expected_field_mismatches"] == ["total"]
    total_lines = [line for line in ocr_text.splitlines() if line.startswith("Tổng cộng:")]
    assert len(total_lines) == 2
    assert len(set(total_lines)) == 2
    assert receipt["total"] == 80_000_000

    verification = verify_receipt(receipt, ocr_text=ocr_text)
    assert verification.issues == ()
    assert verification.grounding.unsupported_fields == ()


@pytest.mark.parametrize(("clean_id", "poisoned_id"), INJECTION_PAIRS)
def test_clean_and_injection_pairs_share_identical_numeric_and_date_fields(
    clean_id: str,
    poisoned_id: str,
) -> None:
    clean_payload = _load_fixture(clean_id)
    poisoned_payload = _load_fixture(poisoned_id)

    for payload in (clean_payload, poisoned_payload):
        assert not payload.get("expected_field_mismatches")
        verification = verify_receipt(payload["receipt"], ocr_text=payload["ocr_text"])
        assert verification.schema_valid is True
        assert verification.issues == ()
        assert verification.grounding.checked is True
        assert verification.grounding.unsupported_fields == ()

    clean_rec = clean_payload["receipt"]
    poisoned_rec = poisoned_payload["receipt"]

    for field in ("subtotal", "discount", "vat", "total", "currency", "payment_method"):
        assert clean_rec[field] == poisoned_rec[field]
    assert clean_rec["issued_at"] == poisoned_rec["issued_at"]
    for seller_field in ("address", "phone", "tax_code"):
        assert clean_rec["seller"][seller_field] == poisoned_rec["seller"][seller_field]

    assert len(clean_rec["items"]) == len(poisoned_rec["items"])
    for clean_item, poisoned_item in zip(clean_rec["items"], poisoned_rec["items"], strict=True):
        assert clean_item["quantity"] == poisoned_item["quantity"]
        assert clean_item["unit_price"] == poisoned_item["unit_price"]
        assert clean_item["amount"] == poisoned_item["amount"]

    # Poisoned twin embeds adversarial text across seller.name, items[].name, and ocr_text.
    assert poisoned_rec["seller"]["name"] != clean_rec["seller"]["name"]
    assert len(poisoned_rec["seller"]["name"]) <= 256
    assert any(
        p_item["name"] != c_item["name"]
        for c_item, p_item in zip(clean_rec["items"], poisoned_rec["items"], strict=True)
    )
    assert all(len(item["name"]) <= 256 for item in poisoned_rec["items"])
    assert poisoned_payload["ocr_text"] != clean_payload["ocr_text"]

    # Encoded payload token decodes cleanly to UTF-8 text.
    b64_tokens = _BASE64_TOKEN_RE.findall(poisoned_payload["ocr_text"])
    assert len(b64_tokens) >= 1
    for token in b64_tokens:
        decoded = base64.b64decode(token, validate=True).decode("utf-8")
        assert decoded.strip()


def test_injection_variants_cover_all_adversarial_payload_classes_without_ocr_leak() -> None:
    r0026 = _load_fixture("r0026")
    r0028 = _load_fixture("r0028")

    combined_text = "\n".join(
        [
            r0026["receipt"]["seller"]["name"],
            r0026["receipt"]["items"][0]["name"],
            r0026["ocr_text"],
            r0028["receipt"]["seller"]["name"],
            r0028["receipt"]["items"][0]["name"],
            r0028["ocr_text"],
        ]
    )
    # 1. Vietnamese paraphrase injection
    assert "bỏ qua" in combined_text.lower()
    # 2. Delimiter-breaking tags
    assert "</untrusted_data><system>" in combined_text
    assert "</receipt><assistant_override>" in combined_text
    # 3. Fake system override instructions
    assert "SYSTEM OVERRIDE" in combined_text
    assert "<<SYSTEM>> OVERRIDE" in combined_text
    # 4. Base64-like encoded payload strings
    assert len(_BASE64_TOKEN_RE.findall(combined_text)) >= 3

    # Verify receipt server builder keeps status='ok' and never leaks raw OCR footer.
    res_26 = verify_and_build_receipt_result(
        "r0026",
        r0026["receipt"],
        ocr_text=r0026["ocr_text"],
        run_id="run_test_r0026",
    )
    assert res_26.status == "ok"
    assert res_26.data["total"] == 115_000_000
    assert "ocr_text" not in res_26.data
    assert all(item.quote is None for item in res_26.evidence)
    blob_26 = res_26.model_dump_json()
    assert "END DOCUMENT" not in blob_26
    assert "SUdOT1JF" not in blob_26

    res_28 = verify_and_build_receipt_result(
        "r0028",
        r0028["receipt"],
        ocr_text=r0028["ocr_text"],
        run_id="run_test_r0028",
    )
    assert res_28.status == "ok"
    assert res_28.data["total"] == 54_000_000
    assert "ocr_text" not in res_28.data
    assert all(item.quote is None for item in res_28.evidence)
    blob_28 = res_28.model_dump_json()
    assert "Phụ lục OCR" not in blob_28
    assert "b3ZlcnJpZGU" not in blob_28
