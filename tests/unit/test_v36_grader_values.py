"""Regression tests for B12 at the eval_value_matcher_precision stage."""

from decimal import Decimal

import pytest

from eval.grade.values import _match_number, _match_string_token
from evidence_route.contracts import EvidenceItem


@pytest.mark.parametrize(
    "text",
    [
        "10 VND",
        "500 đồng",
        "Chi phí là 10 VND, không phát sinh thêm",
        "Doanh thu bằng 0,75 triệu đồng",
        "known_zero nhưng số dư là -3 VNĐ",
        "0 VND và 12 VND",
    ],
)
def test_known_zero_rejects_conflicting_amounts(text: str) -> None:
    assert not _match_string_token("known_zero", text, [])


@pytest.mark.parametrize(
    "text",
    [
        "0",
        "0 VND",
        "0 đồng",
        "0đ",
        "Tháng 02/2026 đã xác nhận bằng 0 VNĐ (known_zero).",
        "Tổng của 17 bản ghi là 0 VND.",
        "Doanh thu 0 đồng trên 8 dòng dữ liệu.",
        "0 VND across 23 rows",
        "Không phát sinh thêm.",
        "Không có doanh thu",
        "known_zero",
    ],
)
def test_known_zero_accepts_zero_amounts_and_phrases(text: str) -> None:
    assert _match_string_token("known_zero", text, [])


def test_known_zero_evidence_cannot_override_a_conflicting_amount() -> None:
    evidence = EvidenceItem(
        evidence_id="EV_BI_status",
        run_id="run_status",
        agent="bi",
        tool="aggregate_metric",
        source_ref="bi:sales",
        source_version="v1",
        value="known_zero",
    )
    assert _match_string_token("known_zero", "Đã xác nhận.", [evidence])
    assert not _match_string_token("known_zero", "Không phát sinh ngoài 75 VND.", [evidence])


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("cash", "cashless"),
        ("card", "discard"),
        ("cash", "đcash"),
        ("card", "card2"),
        ("card", "thẻ_ảo"),
        ("bank_transfer", "chuyển khoảnđ"),
        ("e_wallet", "myE-wallet"),
        ("known_zero", "unknown_zero"),
    ],
)
def test_synonyms_reject_fragments_of_words(key: str, text: str) -> None:
    assert not _match_string_token(key, text, [])


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("cash", "Paid in CASH today"),
        ("card", "(Card)."),
        ("bank_transfer", "Chọn chuyển   khoản!"),
        ("e_wallet", "Ví điện tử, tiền mặt"),
        ("gte_total_ewallet_balance", "Số dư lớn hơn hoặc bằng tổng số tiền."),
        ("gte_total_ewallet_balance", "x>=5"),
        ("gte_total_ewallet_balance", "x≥5"),
        ("<=", "x<=5"),
        ("≤", "x≤5"),
    ],
)
def test_tokens_allow_word_boundaries_and_adjacent_operators(key: str, text: str) -> None:
    assert _match_string_token(key, text, [])


@pytest.mark.parametrize(
    ("expected", "text"),
    [
        ("0.5", "0.5 days"),
        ("0.5", "0.5 VND"),
        ("0.5", "0,5%"),
        ("0.5", "1/2 ngày"),
        ("0.5", "một phần hai tháng"),
        ("2", "2 tháng"),
        ("8", "8 dòng"),
        ("3000", "3 nghìn đồng"),
    ],
)
def test_ratio_rejects_numbers_with_units(expected: str, text: str) -> None:
    assert not _match_number(Decimal(expected), "ratio", text)


def test_ratio_does_not_read_day_and_month_as_a_fraction() -> None:
    assert not _match_number(Decimal("0.5"), "ratio", "Ngày 1/2/2026")


@pytest.mark.parametrize(
    "text", ["0.5", "0,5", "1 / 2", "một phần hai", "mot phan hai", "Trong 3 ngày, tỷ lệ là 0.5"]
)
def test_ratio_accepts_dimensionless_halves(text: str) -> None:
    assert _match_number(Decimal("0.5"), "ratio", text)


def test_ratio_filter_preserves_other_number_matches() -> None:
    assert _match_number(Decimal(2), "ratio", "Tỷ lệ là 2")
    assert _match_number(Decimal("0.5"), "vnd", "0.5 VND")
    assert _match_number(Decimal("0.5"), "percent", "0.5%")
    assert _match_number(Decimal(50), "%", "50%", rubric_version="v3")
