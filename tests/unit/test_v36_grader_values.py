"""Regression tests for B12 at the eval_value_matcher_precision stage."""

from decimal import Decimal

import pytest

from eval.datasets.schema import EvalCase, RequiredFact
from eval.grade import grade_case
from eval.grade.values import _match_number, _match_string_token
from evidence_route.contracts import Claim, EvidenceItem, FinalResponse


@pytest.mark.parametrize(
    "text",
    [
        "10 VND",
        "500 đồng",
        "Chi phí là 10 VND, không phát sinh thêm",
        "Doanh thu bằng 0,75 triệu đồng",
        "known_zero nhưng số dư là -3 VNĐ",
        "0 VND và 12 VND",
        "known_zero nhưng tổng là 1",
        "2026 (known_zero)",
        "Trong quý 2 là 2026 VND (known_zero)",
        "Q1 1500 VND (known_zero)",
        "quý 3 4000,00 đồng (known_zero)",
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
        "Trạng thái quan sát là known_zero (0 dòng dữ liệu).",
        "Tổng cộng 17 bản ghi, không phát sinh doanh thu.",
        "Trong 3 tháng qua không có doanh thu (known_zero).",
        "Trong 5 ngày không phát sinh doanh thu.",
        "Không phát sinh thêm.",
        "Không có doanh thu",
        "known_zero",
    ],
)
def test_known_zero_accepts_zero_amounts_and_phrases(text: str) -> None:
    assert _match_string_token("known_zero", text, [])


@pytest.mark.parametrize("text", ["0 dòng dữ liệu", "17 bản ghi", "3 tháng", "10%"])
def test_units_alone_do_not_establish_known_zero(text: str) -> None:
    assert not _match_string_token("known_zero", text, [])


@pytest.fixture
def zero_evidence() -> EvidenceItem:
    return EvidenceItem(
        evidence_id="EV_BI_status",
        run_id="run_status",
        agent="bi",
        tool="aggregate_metric",
        source_ref="bi:sales",
        source_version="v1",
        value="known_zero",
    )


def test_known_zero_evidence_cannot_override_a_conflicting_amount(
    zero_evidence: EvidenceItem,
) -> None:
    assert _match_string_token("known_zero", "Đã xác nhận.", [zero_evidence])
    assert _match_string_token("known_zero", "Đã xác nhận trên 17 bản ghi.", [zero_evidence])
    assert not _match_string_token("known_zero", "Không phát sinh ngoài 75 VND.", [zero_evidence])


@pytest.mark.parametrize(
    "period", ["Q1/2026", "Q2-2026", "q3 2026", "Q4", "quý 1/2026", "quý 1 năm 2026", "QUÝ 4"]
)
def test_quarter_reference_is_not_an_amount(period: str) -> None:
    text = f"trong {period} là 0 VND (known_zero)"
    assert _match_string_token("known_zero", text, [])
    assert not _match_number(Decimal(2026), "vnd", text)


def test_grade_known_zero_with_quarter_and_grounded_amount(zero_evidence: EvidenceItem) -> None:
    case = EvalCase(
        case_id="dev_001",
        split="dev",
        scenario_id="quarterly_sales",
        scenario_family="bi_only",
        required_agents=["bi"],
        query="Doanh thu kênh EWallet khu vực Central trong Q1/2026?",
        expected_behavior="answer",
        required_facts=[
            RequiredFact(
                fact_id="status",
                description="Trạng thái quan sát",
                expected_value="known_zero",
                source_agent="bi",
            )
        ],
    )
    claim = Claim(
        claim_id="c1",
        kind="fact",
        text=(
            "Doanh thu kênh EWallet ở khu vực Central trong Q1/2026 là 0 VND "
            "(trạng thái quan sát: known_zero)."
        ),
        evidence_ids=[zero_evidence.evidence_id],
    )
    response = FinalResponse(status="answered", reason_code="ok", claims=[claim], trace_id="tr_1")
    assert grade_case(case, response, [], [zero_evidence]).task_success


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
