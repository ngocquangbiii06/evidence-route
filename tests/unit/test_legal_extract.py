"""Unit tests for deterministic legal span extraction and boolean condition polarity."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from evidence_route.contracts import EvidenceItem, ExtractedLegalSpan
from evidence_route.legal.extract import extract_legal_spans
from evidence_route.legal.polarity import evaluate_legal_condition_polarity
from evidence_route.legal.validation import LEGAL_SOURCE_VERSION, make_legal_evidence_id

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGAL_CHUNKS_PATH = REPO_ROOT / "data" / "replay" / "legal_chunks.json"


def _load_corpus_by_ref() -> dict[str, dict[str, str]]:
    raw = json.loads(LEGAL_CHUNKS_PATH.read_text(encoding="utf-8"))
    return {p["ref"]: p for p in raw["passages"]}


def _make_legal_ev(ref: str, quote: str) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=make_legal_evidence_id(ref, quote),
        run_id="run_extract_test",
        agent="legal",
        tool="legal_lookup",
        source_ref=ref,
        source_version=LEGAL_SOURCE_VERSION,
        value=ref,
        unit=None,
        quote=quote,
    )


def test_extracts_vnd_limits_percentages_multipliers_and_ratios_without_structural_noise() -> None:
    corpus = _load_corpus_by_ref()
    refs = [
        "V76:Điều 26 khoản 1",
        "V76:Điều 26 khoản 3",
        "L91:Điều 8 khoản 3",
        "L91:Điều 8 khoản 4",
        "L91:Điều 8 khoản 5",
        "L91:Điều 8 khoản 6",
        "L91:Điều 20 khoản 3",
    ]
    items = [_make_legal_ev(r, corpus[r]["quote"]) for r in refs]
    original_quotes = [ev.quote for ev in items]

    spans = extract_legal_spans(items)
    assert all(isinstance(s, ExtractedLegalSpan) for s in spans)

    # Caller quotes stay verbatim and every quote_span is a verbatim substring of its source quote.
    assert [ev.quote for ev in items] == original_quotes
    quote_by_eid = {ev.evidence_id: ev.quote or "" for ev in items}
    for span in spans:
        assert span.quote_span in quote_by_eid[span.evidence_id]

    by_ref: dict[str, list[tuple[Decimal | str, str | None]]] = {}
    for span in spans:
        by_ref.setdefault(span.source_ref, []).append((span.value, span.unit))

    assert (Decimal("100000000"), "VND") in by_ref["V76:Điều 26 khoản 1"]
    assert (Decimal("300000000"), "VND") in by_ref["V76:Điều 26 khoản 3"]
    assert (Decimal("10"), "times") in by_ref["L91:Điều 8 khoản 3"]
    assert (Decimal("5"), "percent") in by_ref["L91:Điều 8 khoản 4"]
    assert (Decimal("3000000000"), "VND") in by_ref["L91:Điều 8 khoản 5"]
    assert (Decimal("0.5"), "ratio") in by_ref["L91:Điều 8 khoản 6"]
    assert (Decimal("1"), "times") in by_ref["L91:Điều 20 khoản 3"]

    # Structural numbers (Điều 25, khoản 2, khoản 5, Điều 22, 01 khách hàng) MUST NOT be extracted.
    for ref in refs:
        values = {val for val, _ in by_ref.get(ref, [])}
        assert Decimal("25") not in values
        assert Decimal("22") not in values


def test_extracts_durations_business_days_monthly_day_ages_and_statutory_dates() -> None:
    corpus = _load_corpus_by_ref()
    refs = [
        "L91:Điều 23 khoản 1",  # 72 giờ
        "L91:Điều 20 khoản 2",  # 60 ngày
        "V76:Điều 28 khoản 3",  # 30 ngày
        "V76:Điều 4 khoản 2",  # 15 ngày làm việc
        "V76:Điều 41 khoản 3",  # 20 ngày làm việc, 10 ngày làm việc
        "V76:Điều 45 khoản 2",  # 15 ngày làm việc, 03 tháng
        "V76:Điều 32 khoản 3",  # 01 tháng
        "L91:Điều 22 khoản 1",  # 06 tháng
        "L91:Điều 38 khoản 2",  # 05 năm
        "L91:Điều 24 khoản 2",  # 07 tuổi
        "V76:Điều 30 khoản 2",  # ngày 10 hàng tháng
        "V76:Điều 52 khoản 1",  # ngày 17 tháng 7 năm 2024
        "V76:Điều 53 khoản 1",  # ngày 01 tháng 10 năm 2024, ngày 01 tháng 01 năm 2026
        "L91:Điều 38 khoản 1",  # ngày 01 tháng 01 năm 2026
    ]
    items = [_make_legal_ev(r, corpus[r]["quote"]) for r in refs]
    spans = extract_legal_spans(items)

    by_ref: dict[str, list[tuple[Decimal | str, str | None]]] = {}
    for span in spans:
        by_ref.setdefault(span.source_ref, []).append((span.value, span.unit))

    assert (Decimal("72"), "hours") in by_ref["L91:Điều 23 khoản 1"]
    assert (Decimal("60"), "days") in by_ref["L91:Điều 20 khoản 2"]
    assert (Decimal("30"), "days") in by_ref["V76:Điều 28 khoản 3"]
    assert (Decimal("15"), "business_days") in by_ref["V76:Điều 4 khoản 2"]
    assert (Decimal("15"), "days") not in by_ref["V76:Điều 4 khoản 2"]

    assert (Decimal("20"), "business_days") in by_ref["V76:Điều 41 khoản 3"]
    assert (Decimal("10"), "business_days") in by_ref["V76:Điều 41 khoản 3"]
    v41_spans = [s for s in spans if s.source_ref == "V76:Điều 41 khoản 3"]
    assert any(
        s.value == Decimal("20") and "Cục Công nghệ thông tin" in s.subject for s in v41_spans
    )
    assert any(
        s.value == Decimal("10") and "Cục Phòng, chống rửa tiền" in s.subject for s in v41_spans
    )
    # Document number 52/2024/NĐ-CP and Điều 24 / khoản 2 in V76:Điều 41 khoản 3 must be masked.
    v41_vals = {val for val, _ in by_ref["V76:Điều 41 khoản 3"]}
    assert Decimal("52") not in v41_vals
    assert Decimal("24") not in v41_vals

    assert (Decimal("15"), "business_days") in by_ref["V76:Điều 45 khoản 2"]
    assert (Decimal("3"), "months") in by_ref["V76:Điều 45 khoản 2"]
    assert (Decimal("1"), "months") in by_ref["V76:Điều 32 khoản 3"]
    assert (Decimal("6"), "months") in by_ref["L91:Điều 22 khoản 1"]
    assert (Decimal("5"), "years") in by_ref["L91:Điều 38 khoản 2"]
    assert (Decimal("7"), "years") in by_ref["L91:Điều 24 khoản 2"]
    assert (Decimal("10"), "day_of_month") in by_ref["V76:Điều 30 khoản 2"]
    assert (Decimal("10"), "days") not in by_ref["V76:Điều 30 khoản 2"]

    assert ("2024-07-17", "date") in by_ref["V76:Điều 52 khoản 1"]
    # Must NOT leak month 7 or year 2024 as separate durations.
    assert (Decimal("7"), "months") not in by_ref["V76:Điều 52 khoản 1"]
    assert ("2024-10-01", "date") in by_ref["V76:Điều 53 khoản 1"]
    assert ("2026-01-01", "date") in by_ref["V76:Điều 53 khoản 1"]
    assert ("2026-01-01", "date") in by_ref["L91:Điều 38 khoản 1"]


def test_extract_legal_spans_skips_non_legal_and_empty_quotes() -> None:
    bi_item = EvidenceItem(
        evidence_id="EV_BI_rev_2025",
        run_id="run_1",
        agent="bi",
        tool="aggregate_metric",
        source_ref="sales_vnd.csv",
        source_version="v1",
        value=Decimal("84000000000"),
        unit="VND",
        quote="Tổng doanh thu 84 tỷ đồng",
    )
    empty_legal = EvidenceItem(
        evidence_id="EV_RAG_empty1234",
        run_id="run_1",
        agent="legal",
        tool="legal_lookup",
        source_ref="V76:Điều 1",
        source_version=LEGAL_SOURCE_VERSION,
        value="V76:Điều 1",
        quote=None,
    )
    assert extract_legal_spans([bi_item, empty_legal]) == []


def test_extract_legal_spans_masks_document_numbers_and_appendix_refs() -> None:
    quote = (
        "Theo Thông tư số 40/2024/TT-NHNN (76/VBHN-NHNN), Luật số 91/2025/QH15 và "
        "Nghị định số 52/2024/NĐ-CP, báo cáo theo Phụ lục số 01 và Phụ lục 02 "
        "quy định tại Điều 30 khoản 2 điểm a phải nộp chậm nhất ngày 10 hàng tháng."
    )
    ev = _make_legal_ev("V76:Điều 30 khoản 2", quote)
    spans = extract_legal_spans([ev])
    assert len(spans) == 1
    assert spans[0].value == Decimal("10")
    assert spans[0].unit == "day_of_month"
    assert spans[0].quote_span == "ngày 10 hàng tháng"
    assert ev.quote == quote


@pytest.mark.parametrize(
    ("ref", "query", "expected"),
    [
        (
            "V76:Điều 25 khoản 5",
            "Nhờ tổ chức cung ứng ví nhận tiền mặt để nạp tiền mặt vào ví có được không?",
            False,
        ),
        (
            "V76:Điều 25 khoản 5",
            "Khách hàng có được rút tiền mặt từ ví điện tử tại tổ chức cung ứng không?",
            False,
        ),
        (
            "V76:Điều 25 khoản 5",
            "Tổ chức cung ứng ví điện tử có được phép cấp tín dụng cho khách hàng không?",
            False,
        ),
        (
            "V76:Điều 25 khoản 5",
            "Số dư trong ví điện tử có được trả lãi không?",
            False,
        ),
        (
            "V76:Điều 26 khoản 3",
            "Nhóm thanh toán thiết yếu 300 triệu/tháng có bao gồm khoản trả nợ quá hạn "
            "cho tổ chức tín dụng hay không?",
            True,
        ),
        (
            "L91:Điều 20 khoản 6",
            "Doanh nghiệp lưu trữ dữ liệu cá nhân của chính người lao động của mình trên "
            "dịch vụ điện toán đám mây (cloud) có thuộc trường hợp không phải đánh giá "
            "tác động chuyển dữ liệu cá nhân xuyên biên giới không?",
            True,
        ),
        (
            "L91:Điều 38 khoản 3",
            "Một doanh nghiệp siêu nhỏ trực tiếp xử lý dữ liệu cá nhân nhạy cảm của khách hàng "
            "thì có được miễn thực hiện quy định về hồ sơ đánh giá tác động xử lý dữ liệu cá nhân "
            "(Điều 21, Điều 22) như các hộ kinh doanh thông thường không?",
            False,
        ),
    ],
)
def test_evaluate_legal_condition_polarity_core_rules(
    ref: str,
    query: str,
    expected: bool,
) -> None:
    corpus = _load_corpus_by_ref()
    quote = corpus[ref]["quote"]
    assert evaluate_legal_condition_polarity(query, ref, quote) is expected


def test_evaluate_legal_condition_polarity_returns_none_when_underspecified_or_non_boolean() -> (
    None
):
    corpus = _load_corpus_by_ref()
    # Missing enterprise size / carve-out premises -> must NOT guess.
    assert (
        evaluate_legal_condition_polarity(
            "Doanh nghiệp tôi có được miễn lập hồ sơ đánh giá tác động "
            "xử lý dữ liệu cá nhân không?",
            "L91:Điều 38 khoản 3",
            corpus["L91:Điều 38 khoản 3"]["quote"],
        )
        is None
    )
    # Pure numeric/date question (non-boolean) -> None.
    assert (
        evaluate_legal_condition_polarity(
            "Tổng hạn mức tối đa của nhóm thanh toán thiết yếu là bao nhiêu một tháng?",
            "V76:Điều 26 khoản 3",
            corpus["V76:Điều 26 khoản 3"]["quote"],
        )
        is None
    )
    # Empty quote -> None.
    assert (
        evaluate_legal_condition_polarity("Có được trả lãi không?", "V76:Điều 25 khoản 5", "")
        is None
    )

    # Non-included commercial item in V76:Điều 26 khoản 3 enumerated list -> False.
    assert (
        evaluate_legal_condition_polarity(
            "Nhóm thanh toán thiết yếu 300 triệu có bao gồm mua sắm đồ nội thất "
            "thương mại hay không?",
            "V76:Điều 26 khoản 3",
            corpus["V76:Điều 26 khoản 3"]["quote"],
        )
        is False
    )

    # Micro-enterprise explicitly negating all carve-out triggers -> True (exempt).
    assert (
        evaluate_legal_condition_polarity(
            "Doanh nghiệp siêu nhỏ không kinh doanh dịch vụ xử lý dữ liệu cá nhân, "
            "không trực tiếp xử lý dữ liệu cá nhân nhạy cảm và không xử lý dữ liệu "
            "của số lượng lớn chủ thể thì có được miễn thực hiện Điều 21, Điều 22 không?",
            "L91:Điều 38 khoản 3",
            corpus["L91:Điều 38 khoản 3"]["quote"],
        )
        is True
    )


def test_extract_legal_spans_full_corpus_count_and_age_years_unit() -> None:
    raw = json.loads(LEGAL_CHUNKS_PATH.read_text(encoding="utf-8"))["passages"]
    items = [_make_legal_ev(p["ref"], p["quote"]) for p in raw]
    spans = extract_legal_spans(items)
    assert len(spans) == 73
    age_spans = [(s.source_ref, s.value, s.unit) for s in spans if "tuổi" in s.quote_span.lower()]
    assert ("L91:Điều 24 khoản 2", Decimal("7"), "years") in age_spans
    assert ("V76:Điều 18 khoản 2", Decimal("14"), "years") in age_spans
    assert ("V76:Điều 21 khoản 2", Decimal("14"), "years") in age_spans
    assert ("V76:Điều 28 khoản 1", Decimal("18"), "years") in age_spans


@pytest.mark.parametrize(
    ("ref", "query", "expected"),
    [
        # a. Article-level prohibited acts (L91:Điều 7)
        ("L91:Điều 7 khoản 6", "Có được mua, bán dữ liệu cá nhân theo L91 không?", False),
        (
            "L91:Điều 7 khoản 6",
            "Hành vi mua, bán dữ liệu cá nhân có bị nghiêm cấm theo L91 không?",
            True,
        ),
        (
            "L91:Điều 7 khoản 2",
            "Hành vi cản trở hoạt động bảo vệ dữ liệu cá nhân có bị cấm không?",
            True,
        ),
        (
            "L91:Điều 7 khoản 7",
            "Có được phép chiếm đoạt, cố ý làm lộ dữ liệu cá nhân không?",
            False,
        ),
        # b. General statutory prohibitions / non-equivalence / non-application
        (
            "V76:Điều 17 khoản 3",
            "Tổ chức cung ứng dịch vụ ví điện tử có được mở ví điện tử cho chính mình không?",
            False,
        ),
        (
            "V76:Điều 24 khoản 3",
            "Khách hàng có được sử dụng ví điện tử khi chưa liên kết tài khoản đồng Việt Nam "
            "hoặc thẻ ghi nợ không?",
            False,
        ),
        (
            "V76:Điều 25 khoản 3",
            "Khách hàng có được sử dụng ví điện tử để rửa tiền, lừa đảo không?",
            False,
        ),
        (
            "V76:Điều 27 khoản 2",
            "Có được dùng chung tài khoản đảm bảo thanh toán cho dịch vụ ví điện tử và "
            "dịch vụ hỗ trợ thu hộ, chi hộ không?",
            False,
        ),
        (
            "V76:Điều 39 khoản 2",
            "Tổ chức cung ứng trung gian thanh toán có được phép thấu chi trên tài khoản "
            "đảm bảo thanh toán không?",
            False,
        ),
        (
            "V76:Điều 26 khoản 1",
            "Hạn mức 100 triệu đồng/tháng có áp dụng đối với ví điện tử cá nhân của "
            "đơn vị chấp nhận thanh toán không?",
            False,
        ),
        (
            "L91:Điều 9 khoản 4",
            "Theo L91, sự im lặng hoặc không phản hồi có được coi là sự đồng ý không?",
            False,
        ),
        (
            "L91:Điều 10 khoản 4",
            "Yêu cầu rút lại sự đồng ý có áp dụng đối với hoạt động xử lý dữ liệu cá nhân "
            "trước thời điểm yêu cầu không?",
            False,
        ),
        (
            "L91:Điều 14 khoản 4",
            "Cơ quan, tổ chức có được cố ý khôi phục trái phép dữ liệu cá nhân đã bị "
            "xóa, hủy không?",
            False,
        ),
        (
            "L91:Điều 14 khoản 6",
            "Có được tái nhận dạng dữ liệu cá nhân sau khi đã được khử nhận dạng không?",
            False,
        ),
        (
            "L91:Điều 17 khoản 2",
            "Việc chuyển giao dữ liệu cá nhân theo khoản 1 Điều 17 có thu phí có được xác định "
            "là mua, bán dữ liệu cá nhân không?",
            False,
        ),
        (
            "L91:Điều 26 khoản 2",
            "Tổ chức trong lĩnh vực sức khỏe có được cung cấp dữ liệu sức khỏe cho công ty "
            "bảo hiểm nhân thọ khi chưa có yêu cầu bằng văn bản không?",
            False,
        ),
        (
            "L91:Điều 27 khoản 1",
            "Có được sử dụng thông tin tín dụng để chấm điểm, xếp hạng tín dụng khi chưa có "
            "sự đồng ý của chủ thể dữ liệu không?",
            False,
        ),
        (
            "L91:Điều 28 khoản 6",
            "Tổ chức kinh doanh dịch vụ quảng cáo có được thuê lại tổ chức khác thực hiện "
            "toàn bộ dịch vụ quảng cáo có sử dụng dữ liệu cá nhân không?",
            False,
        ),
        (
            "L91:Điều 29 khoản 2",
            "Mạng xã hội và dịch vụ truyền thông trực tuyến có được yêu cầu người dùng chụp ảnh "
            "căn cước công dân làm yếu tố xác thực tài khoản không?",
            False,
        ),
        (
            "L91:Điều 29 khoản 5",
            "Mạng xã hội có được nghe lén, ghi âm cuộc gọi hoặc đọc tin nhắn văn bản khi chưa "
            "có sự đồng ý của chủ thể dữ liệu không?",
            False,
        ),
        (
            "L91:Điều 31 khoản 3",
            "Có được theo dõi định vị qua thẻ RFID khi chưa có sự đồng ý của chủ thể "
            "dữ liệu không?",
            False,
        ),
        (
            "L91:Điều 2 khoản 1",
            "Dữ liệu cá nhân sau khi khử nhận dạng có còn là dữ liệu cá nhân không?",
            False,
        ),
        # c. Without-consent cases (L91:Điều 19 khoản 1, L91:Điều 32 khoản 1)
        (
            "L91:Điều 19 khoản 1",
            "Có được xử lý dữ liệu cá nhân mà không cần sự đồng ý để bảo vệ tính mạng, sức khỏe "
            "trong trường hợp cấp bách không?",
            True,
        ),
        (
            "L91:Điều 19 khoản 1",
            "Xử lý dữ liệu cá nhân để bảo vệ tính mạng, sức khỏe trong trường hợp cấp bách "
            "có cần sự đồng ý của chủ thể dữ liệu không?",
            False,
        ),
        (
            "L91:Điều 32 khoản 1",
            "Có được ghi âm, ghi hình tại hội nghị, hội thảo công cộng không làm tổn hại danh dự "
            "mà không cần sự đồng ý không?",
            True,
        ),
        (
            "L91:Điều 32 khoản 1",
            "Ghi hình tại sự kiện thi đấu thể thao, biểu diễn nghệ thuật công cộng có cần sự "
            "đồng ý của chủ thể dữ liệu không?",
            False,
        ),
        # d. Direct exemptions (L91:Điều 21 khoản 6, L91:Điều 39)
        (
            "L91:Điều 21 khoản 6",
            "Cơ quan nhà nước có thẩm quyền có được miễn thực hiện đánh giá tác động xử lý "
            "dữ liệu cá nhân không?",
            True,
        ),
        (
            "L91:Điều 21 khoản 6",
            "Cơ quan nhà nước có thẩm quyền có phải lập hồ sơ đánh giá tác động xử lý "
            "dữ liệu cá nhân không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân đã có sự đồng ý theo Nghị định 13/2023/NĐ-CP "
            "có phải xin đồng ý lại không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 2",
            "Hồ sơ đánh giá tác động đã nộp theo Nghị định 13/2023/NĐ-CP có tiếp tục được "
            "sử dụng không?",
            True,
        ),
        # e. Permitted-use lists and user-choice clauses
        (
            "V76:Điều 25 khoản 2",
            "Chủ ví điện tử có được sử dụng ví điện tử để chuyển tiền đến ví điện tử khác "
            "ngoài hệ thống không?",
            True,
        ),
        (
            "V76:Điều 27 khoản 3",
            "Tổ chức cung ứng ví điện tử có được rút tiền phí khấu trừ từ tài khoản đảm bảo "
            "thanh toán không?",
            True,
        ),
        (
            "L91:Điều 16 khoản 2",
            "Có được công khai dữ liệu cá nhân để thực hiện nghĩa vụ theo hợp đồng không?",
            True,
        ),
        (
            "L91:Điều 29 khoản 3",
            "Mạng xã hội có phải cung cấp lựa chọn cho phép người dùng từ chối cookies không?",
            True,
        ),
        (
            "L91:Điều 29 khoản 4",
            "Mạng xã hội có phải cung cấp lựa chọn không theo dõi (do not track) không?",
            True,
        ),
        (
            "L91:Điều 29 khoản 4",
            "Mạng xã hội có được theo dõi hoạt động người dùng khi chưa có sự đồng ý không?",
            False,
        ),
        # f. Carve-outs (L91:Điều 38 khoản 2-3)
        (
            "L91:Điều 38 khoản 2",
            "Doanh nghiệp nhỏ chỉ xử lý dữ liệu thông thường nội bộ có được miễn thực hiện "
            "Điều 21, Điều 22 không?",
            True,
        ),
        (
            "L91:Điều 38 khoản 2",
            "Doanh nghiệp khởi nghiệp không thuộc diện kinh doanh dịch vụ xử lý dữ liệu, "
            "không xử lý dữ liệu nhạy cảm hay số lượng lớn có phải lập DPIA không?",
            False,
        ),
        (
            "L91:Điều 38 khoản 2",
            "Doanh nghiệp khởi nghiệp không kinh doanh dịch vụ xử lý dữ liệu nhưng trực tiếp "
            "xử lý dữ liệu cá nhân nhạy cảm có được miễn lập DPIA không?",
            False,
        ),
        (
            "L91:Điều 38 khoản 3",
            "Hộ kinh doanh chỉ xử lý dữ liệu cá nhân thông thường nội bộ có được miễn thực hiện "
            "Điều 21, Điều 22 không?",
            True,
        ),
    ],
)
def test_evaluate_legal_condition_polarity_generalized_v76_and_l91(
    ref: str,
    query: str,
    expected: bool,
) -> None:
    corpus = _load_corpus_by_ref()
    assert evaluate_legal_condition_polarity(query, ref, corpus[ref]["quote"]) is expected


@pytest.mark.parametrize(
    ("ref", "query"),
    [
        (
            "L91:Điều 29 khoản 5",
            "Mạng xã hội và dịch vụ truyền thông trực tuyến có được yêu cầu người dùng chụp ảnh "
            "căn cước công dân làm yếu tố xác thực tài khoản không?",
        ),
        (
            "V76:Điều 25 khoản 6",
            "Mạng xã hội và dịch vụ truyền thông trực tuyến có được yêu cầu người dùng chụp ảnh "
            "căn cước công dân làm yếu tố xác thực tài khoản không?",
        ),
        (
            "V76:Điều 24 khoản 3",
            "Khách hàng có được sử dụng ví điện tử khi đã liên kết tài khoản ngân hàng không?",
        ),
        (
            "V76:Điều 25 khoản 2",
            "Chủ ví điện tử có được rút tiền mặt từ ví điện tử không?",
        ),
        (
            "L91:Điều 7 khoản 6",
            "Chuyển giao dữ liệu cá nhân có thu phí theo Điều 17 có bị coi là mua bán "
            "dữ liệu không?",
        ),
        (
            "L91:Điều 20 khoản 6",
            "Cơ quan nhà nước có thẩm quyền có được miễn thực hiện đánh giá tác động xử lý "
            "dữ liệu cá nhân không?",
        ),
        (
            "L91:Điều 38 khoản 2",
            "Hộ kinh doanh chỉ xử lý dữ liệu thông thường nội bộ có được miễn thực hiện "
            "Điều 21, Điều 22 không?",
        ),
    ],
)
def test_evaluate_legal_condition_polarity_returns_none_on_unrelated_passages(
    ref: str,
    query: str,
) -> None:
    corpus = _load_corpus_by_ref()
    assert evaluate_legal_condition_polarity(query, ref, corpus[ref]["quote"]) is None


@pytest.mark.parametrize(
    ("ref", "query", "expected"),
    [
        # L91:Điều 21 khoản 6 — competent vs non-competent state agency.
        (
            "L91:Điều 21 khoản 6",
            "Cơ quan nhà nước có thẩm quyền có được miễn thực hiện đánh giá tác động xử lý "
            "dữ liệu cá nhân không?",
            True,
        ),
        (
            "L91:Điều 21 khoản 6",
            "Cơ quan nhà nước không có thẩm quyền có được miễn thực hiện đánh giá tác động xử lý "
            "dữ liệu cá nhân không?",
            False,
        ),
        (
            "L91:Điều 21 khoản 6",
            "Cơ quan nhà nước không có thẩm quyền có phải lập hồ sơ đánh giá tác động xử lý "
            "dữ liệu cá nhân không?",
            True,
        ),
        (
            "L91:Điều 21 khoản 6",
            "Cơ quan nhà nước vượt quá thẩm quyền có được miễn thực hiện đánh giá tác động xử lý "
            "dữ liệu cá nhân không?",
            False,
        ),
        # L91:Điều 20 khoản 6 — exemption list point requiring "có thẩm quyền".
        (
            "L91:Điều 20 khoản 6",
            "Việc chuyển dữ liệu cá nhân xuyên biên giới của cơ quan nhà nước có thẩm quyền "
            "có được miễn đánh giá tác động không?",
            True,
        ),
        (
            "L91:Điều 20 khoản 6",
            "Việc chuyển dữ liệu cá nhân xuyên biên giới của cơ quan nhà nước không có thẩm quyền "
            "có được miễn đánh giá tác động không?",
            False,
        ),
        (
            "L91:Điều 20 khoản 6",
            "Việc chuyển dữ liệu cá nhân xuyên biên giới của cơ quan nhà nước ngoài thẩm quyền "
            "có phải thực hiện đánh giá tác động không?",
            True,
        ),
        # L91:Điều 39 khoản 1 — prior consent NOT obtained under Decree 13/2023.
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân chưa có sự đồng ý theo Nghị định 13/2023/NĐ-CP "
            "có được tiếp tục thực hiện mà không phải xin đồng ý lại không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân không được đồng ý theo Nghị định 13/2023/NĐ-CP "
            "có phải xin đồng ý lại không?",
            True,
        ),
        # L91:Điều 39 khoản 2 — prior DPIA NOT filed under Decree 13/2023.
        (
            "L91:Điều 39 khoản 2",
            "Doanh nghiệp chưa nộp hồ sơ đánh giá tác động theo Nghị định 13/2023/NĐ-CP "
            "có được tiếp tục sử dụng và miễn lập hồ sơ không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 2",
            "Doanh nghiệp chưa lập hồ sơ đánh giá tác động theo Nghị định 13/2023/NĐ-CP "
            "có phải lập hồ sơ theo L91 không?",
            True,
        ),
    ],
)
def test_negated_eligibility_conditions_guard_legal_exemptions(
    ref: str,
    query: str,
    expected: bool,
) -> None:
    corpus = _load_corpus_by_ref()
    assert evaluate_legal_condition_polarity(query, ref, corpus[ref]["quote"]) is expected


@pytest.mark.parametrize(
    ("ref", "query", "expected"),
    [
        # L91:Điều 39 khoản 1 — emphatic negated prior consent adverbs.
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân chưa từng có sự đồng ý của chủ thể dữ liệu "
            "theo Nghị định 13/2023 có được miễn xin đồng ý lại không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân chưa từng có sự đồng ý của chủ thể dữ liệu "
            "theo Nghị định 13/2023 có được tiếp tục thực hiện không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân chưa từng có sự đồng ý của chủ thể dữ liệu "
            "theo Nghị định 13/2023 có cần xin đồng ý lại không?",
            True,
        ),
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân chưa hề xin sự đồng ý của chủ thể dữ liệu "
            "theo Nghị định 13/2023 có được tiếp tục thực hiện không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân không hề lấy sự đồng ý của chủ thể dữ liệu "
            "theo Nghị định 13/2023 có cần xin đồng ý lại không?",
            True,
        ),
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân chưa bao giờ có sự đồng ý của chủ thể dữ liệu "
            "theo Nghị định 13/2023 có phải xin đồng ý lại không?",
            True,
        ),
        # L91:Điều 39 khoản 2 — emphatic negated prior DPIA adverbs.
        (
            "L91:Điều 39 khoản 2",
            "Doanh nghiệp chưa từng nộp hồ sơ đánh giá tác động theo Nghị định 13/2023 "
            "có được tiếp tục sử dụng và miễn lập hồ sơ không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 2",
            "Doanh nghiệp chưa từng nộp hồ sơ đánh giá tác động theo Nghị định 13/2023 "
            "có phải lập lại hồ sơ không?",
            True,
        ),
        (
            "L91:Điều 39 khoản 2",
            "Doanh nghiệp chưa hề thực hiện đánh giá tác động theo Nghị định 13/2023 "
            "có được miễn lập hồ sơ không?",
            False,
        ),
        (
            "L91:Điều 39 khoản 2",
            "Doanh nghiệp không hề thực hiện đánh giá tác động theo Nghị định 13/2023 "
            "có phải lập lại hồ sơ không?",
            True,
        ),
        (
            "L91:Điều 39 khoản 2",
            "Doanh nghiệp chưa bao giờ lập hồ sơ đánh giá tác động theo Nghị định 13/2023 "
            "có phải lập lại hồ sơ không?",
            True,
        ),
        # L91:Điều 21 khoản 6 — emphatic negated competence adverbs.
        (
            "L91:Điều 21 khoản 6",
            "Cơ quan nhà nước chưa từng có thẩm quyền có được miễn thực hiện đánh giá tác động "
            "xử lý dữ liệu cá nhân không?",
            False,
        ),
        (
            "L91:Điều 21 khoản 6",
            "Cơ quan nhà nước không hề có thẩm quyền có phải lập hồ sơ đánh giá tác động "
            "xử lý dữ liệu cá nhân không?",
            True,
        ),
        # Positive Decree 13/2023 controls still return True for exemption.
        (
            "L91:Điều 39 khoản 1",
            "Hoạt động xử lý dữ liệu cá nhân đã có sự đồng ý của chủ thể dữ liệu "
            "theo Nghị định 13/2023/NĐ-CP có được miễn xin đồng ý lại không?",
            True,
        ),
        (
            "L91:Điều 39 khoản 2",
            "Doanh nghiệp đã nộp hồ sơ đánh giá tác động theo Nghị định 13/2023/NĐ-CP "
            "có được tiếp tục sử dụng và miễn lập hồ sơ không?",
            True,
        ),
    ],
)
def test_negated_prior_consent_dpia_and_competence_with_emphatic_adverbs(
    ref: str,
    query: str,
    expected: bool,
) -> None:
    corpus = _load_corpus_by_ref()
    assert evaluate_legal_condition_polarity(query, ref, corpus[ref]["quote"]) is expected
