"""Deterministic Vietnamese clarification question and premise clause builders."""

from __future__ import annotations

import re
from collections.abc import Sequence

DEFAULT_CLARIFICATION_FALLBACK = (
    "Thiếu dữ kiện cần thiết để kết luận. Vui lòng cung cấp thêm thông tin làm rõ."
)

_PRIOR_YEAR_REVENUE_RE = re.compile(r"^prior_year_(\d{4})_revenue_vnd\Z")

_RECEIPT_PREMISE_TEMPLATES: dict[str, str] = {
    "payment_method": (
        "phương thức thanh toán dự kiến cho {receipt_label} (ví điện tử, chuyển khoản, thẻ "
        "hay tiền mặt) vì chứng từ không ghi nhận hình thức thanh toán (payment_method = null)"
    ),
    "receipt_total": (
        "tổng tiền, chiết khấu và VAT trên hóa đơn gốc (hoặc cung cấp ảnh rõ hơn) vì "
        "{receipt_label} đang ở trạng thái review (cảnh báo total_missing, thiếu tổng tiền) "
        "nên không thể tự suy đoán tổng cuối từ tạm tính"
    ),
}

_STATIC_PREMISE_CLAUSES: dict[str, str] = {
    "is_merchant_exempt": (
        "khách hàng là cá nhân sử dụng ví điện tử cá nhân hay ví của tổ chức, và có ký hợp "
        "đồng hoặc thỏa thuận làm đơn vị chấp nhận thanh toán (ĐVCNTT) thuộc diện miễn trừ "
        "hạn mức 100.000.000 VND/tháng theo V76 Điều 26 khoản 1 hay không"
    ),
    "monthly_prior_spend_vnd": (
        "tổng giá trị giao dịch ví điện tử đã thực hiện trước đó (lũy kế trong cùng tháng) "
        "tại cùng tổ chức cung ứng ví điện tử để so sánh với hạn mức 100.000.000 VND/tháng "
        "theo V76 Điều 26 khoản 1 (hoặc hạn mức 300.000.000 VND/tháng theo V76 Điều 26 "
        "khoản 3 đối với nhóm dịch vụ thiết yếu/đặc thù như điện, nước, học phí, viện phí)"
    ),
    "is_essential_service": (
        "giao dịch này có thuộc nhóm dịch vụ thiết yếu/đặc thù (viện phí, học phí, điện, "
        "nước, viễn thông, dịch vụ công...) áp dụng hạn mức bổ sung 300.000.000 VND/tháng "
        "theo V76 Điều 26 khoản 3 hay là hàng hóa, dịch vụ thông thường áp dụng hạn mức "
        "100.000.000 VND/tháng theo V76 Điều 26 khoản 1"
    ),
    "prior_year_2026_revenue_vnd": (
        "bổ sung doanh thu cả năm 2026 (hoặc xác nhận đánh giá theo năm vi phạm là năm 2026 "
        "sử dụng doanh thu năm 2025), vì theo L91 Điều 8 khoản 4-5 mức phạt tiền tối đa là "
        "5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng) nhưng dữ liệu BI hiện chỉ "
        "phủ đến trước 2026-04-01 nên chưa có đủ doanh thu trọn năm 2026"
    ),
    "prior_year_2024_revenue_vnd": (
        "bổ sung doanh thu trọn năm 2024 (năm trước liền kề cho vi phạm năm 2025), vì dữ liệu "
        "BI hiện chỉ bắt đầu từ 2025-01-01 nên chưa có doanh thu năm 2024; theo L91 Điều 8 "
        "khoản 4-5 mức phạt tiền tối đa là 5% doanh thu năm trước liền kề và chỉ áp mức "
        "3 tỷ đồng theo khoản 5 khi không có doanh thu năm trước liền kề hoặc mức 5% thấp hơn "
        "3 tỷ đồng"
    ),
    "prior_year_revenue_vnd": (
        "doanh thu trọn năm của năm trước liền kề, vì theo L91 Điều 8 khoản 4-5 mức phạt "
        "tiền tối đa là 5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng theo khoản 5)"
    ),
    "violation_year": (
        "năm xảy ra hành vi vi phạm (năm vi phạm) để xác định đúng doanh thu của năm trước "
        "liền kề theo L91 Điều 8 khoản 4-5 (5% doanh thu năm trước liền kề, tối thiểu "
        "3 tỷ đồng)"
    ),
    "entity_scope": (
        "phạm vi tổ chức bị xử phạt (toàn công ty hay một đơn vị/phân khúc cụ thể theo khu "
        "vực, kênh hoặc sản phẩm) để chọn đúng doanh thu trong dữ liệu BI"
    ),
    "bi_period_year": (
        "tháng/quý và năm cụ thể của kỳ dữ liệu BI cần xem (ví dụ năm 2025 hay năm 2026 trong "
        "phạm vi đã xác nhận từ 2025-01-01 đến trước 2026-04-01) để không tự chọn một năm khi "
        "kỳ thời gian còn mơ hồ"
    ),
    "bi_comparison_periods": (
        "hai kỳ (tháng, quý và năm cụ thể) cần so sánh vì mốc thời gian tương đối chưa xác "
        "định rõ; lưu ý dữ liệu BI chỉ phủ từ 2025-01-01 đến trước 2026-04-01 nên các kỳ "
        "sau thời điểm này không có dữ liệu"
    ),
    "bi_denominator_period": (
        "kỳ thời gian cụ thể của doanh thu dùng làm mẫu số (ví dụ tháng 01/2026, quý 1/2026 "
        "hay cả năm 2025 trong phạm vi 2025-01-01 đến trước 2026-04-01) để không tự chọn kỳ "
        "khi câu hỏi chưa nêu thời gian"
    ),
    "bi_denominator_scope": (
        "phạm vi doanh thu dùng làm mẫu số (toàn công ty hay một phân khúc cụ thể theo khu "
        "vực Region, kênh Channel hoặc sản phẩm Product)"
    ),
    "legal_notice_obligation": (
        "nghĩa vụ thông báo cụ thể và văn bản (V76 hay L91) áp dụng — ví dụ thông báo vi "
        "phạm bảo vệ dữ liệu cá nhân, thông báo khách hàng trước khi giấy tờ tùy thân hết "
        "hiệu lực, hay thông báo Ngân hàng Nhà nước trước khi cung ứng dịch vụ — để không tự "
        "chọn một thời hạn cụ thể khi chưa xác định đúng nghĩa vụ"
    ),
    "dpl_violation_type": (
        "loại hành vi vi phạm theo L91 Điều 8 (mua bán dữ liệu cá nhân theo khoản 3, chuyển "
        "dữ liệu cá nhân xuyên biên giới theo khoản 4 hay hành vi vi phạm khác theo khoản 5) "
        "vì mỗi loại có mức trần phạt tiền khác nhau"
    ),
    "dpl_violator_entity_type": (
        "chủ thể vi phạm là tổ chức hay cá nhân (cá nhân bằng một phần hai mức của tổ chức "
        "theo L91 Điều 8 khoản 6) và các số liệu cần thiết như khoản thu từ vi phạm hoặc "
        "doanh thu năm trước liền kề"
    ),
    "enterprise_size_type": (
        "loại hình, quy mô doanh nghiệp theo L91 Điều 38 khoản 2-3 đối với cả nghĩa vụ lập "
        "hồ sơ đánh giá tác động (Điều 21, Điều 22) và chỉ định bộ phận/nhân sự bảo vệ dữ "
        "liệu cá nhân (Điều 33 khoản 2): doanh nghiệp nhỏ, doanh nghiệp khởi nghiệp được "
        "quyền lựa chọn trong 05 năm; hộ kinh doanh, doanh nghiệp siêu nhỏ không phải thực "
        "hiện; hay doanh nghiệp khác"
    ),
    "sensitive_or_large_scale_data_activity": (
        "doanh nghiệp có thuộc các trường hợp loại trừ miễn trừ hay không (kinh doanh dịch "
        "vụ xử lý dữ liệu cá nhân, trực tiếp xử lý dữ liệu cá nhân nhạy cảm hoặc xử lý dữ "
        "liệu của số lượng lớn chủ thể)"
    ),
    "l91_child_age": (
        "độ tuổi của trẻ em (dưới 7 tuổi hay từ đủ 7 tuổi trở lên) và mục đích xử lý dữ "
        "liệu cá nhân (có nhằm công bố, tiết lộ thông tin về đời sống riêng tư, bí mật cá "
        "nhân hay không), vì theo L91 Điều 24 khoản 2 trẻ từ đủ 7 tuổi trở lên phải có sự "
        "đồng ý của cả trẻ em và người đại diện theo pháp luật"
    ),
    "v76_license_procedure_type": (
        "loại thủ tục hoặc bước xử lý hồ sơ Giấy phép trung gian thanh toán theo V76 "
        "(cấp mới, bổ sung/giải trình hồ sơ theo Điều 41; cấp lại khi hết thời hạn/bị mất "
        "theo Điều 42; sửa đổi, bổ sung nội dung Giấy phép theo Điều 43; thu hồi theo "
        "Điều 44; hay kiểm tra thực tế sau cấp phép theo Điều 45) vì mỗi thủ tục và bước "
        "có thời hạn khác nhau"
    ),
    "unattached_generic_receipt": (
        "đính kèm hóa đơn hoặc cung cấp mã hóa đơn hợp lệ vì hiện chưa có hóa đơn nào được "
        "đính kèm yêu cầu này"
    ),
}


def _dedupe_clean(items: Sequence[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in items:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result


def _clause_for_premise(key: str, *, receipt_label: str) -> str | None:
    if (static := _STATIC_PREMISE_CLAUSES.get(key)) is not None:
        return static
    if (template := _RECEIPT_PREMISE_TEMPLATES.get(key)) is not None:
        return template.format(receipt_label=receipt_label)
    year_match = _PRIOR_YEAR_REVENUE_RE.fullmatch(key)
    if year_match is not None:
        prior_year = year_match.group(1)
        return (
            f"doanh thu trọn năm {prior_year} (năm trước liền kề), vì theo L91 Điều 8 khoản 4-5 "
            "mức phạt tiền tối đa là 5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng "
            "theo khoản 5)"
        )
    return None


__all__ = ["DEFAULT_CLARIFICATION_FALLBACK"]
