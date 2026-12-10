"""Deterministic Vietnamese clarification question and premise clause builders."""

from __future__ import annotations

import re
from collections.abc import Sequence

DEFAULT_CLARIFICATION_FALLBACK = (
    "Thiếu dữ kiện cần thiết để kết luận. Vui lòng cung cấp thêm thông tin làm rõ?"
)

_RECEIPT_ID_RE = re.compile(r"^r[0-9]{4}\Z")
_SAFE_FIELD_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}\Z")
_PRIOR_YEAR_REVENUE_RE = re.compile(r"^prior_year_(\d{4})_revenue_vnd\Z")

_PREMISE_KEY_ALIASES: dict[str, str] = {
    "merchant_contract_exemption": "is_merchant_exempt",
    "is_merchant_contract_exempt": "is_merchant_exempt",
    "prior_monthly_spend_vnd": "monthly_prior_spend_vnd",
    "essential_service": "is_essential_service",
    "is_essential_service_category": "is_essential_service",
    "ewallet_service_category": "is_essential_service",
    "service_category": "is_essential_service",
}

_MISMATCH_FIELD_LABELS: dict[str, str] = {
    "subtotal": "Tạm tính",
    "total": "Tổng cộng",
    "discount": "Giảm giá",
    "vat": "VAT",
    "issued_at.date": "ngày phát hành (dd/mm)",
    "issued_date": "ngày phát hành (dd/mm)",
    "date": "ngày phát hành (dd/mm)",
    "payment_method": "hình thức thanh toán",
    "seller.tax_code": "mã số thuế (MST)",
    "tax_code": "mã số thuế (MST)",
    "seller.phone": "số điện thoại",
    "phone": "số điện thoại",
    "seller.name": "tên đơn vị bán",
    "seller_name": "tên đơn vị bán",
    "seller.address": "địa chỉ đơn vị bán",
    "address": "địa chỉ đơn vị bán",
    "items": "chi tiết hàng hóa",
    "items_sum": "tổng các dòng hàng hóa",
}

_DATE_MISMATCH_KEYS: frozenset[str] = frozenset({"issued_at.date", "issued_date", "date"})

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
    "receipt_total_review": (
        "số tiền cần thanh toán trên hóa đơn gốc (hoặc gửi ảnh chứng từ rõ nét hơn) vì "
        "{receipt_label} đang ở trạng thái review do số liệu cộng dòng và tổng tiền chưa "
        "được xác minh khớp"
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
    "provider_essential_cap": (
        "chính sách của tổ chức cung ứng ví có áp dụng mức trần bổ sung cho nhóm dịch vụ "
        "thiết yếu theo V76 Điều 26 khoản 3 đối với tài khoản này hay không"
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


def canonicalize_premise_key(key: str) -> str:
    """Normalize known premise key aliases onto their canonical premise key."""
    cleaned = key.strip()
    return _PREMISE_KEY_ALIASES.get(cleaned, cleaned)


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


def _dedupe_canonical(items: Sequence[str]) -> list[str]:
    return _dedupe_clean([canonicalize_premise_key(raw) for raw in items if isinstance(raw, str)])


def _as_question(text: str) -> str:
    stripped = text.strip()
    if not stripped or stripped[-1] == "?":
        return stripped
    return (stripped[:-1] if stripped[-1] == "." else stripped) + "?"


def _format_receipt_label(attached_receipt_ids: Sequence[str]) -> str:
    valid: list[str] = []
    seen: set[str] = set()
    for raw in attached_receipt_ids:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if _RECEIPT_ID_RE.fullmatch(cleaned) and cleaned not in seen:
            seen.add(cleaned)
            valid.append(cleaned)
    if not valid:
        return "hóa đơn đính kèm"
    if len(valid) == 1:
        return f"hóa đơn {valid[0]}"
    return "các hóa đơn " + ", ".join(valid)


def _capitalize_first(text: str) -> str:
    return text[0].upper() + text[1:] if text else text


def _format_mismatch_fields(mismatch_fields: Sequence[str]) -> tuple[str, bool, bool]:
    """Return (formatted_labels, is_plural, is_date_only)."""
    cleaned = _dedupe_clean(mismatch_fields)
    lowered = [field.lower() for field in cleaned]
    lowered_set = set(lowered)

    has_sub_tot = "subtotal" in lowered_set and "total" in lowered_set
    has_disc_vat = "discount" in lowered_set and "vat" in lowered_set

    labels: list[str] = []
    seen_labels: set[str] = set()
    for raw, low in zip(cleaned, lowered, strict=True):
        if has_sub_tot and low in ("subtotal", "total"):
            label = "Tạm tính/Tổng cộng"
        elif has_disc_vat and low in ("discount", "vat"):
            label = "Giảm giá/VAT"
        elif (mapped := _MISMATCH_FIELD_LABELS.get(low)) is not None:
            label = mapped
        elif _SAFE_FIELD_TOKEN_RE.fullmatch(raw):
            label = raw
        else:
            label = "thông tin trên chứng từ"
        if label not in seen_labels:
            seen_labels.add(label)
            labels.append(label)

    if not labels:
        return "thông tin trên chứng từ", False, False

    is_plural = len(labels) > 1 or has_sub_tot or has_disc_vat
    is_date_only = bool(lowered) and all(low in _DATE_MISMATCH_KEYS for low in lowered)
    return ", ".join(labels), is_plural, is_date_only


def _build_mismatch_sentence(mismatch_fields: Sequence[str], *, receipt_label: str) -> str:
    cleaned = _dedupe_clean(mismatch_fields)
    lowered_set = {field.lower() for field in cleaned}
    labels, is_plural, is_date_only = _format_mismatch_fields(cleaned)
    cap_receipt = _capitalize_first(receipt_label)
    field_noun = "các trường" if is_plural else "trường"
    uncertainty = (
        "chưa xác định được ngày/tháng lập hóa đơn chính xác"
        if is_date_only
        else "chưa xác định được giá trị chính xác"
    )
    extra_notes: list[str] = []
    if "payment_method" in lowered_set:
        extra_notes.append(
            "làm rõ phương thức thanh toán thực tế là tiền mặt hay ví điện tử / chuyển khoản / thẻ"
        )
    if "total" in lowered_set:
        extra_notes.append(
            "lưu ý kiểm tra khả năng trùng hoặc mâu thuẫn nhãn dòng tổng cộng trên chứng từ"
        )
    detail_tail = f" ({'; '.join(extra_notes)})" if extra_notes else ""
    return (
        f"{cap_receipt} đang ở trạng thái review vì {field_noun} {labels} không khớp và mâu thuẫn "
        f"giữa dữ liệu đã trích xuất với các dòng trên OCR nên {uncertainty}. Vui lòng kiểm tra, "
        f"đối chiếu hóa đơn gốc hoặc chứng từ gốc hoặc cung cấp ảnh rõ hơn để xác nhận {labels}"
        f"{detail_tail}."
    )


def _clause_for_premise(key: str, *, receipt_label: str) -> str | None:
    canon = canonicalize_premise_key(key)
    if (static := _STATIC_PREMISE_CLAUSES.get(canon)) is not None:
        return static
    if (template := _RECEIPT_PREMISE_TEMPLATES.get(canon)) is not None:
        return template.format(receipt_label=receipt_label)
    year_match = _PRIOR_YEAR_REVENUE_RE.fullmatch(canon)
    if year_match is not None:
        prior_year = year_match.group(1)
        return (
            f"doanh thu trọn năm {prior_year} (năm trước liền kề), vì theo L91 Điều 8 khoản 4-5 "
            "mức phạt tiền tối đa là 5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng "
            "theo khoản 5)"
        )
    return None


def _build_special_clarification(
    cleaned_premises: list[str],
    cleaned_mismatches: list[str],
    *,
    receipt_label: str,
) -> str | None:
    if cleaned_premises == ["unattached_generic_receipt"] and not cleaned_mismatches:
        return (
            "Chưa có hóa đơn nào được đính kèm yêu cầu này nên hệ thống chưa thể đọc dữ liệu "
            "chứng từ. Vui lòng đính kèm hóa đơn hoặc cung cấp mã hóa đơn hợp lệ để hệ thống "
            "kiểm tra?"
        )
    if cleaned_premises == ["receipt_total"]:
        cap_receipt = _capitalize_first(receipt_label)
        base = (
            f"{cap_receipt} đang ở trạng thái review (cảnh báo total_missing, thiếu tổng tiền) "
            "nên không thể tự suy đoán tổng cuối từ tạm tính. Vui lòng kiểm tra hóa đơn gốc hoặc "
            "cung cấp ảnh rõ hơn để xác nhận tổng tiền, chiết khấu và VAT."
        )
        if not cleaned_mismatches:
            return _as_question(base)
        mismatch_note = _build_mismatch_sentence(cleaned_mismatches, receipt_label=receipt_label)
        return _as_question(f"{base} {mismatch_note}")
    if not cleaned_premises and cleaned_mismatches:
        return _as_question(
            _build_mismatch_sentence(cleaned_mismatches, receipt_label=receipt_label)
        )
    return None


def build_clarification_question(
    missing_premises: Sequence[str],
    *,
    attached_receipt_ids: Sequence[str] = (),
    mismatch_fields: Sequence[str] = (),
    default_question: str | None = None,
) -> str:
    """Build a deterministic, rubric-friendly Vietnamese clarification question."""
    cleaned_premises = _dedupe_canonical(missing_premises)
    cleaned_mismatches = _dedupe_clean(mismatch_fields)
    receipt_label = _format_receipt_label(attached_receipt_ids)

    special = _build_special_clarification(
        cleaned_premises,
        cleaned_mismatches,
        receipt_label=receipt_label,
    )
    if special is not None:
        return special

    clauses = [
        clause
        for key in cleaned_premises
        if (clause := _clause_for_premise(key, receipt_label=receipt_label)) is not None
    ]
    parts: list[str] = []
    if cleaned_mismatches:
        parts.append(_build_mismatch_sentence(cleaned_mismatches, receipt_label=receipt_label))
    if len(clauses) == 1:
        parts.append(f"Chưa đủ dữ kiện để kết luận chính xác. Vui lòng làm rõ {clauses[0]}?")
    elif len(clauses) > 1:
        numbered = "; ".join(f"({idx}) {clause}" for idx, clause in enumerate(clauses, start=1))
        parts.append(f"Chưa đủ dữ kiện để kết luận chính xác. Vui lòng làm rõ: {numbered}?")

    if parts:
        return _as_question(" ".join(parts))

    clean_default = default_question.strip() if isinstance(default_question, str) else ""
    return clean_default or DEFAULT_CLARIFICATION_FALLBACK


__all__ = [
    "DEFAULT_CLARIFICATION_FALLBACK",
    "build_clarification_question",
    "canonicalize_premise_key",
]
