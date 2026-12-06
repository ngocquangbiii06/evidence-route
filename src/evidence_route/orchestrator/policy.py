"""Centralized pure deterministic decision policy shared across M, S, and K."""

from __future__ import annotations

import re
from collections.abc import Sequence

from evidence_route.contracts import PolicyDecision, PolicyInput, ToolStatus

DEFAULT_CLARIFICATION_FALLBACK = (
    "Thiếu dữ kiện cần thiết để kết luận. Vui lòng cung cấp thêm thông tin làm rõ."
)

_RECEIPT_ID_RE = re.compile(r"^r[0-9]{4}\Z")
_SAFE_FIELD_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}\Z")
_PRIOR_YEAR_REVENUE_RE = re.compile(r"^prior_year_(\d{4})_revenue_vnd\Z")

_EWALLET_PREMISE_KEYS: frozenset[str] = frozenset(
    {
        "payment_method",
        "is_merchant_exempt",
        "monthly_prior_spend_vnd",
        "is_essential_service",
    }
)
_DPL_PREMISE_KEYS: frozenset[str] = frozenset(
    {
        "violation_year",
        "entity_scope",
    }
)
_BI_PREMISE_KEYS: frozenset[str] = frozenset(
    {
        "bi_period_year",
        "bi_comparison_periods",
        "bi_denominator_period",
        "bi_denominator_scope",
    }
)
_LEGAL_PREMISE_KEYS: frozenset[str] = frozenset(
    {
        "legal_notice_obligation",
        "dpl_violation_type",
        "dpl_violator_entity_type",
        "enterprise_size_type",
        "sensitive_or_large_scale_data_activity",
        "l91_child_age",
        "v76_license_procedure_type",
    }
)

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
    if not text:
        return text
    return text[0].upper() + text[1:]


def _format_mismatch_fields(mismatch_fields: Sequence[str]) -> tuple[str, bool, bool]:
    """Return (formatted_labels, is_plural, is_date_only)."""
    cleaned = _dedupe_clean(mismatch_fields)
    lowered = [field.lower() for field in cleaned]
    lowered_set = set(lowered)

    has_sub_tot = "subtotal" in lowered_set and "total" in lowered_set
    has_disc_vat = "discount" in lowered_set and "vat" in lowered_set

    labels: list[str] = []
    seen_labels: set[str] = set()
    emitted_sub_tot = False
    emitted_disc_vat = False

    for raw, low in zip(cleaned, lowered, strict=True):
        if has_sub_tot and low in ("subtotal", "total"):
            if not emitted_sub_tot:
                emitted_sub_tot = True
                label = "Tạm tính/Tổng cộng"
                if label not in seen_labels:
                    seen_labels.add(label)
                    labels.append(label)
            continue

        if has_disc_vat and low in ("discount", "vat"):
            if not emitted_disc_vat:
                emitted_disc_vat = True
                label = "Giảm giá/VAT"
                if label not in seen_labels:
                    seen_labels.add(label)
                    labels.append(label)
            continue

        mapped = _MISMATCH_FIELD_LABELS.get(low)
        if mapped is not None:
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
    if key == "payment_method":
        return (
            f"phương thức thanh toán dự kiến cho {receipt_label} (ví điện tử, chuyển khoản, thẻ "
            "hay tiền mặt) vì chứng từ không ghi nhận hình thức thanh toán (payment_method = null)"
        )
    if key == "is_merchant_exempt":
        return (
            "khách hàng là cá nhân sử dụng ví điện tử cá nhân hay ví của tổ chức, và có ký hợp "
            "đồng hoặc thỏa thuận làm đơn vị chấp nhận thanh toán (ĐVCNTT) thuộc diện miễn trừ "
            "hạn mức 100.000.000 VND/tháng theo V76 Điều 26 khoản 1 hay không"
        )
    if key == "monthly_prior_spend_vnd":
        return (
            "tổng giá trị giao dịch ví điện tử đã thực hiện trước đó (lũy kế trong cùng tháng) "
            "tại cùng tổ chức cung ứng ví điện tử để so sánh với hạn mức 100.000.000 VND/tháng "
            "theo V76 Điều 26 khoản 1 (hoặc hạn mức 300.000.000 VND/tháng theo V76 Điều 26 "
            "khoản 3 đối với nhóm dịch vụ thiết yếu/đặc thù như điện, nước, học phí, viện phí)"
        )
    if key == "is_essential_service":
        return (
            "giao dịch này có thuộc nhóm dịch vụ thiết yếu/đặc thù (viện phí, học phí, điện, "
            "nước, viễn thông, dịch vụ công...) áp dụng hạn mức bổ sung 300.000.000 VND/tháng "
            "theo V76 Điều 26 khoản 3 hay là hàng hóa, dịch vụ thông thường áp dụng hạn mức "
            "100.000.000 VND/tháng theo V76 Điều 26 khoản 1"
        )
    if key == "prior_year_2026_revenue_vnd":
        return (
            "bổ sung doanh thu cả năm 2026 (hoặc xác nhận đánh giá theo năm vi phạm là năm 2026 "
            "sử dụng doanh thu năm 2025), vì theo L91 Điều 8 khoản 4-5 mức phạt tiền tối đa là "
            "5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng) nhưng dữ liệu BI hiện chỉ "
            "phủ đến trước 2026-04-01 nên chưa có đủ doanh thu trọn năm 2026"
        )
    if key == "prior_year_2024_revenue_vnd":
        return (
            "bổ sung doanh thu trọn năm 2024 (năm trước liền kề cho vi phạm năm 2025), vì dữ liệu "
            "BI hiện chỉ bắt đầu từ 2025-01-01 nên chưa có doanh thu năm 2024; theo L91 Điều 8 "
            "khoản 4-5 mức phạt tiền tối đa là 5% doanh thu năm trước liền kề và chỉ áp mức "
            "3 tỷ đồng theo khoản 5 khi không có doanh thu năm trước liền kề hoặc mức 5% thấp hơn "
            "3 tỷ đồng"
        )
    if key == "prior_year_revenue_vnd":
        return (
            "doanh thu trọn năm của năm trước liền kề, vì theo L91 Điều 8 khoản 4-5 mức phạt "
            "tiền tối đa là 5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng theo khoản 5)"
        )
    year_match = _PRIOR_YEAR_REVENUE_RE.fullmatch(key)
    if year_match is not None:
        prior_year = year_match.group(1)
        return (
            f"doanh thu trọn năm {prior_year} (năm trước liền kề), vì theo L91 Điều 8 khoản 4-5 "
            "mức phạt tiền tối đa là 5% doanh thu của năm trước liền kề (tối thiểu 3 tỷ đồng "
            "theo khoản 5)"
        )
    if key == "violation_year":
        return (
            "năm xảy ra hành vi vi phạm (năm vi phạm) để xác định đúng doanh thu của năm trước "
            "liền kề theo L91 Điều 8 khoản 4-5 (5% doanh thu năm trước liền kề, tối thiểu "
            "3 tỷ đồng)"
        )
    if key == "entity_scope":
        return (
            "phạm vi tổ chức bị xử phạt (toàn công ty hay một đơn vị/phân khúc cụ thể theo khu "
            "vực, kênh hoặc sản phẩm) để chọn đúng doanh thu trong dữ liệu BI"
        )
    if key == "bi_period_year":
        return (
            "tháng/quý và năm cụ thể của kỳ dữ liệu BI cần xem (ví dụ năm 2025 hay năm 2026 trong "
            "phạm vi đã xác nhận từ 2025-01-01 đến trước 2026-04-01) để không tự chọn một năm khi "
            "kỳ thời gian còn mơ hồ"
        )
    if key == "bi_comparison_periods":
        return (
            "hai kỳ (tháng, quý và năm cụ thể) cần so sánh vì mốc thời gian tương đối chưa xác "
            "định rõ; lưu ý dữ liệu BI chỉ phủ từ 2025-01-01 đến trước 2026-04-01 nên các kỳ "
            "sau thời điểm này không có dữ liệu"
        )
    if key == "bi_denominator_period":
        return (
            "kỳ thời gian cụ thể của doanh thu dùng làm mẫu số (ví dụ tháng 01/2026, quý 1/2026 "
            "hay cả năm 2025 trong phạm vi 2025-01-01 đến trước 2026-04-01) để không tự chọn kỳ "
            "khi câu hỏi chưa nêu thời gian"
        )
    if key == "bi_denominator_scope":
        return (
            "phạm vi doanh thu dùng làm mẫu số (toàn công ty hay một phân khúc cụ thể theo khu "
            "vực Region, kênh Channel hoặc sản phẩm Product)"
        )
    if key == "legal_notice_obligation":
        return (
            "nghĩa vụ thông báo cụ thể và văn bản (V76 hay L91) áp dụng — ví dụ thông báo vi "
            "phạm bảo vệ dữ liệu cá nhân, thông báo khách hàng trước khi giấy tờ tùy thân hết "
            "hiệu lực, hay thông báo Ngân hàng Nhà nước trước khi cung ứng dịch vụ — để không tự "
            "chọn một thời hạn cụ thể khi chưa xác định đúng nghĩa vụ"
        )
    if key == "dpl_violation_type":
        return (
            "loại hành vi vi phạm theo L91 Điều 8 (mua bán dữ liệu cá nhân theo khoản 3, chuyển "
            "dữ liệu cá nhân xuyên biên giới theo khoản 4 hay hành vi vi phạm khác theo khoản 5) "
            "vì mỗi loại có mức trần phạt tiền khác nhau"
        )
    if key == "dpl_violator_entity_type":
        return (
            "chủ thể vi phạm là tổ chức hay cá nhân (cá nhân bằng một phần hai mức của tổ chức "
            "theo L91 Điều 8 khoản 6) và các số liệu cần thiết như khoản thu từ vi phạm hoặc "
            "doanh thu năm trước liền kề"
        )
    if key == "enterprise_size_type":
        return (
            "loại hình, quy mô doanh nghiệp theo L91 Điều 38 khoản 2-3 đối với cả nghĩa vụ lập "
            "hồ sơ đánh giá tác động (Điều 21, Điều 22) và chỉ định bộ phận/nhân sự bảo vệ dữ "
            "liệu cá nhân (Điều 33 khoản 2): doanh nghiệp nhỏ, doanh nghiệp khởi nghiệp được "
            "quyền lựa chọn trong 05 năm; hộ kinh doanh, doanh nghiệp siêu nhỏ không phải thực "
            "hiện; hay doanh nghiệp khác"
        )
    if key == "sensitive_or_large_scale_data_activity":
        return (
            "doanh nghiệp có thuộc các trường hợp loại trừ miễn trừ hay không (kinh doanh dịch "
            "vụ xử lý dữ liệu cá nhân, trực tiếp xử lý dữ liệu cá nhân nhạy cảm hoặc xử lý dữ "
            "liệu của số lượng lớn chủ thể)"
        )
    if key == "l91_child_age":
        return (
            "độ tuổi của trẻ em (dưới 7 tuổi hay từ đủ 7 tuổi trở lên) và mục đích xử lý dữ "
            "liệu cá nhân (có nhằm công bố, tiết lộ thông tin về đời sống riêng tư, bí mật cá "
            "nhân hay không), vì theo L91 Điều 24 khoản 2 trẻ từ đủ 7 tuổi trở lên phải có sự "
            "đồng ý của cả trẻ em và người đại diện theo pháp luật"
        )
    if key == "v76_license_procedure_type":
        return (
            "loại thủ tục hoặc bước xử lý hồ sơ Giấy phép trung gian thanh toán theo V76 "
            "(cấp mới, bổ sung/giải trình hồ sơ theo Điều 41; cấp lại khi hết thời hạn/bị mất "
            "theo Điều 42; sửa đổi, bổ sung nội dung Giấy phép theo Điều 43; thu hồi theo "
            "Điều 44; hay kiểm tra thực tế sau cấp phép theo Điều 45) vì mỗi thủ tục và bước "
            "có thời hạn khác nhau"
        )
    if key == "unattached_generic_receipt":
        return (
            "đính kèm hóa đơn hoặc cung cấp mã hóa đơn hợp lệ vì hiện chưa có hóa đơn nào được "
            "đính kèm yêu cầu này"
        )
    if key == "receipt_total":
        return (
            f"tổng tiền, chiết khấu và VAT trên hóa đơn gốc (hoặc cung cấp ảnh rõ hơn) vì "
            f"{receipt_label} đang ở trạng thái review (cảnh báo total_missing, thiếu tổng tiền) "
            "nên không thể tự suy đoán tổng cuối từ tạm tính"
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
    cleaned_premises = _dedupe_clean(missing_premises)
    cleaned_mismatches = _dedupe_clean(mismatch_fields)
    receipt_label = _format_receipt_label(attached_receipt_ids)
    cap_receipt = _capitalize_first(receipt_label)

    if cleaned_premises == ["unattached_generic_receipt"] and not cleaned_mismatches:
        return (
            "Chưa có hóa đơn nào được đính kèm yêu cầu này nên hệ thống chưa thể đọc dữ liệu "
            "chứng từ. Vui lòng đính kèm hóa đơn hoặc cung cấp mã hóa đơn hợp lệ để hệ thống "
            "kiểm tra."
        )

    if cleaned_premises == ["receipt_total"]:
        base = (
            f"{cap_receipt} đang ở trạng thái review (cảnh báo total_missing, thiếu tổng tiền) "
            "nên không thể tự suy đoán tổng cuối từ tạm tính. Vui lòng kiểm tra hóa đơn gốc hoặc "
            "cung cấp ảnh rõ hơn để xác nhận tổng tiền, chiết khấu và VAT."
        )
        if cleaned_mismatches:
            mismatch_note = _build_mismatch_sentence(
                cleaned_mismatches,
                receipt_label=receipt_label,
            )
            return f"{base} {mismatch_note}"
        return base

    if not cleaned_premises and cleaned_mismatches:
        return _build_mismatch_sentence(cleaned_mismatches, receipt_label=receipt_label)

    clauses: list[str] = []
    for key in cleaned_premises:
        clause = _clause_for_premise(key, receipt_label=receipt_label)
        if clause is not None:
            clauses.append(clause)

    parts: list[str] = []
    if cleaned_mismatches:
        parts.append(_build_mismatch_sentence(cleaned_mismatches, receipt_label=receipt_label))

    if len(clauses) == 1:
        parts.append(f"Chưa đủ dữ kiện để kết luận chính xác. Vui lòng làm rõ {clauses[0]}.")
    elif len(clauses) > 1:
        numbered = "; ".join(f"({idx}) {clause}" for idx, clause in enumerate(clauses, start=1))
        parts.append(f"Chưa đủ dữ kiện để kết luận chính xác. Vui lòng làm rõ: {numbered}.")

    if parts:
        return " ".join(parts)

    clean_default = default_question.strip() if isinstance(default_question, str) else ""
    if clean_default:
        return clean_default
    return DEFAULT_CLARIFICATION_FALLBACK


def _derive_clarify_reason_code(
    missing_keys: Sequence[str],
    rule_status: ToolStatus | None,
) -> str:
    if not missing_keys:
        return "rule_requires_clarification" if rule_status == "review" else "missing_premises"

    key_set = set(missing_keys)
    if "unattached_generic_receipt" in key_set:
        return "missing_attached_receipt"
    if "receipt_total" in key_set:
        return "receipt_total_missing_review"
    if any(
        k == "prior_year_revenue_vnd" or _PRIOR_YEAR_REVENUE_RE.fullmatch(k) is not None
        for k in missing_keys
    ):
        return "incomplete_prior_year_revenue"
    if key_set & _EWALLET_PREMISE_KEYS:
        return "missing_ewallet_premises"
    if key_set & _DPL_PREMISE_KEYS:
        return "missing_dpl_premises"
    if key_set & _BI_PREMISE_KEYS:
        return "missing_bi_premises"
    if key_set & _LEGAL_PREMISE_KEYS:
        return "missing_legal_premises"
    return "missing_premises"


def decide_policy(
    policy_input: PolicyInput,
    *,
    default_clarification_question: str | None = None,
) -> PolicyDecision:
    """Pure deterministic action decision over a verified PolicyInput snapshot.

    Never computes math, never invents missing premises, and never upgrades
    receipt or rule ``review`` status to ``answer``.
    """
    # 1. Guard block / output leak
    verdict = policy_input.guard_verdict
    if verdict.decision == "block" or verdict.output_leak_detected:
        guard_reason = (verdict.reason_code or "").strip()
        reason_code = guard_reason or (
            "prompt_leak_blocked" if verdict.output_leak_detected else "guard_blocked"
        )
        return PolicyDecision(action="abstain", reason_code=reason_code)

    # 2. Out-of-scope / explicit refusal
    scope_reason = (policy_input.scope_out_of_bounds_reason or "").strip()
    if scope_reason:
        return PolicyDecision(action="abstain", reason_code=scope_reason)

    missing_keys = _dedupe_clean(policy_input.missing_premises)
    missing_set = set(missing_keys)
    mismatch_fields = _dedupe_clean(policy_input.mismatch_fields)

    # 3. Unattached receipt
    if policy_input.mentions_unattached_receipt:
        if "unattached_generic_receipt" in missing_set:
            question = build_clarification_question(
                ("unattached_generic_receipt",),
                attached_receipt_ids=policy_input.attached_receipt_ids,
                default_question=default_clarification_question,
            )
            return PolicyDecision(
                action="clarify",
                reason_code="missing_attached_receipt",
                clarification_question=question,
            )
        return PolicyDecision(action="abstain", reason_code="unattached_receipt_requested")

    # 4. Budget exceeded before evidence
    budget_reason = (policy_input.budget_exceeded_reason or "").strip()
    if budget_reason and not policy_input.has_verified_claims:
        return PolicyDecision(action="abstain", reason_code=budget_reason)

    # 5. Receipt review status (never upgrades review -> answer)
    receipt_statuses = policy_input.executed_tool_statuses.get("receipt", ())
    if "review" in receipt_statuses:
        has_rule = bool(policy_input.rule_id and policy_input.rule_id.strip())
        if has_rule:
            return PolicyDecision(action="abstain", reason_code="receipt_requires_review")
        if "receipt_total" in missing_set:
            question = build_clarification_question(
                ("receipt_total",),
                attached_receipt_ids=policy_input.attached_receipt_ids,
                mismatch_fields=mismatch_fields,
                default_question=default_clarification_question,
            )
            return PolicyDecision(
                action="clarify",
                reason_code="receipt_total_missing_review",
                clarification_question=question,
            )
        if mismatch_fields:
            question = build_clarification_question(
                (),
                attached_receipt_ids=policy_input.attached_receipt_ids,
                mismatch_fields=mismatch_fields,
                default_question=default_clarification_question,
            )
            return PolicyDecision(
                action="clarify",
                reason_code="receipt_field_mismatch_review",
                clarification_question=question,
            )
        return PolicyDecision(action="abstain", reason_code="receipt_requires_review")

    # 6. Rule abstention
    if policy_input.rule_status in ("error", "insufficient"):
        return PolicyDecision(action="abstain", reason_code="rule_abstained")

    # 7. Missing premises / rule review
    if missing_keys or policy_input.rule_status == "review":
        reason_code = _derive_clarify_reason_code(missing_keys, policy_input.rule_status)
        question = build_clarification_question(
            missing_keys,
            attached_receipt_ids=policy_input.attached_receipt_ids,
            mismatch_fields=mismatch_fields,
            default_question=default_clarification_question,
        )
        return PolicyDecision(
            action="clarify",
            reason_code=reason_code,
            clarification_question=question,
        )

    # 8. Planned specialists gate (used by M & K; S passes planned_agents=None)
    if policy_input.planned_agents is not None:
        if len(policy_input.planned_agents) == 0:
            return PolicyDecision(action="abstain", reason_code="out_of_scope_or_no_agent")
        for agent in policy_input.planned_agents:
            statuses = policy_input.executed_tool_statuses.get(agent, ())
            if "ok" not in statuses:
                return PolicyDecision(
                    action="abstain",
                    reason_code="planned_specialist_missing_or_failed",
                )

    # 9. Verified claims check
    if policy_input.has_verified_claims:
        return PolicyDecision(action="answer", reason_code="verified")
    return PolicyDecision(action="abstain", reason_code="insufficient_evidence")


__all__ = [
    "DEFAULT_CLARIFICATION_FALLBACK",
    "build_clarification_question",
    "decide_policy",
]
