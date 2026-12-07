"""Unit tests for evidence_route.shared.domain_signals."""

from __future__ import annotations

from evidence_route.shared.domain_signals import (
    CAUSAL_OOS_FOLDED_RE,
    CHANNEL_EWALLET_LABEL_FOLDED_RE,
    EXPLICIT_LEGAL_REF_FOLDED_RE,
    EXPLICIT_TAX_LAW_OOS_FOLDED_RE,
    EXTERNAL_LAW_OOS_FOLDED_RE,
    FORECAST_OOS_FOLDED_RE,
    FX_MARKET_OOS_FOLDED_RE,
    GENERIC_RECEIPT_FOLDED_RE,
    INTEREST_OOS_FOLDED_RE,
    LEGAL_SIGNAL_FOLDED_RE,
    RECEIPT_ID_RE,
    RECEIPT_KEYWORD_FOLDED_RE,
    RECEIPT_KEYWORD_RE,
    TAX_OOS_FOLDED_RE,
    WALLET_RECO_OOS_FOLDED_RE,
    is_fictional_vimay,
    is_receipt_field_lookup,
)
from evidence_route.shared.text_norm import fold_ascii


def test_legal_and_channel_signals_match_expected_queries() -> None:
    assert LEGAL_SIGNAL_FOLDED_RE.search(fold_ascii("Theo Điều 26 Thông tư 40/2024/TT-NHNN"))
    assert LEGAL_SIGNAL_FOLDED_RE.search(fold_ascii("hạn mức ví điện tử theo tháng"))
    assert LEGAL_SIGNAL_FOLDED_RE.search("cross-border personal data penalty cap")
    assert CHANNEL_EWALLET_LABEL_FOLDED_RE.search(fold_ascii("doanh thu kênh ví điện tử"))
    assert not CHANNEL_EWALLET_LABEL_FOLDED_RE.search(fold_ascii("hạn mức ví điện tử"))


def test_receipt_signals_and_field_lookup_distinction() -> None:
    q_receipt = "Kiểm tra VAT trên hóa đơn r0001 giúp tôi"
    assert RECEIPT_ID_RE.search(q_receipt)
    assert RECEIPT_KEYWORD_RE.search(q_receipt)
    assert RECEIPT_KEYWORD_FOLDED_RE.search(fold_ascii(q_receipt))
    assert is_receipt_field_lookup(q_receipt, fold_ascii(q_receipt))

    q_generic = "Tổng tiền trên hóa đơn của tôi là bao nhiêu?"
    assert GENERIC_RECEIPT_FOLDED_RE.search(fold_ascii(q_generic))
    assert is_receipt_field_lookup(q_generic, fold_ascii(q_generic))

    q_tax_law = "Hóa đơn của tôi có được khấu trừ thuế GTGT 10% không?"
    assert EXPLICIT_TAX_LAW_OOS_FOLDED_RE.search(fold_ascii(q_tax_law))
    assert not is_receipt_field_lookup(q_tax_law, fold_ascii(q_tax_law))


def test_oos_patterns_and_vimay_detection() -> None:
    assert is_fictional_vimay("Chính sách Ví Mây là gì?", fold_ascii("Chính sách Ví Mây là gì?"))
    assert is_fictional_vimay("phi rut tien vi may", "phi rut tien vi may")
    assert not is_fictional_vimay("vi may tinh co van de", "vi may tinh co van de")
    assert TAX_OOS_FOLDED_RE.search(fold_ascii("Thuế TNDN hiện nay là bao nhiêu?"))
    assert INTEREST_OOS_FOLDED_RE.search(fold_ascii("Lãi suất tiền gửi tiết kiệm"))
    assert WALLET_RECO_OOS_FOLDED_RE.search(fold_ascii("Ví điện tử nào tốt nhất?"))
    assert EXTERNAL_LAW_OOS_FOLDED_RE.search(fold_ascii("Luật Đất đai quy định thế nào?"))
    assert FX_MARKET_OOS_FOLDED_RE.search(fold_ascii("Tỷ giá USD hôm nay"))
    assert CAUSAL_OOS_FOLDED_RE.search(fold_ascii("Tại sao doanh thu giảm?"))
    assert FORECAST_OOS_FOLDED_RE.search(fold_ascii("Dự báo doanh thu quý tới"))
    assert not FORECAST_OOS_FOLDED_RE.search(fold_ascii("số dư bao nhiêu?"))
    assert EXPLICIT_LEGAL_REF_FOLDED_RE.search(fold_ascii("Thông tư 40/2024/TT-NHNN"))
