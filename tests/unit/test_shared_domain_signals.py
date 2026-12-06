"""Unit tests for evidence_route.shared.domain_signals."""

from __future__ import annotations

from evidence_route.shared.domain_signals import (
    CHANNEL_EWALLET_LABEL_FOLDED_RE,
    EXPLICIT_TAX_LAW_OOS_FOLDED_RE,
    GENERIC_RECEIPT_FOLDED_RE,
    LEGAL_SIGNAL_FOLDED_RE,
    RECEIPT_ID_RE,
    RECEIPT_KEYWORD_FOLDED_RE,
    RECEIPT_KEYWORD_RE,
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
