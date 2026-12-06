"""Deterministic grounded Vietnamese fact and derived claim builders."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

from evidence_route.contracts import Claim, EvidenceItem, ExtractedLegalSpan, ToolResult
from evidence_route.legal.extract import extract_legal_spans
from evidence_route.legal.polarity import (
    evaluate_legal_condition_polarity,
    normalize_polarity_query,
)
from evidence_route.rules.common import (
    _PAYMENT_METHOD_LABELS,
    _format_decimal_plain,
    _format_legal_ref,
    _format_vnd,
    _select_legal_evidence,
    _strip_diacritics,
)
from evidence_route.rules.receipt_helpers import _extract_receipt_fields

_ENUM_POINT_RE = re.compile(r"^\s*([a-zđ])\)\s+", re.MULTILINE | re.IGNORECASE)
_POLARITY_PROHIBITION_RE = re.compile(
    r"(?:co\s+bi\s+(?:nghiem\s+)?cam|bi\s+(?:nghiem\s+)?cam\s*(?:khong\b|\?)|"
    r"(?:thuoc|la|co\s+phai(?:\s+la)?)\s+hanh\s+vi\s+bi\s+(?:nghiem\s+)?cam|"
    r"co\s+vi\s+pham|\b(?:is|are)\b[^?]{0,80}\bbi\s+(?:nghiem\s+)?cam\b)"
)
_POLARITY_EXEMPTION_RE = re.compile(
    r"(?:duoc\s+mien|co\s+mien|khong\s+phai\s+(?:thuc\s+hien|danh\s+gia|lap|chi\s+dinh|xin)|"
    r"thuoc\s+truong\s+hop\s+khong\s+phai)"
)
_POLARITY_OBLIGATION_RE = re.compile(
    r"(?:co\s+phai\s+|co\s+bat\s+buoc|bat\s+buoc\s+phai|"
    r"co\s+can\s+(?:(?:co\s+)?(?:su\s+)?dong\s+y|xin|lap))"
)
_POLARITY_INCLUSION_RE = re.compile(
    r"(?:co\s+thuoc\s+(?:truong\s+hop|nhom|dien)|co\s+bao\s+gom|"
    r"co\s+(?:duoc\s+|bi\s+)?(?:coi|xac\s+dinh)\s+la|co\s+con\s+la|co\s+ap\s+dung)"
)

_POLARITY_VERDICTS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (_POLARITY_PROHIBITION_RE, "bị nghiêm cấm", "không thuộc hành vi bị nghiêm cấm"),
    (_POLARITY_EXEMPTION_RE, "được miễn theo quy định", "không được miễn theo quy định"),
    (_POLARITY_OBLIGATION_RE, "bắt buộc theo quy định", "không bắt buộc thực hiện"),
    (_POLARITY_INCLUSION_RE, "đúng theo quy định", "không đúng theo quy định"),
)


_RATIO_FRACTIONS: dict[Decimal, str] = {Decimal("0.5"): " (1/2)", Decimal("0.25"): " (1/4)"}


def _format_single_legal_span_note(span: ExtractedLegalSpan, base_text: str) -> str | None:
    if span.unit == "date" and isinstance(span.value, str):
        return f"ngày {span.value}" if span.value not in base_text else None
    if span.unit == "ratio" and isinstance(span.value, Decimal):
        plain = _format_decimal_plain(span.value)
        if plain in base_text:
            return None
        return f"tỷ lệ {plain}{_RATIO_FRACTIONS.get(span.value, '')}"
    if (
        span.unit == "years"
        and isinstance(span.value, Decimal)
        and "tuổi" in span.quote_span.lower()
    ):
        age_label = f"{_format_decimal_plain(span.value)} years"
        return age_label if age_label not in base_text else None
    return None


def _format_legal_span_annotations(ev: EvidenceItem, base_text: str) -> str:
    """Append canonical date, ratio, and age-in-years values extracted deterministically."""
    spans = extract_legal_spans([ev])
    if not spans:
        return ""
    annotations: list[str] = []
    seen: set[str] = set()
    for span in spans:
        note = _format_single_legal_span_note(span, base_text)
        if note and note not in seen:
            seen.add(note)
            annotations.append(note)
    return " (" + "; ".join(annotations) + ")" if annotations else ""


def _extract_quote_point_letters(quote: str) -> list[str]:
    """Extract deduplicated enumerated Vietnamese point letters (preserving đ distinct from d)."""
    nfc_quote = unicodedata.normalize("NFC", quote)
    pts: list[str] = []
    for raw_pt in _ENUM_POINT_RE.findall(nfc_quote):
        pt = raw_pt.lower()
        if pt not in pts:
            pts.append(pt)
    return pts


def _render_legal_polarity_conclusion(query: str, polarity: bool) -> str:
    """Render a question-faithful Vietnamese polarity conclusion suffix for a legal claim."""
    q_folded = normalize_polarity_query(query)
    tag = "true" if polarity else "false"
    for pattern, pos_text, neg_text in _POLARITY_VERDICTS:
        if pattern.search(q_folded):
            verdict = pos_text if polarity else neg_text
            return f" Kết luận đối chiếu quy định: {verdict} ({tag})."
    verdict = "được phép" if polarity else "không cho phép"
    return f" Kết luận đối chiếu quy định: {verdict} ({tag})."


def _build_cash_prohibition_claim(legal_result: ToolResult) -> tuple[Claim, str] | None:
    d25k5 = _select_legal_evidence(
        legal_result, doc_prefix="V76", article="25", clauses=("5",), fallback_all=False
    )
    if not d25k5:
        return None
    target_ev = d25k5[0]
    claim = Claim(
        claim_id="fact_legal_cash_prohibition",
        kind="fact",
        text=(
            "Theo V76 Điều 25 khoản 5, tổ chức cung ứng dịch vụ ví điện tử không được "
            "phép nhận tiền mặt từ khách hàng để nạp tiền vào ví điện tử, không cho "
            "phép khách hàng rút tiền mặt từ ví điện tử tại tổ chức cung ứng, đồng "
            "thời không được phép cấp tín dụng cho khách hàng sử dụng ví điện tử và "
            "không trả lãi trên số dư ví điện tử. Kết luận đối chiếu quy định: không "
            "cho phép (false)."
        ),
        evidence_ids=[target_ev.evidence_id],
        rule_id=None,
    )
    return claim, target_ev.evidence_id


def _build_legal_fact_claims(
    legal_result: ToolResult,
    *,
    query: str = "",
    cash_prohibition_ask: bool = False,
) -> list[Claim]:
    if legal_result.status != "ok" or not legal_result.evidence:
        return []

    claims: list[Claim] = []
    seen_eids: set[str] = set()
    if cash_prohibition_ask and (cash := _build_cash_prohibition_claim(legal_result)) is not None:
        cash_claim, cash_eid = cash
        seen_eids.add(cash_eid)
        claims.append(cash_claim)

    for idx, ev in enumerate(legal_result.evidence, start=1):
        if ev.evidence_id in seen_eids:
            continue
        seen_eids.add(ev.evidence_id)
        ref_label = _format_legal_ref(ev.source_ref)
        quote = ev.quote.strip() if isinstance(ev.quote, str) and ev.quote.strip() else ""
        header = f"Theo {ref_label}"
        if quote and "diem" not in _strip_diacritics(ref_label):
            pts = _extract_quote_point_letters(quote)
            if pts:
                header = f"Theo {ref_label}, điểm {', '.join(pts)}"
        text = f"{header}: {quote}" if quote else f"Căn cứ quy định tại {ref_label}."
        text += _format_legal_span_annotations(ev, text)
        if query:
            polarity = evaluate_legal_condition_polarity(query, ev.source_ref, quote)
            if polarity is not None:
                text += _render_legal_polarity_conclusion(query, polarity)
        claims.append(
            Claim(
                claim_id=f"fact_legal_{idx}",
                kind="fact",
                text=text,
                evidence_ids=[ev.evidence_id],
                rule_id=None,
            )
        )
    return claims


def _build_receipt_fact_claims(receipt_result: ToolResult) -> list[Claim]:
    if receipt_result.status != "ok" or not receipt_result.evidence:
        return []

    fields = _extract_receipt_fields(receipt_result)
    rid_label = fields.receipt_id or "đính kèm"
    parts: list[str] = []
    for amount, label in (
        (fields.total, "tổng tiền"),
        (fields.subtotal, "tạm tính"),
        (fields.discount, "giảm giá"),
        (fields.vat, "thuế VAT"),
    ):
        if amount is not None:
            parts.append(f"{label} {_format_vnd(amount)}")
    for text_val, label in (
        (fields.issued_date, "ngày phát hành"),
        (fields.seller_name, "đơn vị bán"),
        (fields.tax_code, "mã số thuế"),
    ):
        if text_val:
            parts.append(f"{label} {text_val}")
    if fields.payment_method is not None:
        method_label = _PAYMENT_METHOD_LABELS.get(fields.payment_method, fields.payment_method)
        parts.append(f"hình thức thanh toán {method_label}")
    else:
        parts.append("chưa ghi nhận hình thức thanh toán (payment_method = null)")

    if not parts:
        return []
    return [
        Claim(
            claim_id=f"fact_receipt_{rid_label}",
            kind="fact",
            text=f"Hóa đơn {rid_label}: " + ", ".join(parts) + ".",
            evidence_ids=[ev.evidence_id for ev in fields.evidence],
            rule_id=None,
        )
    ]
