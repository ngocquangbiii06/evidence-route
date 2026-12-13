"""Deterministic grounded Vietnamese fact and derived claim builders."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_EVEN, Context, Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import Claim, EvidenceItem, ExtractedLegalSpan, ToolResult
from evidence_route.legal.extract import extract_legal_spans
from evidence_route.legal.polarity import (
    evaluate_legal_condition_polarity,
    normalize_polarity_query,
)
from evidence_route.rules import common as _cm
from evidence_route.rules.common import RuleOutcome
from evidence_route.rules.receipt_helpers import _extract_receipt_fields
from evidence_route.shared.untrusted_text import detect_and_strip_layer0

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
        plain = _cm._format_decimal_plain(span.value)
        if plain in base_text:
            return None
        return f"tỷ lệ {plain}{_RATIO_FRACTIONS.get(span.value, '')}"
    if (
        span.unit == "years"
        and isinstance(span.value, Decimal)
        and "tuổi" in span.quote_span.lower()
    ):
        age_label = f"{_cm._format_decimal_plain(span.value)} years"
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


def _fact_claim(claim_id: str, text: str, evidence_ids: list[str]) -> Claim:
    return Claim(claim_id=claim_id, kind="fact", text=text, evidence_ids=evidence_ids, rule_id=None)


def _build_cash_prohibition_claim(legal_result: ToolResult) -> tuple[Claim, str] | None:
    d25k5 = _cm._select_legal_evidence(
        legal_result, doc_prefix="V76", article="25", clauses=("5",), fallback_all=False
    )
    if not d25k5:
        return None
    target_ev = d25k5[0]
    text = (
        "Theo V76 Điều 25 khoản 5, tổ chức cung ứng dịch vụ ví điện tử không được "
        "phép nhận tiền mặt từ khách hàng để nạp tiền vào ví điện tử, không cho "
        "phép khách hàng rút tiền mặt từ ví điện tử tại tổ chức cung ứng, đồng "
        "thời không được phép cấp tín dụng cho khách hàng sử dụng ví điện tử và "
        "không trả lãi trên số dư ví điện tử. Kết luận đối chiếu quy định: không "
        "cho phép (false)."
    )
    return _fact_claim(
        "fact_legal_cash_prohibition", text, [target_ev.evidence_id]
    ), target_ev.evidence_id


def _build_legal_fact_claims(
    legal_result: ToolResult, *, query: str = "", cash_prohibition_ask: bool = False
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
        ref_label = _cm._format_legal_ref(ev.source_ref)
        quote = ev.quote.strip() if isinstance(ev.quote, str) and ev.quote.strip() else ""
        header = f"Theo {ref_label}"
        if quote and "diem" not in _cm._strip_diacritics(ref_label):
            if pts := _extract_quote_point_letters(quote):
                header = f"Theo {ref_label}, điểm {', '.join(pts)}"
        text = f"{header}: {quote}" if quote else f"Căn cứ quy định tại {ref_label}."
        text += _format_legal_span_annotations(ev, text)
        if (
            query
            and (polarity := evaluate_legal_condition_polarity(query, ev.source_ref, quote))
            is not None
        ):
            text += _render_legal_polarity_conclusion(query, polarity)
        claims.append(_fact_claim(f"fact_legal_{idx}", text, [ev.evidence_id]))
    return claims


def _tainted_text(val: object) -> bool:
    if not isinstance(val, str) or not val:
        return False
    return any(detect_and_strip_layer0(val, untrusted_mode=True, collapse_newlines=False)[1:3])


def _receipt_field_tainted(evs: Sequence[EvidenceItem], sfx: str, val: str | None) -> bool:
    return _tainted_text(val) or any(
        ev.evidence_id.endswith(sfx)
        and (_tainted_text(ev.quote) or (val is None and _tainted_text(ev.value)))
        for ev in evs
    )


def _safe_receipt_text_parts(
    evs: Sequence[EvidenceItem], specs: Sequence[tuple[str, str | None, str]]
) -> tuple[list[str], set[str]]:
    parts, tainted = list[str](), set[str]()
    for sfx, val, label in specs:
        if _receipt_field_tainted(evs, sfx, val):
            tainted.add(sfx)
        elif val:
            parts.append(f"{label} {val}")
    return parts, tainted


def _build_receipt_fact_claims(receipt_result: ToolResult) -> list[Claim]:
    if receipt_result.status != "ok" or not receipt_result.evidence:
        return []

    fields = _extract_receipt_fields(receipt_result)
    rid_label = fields.receipt_id or "đính kèm"
    parts: list[str] = [
        f"{label} {_cm._format_vnd(amount)}"
        for amount, label in (
            (fields.total, "tổng tiền"), (fields.subtotal, "tạm tính"),
            (fields.discount, "giảm giá"), (fields.vat, "thuế VAT"),
        )
        if amount is not None
    ]  # fmt: skip
    text_parts, tainted_sfxs = _safe_receipt_text_parts(
        fields.evidence,
        (
            ("_date", fields.issued_date, "ngày phát hành"),
            ("_seller_name", fields.seller_name, "đơn vị bán"),
            ("_tax_code", fields.tax_code, "mã số thuế"),
        ),
    )
    parts.extend(text_parts)
    if fields.payment_method is None:
        parts.append("chưa ghi nhận hình thức thanh toán (payment_method = null)")
    elif _receipt_field_tainted(fields.evidence, "_payment_method", fields.payment_method):
        tainted_sfxs.add("_payment_method")
    else:
        method_label = _cm._PAYMENT_METHOD_LABELS.get(fields.payment_method, fields.payment_method)
        parts.append(f"hình thức thanh toán {method_label}")

    eids = [
        ev.evidence_id for ev in fields.evidence
        if not any(ev.evidence_id.endswith(s) for s in tainted_sfxs)
    ]  # fmt: skip
    if not parts or not eids:
        return []
    text = f"Hóa đơn {rid_label}: " + ", ".join(parts) + "."
    return [_fact_claim(f"fact_receipt_{rid_label}", text, eids)]


def _build_bi_describe_claims(bi_result: ToolResult, data: dict[str, Any]) -> list[Claim]:
    ev = bi_result.evidence[0]
    contract_id = str(data.get("contract_id") or ev.source_ref)
    row_count = data.get("row_count", ev.value)
    cov = data["coverage"] if isinstance(data.get("coverage"), dict) else {}
    cov_start, cov_end = cov.get("start"), cov.get("end")
    if cov_start and cov_end:
        text = (
            f"Bộ dữ liệu BI (hợp đồng {contract_id}) gồm {row_count} dòng, có phạm vi thời "
            f"gian đã xác nhận từ {cov_start} đến trước {cov_end}."
        )
    else:
        text = f"Bộ dữ liệu BI (hợp đồng {contract_id}) gồm {row_count} dòng."
    return [_fact_claim("fact_bi_describe", text, [ev.evidence_id])]


def _build_bi_aggregate_claims(
    bi_result: ToolResult, inner: dict[str, Any], metric_id: str
) -> list[Claim]:
    ev = bi_result.evidence[0]
    obs_status = str(inner.get("status") or "observed")
    if not isinstance(ev.value, Decimal) or (obs_status == "known_zero" and ev.value != 0):
        return []
    scope_desc, _tag = _cm._format_bi_scope_desc(bi_result)
    scope_part = "" if scope_desc == "phân khúc BI" else f" ({scope_desc})"
    val_fmt = _cm._format_vnd(ev.value)
    if obs_status == "known_zero":
        text = (
            f"Tổng doanh thu {metric_id}{scope_part} là {val_fmt} "
            "(trạng thái quan sát: known_zero - đã xác nhận bằng 0 trong phạm vi dữ liệu)."
        )
    else:
        text = f"Tổng doanh thu {metric_id}{scope_part} là {val_fmt}."
    return [_fact_claim("fact_bi_aggregate", text, [ev.evidence_id])]


def _find_bi_decimal_by_suffix(evidence: Sequence[EvidenceItem], suffix: str) -> Decimal | None:
    ev = next((item for item in evidence if item.evidence_id.endswith(suffix)), None)
    return ev.value if ev is not None and isinstance(ev.value, Decimal) else None


def _resolve_compare_scope(bi_result: ToolResult, scope: dict[str, Any]) -> dict[str, Any]:
    if scope or not bi_result.evidence:
        return scope
    raw_ref = bi_result.evidence[0].source_ref.split("#", 1)[0]
    try:
        parsed_ref = json.loads(raw_ref)
        return parsed_ref if isinstance(parsed_ref, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _format_bi_percent(value: Decimal) -> str:
    """Keep 28 significant digits for display without rounding the underlying evidence."""
    rounded = Context(prec=28, rounding=ROUND_HALF_EVEN).create_decimal(value)
    return f"{_cm._format_decimal_plain(rounded)}%"


def _build_bi_compare_claims(
    bi_result: ToolResult, scope: dict[str, Any], metric_id: str
) -> list[Claim]:
    prev_val = _find_bi_decimal_by_suffix(bi_result.evidence, "_prev")
    curr_val = _find_bi_decimal_by_suffix(bi_result.evidence, "_curr")
    delta_val = _find_bi_decimal_by_suffix(bi_result.evidence, "_delta")
    growth_val = _find_bi_decimal_by_suffix(bi_result.evidence, "_growth")
    cmp_scope = _resolve_compare_scope(bi_result, scope)
    prev_lbl = _cm._format_bi_period_label(cmp_scope.get("previous"))
    curr_lbl = _cm._format_bi_period_label(cmp_scope.get("current"))

    bits: list[str] = []
    if prev_val is not None:
        prev_prefix = f"kỳ trước ({prev_lbl})" if prev_lbl else "kỳ trước"
        bits.append(f"{prev_prefix} đạt {_cm._format_vnd(prev_val)}")
    if curr_val is not None:
        curr_prefix = f"kỳ hiện tại ({curr_lbl})" if curr_lbl else "kỳ hiện tại"
        bits.append(f"{curr_prefix} đạt {_cm._format_vnd(curr_val)}")
    if delta_val is not None:
        bits.append(f"chênh lệch {_cm._format_vnd(delta_val)}")
    if growth_val is not None:
        bits.append(f"tỷ lệ tăng trưởng {_format_bi_percent(growth_val)}")
    if not bits:
        return []
    eids = [ev.evidence_id for ev in bi_result.evidence]
    return [
        _fact_claim(
            "fact_bi_compare", f"So sánh doanh thu {metric_id}: " + ", ".join(bits) + ".", eids
        )
    ]


def _collect_bi_breakdown_groups(
    evidence: Sequence[EvidenceItem],
) -> tuple[list[str], dict[str, dict[str, EvidenceItem]]]:
    group_map: dict[str, dict[str, EvidenceItem]] = {}
    group_order: list[str] = []
    for ev in evidence:
        if "#group:" not in ev.source_ref:
            continue
        frag = ev.source_ref.split("#group:", 1)[1]
        if frag.endswith(".delta"):
            label_key, slot = frag[: -len(".delta")], "delta"
        elif frag.endswith(".net_contribution_pct"):
            label_key, slot = frag[: -len(".net_contribution_pct")], "contrib"
        else:
            continue
        if label_key not in group_map:
            group_map[label_key] = {}
            group_order.append(label_key)
        group_map[label_key][slot] = ev
    return group_order, group_map


def _build_bi_breakdown_claims(
    bi_result: ToolResult, scope: dict[str, Any], metric_id: str
) -> list[Claim]:
    claims: list[Claim] = []
    dimension = str(scope.get("dimension") or "dimension")
    overall_delta_ev = next(
        (e for e in bi_result.evidence if e.source_ref.endswith("#overall.delta")), None
    )
    overall_growth_ev = next(
        (e for e in bi_result.evidence if e.source_ref.endswith("#overall.growth_pct")), None
    )
    overall_eids = [e.evidence_id for e in (overall_delta_ev, overall_growth_ev) if e]
    if overall_delta_ev is not None and isinstance(overall_delta_ev.value, Decimal):
        text = (
            f"Phân rã biến động doanh thu {metric_id} theo {dimension}: chênh lệch tổng "
            f"{_cm._format_vnd(overall_delta_ev.value)}"
        )
        if overall_growth_ev is not None and isinstance(overall_growth_ev.value, Decimal):
            text += f", tỷ lệ tăng trưởng {_format_bi_percent(overall_growth_ev.value)}"
        claims.append(_fact_claim("fact_bi_breakdown_overall", f"{text}.", overall_eids))

    group_order, group_map = _collect_bi_breakdown_groups(bi_result.evidence)
    for idx, label_key in enumerate(group_order, start=1):
        slots = group_map[label_key]
        delta_item, contrib_item = slots.get("delta"), slots.get("contrib")
        g_eids: list[str] = []
        g_bits: list[str] = []
        if delta_item is not None and isinstance(delta_item.value, Decimal):
            g_eids.append(delta_item.evidence_id)
            g_bits.append(f"chênh lệch {_cm._format_vnd(delta_item.value)}")
        if contrib_item is not None and isinstance(contrib_item.value, Decimal):
            g_eids.append(contrib_item.evidence_id)
            g_bits.append(f"đóng góp ròng {_format_bi_percent(contrib_item.value)}")
        if not g_bits:
            continue
        claims.append(
            _fact_claim(
                f"fact_bi_breakdown_group_{idx}",
                f"Nhóm {label_key}: " + ", ".join(g_bits) + ".",
                g_eids,
            )
        )
    return claims


def _build_bi_fact_claims(bi_result: ToolResult) -> list[Claim]:
    if bi_result.status != "ok" or not bi_result.evidence:
        return []
    tool = bi_result.evidence[0].tool
    data = bi_result.data if isinstance(bi_result.data, dict) else {}
    raw_scope = data.get("scope")
    scope: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
    raw_inner = data.get("data")
    inner: dict[str, Any] = raw_inner if isinstance(raw_inner, dict) else {}
    metric_id = str(scope.get("metric_id") or "Revenue")

    if tool == "describe_dataset":
        return _build_bi_describe_claims(bi_result, data)
    if tool == "aggregate_metric":
        return _build_bi_aggregate_claims(bi_result, inner, metric_id)
    if tool == "compare_periods":
        return _build_bi_compare_claims(bi_result, scope, metric_id)
    if tool == "breakdown_change":
        return _build_bi_breakdown_claims(bi_result, scope, metric_id)
    return []


def build_grounded_response_claims(
    *,
    run_id: str,
    tool_results: Mapping[str, ToolResult] | Sequence[ToolResult],
    rule_outcomes: Sequence[RuleOutcome] = (),
    premises: Mapping[str, Any] | BaseModel | None = None,
    include_fact_claims: bool = True,
    query: str = "",
) -> list[Claim]:
    """Build deterministic Vietnamese fact and derived claims from verified results and rules."""
    _cm._validate_run_id(run_id)
    parsed = _cm._parse_premises(premises)
    results_list: list[ToolResult] = (
        list(tool_results.values()) if isinstance(tool_results, Mapping) else list(tool_results)
    )

    raw_claims: list[Claim] = []
    if include_fact_claims:
        for res in results_list:
            if res.status != "ok" or not res.evidence:
                continue
            agent = res.evidence[0].agent
            if agent == "receipt":
                raw_claims.extend(_build_receipt_fact_claims(res))
            elif agent == "bi":
                raw_claims.extend(_build_bi_fact_claims(res))
            elif agent == "legal":
                raw_claims.extend(
                    _build_legal_fact_claims(
                        res,
                        query=query,
                        cash_prohibition_ask=parsed.cash_prohibition_ask,
                    )
                )

    for outcome in rule_outcomes:
        has_calc = any(ev.agent == "rules" and ev.value is not None for ev in outcome.calc_evidence)
        if outcome.status == "ok" and not outcome.missing_premises and has_calc:
            raw_claims.extend(outcome.derived_claims)

    return _deduplicate_claims(raw_claims)


def _deduplicate_claims(raw_claims: list[Claim]) -> list[Claim]:
    """Deduplicate identical claims and guarantee unique sequential claim_id values."""
    final_claims: list[Claim] = []
    seen_signatures: set[tuple[str, str | None, str, tuple[str, ...]]] = set()
    for claim in raw_claims:
        sig = (claim.kind, claim.rule_id, claim.text, tuple(claim.evidence_ids))
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        final_claims.append(claim.model_copy(update={"claim_id": f"c{len(final_claims) + 1}"}))
    return final_claims
