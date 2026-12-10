"""Deterministic receipt-to-BI-segment revenue percentage ratio rule."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from evidence_route.bi import extract_ratio_denominator_spec
from evidence_route.bi.ratio_bind import normalize_filters
from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.rules import common as _cm
from evidence_route.rules.common import RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO, RuleOutcome
from evidence_route.rules.receipt_helpers import _extract_receipt_fields
from evidence_route.shared.domain_signals import RECEIPT_ID_RE

_R_RATIO = RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO
_PM_TO_BI_CHANNEL: dict[str, str] = {
    "e_wallet": "EWallet", "bank_transfer": "BankTransfer", "card": "Card",
}  # fmt: skip


@dataclass(frozen=True)
class _RatioInputs:
    receipt_id: str | None
    receipt_total: Decimal
    segment_revenue: Decimal
    rec_total_evs: list[EvidenceItem]
    bi_evs: list[EvidenceItem]


def _parse_rec_source_ref(ref: str, ev_rid: str, has_field: bool) -> str | None:
    if not ref:
        return ev_rid if has_field else None
    rids = [m.lower() for m in RECEIPT_ID_RE.findall(ref.replace("_", " "))]
    if ref.startswith("receipt:"):
        body = ref[8:]
        head = body.split("#", 1)[0].split(":", 1)[0] if (body and not body[0].isspace()) else ""
        bad = not head or (rids and (rids[0] != head.lower() or set(rids) != {head.lower()}))
        return None if bad else head
    if rids and (rids[0] != ref.lower() or set(rids) != {ref.lower()}):
        return None
    return ref if ref == ev_rid else None


def _collect_rec_ev_ids(evs: Sequence[EvidenceItem], exp: str | None) -> set[str] | None:
    seen: set[str] = set()
    for ev in evs:
        p = ev.evidence_id.split("_")
        if ev.agent != "receipt" or len(p) < 3 or p[0] != "EV" or p[1] != "REC" or not p[2]:
            return None
        ref_id = _parse_rec_source_ref(ev.source_ref.strip(), p[2], len(p) >= 4 and bool(p[3]))
        if ref_id is None or (exp is not None and ref_id != exp):
            return None
        seen.update((p[2], ref_id))
    return seen


def receipt_subject_mismatch(
    res: ToolResult, *, expected_rid: str | None = None, attached_receipt_ids: Sequence[str] = ()
) -> bool:
    """Return True when a receipt ToolResult's data/EV_REC_*/source_ref mismatches subject."""
    d = res.data if isinstance(res.data, Mapping) else {}
    raw_rid = d.get("receipt_id")
    if d.get("receipt_subject_mismatch") is True:
        return True
    exp = expected_rid.strip() if isinstance(expected_rid, str) and expected_rid.strip() else None
    att = {r.strip() for r in attached_receipt_ids if isinstance(r, str) and r.strip()}
    if res.status in ("error", "insufficient") and not res.evidence and raw_rid is None:
        return False
    if (exp is not None and att and exp not in att) or (
        raw_rid is not None and (not isinstance(raw_rid, str) or not raw_rid.strip())
    ):
        return True
    if (seen := _collect_rec_ev_ids(res.evidence, exp)) is None:
        return True
    if isinstance(raw_rid, str) and raw_rid.strip():
        seen.add(raw_rid.strip())
    if exp is not None:
        return bool(seen and seen != {exp})
    return len(seen) > 1 or bool(att and seen and not (seen <= att))


def sanitize_receipt_subject(
    res: ToolResult, *, expected_rid: str | None = None, attached_receipt_ids: Sequence[str] = ()
) -> tuple[ToolResult, bool]:
    """Invalidate a receipt ToolResult and strip foreign evidence on subject mismatch."""
    if not receipt_subject_mismatch(
        res, expected_rid=expected_rid, attached_receipt_ids=attached_receipt_ids
    ):
        return res, False
    warns = list(dict.fromkeys((*res.warnings, "RECEIPT_SUBJECT_MISMATCH")))
    bad = ToolResult(
        status="error", evidence=[], warnings=warns,
        data={"receipt_subject_mismatch": True, "expected_receipt_id": expected_rid},
    )  # fmt: skip
    return bad, True


def check_ratio_bi_scope_match(
    cleaned: str, bi_result: ToolResult, *, channel_bound: bool = False
) -> str | None:
    """Verify a BI ratio denominator matches explicit query period and segment filters."""
    rs = extract_ratio_denominator_spec(cleaned)
    if rs is None or not rs.has_ratio_clause:
        return None
    if rs.has_explicit_period and rs.period_start and rs.period_end:
        if _cm._extract_bi_period_bounds(bi_result) != (rs.period_start, rs.period_end):
            return "ratio_period_mismatch"
    scope = _cm._extract_bi_scope(bi_result)
    bi_flt = normalize_filters(scope.get("filters") if scope else None)
    eff = {k: v for k, v in bi_flt.items() if not (channel_bound and k == "Channel")}
    if rs.filters:
        if any(eff.get(d) != sorted(vs) for d, vs in rs.filters.items()) or (
            set(eff) - set(rs.filters)
        ):
            return "ratio_scope_mismatch"
    elif rs.whole_company and eff:
        return "ratio_scope_mismatch"
    return None


def _match_operand_evidence(
    run_id: str, receipt_result: ToolResult, rec_rid: str | None, rec_total: Decimal,
    bi_evs: Sequence[EvidenceItem], segment_revenue: Decimal,
) -> tuple[list[EvidenceItem], list[EvidenceItem]] | None:  # fmt: skip
    data = receipt_result.data if isinstance(receipt_result.data, Mapping) else {}
    if data.get("total") is not None:
        d_tot, d_bad = _cm._parse_optional_decimal(data.get("total"))
        if d_bad or (d_tot is not None and d_tot != rec_total):
            return None
    rec_num = [
        ev for ev in receipt_result.evidence
        if ev.run_id == run_id and ev.agent == "receipt"
        and isinstance(ev.value, Decimal) and ev.value.is_finite() and ev.value == rec_total
        and (
            ev.evidence_id == f"EV_REC_{rec_rid}_total" if rec_rid is not None
            else (len(p := ev.evidence_id.split("_")) == 4 and p[:2] == ["EV", "REC"]
                  and bool(p[2]) and p[3] == "total")
        )
    ]  # fmt: skip
    bi_num = [
        ev for ev in bi_evs
        if ev.run_id == run_id and ev.agent == "bi"
        and isinstance(ev.value, Decimal) and ev.value.is_finite() and ev.value == segment_revenue
        and len(p := ev.evidence_id.split("_")) >= 3 and p[0] == "EV" and p[1] == "BI"
    ]  # fmt: skip
    return (rec_num, bi_num) if (rec_num and bi_num) else None


def _receipt_currency(receipt_result: ToolResult) -> str | None:
    for ev in receipt_result.evidence:
        if ev.evidence_id.endswith("_currency") and isinstance(ev.value, str) and ev.value.strip():
            return ev.value.strip().upper()
    for ev in receipt_result.evidence:
        if ev.evidence_id.endswith("_total") and isinstance(ev.unit, str) and ev.unit.strip():
            return ev.unit.strip().upper()
    raw = receipt_result.data.get("currency") if isinstance(receipt_result.data, Mapping) else None
    return raw.strip().upper() if isinstance(raw, str) and raw.strip() else None


def _bi_currency(bi_evs: Sequence[EvidenceItem], scope: Mapping[str, Any] | None) -> str | None:
    for ev in bi_evs:
        if isinstance(ev.unit, str) and ev.unit.strip():
            return ev.unit.strip().upper()
    raw = scope.get("unit") if isinstance(scope, Mapping) else None
    return raw.strip().upper() if isinstance(raw, str) and raw.strip() else None


def _channel_filter_values(scope: Mapping[str, Any] | None) -> set[str]:
    filters = scope.get("filters") if isinstance(scope, Mapping) else None
    raw_ch = filters.get("Channel") if isinstance(filters, Mapping) else None
    if isinstance(raw_ch, str):
        return {raw_ch.strip()} if raw_ch.strip() else set()
    if isinstance(raw_ch, Sequence) and not isinstance(raw_ch, bytes):
        return {str(x).strip() for x in raw_ch if x is not None and str(x).strip()}
    return set()


def _check_ratio_compatibility(
    receipt_result: ToolResult, bi_result: ToolResult, bi_evs: Sequence[EvidenceItem],
    *, issued_date: str | None, payment_method: str | None,
) -> RuleOutcome | None:  # fmt: skip
    scope = _cm._extract_bi_scope(bi_result)
    rec_cur, bi_cur = _receipt_currency(receipt_result), _bi_currency(bi_evs, scope)
    if (rec_cur is not None and rec_cur != "VND") or (bi_cur is not None and bi_cur != "VND"):
        return _cm._abstain_outcome(_R_RATIO, "currency_mismatch")
    bi_start, bi_end = _cm._extract_bi_period_bounds(bi_result)
    if bi_start is not None or bi_end is not None:
        ds, de = _cm._parse_iso_ymd(bi_start), _cm._parse_iso_ymd(bi_end)
        dr = _cm._parse_iso_ymd(issued_date)
        if ds is None or de is None or ds >= de or dr is None or not (ds <= dr < de):
            return _cm._abstain_outcome(_R_RATIO, "ratio_period_mismatch")
    channels = _channel_filter_values(scope)
    if channels and payment_method is not None:
        mapped = _PM_TO_BI_CHANNEL.get(payment_method)
        if mapped is None or mapped not in channels:
            return _cm._abstain_outcome(_R_RATIO, "ratio_channel_mismatch")
    return None


def _has_mismatch_fields(res: ToolResult) -> bool:
    raw = res.data.get("mismatch_fields") if isinstance(res.data, Mapping) else None
    return bool(
        isinstance(raw, Sequence) and not isinstance(raw, str | bytes)
        and any(isinstance(x, str) and x.strip() for x in raw)
    )  # fmt: skip


def _bi_data_rev(bi_result: ToolResult) -> Decimal | None:
    d = bi_result.data if isinstance(bi_result.data, Mapping) else {}
    inner = d["data"] if isinstance(d.get("data"), Mapping) else d
    for k in ("amount_minor", "value"):
        val, bad = _cm._parse_optional_decimal(inner.get(k))
        if not bad and val is not None:
            return val
    return None


def _validate_ratio_inputs(
    run_id: str, receipt_result: ToolResult, bi_result: ToolResult,
    *, payment_method_override: str | None = None,
) -> tuple[_RatioInputs | None, RuleOutcome | None]:  # fmt: skip
    rec_fields = _extract_receipt_fields(receipt_result)
    seg_rev, bi_evs = _cm._extract_bi_revenue(bi_result)
    data_rev = seg_rev if seg_rev is not None else _bi_data_rev(bi_result)
    f_bi = _cm._has_warning(bi_result, "FOREIGN_RUN_EVIDENCE_STRIPPED")
    err_rc: str | None = None
    if receipt_result.status == "review" or _has_mismatch_fields(receipt_result):
        err_rc = "receipt_requires_review"
    elif receipt_result.status != "ok" or rec_fields.total is None or rec_fields.total < 0:
        err_rc = "receipt_unavailable"
    elif (bi_result.status == "ok" or f_bi) and not bi_evs and (data_rev or Decimal(0)) > 0:
        err_rc = "missing_operand_evidence"
    elif bi_result.status != "ok" or seg_rev is None or seg_rev <= 0 or not bi_evs:
        err_rc = "bi_revenue_insufficient"
    if err_rc is not None:
        return None, _cm._abstain_outcome(_R_RATIO, err_rc)
    assert rec_fields.total is not None and seg_rev is not None
    eff_pm = _cm._normalize_payment_method(payment_method_override) or rec_fields.payment_method
    compat = _check_ratio_compatibility(
        receipt_result, bi_result, bi_evs, issued_date=rec_fields.issued_date, payment_method=eff_pm
    )
    if compat is not None:
        return None, compat
    matched = _match_operand_evidence(
        run_id, receipt_result, rec_fields.receipt_id, rec_fields.total, bi_evs, seg_rev
    )
    if matched is None:
        return None, _cm._abstain_outcome(_R_RATIO, "missing_operand_evidence")
    return _RatioInputs(rec_fields.receipt_id, rec_fields.total, seg_rev, *matched), None


def evaluate_receipt_to_segment_revenue_ratio(
    *, run_id: str, receipt_result: ToolResult, bi_result: ToolResult,
    payment_method_override: str | None = None,
) -> RuleOutcome:  # fmt: skip
    """Deterministically compute exact percentage ratio of a verified receipt to BI revenue."""
    _cm._validate_run_id(run_id)
    inputs, early_outcome = _validate_ratio_inputs(
        run_id, receipt_result, bi_result, payment_method_override=payment_method_override
    )
    if early_outcome is not None or inputs is None:
        assert early_outcome is not None
        return early_outcome
    ratio_val = _cm._format_ratio_decimal(
        (inputs.receipt_total * Decimal(100)) / inputs.segment_revenue
    )
    ratio_str = _cm._format_decimal_plain(ratio_val)
    rid_text = inputs.receipt_id or "đính kèm"
    segment_desc, segment_tag = _cm._format_bi_scope_desc(bi_result)
    dig = f"{run_id}:{rid_text}:{inputs.receipt_total}:{inputs.segment_revenue}:{segment_tag}"
    ratio_ev = _cm._make_calc_evidence(
        run_id, "ratio", "pct", dig, "rules.receipt_to_segment_revenue_ratio",
        f"receipt:{rid_text}/bi:{segment_tag}", ratio_val,
        f"ratio_pct = ({inputs.receipt_total} * 100) / {inputs.segment_revenue} = {ratio_str}%",
        unit="percent",
    )  # fmt: skip
    rec_eids = [ev.evidence_id for ev in inputs.rec_total_evs]
    tot_f, rev_f = _cm._format_vnd(inputs.receipt_total), _cm._format_vnd(inputs.segment_revenue)
    claim = _cm._make_derived_claim(
        _R_RATIO,
        (
            f"Giá trị hóa đơn {rid_text} là {tot_f}, chiếm {ratio_str}% "
            f"tổng doanh thu {segment_desc} ({rev_f})."
        ),
        [ratio_ev.evidence_id, *rec_eids, *(ev.evidence_id for ev in inputs.bi_evs)],
        scope_key=f"{rid_text}:{segment_tag}",
    )
    return RuleOutcome(
        status="ok", rule_id=_R_RATIO, reason_code="ratio_computed",
        calc_evidence=[ratio_ev], derived_claims=[claim],
    )  # fmt: skip
