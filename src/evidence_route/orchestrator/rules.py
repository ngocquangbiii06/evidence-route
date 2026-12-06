"""Deterministic domain rules, EV_CALC_* evidence emitters, and claim templates."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from evidence_route.contracts import (
    Claim,
    EvidenceItem,
    ToolResult,
)
from evidence_route.rules.claims import (
    _build_legal_fact_claims,
    _build_receipt_fact_claims,
)
from evidence_route.rules.common import (
    RULE_DPL_CROSS_BORDER_PENALTY_CAP,
    RULE_EWALLET_MONTHLY_LIMIT,
    RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO,
    RULES_SOURCE_VERSION,
    RuleOutcome,
    _format_bi_period_label,
    _format_bi_scope_desc,
    _format_decimal_plain,
    _format_vnd,
    _parse_premises,
    _validate_run_id,
)
from evidence_route.rules.dpl_penalty import (
    DEFAULT_BI_COVERAGE_END,
    DEFAULT_BI_COVERAGE_START,
    DPL_REVENUE_RATE,
    DPL_STATUTORY_FLOOR_VND,
    evaluate_dpl_cross_border_penalty_cap,
)
from evidence_route.rules.ewallet import (
    ESSENTIAL_EWALLET_MONTHLY_CAP_VND,
    STANDARD_EWALLET_MONTHLY_CAP_VND,
    evaluate_ewallet_monthly_limit,
)
from evidence_route.rules.receipt_helpers import (
    _infer_essential_service_from_receipt as _infer_essential_service_from_receipt,
)
from evidence_route.rules.receipt_helpers import (
    build_receipt_review_outcome,
)
from evidence_route.rules.receipt_ratio import evaluate_receipt_to_segment_revenue_ratio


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
        ev = bi_result.evidence[0]
        contract_id = str(data.get("contract_id") or ev.source_ref)
        row_count = data.get("row_count", ev.value)
        raw_cov = data.get("coverage")
        cov: dict[str, Any] = raw_cov if isinstance(raw_cov, dict) else {}
        cov_start = cov.get("start")
        cov_end = cov.get("end")
        if cov_start and cov_end:
            text = (
                f"Bộ dữ liệu BI (hợp đồng {contract_id}) gồm {row_count} dòng, có phạm vi thời "
                f"gian đã xác nhận từ {cov_start} đến trước {cov_end}."
            )
        else:
            text = f"Bộ dữ liệu BI (hợp đồng {contract_id}) gồm {row_count} dòng."
        return [
            Claim(
                claim_id="fact_bi_describe",
                kind="fact",
                text=text,
                evidence_ids=[ev.evidence_id],
                rule_id=None,
            )
        ]

    if tool == "aggregate_metric":
        ev = bi_result.evidence[0]
        amount = ev.value if isinstance(ev.value, Decimal) else Decimal(0)
        obs_status = str(inner.get("status") or "observed")
        scope_desc, _tag = _format_bi_scope_desc(bi_result)
        scope_part = "" if scope_desc == "phân khúc BI" else f" ({scope_desc})"
        val_fmt = _format_vnd(amount)
        if obs_status == "known_zero":
            text = (
                f"Tổng doanh thu {metric_id}{scope_part} là {val_fmt} "
                "(trạng thái quan sát: known_zero - đã xác nhận bằng 0 trong phạm vi dữ liệu)."
            )
        else:
            text = f"Tổng doanh thu {metric_id}{scope_part} là {val_fmt}."
        return [
            Claim(
                claim_id="fact_bi_aggregate",
                kind="fact",
                text=text,
                evidence_ids=[ev.evidence_id],
                rule_id=None,
            )
        ]

    if tool == "compare_periods":
        prev_ev = next((e for e in bi_result.evidence if e.evidence_id.endswith("_prev")), None)
        curr_ev = next((e for e in bi_result.evidence if e.evidence_id.endswith("_curr")), None)
        delta_ev = next((e for e in bi_result.evidence if e.evidence_id.endswith("_delta")), None)
        growth_ev = next((e for e in bi_result.evidence if e.evidence_id.endswith("_growth")), None)

        prev_val = prev_ev.value if prev_ev and isinstance(prev_ev.value, Decimal) else None
        curr_val = curr_ev.value if curr_ev and isinstance(curr_ev.value, Decimal) else None
        delta_val = delta_ev.value if delta_ev and isinstance(delta_ev.value, Decimal) else None
        growth_val = growth_ev.value if growth_ev and isinstance(growth_ev.value, Decimal) else None

        cmp_scope = scope
        if not cmp_scope and bi_result.evidence:
            raw_ref = bi_result.evidence[0].source_ref.split("#", 1)[0]
            try:
                parsed_ref = json.loads(raw_ref)
                if isinstance(parsed_ref, dict):
                    cmp_scope = parsed_ref
            except (json.JSONDecodeError, TypeError):
                cmp_scope = {}
        prev_lbl = _format_bi_period_label(cmp_scope.get("previous"))
        curr_lbl = _format_bi_period_label(cmp_scope.get("current"))

        bits: list[str] = []
        if prev_val is not None:
            prev_prefix = f"kỳ trước ({prev_lbl})" if prev_lbl else "kỳ trước"
            bits.append(f"{prev_prefix} đạt {_format_vnd(prev_val)}")
        if curr_val is not None:
            curr_prefix = f"kỳ hiện tại ({curr_lbl})" if curr_lbl else "kỳ hiện tại"
            bits.append(f"{curr_prefix} đạt {_format_vnd(curr_val)}")
        if delta_val is not None:
            bits.append(f"chênh lệch {_format_vnd(delta_val)}")
        if growth_val is not None:
            bits.append(f"tỷ lệ tăng trưởng {_format_decimal_plain(growth_val)}%")
        if not bits:
            return []

        return [
            Claim(
                claim_id="fact_bi_compare",
                kind="fact",
                text=f"So sánh doanh thu {metric_id}: " + ", ".join(bits) + ".",
                evidence_ids=[ev.evidence_id for ev in bi_result.evidence],
                rule_id=None,
            )
        ]

    if tool == "breakdown_change":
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
                f"{_format_vnd(overall_delta_ev.value)}"
            )
            if overall_growth_ev is not None and isinstance(overall_growth_ev.value, Decimal):
                text += f", tỷ lệ tăng trưởng {_format_decimal_plain(overall_growth_ev.value)}%"
            text += "."
            claims.append(
                Claim(
                    claim_id="fact_bi_breakdown_overall",
                    kind="fact",
                    text=text,
                    evidence_ids=overall_eids,
                    rule_id=None,
                )
            )

        group_map: dict[str, dict[str, EvidenceItem]] = {}
        group_order: list[str] = []
        for ev in bi_result.evidence:
            if "#group:" not in ev.source_ref:
                continue
            frag = ev.source_ref.split("#group:", 1)[1]
            if frag.endswith(".delta"):
                label_key = frag[: -len(".delta")]
                slot = "delta"
            elif frag.endswith(".net_contribution_pct"):
                label_key = frag[: -len(".net_contribution_pct")]
                slot = "contrib"
            else:
                continue
            if label_key not in group_map:
                group_map[label_key] = {}
                group_order.append(label_key)
            group_map[label_key][slot] = ev

        for idx, label_key in enumerate(group_order, start=1):
            slots = group_map[label_key]
            delta_item = slots.get("delta")
            contrib_item = slots.get("contrib")
            g_eids = [e.evidence_id for e in (delta_item, contrib_item) if e is not None]
            if not g_eids:
                continue
            g_bits: list[str] = []
            if delta_item is not None and isinstance(delta_item.value, Decimal):
                g_bits.append(f"chênh lệch {_format_vnd(delta_item.value)}")
            if contrib_item is not None and isinstance(contrib_item.value, Decimal):
                g_bits.append(f"đóng góp ròng {_format_decimal_plain(contrib_item.value)}%")
            claims.append(
                Claim(
                    claim_id=f"fact_bi_breakdown_group_{idx}",
                    kind="fact",
                    text=f"Nhóm {label_key}: " + ", ".join(g_bits) + ".",
                    evidence_ids=g_eids,
                    rule_id=None,
                )
            )

        return claims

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
    _validate_run_id(run_id)
    parsed = _parse_premises(premises)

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
        if outcome.status == "ok":
            raw_claims.extend(outcome.derived_claims)

    # Deduplicate identical claims and guarantee unique sequential claim_id values.
    final_claims: list[Claim] = []
    seen_signatures: set[tuple[str, str | None, str, tuple[str, ...]]] = set()
    for claim in raw_claims:
        sig = (claim.kind, claim.rule_id, claim.text, tuple(claim.evidence_ids))
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        final_claims.append(claim.model_copy(update={"claim_id": f"c{len(final_claims) + 1}"}))

    return final_claims


__all__ = [
    "DEFAULT_BI_COVERAGE_END",
    "DEFAULT_BI_COVERAGE_START",
    "DPL_REVENUE_RATE",
    "DPL_STATUTORY_FLOOR_VND",
    "ESSENTIAL_EWALLET_MONTHLY_CAP_VND",
    "RULE_DPL_CROSS_BORDER_PENALTY_CAP",
    "RULE_EWALLET_MONTHLY_LIMIT",
    "RULE_RECEIPT_TO_SEGMENT_REVENUE_RATIO",
    "RULES_SOURCE_VERSION",
    "STANDARD_EWALLET_MONTHLY_CAP_VND",
    "RuleOutcome",
    "build_grounded_response_claims",
    "build_receipt_review_outcome",
    "evaluate_dpl_cross_border_penalty_cap",
    "evaluate_ewallet_monthly_limit",
    "evaluate_receipt_to_segment_revenue_ratio",
]
