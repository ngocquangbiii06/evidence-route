"""Unit tests for v3 P2 query-scope and mandatory vs optional premise classification."""

from __future__ import annotations

from typing import Any

import pytest

from evidence_route.contracts import PolicyInput, PremiseNeed
from evidence_route.planning import (
    classify_query_scope,
    extract_premises,
    merge_premise_needs,
    query_asks_exact_excess,
    resolve_premise_requirements,
)


@pytest.mark.parametrize(
    "query",
    [
        "Hạn mức giao dịch ví điện tử cá nhân theo V76 Điều 26 là bao nhiêu?",
        "Hạn mức 100 triệu đồng/tháng theo V76 Điều 26 khoản 1 áp dụng cho đối tượng nào?",
        "Thanh toán hóa đơn điện, nước, học phí qua ví điện tử có hạn mức 300 triệu đúng không?",
        "Quy định mức phạt tối đa chuyển dữ liệu cá nhân xuyên biên giới theo L91 Điều 8 là gì?",
        (
            "Theo L91 Điều 8 khoản 4, trường hợp không có doanh thu năm trước liền kề "
            "phạt tối đa bao nhiêu?"
        ),
        "Theo V76 Điều 25 khoản 5, tổ chức ví điện tử có được nhận tiền mặt nạp vào ví không?",
        "Theo V76 Điều 30 khoản 2, thời hạn gửi báo cáo ví nghi ngờ gian lận là ngày nào?",
        "Theo L91 Điều 8 khoản 5, mức phạt tối đa 3 tỷ đồng áp dụng cho hành vi nào?",
    ],
)
def test_classify_query_scope_general_rule_queries(query: str) -> None:
    premises = extract_premises(query)
    assert premises.missing_premise_keys == ()
    assert classify_query_scope(query, premises=premises) == "general_rule"
    assert classify_query_scope(query) == "general_rule"


@pytest.mark.parametrize(
    ("query", "attached", "planned"),
    [
        ("Hóa đơn r0001 có vượt hạn mức ví điện tử không?", ("r0001",), None),
        ("Hóa đơn r0003 thanh toán có vượt hạn mức không?", (), None),
        ("Hóa đơn của tôi có vượt hạn mức không?", (), None),
        ("Tôi chi 120 triệu đồng qua ví điện tử cá nhân, có vượt hạn mức không?", (), None),
        ("Giao dịch 65tr bằng ví điện tử cá nhân có vượt trần V76 không?", (), None),
        (
            "Tháng này đã chi 45 triệu qua ví điện tử, giao dịch tiếp có vượt hạn mức không?",
            (),
            None,
        ),
        ("Tổng doanh thu quý 1/2026 là bao nhiêu?", (), None),
        ("Tổng doanh thu là bao nhiêu?", (), None),
        ("Tính mức phạt tối đa vi phạm chuyển dữ liệu xuyên biên giới năm 2026.", (), None),
        (
            "Dựa vào doanh thu trong dữ liệu BI, mức phạt tối đa chuyển dữ liệu xuyên biên giới?",
            (),
            None,
        ),
        ("Theo L91 thời hạn thông báo là bao lâu?", (), None),
        ("Hạn mức ví điện tử theo V76 là bao nhiêu?", (), frozenset({"receipt", "legal"})),
        ("Hạn mức ví điện tử theo V76 là bao nhiêu?", (), frozenset({"bi", "legal"})),
    ],
)
def test_classify_query_scope_specific_transaction_queries(
    query: str,
    attached: tuple[str, ...],
    planned: frozenset[str] | None,
) -> None:
    premises = extract_premises(query, attached_receipt_ids=attached)
    scope = classify_query_scope(
        query,
        premises=premises,
        attached_receipt_ids=attached,
        planned_agents=planned,  # type: ignore[arg-type]
    )
    assert scope == "specific_transaction"


def test_query_asks_exact_excess_distinguishes_boolean_from_delta() -> None:
    assert query_asks_exact_excess("Hóa đơn r0002 có vượt hạn mức ví điện tử không?") is False
    assert query_asks_exact_excess("Hạn mức ví điện tử cá nhân là bao nhiêu?") is False
    assert query_asks_exact_excess("Hóa đơn r0002 vượt hạn mức bao nhiêu tiền?") is True
    assert query_asks_exact_excess("Giao dịch vượt quá hạn mức 100 triệu bao nhiêu VND?") is True
    assert query_asks_exact_excess("Chênh lệch vượt hạn mức là bao nhiêu?") is True
    assert query_asks_exact_excess("How much does this payment exceed the monthly cap?") is True


def test_merge_premise_needs_mandatory_wins_and_preserves_policy_invariants() -> None:
    missing = ("payment_method", "is_essential_service", "monthly_prior_spend_vnd", "unclassified")
    needs = (
        PremiseNeed(key="payment_method", requirement="optional", rule_id="r1", step_id="s1"),
        PremiseNeed(key="payment_method", requirement="mandatory", rule_id="r2", step_id="s2"),
        PremiseNeed(key="is_essential_service", requirement="optional", rule_id="r1", step_id="s1"),
        PremiseNeed(key="monthly_prior_spend_vnd", requirement="optional", rule_id="r1"),
        PremiseNeed(key="monthly_prior_spend_vnd", requirement="mandatory", rule_id="r2"),
        PremiseNeed(key="extra_not_in_missing", requirement="mandatory", rule_id="r2"),
    )
    man, opt = merge_premise_needs(missing, needs, query_scope="specific_transaction")
    assert man == ("payment_method", "monthly_prior_spend_vnd")
    assert opt == ("is_essential_service",)
    assert not (set(man) & set(opt))
    assert (set(man) | set(opt)) <= set(missing)

    pol = PolicyInput(
        missing_premises=missing,
        mandatory_missing_keys=man,
        optional_missing_keys=opt,
        query_scope="specific_transaction",
    )
    assert pol.blocking_missing_keys == (
        "payment_method",
        "monthly_prior_spend_vnd",
        "unclassified",
    )


def test_merge_premise_needs_fail_closed_gates_and_general_rule_scope() -> None:
    always_blocking = (
        "bi_period_year",
        "bi_denominator_period",
        "receipt_total",
        "unattached_generic_receipt",
    )
    all_missing = (*always_blocking, "payment_method", "monthly_prior_spend_vnd")
    try_demote = tuple(PremiseNeed(key=k, requirement="optional") for k in all_missing)

    # Under specific_transaction, BI/receipt gates stay mandatory even if a need says optional.
    man_s, opt_s = merge_premise_needs(all_missing, try_demote, query_scope="specific_transaction")
    assert man_s == always_blocking
    assert opt_s == ("payment_method", "monthly_prior_spend_vnd")

    # Under general_rule, personal tx keys become optional while BI/receipt keys remain blocking!
    man_g, opt_g = merge_premise_needs(all_missing, try_demote, query_scope="general_rule")
    assert man_g == ()
    assert opt_g == ("payment_method", "monthly_prior_spend_vnd")
    pol_g = PolicyInput(
        missing_premises=all_missing,
        mandatory_missing_keys=man_g,
        optional_missing_keys=opt_g,
        query_scope="general_rule",
    )
    assert pol_g.blocking_missing_keys == always_blocking


def test_resolve_premise_requirements_general_vs_specific_roundtrip() -> None:
    gen_q = "Hạn mức giao dịch ví điện tử cá nhân theo V76 Điều 26 là bao nhiêu?"
    gen_prem = extract_premises(gen_q)
    scope_g, man_g, opt_g = resolve_premise_requirements(
        gen_q,
        premises=gen_prem,
        missing_premises=("payment_method", "is_merchant_exempt", "monthly_prior_spend_vnd"),
        rule_needs=(PremiseNeed(key="payment_method", requirement="mandatory"),),
    )
    assert scope_g == "general_rule"
    assert man_g == ()
    assert opt_g == ("payment_method", "is_merchant_exempt", "monthly_prior_spend_vnd")
    pol_g = PolicyInput(
        missing_premises=("payment_method", "is_merchant_exempt", "monthly_prior_spend_vnd"),
        mandatory_missing_keys=man_g,
        optional_missing_keys=opt_g,
        query_scope=scope_g,
    )
    assert pol_g.blocking_missing_keys == ()

    dpl_q = (
        "Dựa trên doanh thu của công ty, tính mức phạt tối đa khi vi phạm chuyển dữ liệu "
        "xuyên biên giới."
    )
    dpl_prem = extract_premises(dpl_q)
    assert dpl_prem.missing_premise_keys == ("violation_year", "entity_scope")
    scope_d, man_d, opt_d = resolve_premise_requirements(dpl_q, premises=dpl_prem)
    assert scope_d == "specific_transaction"
    assert man_d == ("violation_year", "entity_scope")
    assert opt_d == ()


def _ev(
    eid: str,
    agent: str,
    tool: str,
    ref: str,
    val: Any,
    unit: str | None = None,
    quote: str | None = None,
) -> Any:
    from evidence_route.contracts import EvidenceItem

    return EvidenceItem(
        evidence_id=eid,
        run_id="r",
        agent=agent,  # type: ignore[arg-type]
        tool=tool,
        source_ref=ref,
        source_version="v1",
        value=val,
        unit=unit,
        quote=quote,
    )


def _mk_rec(
    rid: str = "r0099",
    total: int = 120_000_000,
    pm: str | None = "e_wallet",
    seller: str = "Công ty TNHH Dịch vụ Tổng hợp",
    status: str = "ok",
    warnings: list[str] | None = None,
) -> Any:
    from decimal import Decimal

    from evidence_route.contracts import ToolResult

    tot = Decimal(total) if total >= 0 else None
    ev = [
        _ev(f"EV_REC_{rid}_total", "receipt", "receipt_get", f"receipt:{rid}", tot, "VND"),
        _ev(f"EV_REC_{rid}_pm", "receipt", "receipt_get", f"receipt:{rid}", pm),
        _ev(f"EV_REC_{rid}_date", "receipt", "receipt_get", f"receipt:{rid}", "2026-02-10", "date"),
        _ev(f"EV_REC_{rid}_seller", "receipt", "receipt_get", f"receipt:{rid}", seller),
    ]
    data = {
        "receipt_id": rid,
        "total": total if total >= 0 else None,
        "payment_method": pm,
        "issued_date": "2026-02-10",
        "seller_name": seller,
        "item_names": ["Thanh toán hợp đồng"],
    }
    return ToolResult(status=status, evidence=ev, data=data, warnings=warnings or [])  # type: ignore[arg-type]


def _mk_legal() -> Any:
    from evidence_route.contracts import ToolResult

    refs = ("V76:Điều 26 khoản 1", "V76:Điều 26 khoản 3")
    ev = [
        _ev(f"EV_RAG_test_{i}", "legal", "legal_lookup", r, r, quote=r)
        for i, r in enumerate(refs, 1)
    ]
    return ToolResult(status="ok", evidence=ev, data={"corpus": "legal"}, warnings=[])


def _mk_bi(start: str, end: str, tool: str = "aggregate_metric") -> Any:
    from decimal import Decimal

    from evidence_route.contracts import ToolResult

    q = f"coverage=[2025-01-01, 2026-04-01) period=[{start}, {end})"
    ev = [_ev("EV_BI_test_rev", "bi", tool, "bi:Revenue", Decimal("84000000000"), "VND", q)]
    data = {"scope": {"start": start, "end": end}, "coverage": {"end": "2026-04-01"}}
    return ToolResult(status="ok", evidence=ev, data=data)


def test_ewallet_exemptions_review_and_dominance() -> None:
    from evidence_route.rules.ewallet import (
        classify_ewallet_premise_needs as cls_ew,
    )
    from evidence_route.rules.ewallet import (
        evaluate_ewallet_monthly_limit as eval_ew,
    )

    bank = cls_ew(receipt_result=_mk_rec(pm="bank_transfer"), step_id="s1")
    assert bank and all(n.requirement == "optional" and n.step_id == "s1" for n in bank)
    ex = cls_ew(receipt_result=_mk_rec(), premises={"is_merchant_exempt": True})
    assert {n.key: n.requirement for n in ex} == {
        "monthly_prior_spend_vnd": "optional",
        "is_essential_service": "optional",
    }
    rev = cls_ew(receipt_result=_mk_rec(total=-1, status="review", warnings=["total_missing"]))
    assert [(n.key, n.requirement) for n in rev] == [("receipt_total", "mandatory")]

    legal, big, p_no = (
        _mk_legal(),
        _mk_rec("r0101", total=350_000_000),
        {"is_merchant_exempt": False},
    )
    assert {n.key: n.requirement for n in cls_ew(receipt_result=big, premises=p_no)} == {
        "monthly_prior_spend_vnd": "optional",
        "is_essential_service": "optional",
    }
    big_out = eval_ew(run_id="r", receipt_result=big, legal_result=legal, premises=p_no)
    assert big_out.status == "ok" and big_out.reason_code == "exceeds_limit"
    assert not any("monthly_prior_spend_vnd" in (e.quote or "") for e in big_out.calc_evidence)
    big_ex = eval_ew(
        run_id="r", receipt_result=big, legal_result=legal, premises=p_no, needs_exact_excess=True
    )
    assert big_ex.status == "needs_clarification"
    assert set(big_ex.missing_premises) == {"monthly_prior_spend_vnd", "is_essential_service"}

    reg = _mk_rec("r0102", total=120_000_000, seller="Công ty TNHH Thiết bị Văn phòng ABC")
    assert (
        eval_ew(run_id="r", receipt_result=reg, legal_result=legal, premises=p_no).reason_code
        == "exceeds_limit"
    )
    reg_ex = eval_ew(
        run_id="r", receipt_result=reg, legal_result=legal, premises=p_no, needs_exact_excess=True
    )
    assert reg_ex.status == "needs_clarification" and reg_ex.missing_premises == [
        "monthly_prior_spend_vnd"
    ]


def test_ewallet_100m_boundary_and_dpl_premise_needs() -> None:
    from evidence_route.rules.dpl_penalty import classify_dpl_premise_needs
    from evidence_route.rules.ewallet import (
        classify_ewallet_premise_needs as cls_ew,
    )
    from evidence_route.rules.ewallet import (
        evaluate_ewallet_monthly_limit as eval_ew,
    )

    legal, r65 = _mk_legal(), _mk_rec("r0103", total=65_000_000)
    p100 = {"is_merchant_exempt": False, "monthly_prior_spend_vnd": 35_000_000}
    assert {n.key: n.requirement for n in cls_ew(receipt_result=r65, premises=p100)} == {
        "is_essential_service": "optional"
    }
    assert (
        eval_ew(run_id="r", receipt_result=r65, legal_result=legal, premises=p100).reason_code
        == "within_limit"
    )
    p_over = {"is_merchant_exempt": False, "monthly_prior_spend_vnd": 35_000_001}
    over = eval_ew(run_id="r", receipt_result=r65, legal_result=legal, premises=p_over)
    assert over.status == "needs_clarification" and over.missing_premises == [
        "is_essential_service"
    ]

    s_out = eval_ew(
        run_id="r",
        receipt_result=_mk_rec("r0104", total=30_000_000),
        legal_result=legal,
        premises={"monthly_prior_spend_vnd": 50_000_000},
    )
    assert s_out.status == "ok" and s_out.reason_code == "within_limit"

    bi_desc = _mk_bi("2025-01-01", "2026-04-01", tool="describe_dataset")
    bi_2025 = _mk_bi("2025-01-01", "2026-01-01")
    dpl_m = classify_dpl_premise_needs(bi_result=bi_desc, premises=None, step_id="rs_dpl")
    assert [(n.key, n.requirement, n.step_id) for n in dpl_m] == [
        ("violation_year", "mandatory", "rs_dpl"),
        ("entity_scope", "mandatory", "rs_dpl"),
    ]
    dpl_27 = classify_dpl_premise_needs(bi_result=bi_2025, premises={"violation_year": 2027})
    assert [(n.key, n.requirement) for n in dpl_27] == [
        ("prior_year_2026_revenue_vnd", "mandatory")
    ]
    assert classify_dpl_premise_needs(bi_result=bi_2025, premises={"violation_year": 2026}) == ()
