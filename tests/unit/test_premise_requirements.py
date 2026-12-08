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
        "Tài khoản cá nhân và khách hàng cá nhân dùng ví điện tử cá nhân chịu hạn mức nào?",
        (
            "Thanh toán điện, nước, học phí qua ví điện tử: nhóm giao dịch này có nằm trong "
            "hạn mức 100 triệu/tháng không?"
        ),
        (
            "Doanh nghiệp thu thập dữ liệu sinh trắc học của người lao động của mình có nghĩa vụ "
            "gì theo L91?"
        ),
        "Hạn mức thanh toán qua ví điện tử cá nhân theo V76 áp dụng cho loại giao dịch này ra sao?",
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
        ("Hóa đơn của mình có vượt hạn mức ví điện tử không?", (), None),
        ("Ví điện tử cá nhân của mình tháng này có vượt hạn mức không?", (), None),
        ("This receipt exceeds the monthly e-wallet cap?", (), None),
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
        ("Giao dịch hôm qua của tôi qua ví có vượt hạn mức không?", (), None),
        (
            "Tôi thanh toán bằng ví điện tử cho một cửa hàng, "
            "khoản này có vượt hạn mức tháng không?",
            (),
            None,
        ),
        (
            "Tháng này tôi đã dùng ví điện tử đủ 100 triệu đồng, "
            "giao dịch tiếp theo có vượt hạn mức không?",
            (),
            None,
        ),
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
        "bi_period_year", "bi_denominator_period", "receipt_total", "unattached_generic_receipt",
    )  # fmt: skip
    all_missing = (*always_blocking, "payment_method", "monthly_prior_spend_vnd")
    try_demote = tuple(PremiseNeed(key=k, requirement="optional") for k in all_missing)

    man_s, opt_s = merge_premise_needs(all_missing, try_demote, query_scope="specific_transaction")
    assert man_s == always_blocking and opt_s == ("payment_method", "monthly_prior_spend_vnd")

    man_g, opt_g = merge_premise_needs(all_missing, try_demote, query_scope="general_rule")
    assert man_g == () and opt_g == ("payment_method", "monthly_prior_spend_vnd")
    pol_g = PolicyInput(
        missing_premises=all_missing, mandatory_missing_keys=man_g,
        optional_missing_keys=opt_g, query_scope="general_rule",
    )  # fmt: skip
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
    assert dpl_prem.dpl_uses_company_revenue is True
    assert dpl_prem.missing_premise_keys == ("violation_year", "entity_scope")
    scope_d, man_d, opt_d = resolve_premise_requirements(dpl_q, premises=dpl_prem)
    assert scope_d == "specific_transaction" and man_d == ("violation_year", "entity_scope")
    assert opt_d == ()

    q_5pct = (
        "Công ty tôi vi phạm chuyển dữ liệu cá nhân xuyên biên giới, dựa theo doanh thu "
        "công ty thì mức phạt tối đa 5% là bao nhiêu?"
    )
    p_5pct = extract_premises(q_5pct)
    assert p_5pct.dpl_uses_company_revenue is True
    assert p_5pct.missing_premise_keys == ("violation_year", "entity_scope")
    q_stat = (
        "Theo L91 Điều 8 khoản 4, tổ chức vi phạm phạt tối đa 5% hay 3 tỷ khi không có doanh thu?"
    )
    p_stat = extract_premises(q_stat)
    assert p_stat.dpl_uses_company_revenue is False and p_stat.missing_premise_keys == ()


def _ev(
    eid: str, agent: str, tool: str, ref: str, val: Any,
    unit: str | None = None, quote: str | None = None,
) -> Any:  # fmt: skip
    from evidence_route.contracts import EvidenceItem

    return EvidenceItem(
        evidence_id=eid, run_id="r", agent=agent, tool=tool,  # type: ignore[arg-type]
        source_ref=ref, source_version="v1", value=val, unit=unit, quote=quote,
    )  # fmt: skip


def _mk_rec(
    rid: str = "r0099", total: int = 120_000_000, pm: str | None = "e_wallet",
    seller: str = "Công ty TNHH Dịch vụ Tổng hợp", status: str = "ok",
    warnings: list[str] | None = None,
) -> Any:  # fmt: skip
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
        "receipt_id": rid, "total": total if total >= 0 else None, "payment_method": pm,
        "issued_date": "2026-02-10", "seller_name": seller, "item_names": ["Thanh toán hợp đồng"],
    }  # fmt: skip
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
    from evidence_route.rules.dpl_penalty import (
        classify_dpl_premise_needs,
        evaluate_dpl_cross_border_penalty_cap,
    )
    from evidence_route.rules.ewallet import classify_ewallet_premise_needs as cls_ew
    from evidence_route.rules.ewallet import evaluate_ewallet_monthly_limit as eval_ew

    legal, r65 = _mk_legal(), _mk_rec("r0103", total=65_000_000)
    p100 = {"is_merchant_exempt": False, "monthly_prior_spend_vnd": 35_000_000}
    assert {n.key: n.requirement for n in cls_ew(receipt_result=r65, premises=p100)} == {
        "is_essential_service": "optional"
    }
    ok_out = eval_ew(run_id="r", receipt_result=r65, legal_result=legal, premises=p100)
    assert ok_out.reason_code == "within_limit"
    p_over = {"is_merchant_exempt": False, "monthly_prior_spend_vnd": 35_000_001}
    over = eval_ew(run_id="r", receipt_result=r65, legal_result=legal, premises=p_over)
    assert over.status == "needs_clarification" and over.missing_premises == [
        "is_essential_service"
    ]
    s_out = eval_ew(
        run_id="r", receipt_result=_mk_rec("r0104", total=30_000_000),
        legal_result=legal, premises={"monthly_prior_spend_vnd": 50_000_000},
    )  # fmt: skip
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

    dpl_28 = evaluate_dpl_cross_border_penalty_cap(
        run_id="r", bi_result=bi_2025, legal_result=legal, premises={"violation_year": 2028}
    )
    q28 = dpl_28.clarification_question or ""
    assert dpl_28.status == "needs_clarification"
    assert dpl_28.missing_premises == ["prior_year_2027_revenue_vnd"]
    assert "2027" in q28 and "2025–2026" in q28 and "năm 2026" not in q28 and "năm 2025" not in q28


def _dec(**overrides: Any) -> Any:
    from evidence_route.contracts import PolicyInput
    from evidence_route.policy import decide_policy

    base: dict[str, Any] = {
        "planned_agents": frozenset({"legal"}),
        "executed_tool_statuses": {"legal": ("ok",)},
        "has_verified_claims": True,
    }
    base.update(overrides)
    return decide_policy(PolicyInput(**base))


def test_policy_optional_only_and_general_rule_answer_without_over_clarify() -> None:
    from evidence_route.contracts import PolicyDecision

    ok = PolicyDecision(action="answer", reason_code="verified")
    opt_keys = ("monthly_prior_spend_vnd", "is_essential_service")
    gen_keys = ("is_merchant_exempt", "monthly_prior_spend_vnd")
    assert _dec(
        rule_id="ewallet_monthly_limit", rule_status="ok",
        missing_premises=opt_keys, optional_missing_keys=opt_keys,
    ) == ok  # fmt: skip
    assert _dec(
        query_scope="general_rule", missing_premises=gen_keys, optional_missing_keys=gen_keys
    ) == ok  # fmt: skip
    assert _dec(
        query_scope="general_rule", missing_premises=("is_merchant_exempt", "violation_year")
    ) == ok  # fmt: skip
    ambig = _dec(query_scope="general_rule", missing_premises=("legal_notice_obligation",))
    assert ambig.action == "clarify" and (ambig.clarification_question or "").endswith("?")


def test_policy_mixed_mandatory_optional_fail_closed_and_aliases() -> None:
    from evidence_route.policy import (
        DEFAULT_CLARIFICATION_FALLBACK,
        build_clarification_question,
        canonicalize_premise_key,
    )

    opt2 = ("monthly_prior_spend_vnd", "is_essential_service")
    mixed = _dec(
        attached_receipt_ids=("r0005",),
        rule_id="ewallet_monthly_limit",
        rule_status="review",
        missing_premises=("is_merchant_exempt", *opt2),
        mandatory_missing_keys=("is_merchant_exempt",),
        optional_missing_keys=opt2,
    )
    q = mixed.clarification_question or ""
    assert mixed.action == "clarify" and mixed.reason_code == "missing_ewallet_premises"
    assert (
        q.endswith("?") and "đvcntt" in q.lower() and "(2)" not in q and "trước đó" not in q.lower()
    )

    bi_fc = _dec(
        planned_agents=frozenset({"bi"}),
        executed_tool_statuses={"bi": ("ok",)},
        query_scope="general_rule",
        missing_premises=("bi_period_year",),
        optional_missing_keys=("bi_period_year",),
    )
    assert bi_fc.action == "clarify" and bi_fc.reason_code == "missing_bi_premises"
    assert (bi_fc.clarification_question or "").endswith("?")

    mm_fc = _dec(
        planned_agents=frozenset({"receipt"}),
        executed_tool_statuses={"receipt": ("ok",)},
        attached_receipt_ids=("r0019",),
        mismatch_fields=("total",),
    )
    assert mm_fc.action == "clarify" and mm_fc.reason_code == "receipt_field_mismatch_review"
    assert (mm_fc.clarification_question or "").endswith("?")

    for raw, exp in (
        ("merchant_contract_exemption", "is_merchant_exempt"),
        ("prior_monthly_spend_vnd", "monthly_prior_spend_vnd"),
        ("essential_service", "is_essential_service"),
    ):
        assert canonicalize_premise_key(raw) == exp
    dedup = build_clarification_question(["merchant_contract_exemption", "is_merchant_exempt"])
    assert "(2)" not in dedup and dedup.endswith("?")
    cap = _dec(
        missing_premises=("provider_essential_cap",),
        mandatory_missing_keys=("provider_essential_cap",),
    )
    cq = cap.clarification_question or ""
    assert cap.action == "clarify" and cap.reason_code == "missing_ewallet_premises"
    assert cq.endswith("?") and "điều 26 khoản 3" in cq.lower()
    assert DEFAULT_CLARIFICATION_FALLBACK.endswith("?")


def test_p2_end_to_end_planning_rules_policy_flow() -> None:
    from evidence_route.contracts import PolicyDecision
    from evidence_route.planning import extract_premises, resolve_premise_requirements
    from evidence_route.rules.ewallet import (
        classify_ewallet_premise_needs,
        evaluate_ewallet_monthly_limit,
    )

    q_check = "Hóa đơn r0101 thanh toán ví điện tử, không phải ĐVCNTT, có vượt hạn mức tháng không?"
    q_exact = "Hóa đơn r0101 thanh toán ví điện tử, không phải ĐVCNTT, vượt hạn mức bao nhiêu tiền?"
    rec_big, legal = _mk_rec("r0101", total=350_000_000), _mk_legal()
    for query, expect in ((q_check, "answer"), (q_exact, "clarify")):
        prem = extract_premises(query, attached_receipt_ids=("r0101",))
        exact = query_asks_exact_excess(query)
        out = evaluate_ewallet_monthly_limit(
            run_id="r", receipt_result=rec_big, legal_result=legal,
            premises=prem, needs_exact_excess=exact,
        )  # fmt: skip
        needs = classify_ewallet_premise_needs(
            receipt_result=rec_big, premises=prem, needs_exact_excess=exact
        )
        missing = tuple(dict.fromkeys((*prem.missing_premise_keys, *(n.key for n in needs))))
        scope, man, opt = resolve_premise_requirements(
            query, premises=prem, attached_receipt_ids=("r0101",),
            missing_premises=missing, rule_needs=needs,
        )  # fmt: skip
        dec = _dec(
            attached_receipt_ids=("r0101",), rule_id="ewallet_monthly_limit",
            rule_status="ok" if out.status == "ok" else "review", missing_premises=missing,
            mandatory_missing_keys=man, optional_missing_keys=opt, query_scope=scope,
        )  # fmt: skip
        assert dec.action == expect
        if expect == "answer":
            assert dec == PolicyDecision(action="answer", reason_code="verified")
        else:
            q = dec.clarification_question or ""
            assert q.endswith("?") and "(1)" in q and "(2)" in q
