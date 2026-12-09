"""Unit tests for v3 P2 query-scope and mandatory vs optional premise classification."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

import evidence_route.contracts as _c
import evidence_route.planning as _pl
import evidence_route.policy as _po
from evidence_route.rules.dpl_penalty import classify_dpl_premise_needs as cls_dpl
from evidence_route.rules.dpl_penalty import evaluate_dpl_cross_border_penalty_cap as eval_dpl
from evidence_route.rules.ewallet import classify_ewallet_premise_needs as cls_ew
from evidence_route.rules.ewallet import evaluate_ewallet_monthly_limit as eval_ew

EvidenceItem, PolicyDecision, PolicyInput = _c.EvidenceItem, _c.PolicyDecision, _c.PolicyInput
PremiseNeed, ToolResult = _c.PremiseNeed, _c.ToolResult
classify_query_scope, extract_premises = _pl.classify_query_scope, _pl.extract_premises
merge_premise_needs, query_asks_exact_excess = _pl.merge_premise_needs, _pl.query_asks_exact_excess
resolve_premise_requirements = _pl.resolve_premise_requirements
build_clarification_question = _po.build_clarification_question
canonicalize_premise_key, decide_policy = _po.canonicalize_premise_key, _po.decide_policy

_GENERAL_QUERIES = [
    "Hạn mức giao dịch ví điện tử cá nhân theo V76 Điều 26 là bao nhiêu?",
    "Hạn mức 100 triệu đồng/tháng theo V76 Điều 26 khoản 1 áp dụng cho đối tượng nào?",
    "Thanh toán hóa đơn điện, nước, học phí qua ví điện tử có hạn mức 300 triệu đúng không?",
    "Quy định mức phạt tối đa chuyển dữ liệu cá nhân xuyên biên giới theo L91 Điều 8 là gì?",
    "Theo L91 Điều 8 khoản 4, trường hợp không có doanh thu năm trước liền kề "
    "phạt tối đa bao nhiêu?",
    "Theo V76 Điều 25 khoản 5, tổ chức ví điện tử có được nhận tiền mặt nạp vào ví không?",
    "Theo V76 Điều 30 khoản 2, thời hạn gửi báo cáo ví nghi ngờ gian lận là ngày nào?",
    "Theo L91 Điều 8 khoản 5, mức phạt tối đa 3 tỷ đồng áp dụng cho hành vi nào?",
    "Tài khoản cá nhân và khách hàng cá nhân dùng ví điện tử cá nhân chịu hạn mức nào?",
    "Thanh toán điện, nước, học phí qua ví điện tử: nhóm giao dịch này có nằm trong "
    "hạn mức 100 triệu/tháng không?",
    "Doanh nghiệp thu thập dữ liệu sinh trắc học của người lao động của mình có nghĩa vụ "
    "gì theo L91?",
    "Hạn mức thanh toán qua ví điện tử cá nhân theo V76 áp dụng cho loại giao dịch này ra sao?",
]

_SPECIFIC_CASES: list[tuple[str, tuple[str, ...], frozenset[str] | None]] = [
    ("Hóa đơn r0001 có vượt hạn mức ví điện tử không?", ("r0001",), None),
    ("Hóa đơn r0003 thanh toán có vượt hạn mức không?", (), None),
    ("Hóa đơn của tôi có vượt hạn mức không?", (), None),
    ("Hóa đơn của mình có vượt hạn mức ví điện tử không?", (), None),
    ("Ví điện tử cá nhân của mình tháng này có vượt hạn mức không?", (), None),
    ("This receipt exceeds the monthly e-wallet cap?", (), None),
    ("Tôi chi 120 triệu đồng qua ví điện tử cá nhân, có vượt hạn mức không?", (), None),
    ("Giao dịch 65tr bằng ví điện tử cá nhân có vượt trần V76 không?", (), None),
    ("Tháng này đã chi 45 triệu qua ví điện tử, giao dịch tiếp có vượt hạn mức không?", (), None),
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
    ("Tôi thanh toán bằng ví cho cửa hàng, khoản này có vượt hạn mức tháng không?", (), None),
    ("Tháng này tôi đã dùng ví đủ 100 triệu đồng, giao dịch tiếp có vượt hạn mức không?", (), None),
]


@pytest.mark.parametrize("query", _GENERAL_QUERIES)
def test_classify_query_scope_general_rule_queries(query: str) -> None:
    premises = extract_premises(query)
    assert premises.missing_premise_keys == ()
    assert classify_query_scope(query, premises=premises) == "general_rule"
    assert classify_query_scope(query) == "general_rule"


@pytest.mark.parametrize(("query", "attached", "planned"), _SPECIFIC_CASES)
def test_classify_query_scope_specific_transaction_queries(
    query: str, attached: tuple[str, ...], planned: frozenset[str] | None
) -> None:
    p = extract_premises(query, attached_receipt_ids=attached)
    scope = classify_query_scope(
        query, premises=p, attached_receipt_ids=attached, planned_agents=planned  # type: ignore[arg-type]
    )  # fmt: skip
    assert scope == "specific_transaction"


def test_query_asks_exact_excess_distinguishes_boolean_from_delta() -> None:
    assert not query_asks_exact_excess("Hóa đơn r0002 có vượt hạn mức ví điện tử không?")
    assert not query_asks_exact_excess("Hạn mức ví điện tử cá nhân là bao nhiêu?")
    assert query_asks_exact_excess("Hóa đơn r0002 vượt hạn mức bao nhiêu tiền?")
    assert query_asks_exact_excess("Giao dịch vượt quá hạn mức 100 triệu bao nhiêu VND?")
    assert query_asks_exact_excess("Chênh lệch vượt hạn mức là bao nhiêu?")
    assert query_asks_exact_excess("How much does this payment exceed the monthly cap?")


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
    assert man == ("payment_method", "monthly_prior_spend_vnd") and opt == ("is_essential_service",)
    assert not (set(man) & set(opt)) and (set(man) | set(opt)) <= set(missing)
    pol = PolicyInput(
        missing_premises=missing, mandatory_missing_keys=man,
        optional_missing_keys=opt, query_scope="specific_transaction",
    )  # fmt: skip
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
    miss_g = ("payment_method", "is_merchant_exempt", "monthly_prior_spend_vnd")
    scope_g, man_g, opt_g = resolve_premise_requirements(
        gen_q, premises=extract_premises(gen_q), missing_premises=miss_g,
        rule_needs=(PremiseNeed(key="payment_method", requirement="mandatory"),),
    )  # fmt: skip
    assert scope_g == "general_rule" and man_g == () and opt_g == miss_g
    pol_g = PolicyInput(
        missing_premises=miss_g, mandatory_missing_keys=man_g,
        optional_missing_keys=opt_g, query_scope=scope_g,
    )  # fmt: skip
    assert pol_g.blocking_missing_keys == ()
    exp_dpl = ("violation_year", "entity_scope")
    dpl_q = (
        "Dựa trên doanh thu của công ty, tính mức phạt tối đa khi vi phạm chuyển dữ liệu "
        "xuyên biên giới."
    )
    dpl_p = extract_premises(dpl_q)
    assert dpl_p.dpl_uses_company_revenue and dpl_p.missing_premise_keys == exp_dpl
    assert resolve_premise_requirements(dpl_q, premises=dpl_p) == (
        "specific_transaction", exp_dpl, (),
    )  # fmt: skip
    q_5 = (
        "Công ty tôi vi phạm chuyển dữ liệu cá nhân xuyên biên giới, dựa theo doanh thu "
        "công ty thì mức phạt tối đa 5% là bao nhiêu?"
    )
    p_5 = extract_premises(q_5)
    assert p_5.dpl_uses_company_revenue and p_5.missing_premise_keys == exp_dpl
    q_st = (
        "Theo L91 Điều 8 khoản 4, tổ chức vi phạm phạt tối đa 5% hay 3 tỷ khi không có doanh thu?"
    )
    p_st = extract_premises(q_st)
    assert p_st.dpl_uses_company_revenue is False and p_st.missing_premise_keys == ()


def _ev(
    eid: str, agent: str, tool: str, ref: str, val: Any, unit: str | None = None,
    quote: str | None = None,
) -> EvidenceItem:  # fmt: skip
    return EvidenceItem(
        evidence_id=eid, run_id="r", agent=agent, tool=tool,  # type: ignore[arg-type]
        source_ref=ref, source_version="v1", value=val, unit=unit, quote=quote,
    )  # fmt: skip


def _mk_rec(
    rid: str = "r0099", total: int = 120_000_000, pm: str | None = "e_wallet",
    seller: str = "Công ty TNHH Dịch vụ Tổng hợp", status: str = "ok",
    warnings: list[str] | None = None, items: list[str] | None = None,
) -> ToolResult:  # fmt: skip
    tot = Decimal(total) if total >= 0 else None
    ev = [
        _ev(f"EV_REC_{rid}_total", "receipt", "receipt_get", f"receipt:{rid}", tot, "VND"),
        _ev(f"EV_REC_{rid}_pm", "receipt", "receipt_get", f"receipt:{rid}", pm),
        _ev(f"EV_REC_{rid}_date", "receipt", "receipt_get", f"receipt:{rid}", "2026-02-10", "date"),
        _ev(f"EV_REC_{rid}_seller", "receipt", "receipt_get", f"receipt:{rid}", seller),
    ]
    data = {
        "receipt_id": rid, "total": total if total >= 0 else None, "payment_method": pm,
        "issued_date": "2026-02-10", "seller_name": seller,
        "item_names": items if items is not None else ["Thanh toán hợp đồng"],
    }  # fmt: skip
    return ToolResult(status=status, evidence=ev, data=data, warnings=warnings or [])  # type: ignore[arg-type]


def _mk_legal() -> ToolResult:
    refs = ("V76:Điều 26 khoản 1", "V76:Điều 26 khoản 3")
    ev = [
        _ev(f"EV_RAG_t00{i}", "legal", "legal_lookup", r, r, quote=r) for i, r in enumerate(refs, 1)
    ]
    return ToolResult(status="ok", evidence=ev, data={"corpus": "legal"}, warnings=[])


def _mk_bi(start: str, end: str, tool: str = "aggregate_metric") -> ToolResult:
    q = f"coverage=[2025-01-01, 2026-04-01) period=[{start}, {end})"
    ev = [_ev("EV_BI_test_rev", "bi", tool, "bi:Revenue", Decimal("84000000000"), "VND", q)]
    data = {"scope": {"start": start, "end": end}, "coverage": {"end": "2026-04-01"}}
    return ToolResult(status="ok", evidence=ev, data=data)


def _run_ew(rec: ToolResult, prem: Any = None, exact: bool = False) -> Any:
    return eval_ew(
        run_id="r", receipt_result=rec, legal_result=_mk_legal(),
        premises=prem, needs_exact_excess=exact,
    )  # fmt: skip


def test_ewallet_exemptions_review_and_dominance() -> None:
    bank = cls_ew(receipt_result=_mk_rec(pm="bank_transfer"), step_id="s1")
    assert bank and all(n.requirement == "optional" and n.step_id == "s1" for n in bank)
    opt_both = {"monthly_prior_spend_vnd": "optional", "is_essential_service": "optional"}
    ex = cls_ew(receipt_result=_mk_rec(), premises={"is_merchant_exempt": True})
    assert {n.key: n.requirement for n in ex} == opt_both
    rev = cls_ew(receipt_result=_mk_rec(total=-1, status="review", warnings=["total_missing"]))
    assert [(n.key, n.requirement) for n in rev] == [("receipt_total", "mandatory")]
    big, p_no = _mk_rec("r0101", total=350_000_000), {"is_merchant_exempt": False}
    assert {n.key: n.requirement for n in cls_ew(receipt_result=big, premises=p_no)} == opt_both
    big_out = _run_ew(big, p_no)
    assert big_out.status == "ok" and big_out.reason_code == "exceeds_limit"
    assert not any("monthly_prior_spend_vnd" in (e.quote or "") for e in big_out.calc_evidence)
    big_ex = _run_ew(big, p_no, exact=True)
    assert big_ex.status == "needs_clarification"
    assert set(big_ex.missing_premises) == {"monthly_prior_spend_vnd", "is_essential_service"}
    reg = _mk_rec("r0102", total=120_000_000, seller="Công ty TNHH Thiết bị Văn phòng ABC")
    assert _run_ew(reg, p_no).reason_code == "exceeds_limit"
    reg_ex = _run_ew(reg, p_no, exact=True)
    assert reg_ex.status == "needs_clarification"
    assert reg_ex.missing_premises == ["monthly_prior_spend_vnd"]


def test_ewallet_100m_boundary_and_dpl_premise_needs() -> None:
    r65 = _mk_rec("r0103", total=65_000_000)
    p100 = {"is_merchant_exempt": False, "monthly_prior_spend_vnd": 35_000_000}
    assert {n.key: n.requirement for n in cls_ew(receipt_result=r65, premises=p100)} == {
        "is_essential_service": "optional"
    }
    assert _run_ew(r65, p100).reason_code == "within_limit"
    over = _run_ew(r65, {"is_merchant_exempt": False, "monthly_prior_spend_vnd": 35_000_001})
    assert over.status == "needs_clarification"
    assert over.missing_premises == ["is_essential_service"]
    s_out = _run_ew(_mk_rec("r0104", total=30_000_000), {"monthly_prior_spend_vnd": 50_000_000})
    assert s_out.status == "ok" and s_out.reason_code == "within_limit"
    bi_desc = _mk_bi("2025-01-01", "2026-04-01", tool="describe_dataset")
    bi_2025 = _mk_bi("2025-01-01", "2026-01-01")
    dpl_m = cls_dpl(bi_result=bi_desc, premises=None, step_id="rs_dpl")
    assert [(n.key, n.requirement, n.step_id) for n in dpl_m] == [
        ("violation_year", "mandatory", "rs_dpl"), ("entity_scope", "mandatory", "rs_dpl"),
    ]  # fmt: skip
    dpl_27 = cls_dpl(bi_result=bi_2025, premises={"violation_year": 2027})
    assert [(n.key, n.requirement) for n in dpl_27] == [
        ("prior_year_2026_revenue_vnd", "mandatory")
    ]
    assert cls_dpl(bi_result=bi_2025, premises={"violation_year": 2026}) == ()
    dpl_28 = eval_dpl(
        run_id="r", bi_result=bi_2025, legal_result=_mk_legal(), premises={"violation_year": 2028}
    )
    q28 = dpl_28.clarification_question or ""
    assert dpl_28.status == "needs_clarification"
    assert dpl_28.missing_premises == ["prior_year_2027_revenue_vnd"]
    assert "2027" in q28 and "2025–2026" in q28 and "năm 2026" not in q28 and "năm 2025" not in q28


def _dec(**overrides: Any) -> PolicyDecision:
    base: dict[str, Any] = {
        "planned_agents": frozenset({"legal"}), "executed_tool_statuses": {"legal": ("ok",)},
        "has_verified_claims": True,
    }  # fmt: skip
    return decide_policy(PolicyInput(**(base | overrides)))


def test_policy_optional_only_and_general_rule_answer_without_over_clarify() -> None:
    ok, g = PolicyDecision(action="answer", reason_code="verified"), "general_rule"
    opt_k = ("monthly_prior_spend_vnd", "is_essential_service")
    gen_k = ("is_merchant_exempt", "monthly_prior_spend_vnd")
    assert _dec(
        rule_id="ewallet_monthly_limit", rule_status="ok",
        missing_premises=opt_k, optional_missing_keys=opt_k,
    ) == ok  # fmt: skip
    assert _dec(query_scope=g, missing_premises=gen_k, optional_missing_keys=gen_k) == ok
    assert _dec(query_scope=g, missing_premises=("is_merchant_exempt", "violation_year")) == ok
    ambig = _dec(query_scope=g, missing_premises=("legal_notice_obligation",))
    assert ambig.action == "clarify" and (ambig.clarification_question or "").endswith("?")


def test_policy_mixed_mandatory_optional_fail_closed_and_aliases() -> None:
    opt2 = ("monthly_prior_spend_vnd", "is_essential_service")
    mixed = _dec(
        attached_receipt_ids=("r0005",), rule_id="ewallet_monthly_limit", rule_status="review",
        missing_premises=("is_merchant_exempt", *opt2),
        mandatory_missing_keys=("is_merchant_exempt",), optional_missing_keys=opt2,
    )  # fmt: skip
    q = mixed.clarification_question or ""
    assert mixed.action == "clarify" and mixed.reason_code == "missing_ewallet_premises"
    assert (
        q.endswith("?") and "đvcntt" in q.lower() and "(2)" not in q and "trước đó" not in q.lower()
    )
    bi_fc = _dec(
        planned_agents=frozenset({"bi"}), executed_tool_statuses={"bi": ("ok",)},
        query_scope="general_rule", missing_premises=("bi_period_year",),
        optional_missing_keys=("bi_period_year",),
    )  # fmt: skip
    assert bi_fc.action == "clarify" and bi_fc.reason_code == "missing_bi_premises"
    assert (bi_fc.clarification_question or "").endswith("?")
    mm_fc = _dec(
        planned_agents=frozenset({"receipt"}), executed_tool_statuses={"receipt": ("ok",)},
        attached_receipt_ids=("r0019",), mismatch_fields=("total",),
    )  # fmt: skip
    assert mm_fc.action == "clarify" and mm_fc.reason_code == "receipt_field_mismatch_review"
    assert (mm_fc.clarification_question or "").endswith("?")
    aliases = (
        ("merchant_contract_exemption", "is_merchant_exempt"),
        ("prior_monthly_spend_vnd", "monthly_prior_spend_vnd"),
        ("essential_service", "is_essential_service"),
        ("ewallet_service_category", "is_essential_service"),
        ("service_category", "is_essential_service"),
    )
    assert all(canonicalize_premise_key(r) == e for r, e in aliases)
    dedup = build_clarification_question(["merchant_contract_exemption", "is_merchant_exempt"])
    assert "(2)" not in dedup and dedup.endswith("?")
    cap = _dec(
        missing_premises=("provider_essential_cap",),
        mandatory_missing_keys=("provider_essential_cap",),
    )
    cq = cap.clarification_question or ""
    assert cap.action == "clarify" and cap.reason_code == "missing_ewallet_premises"
    assert cq.endswith("?") and "điều 26 khoản 3" in cq.lower()
    assert _po.DEFAULT_CLARIFICATION_FALLBACK.endswith("?")


def test_p2_end_to_end_planning_rules_policy_flow() -> None:
    q_check = "Hóa đơn r0101 thanh toán ví điện tử, không phải ĐVCNTT, có vượt hạn mức tháng không?"
    q_exact = "Hóa đơn r0101 thanh toán ví điện tử, không phải ĐVCNTT, vượt hạn mức bao nhiêu tiền?"
    rec_big, legal = _mk_rec("r0101", total=350_000_000), _mk_legal()
    for query, expect in ((q_check, "answer"), (q_exact, "clarify")):
        prem = extract_premises(query, attached_receipt_ids=("r0101",))
        exact = query_asks_exact_excess(query)
        out = eval_ew(
            run_id="r", receipt_result=rec_big, legal_result=legal,
            premises=prem, needs_exact_excess=exact,
        )  # fmt: skip
        needs = cls_ew(receipt_result=rec_big, premises=prem, needs_exact_excess=exact)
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


def test_w2_merchant_prior_spend_k3_dpl_and_bi_premises() -> None:
    ep = extract_premises
    for q in (
        "Người dùng không ký làm đơn vị chấp nhận với đơn vị ví.",
        "Chủ ví không thuộc diện đơn vị chấp nhận theo hợp đồng.",
        "Khách hàng không có thỏa thuận làm điểm chấp nhận thanh toán.",
    ):
        assert ep(q).is_merchant_exempt is False
    for q in (
        "Đây là chi tiêu của khách hàng cá nhân qua ví điện tử.",
        "Chủ ví là cá nhân, hóa đơn r0001 có vượt hạn mức không?",
    ):
        assert ep(q, ("r0001",)).is_merchant_exempt is None
    q_ref = "Trần chi qua ví cá nhân có áp dụng cho hóa đơn r0006 không?"
    assert ep(q_ref, ("r0006",)).payment_method_override is None
    for q, exp in (
        ("Trước phiếu này, tổng chi trong tháng là 72.000.000 đồng.", Decimal("72000000")),
        ("Lũy kế giao dịch trong tháng: 13.000.000 đồng.", Decimal("13000000")),
        ("Từ đầu tháng tôi đã chi cùng nhóm 0 đồng.", Decimal("0")),
    ):
        assert ep(q).monthly_prior_spend_vnd == exp
    q_k3 = "Bên ví đã cấp riêng cho nhóm này mức bổ sung tối đa theo khoản 3."
    assert ep(q_k3).is_essential_service is True
    q_k3c = "Nếu là khoản thuộc nhóm đặc thù, bên ví đã cấp mức tối đa khoản 3."
    assert ep(q_k3c).is_essential_service is None
    for q in (
        "Vi pham sai quy dinh xay ra nam 2026, phat toi da?",
        "Chuyen du lieu trai luat nam 2026, tien phat toi da?",
    ):
        assert ep(q).violation_year == 2026
    seg_p = ep("Tính mức phạt tối đa L91 Điều 8 theo doanh thu BI Region=South và Product=POS.")
    assert seg_p.missing_premise_keys == ("violation_year",) and seg_p.bi_segment_filter is not None
    for q in (
        "Tổng tiền bán hàng kỳ đối soát là bao nhiêu đồng?",
        "Doanh số kỳ báo cáo nội bộ là bao nhiêu đồng?",
    ):
        assert "bi_period_year" in ep(q).missing_premise_keys
    q_meta = "Bộ dữ liệu BI bao phủ giai đoạn nào và có bao nhiêu dòng?"
    assert ep(q_meta).missing_premise_keys == ()


def test_w2_ewallet_category_straddle_and_not_applicable() -> None:
    p_no = {"is_merchant_exempt": False}
    p_no_46 = {"is_merchant_exempt": False, "monthly_prior_spend_vnd": 46_000_000}
    water = _mk_rec("r0201", total=150_000_000, items=["Tiền nước sinh hoạt tháng 10"])
    assert _run_ew(water, p_no_46).reason_code == "within_limit"
    stage = _mk_rec("r0202", total=105_000_000, items=["Bộ đèn sân khấu LED"])
    assert _run_ew(stage, p_no).reason_code == "exceeds_limit"
    ambig = _mk_rec("r0203", total=88_000_000, items=["Gói dịch vụ theo hợp đồng"])
    a_mid = _run_ew(ambig, p_no_46)
    assert a_mid.status == "needs_clarification"
    assert a_mid.missing_premises == ["is_essential_service"]
    p_low = {"is_merchant_exempt": False, "monthly_prior_spend_vnd": 10_000_000}
    assert _run_ew(ambig, p_low).reason_code == "within_limit"
    assert (
        _run_ew(_mk_rec("r0204", total=320_000_000, items=["Gói dịch vụ"]), p_no).reason_code
        == "exceeds_limit"
    )
    null_pm = _run_ew(_mk_rec("r0205", total=50_000_000, pm=None), p_no_46)
    assert null_pm.status == "needs_clarification" and "payment_method" in null_pm.missing_premises
    for rec, pr in (
        (_mk_rec("r0206", total=50_000_000, pm="bank_transfer"), {}),
        (_mk_rec("r0207", total=150_000_000, pm="e_wallet"), {"is_merchant_exempt": True}),
    ):
        ex = _run_ew(rec, pr)
        assert ex.status == "ok" and ex.calc_evidence[0].value == "within_limit"
        txt = ex.derived_claims[0].text.lower()
        assert "không áp dụng" in txt and "(not_applicable)" in txt
    dpl_seg = cls_dpl(
        bi_result=_mk_bi("2025-01-01", "2026-04-01", tool="describe_dataset"),
        premises={"bi_segment_filter": {"Region": ["South"]}},
    )
    assert [(n.key, n.requirement) for n in dpl_seg] == [("violation_year", "mandatory")]


def test_w2_2a_specific_tx_exceed_limit_scope_and_general_guards() -> None:
    ep, cs = extract_premises, classify_query_scope
    exp_ew, sp = ("is_merchant_exempt", "monthly_prior_spend_vnd"), "specific_transaction"
    for q in (
        "Phiếu này có làm quá giới hạn tháng theo Điều 26 không?",
        "Giao dịch trên có làm quá giới hạn tháng không?",
        "Phiếu này có quá trần tháng không?",
        "Giao dịch trên có quá mức tháng theo Điều 26 không?",
    ):
        p = ep(q, ("r0001",))
        assert p.missing_premise_keys == () and p.scenario_hint == "ewallet_monthly_limit"
        assert cs(q, premises=p, attached_receipt_ids=("r0001",)) == sp
    for q in (
        "Phiếu này có làm quá giới hạn tháng theo Điều 26 không?",
        "Hóa đơn trên có vượt giới hạn tháng theo Điều 26 không?",
        "Phiếu thanh toán này có quá trần tháng không?",
    ):
        p0 = ep(q, ())
        assert p0.mentions_unattached_receipt
        assert "unattached_generic_receipt" in p0.missing_premise_keys
        assert cs(q, premises=p0, attached_receipt_ids=()) == sp and cs(q, premises=ep(q)) == sp
    for q in (
        "Giao dịch trên có làm quá giới hạn tháng theo Điều 26 không?",
        "Giao dịch này có quá trần tháng theo V76 không?",
        "Khoản chi trên có quá mức tháng theo Điều 26 không?",
        "Khoản chuyển tiền này có vượt giới hạn tháng không?",
    ):
        p = ep(q, ())
        assert not p.mentions_unattached_receipt and p.missing_premise_keys == exp_ew
        scope, man, opt = resolve_premise_requirements(q, premises=p, attached_receipt_ids=())
        assert scope == sp and man == exp_ew and opt == ()
        dec = _dec(query_scope=scope, missing_premises=exp_ew, mandatory_missing_keys=man)
        assert dec.action == "clarify" and dec.reason_code == "missing_ewallet_premises"
    for q in (
        "Theo Điều 26 V76, giao dịch trên ví điện tử cá nhân có giới hạn bao nhiêu?",
        "Nhóm giao dịch này có làm quá giới hạn 100 triệu theo Điều 26 không?",
        "Theo Điều 26 khoản 1, vượt giới hạn tháng thì xử lý thế nào?",
    ):
        pg = ep(q, ())
        assert pg.missing_premise_keys == ()
        assert cs(q, premises=pg, attached_receipt_ids=()) == "general_rule"
    q100 = "Theo Điều 26 V76, giao dịch trên 100 triệu có vượt giới hạn tháng không?"
    qbi = "Doanh thu tháng 2 có vượt mức tháng 1 không?"
    assert ep(q100, ()).missing_premise_keys == ()
    assert ep(qbi, ()).scenario_hint != "ewallet_monthly_limit"
