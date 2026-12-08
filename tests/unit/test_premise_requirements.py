"""Unit tests for v3 P2 query-scope and mandatory vs optional premise classification."""

from __future__ import annotations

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
