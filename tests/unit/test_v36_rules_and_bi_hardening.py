"""W1-B regression tests for rule inputs, BI observations and monetary precision."""

from decimal import Decimal, localcontext

import pytest

from evidence_route.bi import normalize_bi_result
from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.rules import (
    RuleOutcome,
    build_grounded_response_claims,
    evaluate_dpl_cross_border_penalty_cap,
    evaluate_ewallet_monthly_limit,
)
from evidence_route.rules.common import _format_ratio_decimal, _format_vnd
from evidence_route.rules.ewallet import evaluate_ewallet_monthly_batch

RUN = "run_w1b"
STANDARD = dict(is_merchant_exempt=False, is_essential_service=False, monthly_prior_spend_vnd=0)
YEAR = {"start": "2025-01-01", "end": "2026-01-01"}
SCOPE = dict(metric_id="Revenue", unit="VND", scale=0, period=YEAR)


def _legal(*refs: str) -> ToolResult:
    evidence = [
        EvidenceItem(
            evidence_id=f"EV_RAG_rule_{i}",
            run_id=RUN,
            agent="legal",
            tool="legal_lookup",
            source_ref=ref,
            source_version="fixture",
        )
        for i, ref in enumerate(refs)
    ]
    return ToolResult(status="ok", evidence=evidence)


def _receipt(rid: str = "r0101", amount: int = 65_000_000) -> ToolResult:
    ev = EvidenceItem(
        evidence_id=f"EV_REC_{rid}_total",
        run_id=RUN,
        agent="receipt",
        tool="receipt_get",
        source_ref=f"receipt:{rid}",
        source_version="fixture",
        value=Decimal(amount),
        unit="VND",
    )
    data = dict(receipt_id=rid, total=str(amount), payment_method="e_wallet", issued_date="2026-01")
    return ToolResult(status="ok", evidence=[ev], data=data)


def _wallet(rec: ToolResult, *, grouped: bool) -> RuleOutcome:
    leg = _legal("V76:Điều 26 khoản 1")
    if grouped:
        items = [("a", _receipt("r0100", 35_000_001), leg), ("b", rec, leg)]
        (out,), _ = evaluate_ewallet_monthly_batch(run_id=RUN, items=items, premises=STANDARD)
        return out
    return evaluate_ewallet_monthly_limit(
        run_id=RUN,
        receipt_result=rec,
        legal_result=leg,
        premises={**STANDARD, "monthly_prior_spend_vnd": 35_000_001},
    )


def _aggregate(**overrides: object) -> ToolResult:
    data = dict(amount_minor=84_000_000_001, coverage_confirmed=True, status="observed")
    return normalize_bi_result(
        "aggregate_metric", {"scope": dict(SCOPE), "data": {**data, **overrides}}, run_id=RUN
    )


def _dpl(bi: ToolResult) -> RuleOutcome:
    return evaluate_dpl_cross_border_penalty_cap(
        run_id=RUN,
        bi_result=bi,
        legal_result=_legal("L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"),
        premises={"violation_year": 2026},
    )


def _abstained(out: RuleOutcome, reason: str) -> None:
    assert (out.status, out.reason_code) == ("abstained", reason)
    assert not out.calc_evidence and not out.derived_claims


@pytest.mark.parametrize("essential,clause", [(False, 3), (True, 1), (None, 1), (None, 3)])
def test_rule_statutory_clause_binding(essential: bool | None, clause: int) -> None:
    out = evaluate_ewallet_monthly_limit(
        run_id=RUN,
        receipt_result=_receipt(amount=310_000_000),
        legal_result=_legal(f"V76:Điều 26 khoản {clause}"),
        premises={**STANDARD, "is_essential_service": essential},
    )
    _abstained(out, "missing_statutory_clause_mismatch")


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize(
    "ev_update,data_update",
    [
        (None, {}),
        ({"run_id": "different"}, {}),
        ({"agent": "bi"}, {}),
        ({"evidence_id": "EV_REC_r0102_total"}, {}),
        ({"unit": "USD"}, {}),
        ({"value": "65000000"}, {}),
        ({}, {"total": "bad"}),
        ({}, {"total": 65_000_001}),
        ({}, {"receipt": {"total": 65_000_001}}),
    ],
)
def test_rule_operand_provenance(
    grouped: bool, ev_update: dict[str, object] | None, data_update: dict[str, object]
) -> None:
    rec = _receipt()
    evs = [] if ev_update is None else [rec.evidence[0].model_copy(update=ev_update)]
    rec = rec.model_copy(update={"evidence": evs, "data": {**rec.data, **data_update}})
    _abstained(_wallet(rec, grouped=grouped), "missing_operand_evidence")


@pytest.mark.parametrize(
    "bad",
    [
        {"coverage_confirmed": "false"},
        {"coverage_confirmed": 1},
        {"amount_minor": None},
        {"status": "known_zero", "amount_minor": None},
        {"status": "known_zero", "amount_minor": 1},
    ],
)
def test_bi_null_amount_normalization(bad: dict[str, object]) -> None:
    bi = _aggregate(**bad)
    assert bi.status == "insufficient"
    assert not build_grounded_response_claims(run_id=RUN, tool_results=[bi])


@pytest.mark.parametrize("tool", ["compare_periods", "breakdown_change"])
@pytest.mark.parametrize("side", ["previous", "current"])
@pytest.mark.parametrize(
    "bad",
    [
        {"coverage_confirmed": "false"},
        {"amount_minor": None},
        {"status": "known_zero"},
        {"status": "no_observations"},
        {"status": "no_valid_values"},
    ],
)
def test_bi_change_requires_valid_periods(tool: str, side: str, bad: dict[str, object]) -> None:
    period = dict(coverage_confirmed=True, amount_minor=10, status="observed")
    data = {"previous": period, "current": period, "delta_minor": 0, side: {**period, **bad}}
    if tool == "breakdown_change":
        data = {"overall": data, "groups": []}
    bi = normalize_bi_result(tool, {"scope": SCOPE, "data": data}, run_id=RUN)
    assert bi.status == "insufficient"


def _breakdown(**group: object) -> ToolResult:
    period = dict(coverage_confirmed=True, amount_minor=10)
    overall = dict(previous=period, current=period, delta_minor=0)
    data = dict(overall=overall, groups=[{"label": "North", "delta_minor": 0, **group}])
    return normalize_bi_result("breakdown_change", {"scope": SCOPE, "data": data}, run_id=RUN)


@pytest.mark.parametrize(
    "bad",
    [
        {"current_coverage_confirmed": 1},
        {"delta_minor": None},
        {"previous_status": "no_observations", "previous_minor": 10},
        {"current_status": "no_valid_values", "current_minor": 10},
        {"previous_status": "known_zero", "previous_minor": 10},
        {"current_status": "known_zero", "current_minor": None},
        {"current_status": "known_zero", "current_minor": "invalid"},
    ],
)
def test_breakdown_rejects_invalid_group(bad: dict[str, object]) -> None:
    bi = _breakdown(**bad)
    assert bi.status == "insufficient"
    assert not build_grounded_response_claims(run_id=RUN, tool_results=[bi])


def test_breakdown_accepts_confirmed_zero_and_omits_empty_group_claims() -> None:
    bi = _breakdown(previous_status="known_zero", previous_minor="0")
    assert bi.status == "ok"
    overall, delta = bi.evidence
    assert len(build_grounded_response_claims(run_id=RUN, tool_results=[bi])) == 2
    missing = delta.model_copy(update={"value": None})
    changed = bi.model_copy(update={"evidence": [overall, missing]})
    (claim,) = build_grounded_response_claims(run_id=RUN, tool_results=[changed])
    assert claim.evidence_ids == [overall.evidence_id]


@pytest.mark.parametrize("missing,kept", [(1, 2), (2, 1)])
def test_breakdown_cites_only_numeric_group_evidence(missing: int, kept: int) -> None:
    bi = _breakdown(net_contribution_pct="12.5")
    evidence = list(bi.evidence)
    evidence[missing] = evidence[missing].model_copy(update={"value": None})
    changed = bi.model_copy(update={"evidence": evidence})
    _, group = build_grounded_response_claims(run_id=RUN, tool_results=[changed])
    assert group.evidence_ids == [evidence[kept].evidence_id]


@pytest.mark.parametrize("tool", ["compare_periods", "breakdown_change"])
def test_bi_percentage_display_preserves_evidence_precision(tool: str) -> None:
    growth = Decimal("66.666666666666666666666666666666666667")
    data = dict(
        previous=dict(coverage_confirmed=True, amount_minor=3),
        current=dict(coverage_confirmed=True, amount_minor=5),
        delta_minor=2,
        growth_pct=str(growth),
    )
    if tool == "breakdown_change":
        data = {"overall": data, "groups": []}
    bi = normalize_bi_result(tool, {"scope": SCOPE, "data": data}, run_id=RUN)
    with localcontext() as ctx:
        ctx.prec = 6
        (claim,) = build_grounded_response_claims(run_id=RUN, tool_results=[bi])
        assert "66.66666666666666666666666667%" in claim.text
        assert ctx.prec == 6
    assert bi.evidence[-1].value == growth


@pytest.mark.parametrize("value", [None, "unknown", Decimal(1), Decimal("-0.01")])
def test_bi_claim_cannot_invent_zero(value: Decimal | str | None) -> None:
    bi = _aggregate(status="known_zero", amount_minor=0)
    assert build_grounded_response_claims(run_id=RUN, tool_results=[bi])
    ev = bi.evidence[0].model_copy(update={"value": value})
    assert not build_grounded_response_claims(
        run_id=RUN, tool_results=[bi.model_copy(update={"evidence": [ev]})]
    )


@pytest.mark.parametrize(
    "scope,ev",
    [
        ({"metric_id": "Profit"}, {}),
        ({"unit": "USD"}, {}),
        ({"scale": 2}, {}),
        ({"scale": False}, {}),
        ({"scale": 0.0}, {}),
        ({"scale": None}, {}),
        ({}, {"unit": "EUR"}),
        ({}, {"run_id": "different"}),
    ],
)
def test_dpl_currency_scale_validation(scope: dict[str, object], ev: dict[str, object]) -> None:
    bi = _aggregate()
    bi.data["scope"].update(scope)
    changed = bi.evidence[0].model_copy(update=ev)
    _abstained(_dpl(bi.model_copy(update={"evidence": [changed]})), "bi_operand_mismatch")


@pytest.mark.parametrize("grouped", [False, True])
def test_decimal_context_isolation(grouped: bool) -> None:
    with localcontext() as ctx:
        ctx.prec = 6
        out = _wallet(_receipt(), grouped=grouped)
        assert out.reason_code == "exceeds_limit"
        assert [e.value for e in out.calc_evidence[:2]] == [Decimal(100_000_001), Decimal(1)]
        assert ctx.prec == 6


def test_ratio_display_rounds_under_low_caller_precision() -> None:
    with localcontext() as ctx:
        ctx.prec = 3
        assert _format_ratio_decimal(Decimal("0.12345")) == Decimal("0.1235")
        assert ctx.prec == 3


def test_decimal_context_isolation_dpl_and_display() -> None:
    with localcontext() as ctx:
        ctx.prec = 6
        assert _dpl(_aggregate()).calc_evidence[-1].value == Decimal("4200000000.05")
        assert _format_vnd(Decimal("-12345678.9010")) == "-12.345.678,901 VND"
        assert ctx.prec == 6
