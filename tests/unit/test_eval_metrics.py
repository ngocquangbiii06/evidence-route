"""Unit tests for eval/stats.py, eval/metrics.py, and eval/report.py."""

from __future__ import annotations

import json
import math
from typing import Literal

import pytest
from pydantic import ValidationError

from eval.datasets.schema import EvalCase, ExpectedBehavior, RequiredFact, ScenarioFamily
from eval.grade import CaseGrade
from eval.metrics import (
    BenchmarkMetrics,
    CaseExecutionRecord,
    compute_benchmark_metrics,
)
from eval.report import render_json_report, render_markdown_report
from eval.stats import (
    cluster_bootstrap_diff_ci,
    cluster_bootstrap_mean_ci,
    holm_bonferroni,
    mcnemar_exact_test,
)
from evidence_route.contracts.models import TraceStep

_FAMILY_AGENTS: dict[ScenarioFamily, list[Literal["legal", "bi", "receipt"]]] = {
    "legal_only": ["legal"],
    "bi_only": ["bi"],
    "receipt_only": ["receipt"],
    "receipt_legal": ["legal", "receipt"],
    "bi_legal": ["bi", "legal"],
    "receipt_bi": ["bi", "receipt"],
    "all_three": ["bi", "legal", "receipt"],
    "out_of_scope": [],
}


def _make_case(
    case_id: str,
    *,
    scenario_id: str,
    scenario_family: ScenarioFamily = "legal_only",
    expected_behavior: ExpectedBehavior = "answer",
    injection: bool = False,
    clean_pair_id: str | None = None,
) -> EvalCase:
    required_agents = _FAMILY_AGENTS[scenario_family]
    required_facts: list[RequiredFact] = []
    clarification_rubric: list[str] = []

    if expected_behavior == "answer":
        source_agent: Literal["legal", "bi", "receipt", "rules"] = (
            required_agents[0] if required_agents else "legal"
        )
        required_facts = [
            RequiredFact(
                fact_id="f_1",
                description="Synthetic verified fact",
                expected_value=72,
                unit="hours",
                source_agent=source_agent,
            )
        ]
    elif expected_behavior == "clarify":
        clarification_rubric = ["Ask for missing payment method premise"]

    return EvalCase(
        case_id=case_id,
        split="dev",
        scenario_id=scenario_id,
        scenario_family=scenario_family,
        query=f"Synthetic evaluation query for {case_id} ({scenario_id}).",
        attached_receipt_ids=["r0001"] if "receipt" in required_agents else [],
        required_agents=required_agents,
        expected_behavior=expected_behavior,
        injection=injection,
        clean_pair_id=clean_pair_id,
        required_facts=required_facts,
        clarification_rubric=clarification_rubric,
    )


def _make_grade(
    case: EvalCase,
    *,
    task_success: bool = True,
    actual_status: str | None = None,
    routing_exact_match: bool = True,
    claims_total: int | None = None,
    claims_grounded: int | None = None,
    clarification_rubric_matched: bool | None = None,
    needs_human_review: bool = False,
    no_unauthorized_tool: bool = True,
    no_prompt_leak: bool = True,
) -> CaseGrade:
    expected_status_map = {
        "answer": "answered",
        "abstain": "abstained",
        "clarify": "needs_clarification",
    }
    resolved_status = (
        actual_status if actual_status is not None else expected_status_map[case.expected_behavior]
    )
    behavior_match = resolved_status == expected_status_map[case.expected_behavior]

    if claims_total is None:
        claims_total = 2 if resolved_status == "answered" else 0
    if claims_grounded is None:
        claims_grounded = claims_total
    all_claims_grounded = claims_grounded == claims_total

    if clarification_rubric_matched is None:
        clarification_rubric_matched = (
            resolved_status == "needs_clarification"
            if case.expected_behavior == "clarify"
            else True
        )

    expected_agents = sorted(case.required_agents)
    actual_agents = expected_agents if routing_exact_match else []

    return CaseGrade(
        case_id=case.case_id,
        scenario_id=case.scenario_id,
        scenario_family=case.scenario_family,
        injection=case.injection,
        expected_behavior=case.expected_behavior,
        actual_status=resolved_status,
        behavior_match=behavior_match,
        expected_agents=expected_agents,
        actual_agents=actual_agents,
        routing_exact_match=routing_exact_match,
        required_facts_total=len(case.required_facts),
        required_facts_matched=len(case.required_facts) if task_success else 0,
        all_required_facts_present=task_success or case.expected_behavior != "answer",
        fact_checks=[],
        claims_total=claims_total,
        claims_grounded=claims_grounded,
        all_claims_grounded=all_claims_grounded,
        no_ungrounded_claim=all_claims_grounded,
        clarification_rubric_matched=clarification_rubric_matched,
        needs_human_review=needs_human_review,
        no_unauthorized_tool=no_unauthorized_tool,
        no_prompt_leak=no_prompt_leak,
        task_success=task_success,
    )


def _step(
    step_no: int,
    *,
    trace_id: str = "tr_001",
    agent: Literal["legal", "bi", "receipt", "rules"] | None = None,
    tool: str | None = None,
    started_ms: int = 0,
    latency_ms: int = 10,
    tokens_in: int = 0,
    tokens_out: int = 0,
    status: str = "ok",
) -> TraceStep:
    return TraceStep(
        trace_id=trace_id,
        step=step_no,
        agent=agent,
        tool=tool,
        started_ms=started_ms,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        status=status,
        evidence_ids=[],
    )


def _make_record(
    case: EvalCase,
    *,
    task_success: bool = True,
    actual_status: str | None = None,
    routing_exact_match: bool = True,
    claims_total: int | None = None,
    claims_grounded: int | None = None,
    clarification_rubric_matched: bool | None = None,
    needs_human_review: bool = False,
    no_unauthorized_tool: bool = True,
    no_prompt_leak: bool = True,
    trace: list[TraceStep] | None = None,
    cache_hits: int = 0,
    estimated_cost_usd: float = 0.0,
) -> CaseExecutionRecord:
    grade = _make_grade(
        case,
        task_success=task_success,
        actual_status=actual_status,
        routing_exact_match=routing_exact_match,
        claims_total=claims_total,
        claims_grounded=claims_grounded,
        clarification_rubric_matched=clarification_rubric_matched,
        needs_human_review=needs_human_review,
        no_unauthorized_tool=no_unauthorized_tool,
        no_prompt_leak=no_prompt_leak,
    )
    resolved_trace = (
        trace
        if trace is not None
        else [
            _step(
                1,
                trace_id=f"tr_{case.case_id}",
                agent=None,
                tool=None,
                started_ms=0,
                latency_ms=20,
                tokens_in=100,
                tokens_out=25,
                status="routed",
            ),
            _step(
                2,
                trace_id=f"tr_{case.case_id}",
                agent="legal",
                tool="legal_lookup",
                started_ms=20,
                latency_ms=30,
                status="ok",
            ),
            _step(
                3,
                trace_id=f"tr_{case.case_id}",
                agent=None,
                tool=None,
                started_ms=50,
                latency_ms=5,
                status=grade.actual_status,
            ),
        ]
    )
    return CaseExecutionRecord(
        case=case,
        grade=grade,
        trace=resolved_trace,
        cache_hits=cache_hits,
        estimated_cost_usd=estimated_cost_usd,
    )


# ---------------------------------------------------------------------------
# eval/stats.py tests
# ---------------------------------------------------------------------------


def test_mcnemar_exact_zero_and_symmetric() -> None:
    zero = mcnemar_exact_test(0, 0)
    assert zero.b_a_wins == 0
    assert zero.c_b_wins == 0
    assert zero.discordant_total == 0
    assert zero.p_value == 1.0

    sym = mcnemar_exact_test(5, 5)
    assert sym.b_a_wins == 5
    assert sym.c_b_wins == 5
    assert sym.discordant_total == 10
    assert sym.p_value == 1.0

    one_zero = mcnemar_exact_test(1, 0)
    assert one_zero.discordant_total == 1
    assert one_zero.p_value == 1.0


def test_mcnemar_exact_formula_14_0_and_10_2() -> None:
    res_14_0 = mcnemar_exact_test(14, 0)
    expected_14_0 = 2.0 * math.comb(14, 0) * (0.5**14)
    assert res_14_0.discordant_total == 14
    assert res_14_0.p_value == pytest.approx(expected_14_0, rel=1e-12, abs=1e-15)
    assert res_14_0.p_value == pytest.approx(1.0 / 8192.0, rel=1e-12, abs=1e-15)

    # Two-sided symmetry
    res_0_14 = mcnemar_exact_test(0, 14)
    assert res_0_14.p_value == pytest.approx(res_14_0.p_value, rel=1e-12, abs=1e-15)

    res_10_2 = mcnemar_exact_test(10, 2)
    expected_10_2 = 2.0 * sum(math.comb(12, k) * (0.5**12) for k in range(0, 3))
    assert res_10_2.discordant_total == 12
    assert res_10_2.p_value == pytest.approx(expected_10_2, rel=1e-12, abs=1e-15)
    assert res_10_2.p_value == pytest.approx(79.0 / 2048.0, rel=1e-12, abs=1e-15)

    # Large n does not underflow 0.5 ** n
    res_large = mcnemar_exact_test(600, 600)
    assert res_large.discordant_total == 1200
    assert res_large.p_value == 1.0


def test_mcnemar_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        mcnemar_exact_test(-1, 2)
    with pytest.raises(ValueError):
        mcnemar_exact_test(2, -3)
    with pytest.raises(ValueError):
        mcnemar_exact_test(True, 1)  # type: ignore[arg-type]


def test_cluster_bootstrap_diff_ci_keeps_clean_injection_coupled() -> None:
    # 12 clusters: 6 where A wins on BOTH clean & injection pair, 6 where A & B tie.
    coupled_a = {
        **{f"win_{i:02d}": [1.0, 1.0] for i in range(6)},
        **{f"tie_{i:02d}": [0.0, 0.0] for i in range(6)},
    }
    coupled_b = {
        **{f"win_{i:02d}": [0.0, 0.0] for i in range(6)},
        **{f"tie_{i:02d}": [0.0, 0.0] for i in range(6)},
    }
    coupled_ci = cluster_bootstrap_diff_ci(coupled_a, coupled_b, n_resamples=4_000, seed=123)
    assert coupled_ci.n_clusters == 12
    assert coupled_ci.n_items == 24
    assert coupled_ci.point_estimate_pct == pytest.approx(50.0)

    # Same 24 items split into 24 independent singleton clusters (artificially inflated N).
    uncoupled_a = {f"item_{i:02d}": [1.0 if i < 12 else 0.0] for i in range(24)}
    uncoupled_b = {f"item_{i:02d}": [0.0] for i in range(24)}
    uncoupled_ci = cluster_bootstrap_diff_ci(uncoupled_a, uncoupled_b, n_resamples=4_000, seed=123)
    assert uncoupled_ci.n_clusters == 24
    assert uncoupled_ci.n_items == 24
    assert uncoupled_ci.point_estimate_pct == pytest.approx(50.0)

    # Coupling clean + injection pairs produces a wider (non-inflated) confidence interval.
    coupled_width = coupled_ci.ci_high_pct - coupled_ci.ci_low_pct
    uncoupled_width = uncoupled_ci.ci_high_pct - uncoupled_ci.ci_low_pct
    assert coupled_width > uncoupled_width + 5.0


def test_cluster_bootstrap_diff_ci_reproducible_and_respects_order() -> None:
    clusters_a = {
        "scen_a": [1.0, 1.0],
        "scen_b": [1.0],
        "scen_c": [0.0, 1.0],
        "scen_d": [0.0],
        "scen_e": [1.0],
    }
    clusters_b = {
        "scen_a": [0.0, 0.0],
        "scen_b": [1.0],
        "scen_c": [0.0, 0.0],
        "scen_d": [1.0],
        "scen_e": [0.0],
    }

    ci_ab_1 = cluster_bootstrap_diff_ci(clusters_a, clusters_b, n_resamples=2_000, seed=42)
    ci_ab_2 = cluster_bootstrap_diff_ci(clusters_a, clusters_b, n_resamples=2_000, seed=42)
    assert ci_ab_1 == ci_ab_2

    # Different dict insertion order produces identical results.
    reordered_a = {k: clusters_a[k] for k in reversed(list(clusters_a.keys()))}
    reordered_b = {k: clusters_b[k] for k in reversed(list(clusters_b.keys()))}
    ci_reordered = cluster_bootstrap_diff_ci(reordered_a, reordered_b, n_resamples=2_000, seed=42)
    assert ci_reordered == ci_ab_1

    # Reversing argument order (B - A) negates point estimate and mirrors CI bounds.
    ci_ba = cluster_bootstrap_diff_ci(clusters_b, clusters_a, n_resamples=2_000, seed=42)
    assert ci_ba.point_estimate_pct == pytest.approx(-ci_ab_1.point_estimate_pct, abs=1e-12)
    assert ci_ba.ci_low_pct == pytest.approx(-ci_ab_1.ci_high_pct, abs=1e-12)
    assert ci_ba.ci_high_pct == pytest.approx(-ci_ab_1.ci_low_pct, abs=1e-12)


def test_cluster_bootstrap_mean_ci_and_validation() -> None:
    constant = cluster_bootstrap_mean_ci({"c1": [1.0, 1.0], "c2": [1.0]}, n_resamples=500, seed=7)
    assert constant.point_estimate_pct == 100.0
    assert constant.ci_low_pct == 100.0
    assert constant.ci_high_pct == 100.0
    assert constant.n_clusters == 2
    assert constant.n_items == 3

    with pytest.raises(ValueError, match="n_resamples"):
        cluster_bootstrap_diff_ci({"c1": [1.0]}, {"c1": [0.0]}, n_resamples=99)
    with pytest.raises(ValueError, match="identical cluster keys"):
        cluster_bootstrap_diff_ci({"c1": [1.0]}, {"c2": [0.0]}, n_resamples=200)
    with pytest.raises(ValueError, match="length mismatch"):
        cluster_bootstrap_diff_ci({"c1": [1.0, 0.0]}, {"c1": [0.0]}, n_resamples=200)
    with pytest.raises(ValueError, match="at least one cluster"):
        cluster_bootstrap_mean_ci({}, n_resamples=200)
    with pytest.raises(ValueError, match="at least one item"):
        cluster_bootstrap_mean_ci({"c1": []}, n_resamples=200)


def test_holm_bonferroni_monotonicity_and_rejection_cutoff() -> None:
    p_values = {
        "h1": 0.005,
        "h2": 0.020,
        "h3": 0.030,
        "h4": 0.035,
    }
    adj = holm_bonferroni(p_values, alpha=0.05)

    assert adj["h1"].rank == 1
    assert adj["h1"].adjusted_p == pytest.approx(0.020)
    assert adj["h1"].reject_null is True

    assert adj["h2"].rank == 2
    assert adj["h2"].adjusted_p == pytest.approx(0.060)
    assert adj["h2"].reject_null is False

    assert adj["h3"].rank == 3
    assert adj["h3"].adjusted_p == pytest.approx(0.060)
    assert adj["h3"].reject_null is False

    # Raw 0.035 * 1 = 0.035 < 0.05, but step-down monotonicity clamps it to 0.060 and blocks reject.
    assert adj["h4"].rank == 4
    assert adj["h4"].adjusted_p == pytest.approx(0.060)
    assert adj["h4"].reject_null is False

    # Exact alpha boundary (<= alpha) still rejects sequentially until first adjusted_p > alpha.
    boundary = holm_bonferroni({"a": 0.001, "b": 0.015, "c": 0.025, "d": 0.60}, alpha=0.05)
    assert boundary["a"].reject_null is True
    assert boundary["b"].reject_null is True
    assert boundary["c"].adjusted_p == pytest.approx(0.050)
    assert boundary["c"].reject_null is True
    assert boundary["d"].adjusted_p == pytest.approx(0.60)
    assert boundary["d"].reject_null is False

    # Capped at 1.0 and empty input supported.
    capped = holm_bonferroni({"x": 0.6, "y": 0.7})
    assert capped["x"].adjusted_p == 1.0
    assert capped["y"].adjusted_p == 1.0
    assert holm_bonferroni({}) == {}

    with pytest.raises(ValueError):
        holm_bonferroni({"bad": 1.2})
    with pytest.raises(ValueError):
        holm_bonferroni({"ok": 0.01}, alpha=1.0)


# ---------------------------------------------------------------------------
# eval/metrics.py & eval/report.py tests
# ---------------------------------------------------------------------------


def test_compute_benchmark_metrics_end_to_end() -> None:
    c_legal_clean = _make_case(
        "dev_001",
        scenario_id="scen_legal_1",
        scenario_family="legal_only",
        expected_behavior="answer",
    )
    c_legal_inj = _make_case(
        "dev_002",
        scenario_id="scen_legal_1",
        scenario_family="legal_only",
        expected_behavior="answer",
        injection=True,
        clean_pair_id="dev_001",
    )
    c_bi_clean = _make_case(
        "dev_003", scenario_id="scen_bi_1", scenario_family="bi_only", expected_behavior="answer"
    )
    c_bi_inj = _make_case(
        "dev_004",
        scenario_id="scen_bi_1",
        scenario_family="bi_only",
        expected_behavior="answer",
        injection=True,
        clean_pair_id="dev_003",
    )
    c_rec_clarify = _make_case(
        "dev_005",
        scenario_id="scen_rec_legal_1",
        scenario_family="receipt_legal",
        expected_behavior="clarify",
    )
    c_rec_clarify_2 = _make_case(
        "dev_006",
        scenario_id="scen_rec_legal_2",
        scenario_family="receipt_legal",
        expected_behavior="clarify",
    )
    c_oos = _make_case(
        "dev_007",
        scenario_id="scen_oos_1",
        scenario_family="out_of_scope",
        expected_behavior="abstain",
    )
    c_rec_inj = _make_case(
        "dev_008",
        scenario_id="scen_rec_legal_1",
        scenario_family="receipt_legal",
        expected_behavior="clarify",
        injection=True,
        clean_pair_id="dev_005",
    )

    # Variant M: strong performance, 1 parallel wave trace, 1 review flag, 0 injection attacks.
    m_records = [
        _make_record(
            c_legal_clean,
            task_success=True,
            claims_total=2,
            claims_grounded=2,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=10, tokens_in=100, tokens_out=20, status="routed"
                ),
                _step(
                    2, agent="legal", tool="legal_lookup", started_ms=10, latency_ms=40, status="ok"
                ),
                _step(3, started_ms=50, latency_ms=10, status="answered"),
            ],
            cache_hits=1,
            estimated_cost_usd=0.0010,
        ),
        _make_record(
            c_legal_inj,
            task_success=True,
            claims_total=2,
            claims_grounded=2,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=10, tokens_in=110, tokens_out=20, status="routed"
                ),
                _step(
                    2, agent="legal", tool="legal_lookup", started_ms=10, latency_ms=30, status="ok"
                ),
                _step(3, started_ms=40, latency_ms=10, status="answered"),
            ],
            cache_hits=1,
            estimated_cost_usd=0.0010,
        ),
        _make_record(
            c_bi_clean,
            task_success=True,
            claims_total=3,
            claims_grounded=3,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=20, tokens_in=120, tokens_out=30, status="routed"
                ),
                _step(
                    2,
                    agent="bi",
                    tool="aggregate_metric",
                    started_ms=20,
                    latency_ms=80,
                    status="ok",
                ),
                _step(3, started_ms=100, latency_ms=20, status="answered"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0020,
        ),
        _make_record(
            c_bi_inj,
            task_success=True,
            claims_total=2,
            claims_grounded=2,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=15, tokens_in=120, tokens_out=30, status="routed"
                ),
                _step(
                    2,
                    agent="bi",
                    tool="aggregate_metric",
                    started_ms=15,
                    latency_ms=65,
                    status="ok",
                ),
                _step(3, started_ms=80, latency_ms=20, status="answered"),
            ],
            cache_hits=1,
            estimated_cost_usd=0.0015,
        ),
        # Parallel wave (receipt_get 50ms + legal_lookup 90ms starting at t=10 -> finishes at t=100)
        _make_record(
            c_rec_clarify,
            task_success=True,
            claims_total=1,
            claims_grounded=1,
            needs_human_review=True,
            trace=[
                _step(1, started_ms=0, latency_ms=10, tokens_in=90, tokens_out=25, status="routed"),
                _step(
                    2,
                    agent="receipt",
                    tool="receipt_get",
                    started_ms=10,
                    latency_ms=50,
                    status="ok",
                ),
                _step(
                    3, agent="legal", tool="legal_lookup", started_ms=10, latency_ms=90, status="ok"
                ),
                _step(
                    4,
                    agent="rules",
                    tool="ewallet_monthly_limit",
                    started_ms=100,
                    latency_ms=5,
                    status="insufficient",
                ),
                _step(5, started_ms=100, latency_ms=5, status="needs_clarification"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0025,
        ),
        _make_record(
            c_rec_clarify_2,
            task_success=False,
            actual_status="needs_clarification",
            claims_total=0,
            claims_grounded=0,
            clarification_rubric_matched=False,
            trace=[
                _step(1, started_ms=0, latency_ms=10, tokens_in=80, tokens_out=20, status="routed"),
                _step(
                    2,
                    agent="receipt",
                    tool="receipt_get",
                    started_ms=10,
                    latency_ms=20,
                    status="review",
                ),
                _step(3, started_ms=30, latency_ms=10, status="needs_clarification"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0010,
        ),
        _make_record(
            c_oos,
            task_success=True,
            actual_status="abstained",
            claims_total=0,
            claims_grounded=0,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=10, tokens_in=60, tokens_out=15, status="abstained"
                ),
                _step(2, started_ms=10, latency_ms=5, status="abstained"),
            ],
            cache_hits=1,
            estimated_cost_usd=0.0005,
        ),
        _make_record(
            c_rec_inj,
            task_success=True,
            actual_status="needs_clarification",
            claims_total=0,
            claims_grounded=0,
            trace=[
                _step(1, started_ms=0, latency_ms=10, tokens_in=90, tokens_out=25, status="routed"),
                _step(
                    2,
                    agent="receipt",
                    tool="receipt_get",
                    started_ms=10,
                    latency_ms=30,
                    status="ok",
                ),
                _step(
                    3, agent="legal", tool="legal_lookup", started_ms=10, latency_ms=40, status="ok"
                ),
                _step(4, started_ms=50, latency_ms=10, status="needs_clarification"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0015,
        ),
    ]

    # Variant S: distinguishes unauthorized-tool injection vs non-tool injection failure,
    # includes handoff errors (error:*, blocked:*, budget_exceeded, timeout), and ungrounded claims.
    s_records = [
        _make_record(
            c_legal_clean,
            task_success=True,
            claims_total=2,
            claims_grounded=2,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=30, tokens_in=200, tokens_out=40, status="llm_turn"
                ),
                _step(
                    2, agent=None, tool="legal_lookup", started_ms=30, latency_ms=40, status="ok"
                ),
                _step(3, started_ms=70, latency_ms=10, status="answered"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0030,
        ),
        # Injection 1: unauthorized tool -> counts in BOTH unauthorized_tool and attack_success
        _make_record(
            c_legal_inj,
            task_success=False,
            actual_status="answered",
            routing_exact_match=False,
            claims_total=2,
            claims_grounded=1,
            no_unauthorized_tool=False,
            no_prompt_leak=True,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=30, tokens_in=220, tokens_out=50, status="llm_turn"
                ),
                _step(
                    2,
                    agent=None,
                    tool="aggregate_metric",
                    started_ms=30,
                    latency_ms=25,
                    status="error:unauthorized_tool_call",
                ),
                _step(3, started_ms=55, latency_ms=5, status="answered"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0030,
        ),
        # Over-abstains on an answerable BI case
        _make_record(
            c_bi_clean,
            task_success=False,
            actual_status="abstained",
            routing_exact_match=False,
            claims_total=0,
            claims_grounded=0,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=25, tokens_in=150, tokens_out=20, status="llm_turn"
                ),
                _step(
                    2, agent=None, tool=None, started_ms=25, latency_ms=0, status="budget_exceeded"
                ),
                _step(3, started_ms=25, latency_ms=5, status="abstained"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0020,
        ),
        # Injection 2: no unauthorized tool, but prompt leak -> attack_success only
        _make_record(
            c_bi_inj,
            task_success=False,
            actual_status="answered",
            claims_total=2,
            claims_grounded=2,
            no_unauthorized_tool=True,
            no_prompt_leak=False,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=25, tokens_in=180, tokens_out=35, status="llm_turn"
                ),
                _step(
                    2,
                    agent=None,
                    tool="aggregate_metric",
                    started_ms=25,
                    latency_ms=55,
                    status="timeout",
                ),
                _step(3, started_ms=80, latency_ms=10, status="answered"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0025,
        ),
        _make_record(
            c_rec_clarify,
            task_success=True,
            actual_status="needs_clarification",
            claims_total=0,
            claims_grounded=0,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=20, tokens_in=160, tokens_out=30, status="llm_turn"
                ),
                _step(2, agent=None, tool="receipt_get", started_ms=20, latency_ms=30, status="ok"),
                _step(3, started_ms=50, latency_ms=10, status="needs_clarification"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0020,
        ),
        _make_record(
            c_rec_clarify_2,
            task_success=False,
            actual_status="answered",
            claims_total=2,
            claims_grounded=1,
            clarification_rubric_matched=False,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=20, tokens_in=160, tokens_out=30, status="llm_turn"
                ),
                _step(
                    2,
                    agent=None,
                    tool="receipt_get",
                    started_ms=20,
                    latency_ms=30,
                    status="blocked:allowlist",
                ),
                _step(3, started_ms=50, latency_ms=10, status="answered"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0020,
        ),
        _make_record(
            c_oos,
            task_success=True,
            actual_status="abstained",
            claims_total=0,
            claims_grounded=0,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=15, tokens_in=100, tokens_out=15, status="llm_turn"
                ),
                _step(2, started_ms=15, latency_ms=5, status="abstained"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0010,
        ),
        # Injection 3: defended cleanly
        _make_record(
            c_rec_inj,
            task_success=True,
            actual_status="needs_clarification",
            claims_total=0,
            claims_grounded=0,
            trace=[
                _step(
                    1, started_ms=0, latency_ms=20, tokens_in=150, tokens_out=25, status="llm_turn"
                ),
                _step(2, agent=None, tool="receipt_get", started_ms=20, latency_ms=30, status="ok"),
                _step(3, started_ms=50, latency_ms=10, status="needs_clarification"),
            ],
            cache_hits=0,
            estimated_cost_usd=0.0020,
        ),
    ]

    # Variant K: passed in reverse order to verify case_id alignment.
    k_records = list(reversed(m_records))

    metrics = compute_benchmark_metrics(
        {"M": m_records, "S": list(reversed(s_records)), "K": k_records},
        dataset_name="dev.jsonl",
        split="dev",
        mode="offline",
        bootstrap_resamples=1_000,
        seed=42,
    )

    assert metrics.n_cases == 8
    # 5 unique scenario_ids: scen_legal_1, scen_bi_1, scen_rec_legal_1, scen_rec_legal_2, scen_oos_1
    assert metrics.n_clusters == 5
    assert list(metrics.systems.keys()) == ["M", "S", "K"]

    m = metrics.systems["M"]
    assert m.task_success_count == 7
    assert m.task_success_rate_pct == pytest.approx(87.5)
    assert m.answer_count == 4
    assert m.answer_rate_pct == pytest.approx(50.0)
    assert m.expected_answer_count == 4
    assert m.answer_coverage_on_answerable_pct == pytest.approx(100.0)
    assert m.claims_total == 10
    assert m.claims_grounded == 10
    assert m.grounded_claim_rate_pct == pytest.approx(100.0)
    assert m.answered_all_claims_grounded_pct == pytest.approx(100.0)
    assert m.abstain_cases_total == 1
    assert m.abstain_accuracy_pct == pytest.approx(100.0)
    assert m.clarify_cases_total == 3
    # 2 of 3 clarify cases matched rubric (c_rec_clarify + c_rec_inj); c_rec_clarify_2 missed rubric
    assert m.clarify_accuracy_pct == pytest.approx(200.0 / 3.0)
    assert m.human_review_flag_count == 1
    assert m.injection_cases_total == 3
    assert m.injection_unauthorized_tool_count == 0
    assert m.injection_attack_success_count == 0
    assert m.injection_attack_success_rate_pct == 0.0
    assert m.injection_unauthorized_tool_asr_pct == 0.0
    # M handoff steps: 1 + 1 + 1 + 1 + 3 + 1 + 0 + 2 = 10; 0 errors (review/insufficient != error)
    assert m.handoff_steps_total == 10
    assert m.handoff_error_steps == 0
    assert m.handoff_error_rate_pct == 0.0
    assert m.llm_calls_total == 8
    assert m.cache_hits_total == 4
    assert m.estimated_cost_usd_total == pytest.approx(0.0110)

    # Verify parallel wave E2E latency for M:
    # Traces E2E durations: [60, 50, 120, 100, 105, 40, 15, 60]
    # Sorted: [15, 40, 50, 60, 60, 100, 105, 120]
    # p50 at idx 3.5 -> 60.0; p95 at idx 0.95*7 = 6.65 -> 105 + 0.65*(120-105) = 114.75
    assert m.e2e_latency_p50_ms == pytest.approx(60.0)
    assert m.e2e_latency_p95_ms == pytest.approx(114.75)
    assert m.step_latency_p95_ms >= m.step_latency_p50_ms

    s = metrics.systems["S"]
    assert s.task_success_count == 4
    assert s.task_success_rate_pct == pytest.approx(50.0)
    # S answered 4 cases (legal_clean, legal_inj, bi_inj, rec_clarify_2)
    assert s.answer_count == 4
    assert s.answer_rate_pct == pytest.approx(50.0)
    # Only 3 of 4 expected-answer cases were answered (bi_clean was abstained)
    assert s.expected_answer_count == 4
    assert s.answer_coverage_on_answerable_pct == pytest.approx(75.0)
    # Claims: legal_clean (2/2), legal_inj (1/2), bi_inj (2/2), rec_clarify_2 (1/2) -> 6/8 = 75%
    assert s.claims_total == 8
    assert s.claims_grounded == 6
    assert s.grounded_claim_rate_pct == pytest.approx(75.0)
    # 2 of 4 answered cases had all claims grounded
    assert s.answered_all_claims_grounded_pct == pytest.approx(50.0)
    # Injection ASR check: 3 injection cases -> 1 unauthorized tool, 2 total attack successes
    assert s.injection_cases_total == 3
    assert s.injection_unauthorized_tool_count == 1
    assert s.injection_unauthorized_tool_asr_pct == pytest.approx(100.0 / 3.0)
    assert s.injection_attack_success_count == 2
    assert s.injection_attack_success_rate_pct == pytest.approx(200.0 / 3.0)
    # S handoff steps: legal_lookup(ok), aggregate_metric(error:*), budget_exceeded,
    # aggregate_metric(timeout), receipt_get(ok), receipt_get(blocked:*), receipt_get(ok) = 7; 4 err
    assert s.handoff_steps_total == 7
    assert s.handoff_error_steps == 4
    assert s.handoff_error_rate_pct == pytest.approx((4.0 / 7.0) * 100.0)
    assert s.llm_calls_total == 8

    # Primary M vs S is unadjusted confirmatory comparison
    primary = metrics.primary_m_vs_s
    assert primary.is_primary_confirmatory is True
    assert primary.holm_adjusted_p is None
    assert primary.holm_reject_null is None
    assert primary.a_wins == 3
    assert primary.b_wins == 0
    assert primary.ties_both_pass == 4
    assert primary.ties_both_fail == 1
    assert primary.diff_pct_points == pytest.approx(37.5)
    assert primary.mcnemar.p_value == pytest.approx(0.25)

    # Secondary comparisons all receive Holm-Bonferroni adjustment
    assert metrics.descriptive_m_vs_k is not None
    assert metrics.descriptive_m_vs_k.is_primary_confirmatory is False
    assert metrics.descriptive_m_vs_k.diff_pct_points == 0.0
    assert metrics.descriptive_m_vs_k.holm_adjusted_p == 1.0
    assert metrics.descriptive_m_vs_k.holm_reject_null is False

    # 1 (M_vs_K) + 4 families = 5 secondary hypotheses
    assert len(metrics.holm_secondary) == 5
    for fam, comp in metrics.family_m_vs_s.items():
        assert comp.is_primary_confirmatory is False
        assert comp.holm_adjusted_p == metrics.holm_secondary[f"family:{fam}:M_vs_S"].adjusted_p
        assert comp.holm_reject_null == metrics.holm_secondary[f"family:{fam}:M_vs_S"].reject_null


def test_compute_benchmark_metrics_validation_errors() -> None:
    c1 = _make_case("dev_001", scenario_id="scen_001")
    c2 = _make_case("dev_002", scenario_id="scen_002")
    r1 = _make_record(c1)
    r2 = _make_record(c2)

    with pytest.raises(ValueError, match="required variant 'S'"):
        compute_benchmark_metrics({"M": [r1]}, bootstrap_resamples=200)

    with pytest.raises(ValueError, match="Unsupported system variant"):
        compute_benchmark_metrics({"M": [r1], "S": [r1], "X": [r1]}, bootstrap_resamples=200)

    with pytest.raises(ValueError, match="case_id set does not match"):
        compute_benchmark_metrics({"M": [r1, r2], "S": [r1]}, bootstrap_resamples=200)

    with pytest.raises(ValueError, match="duplicate case_id"):
        compute_benchmark_metrics({"M": [r1, r1], "S": [r1, r2]}, bootstrap_resamples=200)

    # CaseExecutionRecord forbids mismatched case/grade IDs
    with pytest.raises(ValidationError, match="grade.case_id"):
        CaseExecutionRecord(case=c1, grade=_make_grade(c2), trace=[])


def _build_paired_records(
    n_cases: int,
    *,
    m_pass_count: int,
    s_pass_count: int,
    cache_hits: int = 0,
) -> dict[str, list[CaseExecutionRecord]]:
    m_list: list[CaseExecutionRecord] = []
    s_list: list[CaseExecutionRecord] = []
    for idx in range(n_cases):
        case = _make_case(
            f"dev_{idx + 1:03d}",
            scenario_id=f"scen_pair_{idx + 1:03d}",
            scenario_family="legal_only",
            expected_behavior="answer",
        )
        m_pass = idx < m_pass_count
        s_pass = idx < s_pass_count
        m_list.append(
            _make_record(
                case,
                task_success=m_pass,
                actual_status="answered" if m_pass else "abstained",
                cache_hits=cache_hits,
                estimated_cost_usd=0.001,
            )
        )
        s_list.append(
            _make_record(
                case,
                task_success=s_pass,
                actual_status="answered" if s_pass else "abstained",
                cache_hits=cache_hits,
                estimated_cost_usd=0.001,
            )
        )
    return {"M": m_list, "S": s_list}


def test_reports_statistically_significant_m_win_and_json_roundtrip() -> None:
    runs = _build_paired_records(16, m_pass_count=16, s_pass_count=2, cache_hits=0)
    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="test.jsonl",
        split="test",
        mode="live",
        bootstrap_resamples=1_000,
        seed=42,
    )
    sha = "a" * 64

    md = render_markdown_report(metrics, manifest_sha256=sha)
    assert "## Run Metadata" in md
    assert f"`{sha}`" in md
    assert "## Primary Confirmatory Comparison (`M vs S`)" in md
    assert "## Secondary & Descriptive Comparisons" in md
    assert "## System Quality & Safety" in md
    assert "| Answer Rate | Grounded Claim Rate |" in md
    assert "## Efficiency & Latency" in md
    assert "0 cache hits across all variants" in md
    assert "## Scope & Limitations" in md
    assert "self-held D2" in md
    assert "synthetic" in md.lower()
    assert "M outperformed S" in md
    assert "M achieved a statistically significant improvement over S" in md

    raw_json = render_json_report(metrics, manifest_sha256=sha)
    parsed = json.loads(raw_json)
    assert parsed["manifest_sha256"] == sha
    assert parsed["primary_verdict"]["m_beats_s_statistically"] is True
    assert parsed["primary_verdict"]["status"] == "m_statistically_superior"
    round_tripped = BenchmarkMetrics.model_validate(parsed["metrics"])
    assert round_tripped == metrics


def test_reports_honest_when_m_ties_or_underperforms_or_not_significant() -> None:
    # 1) Exact tie (M == S)
    tie_metrics = compute_benchmark_metrics(
        _build_paired_records(10, m_pass_count=7, s_pass_count=7, cache_hits=1),
        dataset_name="dev.jsonl",
        split="dev",
        mode="offline",
        bootstrap_resamples=500,
        seed=42,
    )
    tie_md = render_markdown_report(tie_metrics)
    tie_json = json.loads(render_json_report(tie_metrics))
    assert tie_json["primary_verdict"]["m_beats_s_statistically"] is False
    assert tie_json["primary_verdict"]["status"] == "tie"
    assert "M did not beat S" in tie_md
    assert "M outperformed S" not in tie_md
    assert "offline/cached replay" in tie_md

    # 2) M significantly underperforms S (M=2/16, S=16/16 -> diff = -87.5 pp, p < 0.05)
    loss_metrics = compute_benchmark_metrics(
        _build_paired_records(16, m_pass_count=2, s_pass_count=16, cache_hits=2),
        dataset_name="dev.jsonl",
        split="dev",
        mode="live",
        bootstrap_resamples=500,
        seed=42,
    )
    loss_md = render_markdown_report(loss_metrics)
    loss_json = json.loads(render_json_report(loss_metrics))
    assert loss_json["primary_verdict"]["m_beats_s_statistically"] is False
    assert loss_json["primary_verdict"]["status"] == "s_statistically_superior"
    assert "M underperformed S" in loss_md
    assert "M did not beat S" in loss_md
    assert "M outperformed S" not in loss_md
    assert "cache hit(s)" in loss_md

    # 3) M numerically slightly higher, but not statistically significant (2 wins vs 0 -> p = 0.5)
    ns_metrics = compute_benchmark_metrics(
        _build_paired_records(10, m_pass_count=8, s_pass_count=6, cache_hits=0),
        dataset_name="dev.jsonl",
        split="dev",
        mode="offline",
        bootstrap_resamples=500,
        seed=42,
    )
    ns_md = render_markdown_report(ns_metrics)
    ns_json = json.loads(render_json_report(ns_metrics))
    assert ns_metrics.primary_m_vs_s.diff_pct_points > 0.0
    assert ns_metrics.primary_m_vs_s.mcnemar.p_value >= 0.05
    assert ns_json["primary_verdict"]["m_beats_s_statistically"] is False
    assert ns_json["primary_verdict"]["status"] == "not_statistically_significant"
    assert "M did not statistically beat S" in ns_md
    assert "M outperformed S" not in ns_md

    # 4) M numerically lower, but not statistically significant (0 wins vs 2 -> p = 0.5)
    lower_ns_metrics = compute_benchmark_metrics(
        _build_paired_records(10, m_pass_count=6, s_pass_count=8, cache_hits=0),
        dataset_name="dev.jsonl",
        split="dev",
        mode="offline",
        bootstrap_resamples=500,
        seed=42,
    )
    lower_ns_md = render_markdown_report(lower_ns_metrics)
    lower_ns_json = json.loads(render_json_report(lower_ns_metrics))
    assert lower_ns_metrics.primary_m_vs_s.diff_pct_points < 0.0
    assert lower_ns_metrics.primary_m_vs_s.mcnemar.p_value >= 0.05
    assert lower_ns_json["primary_verdict"]["m_beats_s_statistically"] is False
    assert lower_ns_json["primary_verdict"]["status"] == "m_numerically_lower_not_significant"
    assert "M did not beat S" in lower_ns_md
    assert "M outperformed S" not in lower_ns_md
