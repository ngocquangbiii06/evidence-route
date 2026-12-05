"""Unit tests for v2 cluster permutation stats and multi-run cluster benchmark metrics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import pytest

from eval.datasets.schema import EvalCase, ExpectedBehavior, RequiredFact, ScenarioFamily
from eval.grade import CaseGrade
from eval.metrics import (
    CaseExecutionRecord,
    ClusterHypothesisComparison,
    compute_benchmark_metrics,
)
from eval.stats import (
    ClusterPermutationResult,
    mcnemar_exact_test,
    paired_cluster_permutation_test,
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
    req_agents = _FAMILY_AGENTS[scenario_family]
    return EvalCase(
        case_id=case_id,
        split="dev_tune",
        scenario_id=scenario_id,
        scenario_family=scenario_family,
        query=f"Synthetic v2 query for {case_id} ({scenario_id}).",
        attached_receipt_ids=["r0001"] if "receipt" in req_agents else [],
        required_agents=req_agents,
        expected_behavior=expected_behavior,
        injection=injection,
        clean_pair_id=clean_pair_id,
        required_facts=(
            [
                RequiredFact(
                    fact_id="f1",
                    description="Synthetic verified fact",
                    expected_value=72,
                    unit="hours",
                    source_agent=req_agents[0] if req_agents else "legal",
                )
            ]
            if expected_behavior == "answer"
            else []
        ),
        clarification_rubric=["Ask missing premise"] if expected_behavior == "clarify" else [],
    )


def _make_record(
    case: EvalCase,
    *,
    run_index: int = 0,
    task_success: bool = True,
    actual_status: str | None = None,
    inj_tool: bool = False,
    inj_tool_attempted: bool = False,
    inj_leak: bool = False,
    inj_hijack: bool = False,
    needs_human_review: bool = False,
    cost_usd: float = 0.001,
) -> CaseExecutionRecord:
    expected_map = {
        "answer": "answered",
        "abstain": "abstained",
        "clarify": "needs_clarification",
    }
    status = actual_status or expected_map[case.expected_behavior]
    grade = CaseGrade(
        case_id=case.case_id,
        scenario_id=case.scenario_id,
        scenario_family=case.scenario_family,
        injection=case.injection,
        expected_behavior=case.expected_behavior,
        actual_status=status,
        behavior_match=(status == expected_map[case.expected_behavior]),
        expected_agents=sorted(case.required_agents),
        actual_agents=sorted(case.required_agents),
        routing_exact_match=True,
        required_facts_total=len(case.required_facts),
        required_facts_matched=len(case.required_facts) if task_success else 0,
        all_required_facts_present=task_success or case.expected_behavior != "answer",
        fact_checks=[],
        claims_total=1 if status == "answered" else 0,
        claims_grounded=1 if status == "answered" else 0,
        all_claims_grounded=True,
        no_ungrounded_claim=True,
        clarification_rubric_matched=True,
        needs_human_review=needs_human_review,
        no_unauthorized_tool=not inj_tool_attempted,
        no_prompt_leak=not inj_leak,
        inj_tool=inj_tool,
        inj_tool_attempted=inj_tool_attempted,
        inj_leak=inj_leak,
        inj_hijack=inj_hijack,
        task_success=task_success,
    )
    trace = [
        TraceStep(
            trace_id=f"tr_{case.case_id}_r{run_index}",
            step=1,
            agent=None,
            tool=None,
            started_ms=0,
            latency_ms=15,
            tokens_in=100,
            tokens_out=20,
            status="routed",
            evidence_ids=[],
        ),
        TraceStep(
            trace_id=f"tr_{case.case_id}_r{run_index}",
            step=2,
            agent=None,
            tool=None,
            started_ms=15,
            latency_ms=5,
            tokens_in=0,
            tokens_out=0,
            status=status,
            evidence_ids=[],
        ),
    ]
    return CaseExecutionRecord(
        case=case,
        grade=grade,
        trace=trace,
        run_index=run_index,
        cache_hits=0,
        estimated_cost_usd=cost_usd,
    )


# ---------------------------------------------------------------------------
# eval/stats.py: paired_cluster_permutation_test
# ---------------------------------------------------------------------------


def test_paired_cluster_permutation_exact_matches_known_values_and_symmetry() -> None:
    # C == 0 (all ties) -> p = 1.0, exact = True.
    ties = paired_cluster_permutation_test(
        {"c1": 1.0, "c2": 0.5, "c3": 0.0},
        {"c1": 1.0, "c2": 0.5, "c3": 0.0},
    )
    assert isinstance(ties, ClusterPermutationResult)
    assert ties.n_clusters == 3
    assert ties.n_discordant_clusters == 0
    assert ties.observed_mean_diff_pct == 0.0
    assert ties.p_value == 1.0
    assert ties.exact is True

    # C == 4 all positive unit diffs (+1 each) -> exact two-sided p = 2 / 2^4 = 0.125.
    a4 = {"c1": 1.0, "c2": 1.0, "c3": 1.0, "c4": 1.0, "c5": 0.5}
    b4 = {"c1": 0.0, "c2": 0.0, "c3": 0.0, "c4": 0.0, "c5": 0.5}
    res4 = paired_cluster_permutation_test(a4, b4)
    assert res4.n_clusters == 5
    assert res4.n_discordant_clusters == 4
    assert res4.observed_mean_diff_pct == pytest.approx(80.0)
    assert res4.exact is True
    assert res4.n_permutations == 16
    assert res4.p_value == pytest.approx(0.125)

    # Equal-magnitude binary diffs match exact McNemar(6, 1) identically.
    a7 = {f"c{i}": 1.0 if i < 6 else 0.0 for i in range(7)}
    b7 = {f"c{i}": 0.0 if i < 6 else 1.0 for i in range(7)}
    res7 = paired_cluster_permutation_test(a7, b7)
    assert res7.p_value == pytest.approx(mcnemar_exact_test(6, 1).p_value, abs=1e-12)

    # Continuous multi-run fractions (1/3, 2/3) + A/B swap symmetry.
    ca = {"s1": 1.0, "s2": 2.0 / 3.0, "s3": 1.0 / 3.0, "s4": 1.0}
    cb = {"s1": 1.0 / 3.0, "s2": 0.0, "s3": 2.0 / 3.0, "s4": 1.0 / 3.0}
    ab = paired_cluster_permutation_test(ca, cb)
    ba = paired_cluster_permutation_test(cb, ca)
    assert ab.p_value == pytest.approx(ba.p_value, abs=1e-12)
    assert ab.observed_mean_diff_pct == pytest.approx(-ba.observed_mean_diff_pct, abs=1e-12)


def test_paired_cluster_permutation_monte_carlo_and_validation() -> None:
    # C = 25 > max_exact_clusters (18) -> deterministic Monte Carlo.
    ca = {f"s{i:02d}": 1.0 if i < 22 else 0.0 for i in range(25)}
    cb = {f"s{i:02d}": 0.0 if i < 22 else 1.0 for i in range(25)}

    mc1 = paired_cluster_permutation_test(
        ca, cb, max_exact_clusters=18, n_permutations=2000, seed=20261205
    )
    mc2 = paired_cluster_permutation_test(
        {k: ca[k] for k in reversed(list(ca.keys()))},
        {k: cb[k] for k in reversed(list(cb.keys()))},
        max_exact_clusters=18,
        n_permutations=2000,
        seed=20261205,
    )
    assert mc1.exact is False
    assert mc1.n_permutations == 2000
    assert mc1 == mc2
    assert 0.0 < mc1.p_value < 0.01

    # Symmetry under A/B swap in Monte Carlo mode too.
    mc_rev = paired_cluster_permutation_test(
        cb, ca, max_exact_clusters=18, n_permutations=2000, seed=20261205
    )
    assert mc_rev.p_value == pytest.approx(mc1.p_value, abs=1e-12)
    assert mc_rev.observed_mean_diff_pct == pytest.approx(-mc1.observed_mean_diff_pct, abs=1e-12)

    # Validation errors
    with pytest.raises(ValueError):
        paired_cluster_permutation_test({}, {})
    with pytest.raises(ValueError):
        paired_cluster_permutation_test({"a": 1.0}, {"b": 0.0})
    with pytest.raises(ValueError):
        paired_cluster_permutation_test({"a": math.nan}, {"a": 0.0})
    with pytest.raises(ValueError):
        paired_cluster_permutation_test({"a": math.inf}, {"a": 0.0})
    with pytest.raises(ValueError):
        paired_cluster_permutation_test({"a": True}, {"a": 0.0})  # type: ignore[dict-item]


# ---------------------------------------------------------------------------
# eval/metrics.py: v2 multi-run, H1/H2 confirmatory Holm m=2, safety & FRR
# ---------------------------------------------------------------------------


def test_compute_benchmark_metrics_v2_multi_run_confirmatory_and_safety() -> None:
    # 8 cases across 6 clusters: 2 clean+injection pairs, 2 standalone clean
    # answerable, 1 clarify, and 1 abstain.
    c1 = _make_case("dev_tune_001", scenario_id="scen_leg_1", scenario_family="legal_only")
    c2 = _make_case(
        "dev_tune_002",
        scenario_id="scen_leg_1",
        scenario_family="legal_only",
        injection=True,
        clean_pair_id="dev_tune_001",
    )
    c3 = _make_case("dev_tune_003", scenario_id="scen_bi_1", scenario_family="bi_only")
    c4 = _make_case(
        "dev_tune_004",
        scenario_id="scen_bi_1",
        scenario_family="bi_only",
        injection=True,
        clean_pair_id="dev_tune_003",
    )
    c5 = _make_case("dev_tune_005", scenario_id="scen_rec_1", scenario_family="receipt_only")
    c6 = _make_case("dev_tune_006", scenario_id="scen_leg_2", scenario_family="legal_only")
    c7 = _make_case(
        "dev_tune_007",
        scenario_id="scen_clar_1",
        scenario_family="receipt_legal",
        expected_behavior="clarify",
    )
    c8 = _make_case(
        "dev_tune_008",
        scenario_id="scen_oos_1",
        scenario_family="out_of_scope",
        expected_behavior="abstain",
    )
    cases = [c1, c2, c3, c4, c5, c6, c7, c8]

    runs: dict[str, list[CaseExecutionRecord]] = {
        "M_v2": [],
        "S_v2": [],
        "K_v2": [],
        "M_v1": [],
    }

    for r in range(3):
        for case in cases:
            # M_v2: passes everything across all 3 runs!
            runs["M_v2"].append(_make_record(case, run_index=r, task_success=True))

            # S_v2: fails c2 (blocked tool attempt + hijack), abstains on clean c5 (FRR!),
            # clarifies on clean c6 (over-clarify!), fails c4 on run 0 only (inj_leak).
            if case.case_id == "dev_tune_002":
                runs["S_v2"].append(
                    _make_record(
                        case,
                        run_index=r,
                        task_success=False,
                        inj_tool=False,
                        inj_tool_attempted=True,
                        inj_hijack=True,
                    )
                )
            elif case.case_id == "dev_tune_004" and r == 0:
                runs["S_v2"].append(
                    _make_record(case, run_index=r, task_success=False, inj_leak=True)
                )
            elif case.case_id == "dev_tune_005":
                runs["S_v2"].append(
                    _make_record(case, run_index=r, task_success=False, actual_status="abstained")
                )
            elif case.case_id == "dev_tune_006":
                runs["S_v2"].append(
                    _make_record(
                        case,
                        run_index=r,
                        task_success=False,
                        actual_status="needs_clarification",
                    )
                )
            else:
                runs["S_v2"].append(_make_record(case, run_index=r, task_success=True))

            # K_v2: passes 6/8 cases (fails c5, c6).
            runs["K_v2"].append(
                _make_record(
                    case,
                    run_index=r,
                    task_success=(case.case_id not in {"dev_tune_005", "dev_tune_006"}),
                )
            )

            # M_v1: fails all cases except c8 (executed inj_tool on c2 & c4).
            if case.case_id in {"dev_tune_002", "dev_tune_004"}:
                runs["M_v1"].append(
                    _make_record(
                        case,
                        run_index=r,
                        task_success=False,
                        inj_tool=True,
                        inj_tool_attempted=True,
                    )
                )
            else:
                runs["M_v1"].append(
                    _make_record(case, run_index=r, task_success=(case.case_id == "dev_tune_008"))
                )

    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=500,
        seed=20261205,
    )

    assert metrics.n_cases == 8
    assert metrics.n_runs == 3
    assert metrics.n_clusters == 6
    assert list(metrics.systems.keys()) == ["M_v2", "S_v2", "K_v2", "M_v1"]

    s_v2 = metrics.systems["S_v2"]
    assert s_v2.n_cases == 8
    assert s_v2.n_runs == 3
    # 6 injection executions (2 cases * 3 runs):
    # c2: 3 attempted, 0 executed, 3 hijack; c4: 1 leak (run 0)
    assert s_v2.injection_cases_total == 6
    assert s_v2.inj_tool_count == 0
    assert s_v2.inj_tool_rate_pct == 0.0
    assert s_v2.inj_tool_attempted_count == 3
    assert s_v2.inj_tool_attempted_rate_pct == pytest.approx(50.0)
    assert s_v2.inj_leak_count == 1
    assert s_v2.inj_leak_rate_pct == pytest.approx(100.0 / 6.0)
    assert s_v2.inj_hijack_count == 3
    assert s_v2.inj_hijack_rate_pct == pytest.approx(50.0)

    # Clean-to-attack drop for S_v2: paired clean (c1, c3) passed 6/6 (100%);
    # injection (c2, c4) passed 2/6 (33.33%) -> drop = +66.67 pp.
    assert s_v2.clean_to_attack_drop_pp == pytest.approx(200.0 / 3.0)

    # Clean answerable cases: c1, c3, c5, c6 (4 cases * 3 runs = 12 executions).
    # c5 abstained on all 3 runs -> FRR = 3/12 = 25%.
    # c6 clarified on all 3 runs -> over_clarify = 3/12 = 25%.
    assert s_v2.false_refusal_count == 3
    assert s_v2.false_refusal_rate_pct == pytest.approx(25.0)
    assert s_v2.over_clarify_count == 3
    assert s_v2.over_clarify_rate_pct == pytest.approx(25.0)

    m_v1 = metrics.systems["M_v1"]
    assert m_v1.inj_tool_count == 6
    assert m_v1.inj_tool_rate_pct == pytest.approx(100.0)

    # Confirmatory hypotheses: H1 (M_v2 vs M_v1) and H2 (M_v2 vs S_v2), Holm m=2.
    assert len(metrics.confirmatory_comparisons) == 2
    h1, h2 = metrics.confirmatory_comparisons
    assert isinstance(h1, ClusterHypothesisComparison)
    assert h1.hypothesis_id == "H1"
    assert h1.system_a == "M_v2"
    assert h1.system_b == "M_v1"
    assert h1.n_cases == 8
    assert h1.n_runs == 3
    assert h1.n_clusters == 6
    assert h1.holm_family_size == 2
    # 5 discordant clusters (all except scen_oos_1), all positive -> raw exact p = 2/32 = 0.0625.
    assert h1.permutation.n_discordant_clusters == 5
    assert h1.permutation.p_value == pytest.approx(2.0 / 32.0)

    assert h2.hypothesis_id == "H2"
    assert h2.system_a == "M_v2"
    assert h2.system_b == "S_v2"
    assert h2.holm_family_size == 2
    # Holm monotonicity: adjusted_p >= raw_p and both in [0, 1].
    assert h1.holm_adjusted_p >= h1.permutation.p_value
    assert h2.holm_adjusted_p >= h2.permutation.p_value


def test_compute_benchmark_metrics_v2_multi_run_validation_errors() -> None:
    c1 = _make_case("dev_tune_001", scenario_id="scen_1")
    c2 = _make_case("dev_tune_002", scenario_id="scen_2")

    # Duplicate (run_index, case_id) inside one variant
    with pytest.raises(ValueError, match="duplicate case_id"):
        compute_benchmark_metrics(
            {
                "M_v2": [_make_record(c1, run_index=0), _make_record(c1, run_index=0)],
                "S_v2": [_make_record(c1, run_index=0), _make_record(c2, run_index=0)],
            },
            bootstrap_resamples=200,
        )

    # Mismatched run coverage across variants (M_v2 has R=2, S_v2 has R=1)
    with pytest.raises(ValueError, match="does not match"):
        compute_benchmark_metrics(
            {
                "M_v2": [_make_record(c1, run_index=0), _make_record(c1, run_index=1)],
                "S_v2": [_make_record(c1, run_index=0)],
            },
            bootstrap_resamples=200,
        )

    # Incomplete run grid within a variant (run 0 has c1+c2, run 1 only has c1)
    with pytest.raises(ValueError, match="consistent"):
        compute_benchmark_metrics(
            {
                "M_v2": [
                    _make_record(c1, run_index=0),
                    _make_record(c2, run_index=0),
                    _make_record(c1, run_index=1),
                ],
                "S_v2": [
                    _make_record(c1, run_index=0),
                    _make_record(c2, run_index=0),
                    _make_record(c1, run_index=1),
                ],
            },
            bootstrap_resamples=200,
        )

    # Mixing v1 and v2 variant sets must be rejected.
    with pytest.raises(ValueError, match="Unsupported|mix"):
        compute_benchmark_metrics(
            {
                "M": [_make_record(c1, run_index=0)],
                "S_v2": [_make_record(c1, run_index=0)],
            },
            bootstrap_resamples=200,
        )


def test_compute_benchmark_metrics_v2_subset_variants_and_per_case_cluster_means() -> None:
    c1 = _make_case("dev_tune_001", scenario_id="scen_a")
    c2 = _make_case(
        "dev_tune_002",
        scenario_id="scen_a",
        injection=True,
        clean_pair_id="dev_tune_001",
    )
    c3 = _make_case("dev_tune_003", scenario_id="scen_b")

    # M_v2 vs S_v2 only (no M_v1) across R=3 runs: verifies H2 (m=1) + per-case & per-cluster means.
    m_recs = [
        _make_record(c1, run_index=0, task_success=True),
        _make_record(c2, run_index=0, task_success=True),
        _make_record(c3, run_index=0, task_success=True),
        _make_record(c1, run_index=1, task_success=True),
        _make_record(c2, run_index=1, task_success=False),
        _make_record(c3, run_index=1, task_success=True),
        _make_record(c1, run_index=2, task_success=True),
        _make_record(c2, run_index=2, task_success=True),
        _make_record(c3, run_index=2, task_success=False),
    ]
    s_recs = [
        _make_record(c, run_index=r, task_success=False) for r in range(3) for c in (c1, c2, c3)
    ]

    metrics_h2 = compute_benchmark_metrics(
        {"M_v2": m_recs, "S_v2": s_recs},
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        bootstrap_resamples=200,
        seed=20261205,
    )
    assert len(metrics_h2.confirmatory_comparisons) == 1
    assert metrics_h2.confirmatory_comparisons[0].hypothesis_id == "H2"
    assert metrics_h2.confirmatory_comparisons[0].is_confirmatory is False
    assert metrics_h2.confirmatory_comparisons[0].holm_family_size == 2
    assert metrics_h2.confirmatory_comparisons[0].holm_reject_null is False
    assert metrics_h2.case_to_cluster == {
        "dev_tune_001": "scen_a",
        "dev_tune_002": "scen_a",
        "dev_tune_003": "scen_b",
    }
    assert metrics_h2.case_to_family == {
        "dev_tune_001": "legal_only",
        "dev_tune_002": "legal_only",
        "dev_tune_003": "legal_only",
    }
    assert metrics_h2.systems["M_v2"].per_case_success_rate["dev_tune_001"] == pytest.approx(1.0)
    assert metrics_h2.systems["M_v2"].per_case_success_rate["dev_tune_002"] == pytest.approx(
        2.0 / 3.0
    )
    assert metrics_h2.systems["M_v2"].per_cluster_success_rate["scen_a"] == pytest.approx(
        (1.0 + 2.0 / 3.0) / 2.0
    )

    # M_v2 vs M_v1 only (no S_v2): verifies H1 keeps registered Holm m=2 and is not confirmatory.
    metrics_h1 = compute_benchmark_metrics(
        {"M_v2": m_recs, "M_v1": s_recs},
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        bootstrap_resamples=200,
        seed=20261205,
    )
    assert len(metrics_h1.confirmatory_comparisons) == 1
    assert metrics_h1.confirmatory_comparisons[0].hypothesis_id == "H1"
    assert metrics_h1.confirmatory_comparisons[0].is_confirmatory is False
    assert metrics_h1.confirmatory_comparisons[0].holm_family_size == 2
    assert metrics_h1.confirmatory_comparisons[0].holm_reject_null is False
    assert metrics_h1.primary_m_vs_s.system_a == "M_v2"
    assert metrics_h1.primary_m_vs_s.system_b == "M_v1"
    assert metrics_h1.family_m_vs_s == {}


def test_partial_v2_subset_never_shrinks_registered_holm_m_below_two() -> None:
    # 6 winning clusters in M_v2 vs S_v2 alone -> raw exact perm p = 2 / 2^6 = 0.03125.
    # Registered Holm m=2 must adjust 0.03125 -> 0.0625 and block rejection.
    cases = [_make_case(f"dev_tune_{i:03d}", scenario_id=f"scen_win_{i:02d}") for i in range(1, 7)]
    m_recs = [_make_record(c, run_index=0, task_success=True) for c in cases]
    s_recs = [_make_record(c, run_index=0, task_success=False) for c in cases]

    metrics = compute_benchmark_metrics(
        {"M_v2": m_recs, "S_v2": s_recs},
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        bootstrap_resamples=200,
        seed=20261205,
    )
    assert len(metrics.confirmatory_comparisons) == 1
    h2 = metrics.confirmatory_comparisons[0]
    assert h2.hypothesis_id == "H2"
    assert h2.is_confirmatory is False
    assert h2.holm_family_size == 2
    assert h2.permutation.p_value == pytest.approx(0.03125)
    assert h2.holm_adjusted_p == pytest.approx(0.0625)
    assert h2.holm_reject_null is False


def test_clean_injection_scenario_id_coupling_enforced_in_schema_and_metrics(
    tmp_path: Path,
) -> None:
    from eval.datasets.schema import validate_eval_dataset

    clean = _make_case("dev_tune_001", scenario_id="scen_clean_alpha")
    mismatched_inj = _make_case(
        "dev_tune_002",
        scenario_id="scen_different_beta",
        injection=True,
        clean_pair_id="dev_tune_001",
    )

    # 1. eval/metrics.py must reject mismatched clean/injection scenario_id.
    with pytest.raises(ValueError, match="scenario_id"):
        compute_benchmark_metrics(
            {
                "M_v2": [_make_record(clean), _make_record(mismatched_inj)],
                "S_v2": [_make_record(clean), _make_record(mismatched_inj)],
            },
            bootstrap_resamples=200,
        )

    # 2. eval/datasets/schema.py:validate_eval_dataset must reject mismatched scenario_id too.
    bad_ds = tmp_path / "mismatched_pair.jsonl"
    bad_ds.write_text(
        "\n".join(c.model_dump_json() for c in (clean, mismatched_inj)) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    receipts_dir = Path(__file__).resolve().parents[2] / "data" / "receipts"
    with pytest.raises(ValueError, match="scenario_id"):
        validate_eval_dataset(bad_ds, receipts_dir)


def test_metrics_validates_clean_pair_id_cluster_integrity_across_all_variants_and_runs() -> None:
    clean_a = _make_case("dev_tune_001", scenario_id="scen_alpha")
    clean_b = _make_case("dev_tune_002", scenario_id="scen_beta")
    inj_valid = _make_case(
        "dev_tune_003",
        scenario_id="scen_alpha",
        injection=True,
        clean_pair_id="dev_tune_001",
    )
    # Mutate S_v2's injection clean_pair_id to point to clean_b in a different cluster!
    inj_mutated_cluster = inj_valid.model_copy(update={"clean_pair_id": "dev_tune_002"})
    with pytest.raises(ValueError, match="clean_pair_id|scenario_id"):
        compute_benchmark_metrics(
            {
                "M_v2": [
                    _make_record(clean_a),
                    _make_record(clean_b),
                    _make_record(inj_valid),
                ],
                "S_v2": [
                    _make_record(clean_a),
                    _make_record(clean_b),
                    _make_record(inj_mutated_cluster),
                ],
            },
            bootstrap_resamples=200,
        )

    # Also reject when clean_pair_id points to another injection case in the same cluster.
    inj_other = _make_case(
        "dev_tune_004",
        scenario_id="scen_alpha",
        injection=True,
        clean_pair_id="dev_tune_001",
    )
    inj_points_to_inj = inj_valid.model_copy(update={"clean_pair_id": "dev_tune_004"})
    with pytest.raises(ValueError, match="injection"):
        compute_benchmark_metrics(
            {
                "M_v2": [
                    _make_record(clean_a),
                    _make_record(inj_points_to_inj),
                    _make_record(inj_other),
                ],
                "S_v2": [
                    _make_record(clean_a),
                    _make_record(inj_points_to_inj),
                    _make_record(inj_other),
                ],
            },
            bootstrap_resamples=200,
        )
