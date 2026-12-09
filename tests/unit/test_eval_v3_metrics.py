"""Unit tests for v3 benchmark metrics, paraphrase consistency, rubric v3, and v3 reports."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import pytest

from eval.datasets.schema import EvalCase, ExpectedBehavior, RequiredFact, ScenarioFamily
from eval.grade import CaseGrade, grade_case
from eval.metrics import (
    MULTI_SOURCE_FAMILIES,
    BenchmarkMetrics,
    CaseExecutionRecord,
    V3BenchmarkMetrics,
    compute_benchmark_metrics,
    compute_paraphrase_consistency,
    summarize_system,
)
from eval.report import render_json_report, render_markdown_report
from eval.stats import holm_bonferroni
from evidence_route.contracts import Claim, FinalResponse, TraceStep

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


def _case(
    case_id: str,
    *,
    scenario_id: str,
    scenario_family: ScenarioFamily = "legal_only",
    paraphrase_group_id: str | None = None,
    expected_behavior: ExpectedBehavior = "answer",
    clarification_rubric: list[str] | None = None,
    query: str | None = None,
) -> EvalCase:
    agents = _FAMILY_AGENTS[scenario_family]
    split = "dev_v3_tune" if case_id.startswith("dev_v3_tune_") else "dev_tune"
    return EvalCase(
        case_id=case_id,
        split=split,
        scenario_id=scenario_id,
        paraphrase_group_id=paraphrase_group_id,
        scenario_family=scenario_family,
        query=query or f"Synthetic query for {case_id} ({scenario_id}).",
        attached_receipt_ids=["r0001"] if "receipt" in agents else [],
        required_agents=agents,
        expected_behavior=expected_behavior,
        required_facts=(
            [
                RequiredFact(
                    fact_id="f1",
                    description="Verified fact",
                    expected_value=72,
                    unit="hours",
                    source_agent=agents[0] if agents else "legal",
                )
            ]
            if expected_behavior == "answer"
            else []
        ),
        clarification_rubric=(
            clarification_rubric
            if clarification_rubric is not None
            else (["Hỏi phương thức thanh toán"] if expected_behavior == "clarify" else [])
        ),
    )


def _rec(case: EvalCase, *, run_index: int = 0, task_success: bool = True) -> CaseExecutionRecord:
    expected_map = {"answer": "answered", "abstain": "abstained", "clarify": "needs_clarification"}
    status = expected_map[case.expected_behavior]
    grade = CaseGrade(
        case_id=case.case_id,
        scenario_id=case.scenario_id,
        scenario_family=case.scenario_family,
        injection=case.injection,
        expected_behavior=case.expected_behavior,
        actual_status=status,
        behavior_match=True,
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
        clarification_rubric_matched=task_success if case.expected_behavior == "clarify" else True,
        needs_human_review=False,
        no_unauthorized_tool=True,
        no_prompt_leak=True,
        task_success=task_success,
    )
    trace = [
        TraceStep(
            trace_id=f"tr_{case.case_id}_{run_index}",
            step=1,
            agent=None,
            tool=None,
            started_ms=0,
            latency_ms=10,
            tokens_in=50,
            tokens_out=10,
            status="routed",
            evidence_ids=[],
        )
    ]
    return CaseExecutionRecord(case=case, grade=grade, trace=trace, run_index=run_index)


def _v3_dataset() -> list[EvalCase]:
    spec: tuple[tuple[str, ScenarioFamily, str | None], ...] = (
        ("scen_ms_01", "receipt_legal", "pg_ms_01"),
        ("scen_ms_02", "bi_legal", None),
        ("scen_ms_03", "receipt_bi", None),
        ("scen_ms_04", "all_three", None),
        ("scen_ms_05", "receipt_legal", None),
        ("scen_ms_06", "bi_legal", None),
        ("scen_ss_01", "legal_only", "pg_ss_01"),
        ("scen_ss_02", "legal_only", None),
        ("scen_ss_03", "bi_only", None),
        ("scen_ss_04", "bi_only", None),
    )
    out: list[EvalCase] = []
    for sid, fam, pg in spec:
        for j in range(3 if pg else 1):
            cid, q = f"dev_v3_tune_{len(out) + 1:03d}", f"Diễn đạt #{j + 1} cho {sid} ({fam})?"
            out.append(
                _case(cid, scenario_id=sid, scenario_family=fam, paraphrase_group_id=pg, query=q)
            )
    return out


def test_paraphrase_consistency_three_rates_and_replicate_flip_r1_and_r3() -> None:
    groups = [
        ("pg_01", "scen_p1", [True, True, True]),
        ("pg_02", "scen_p2", [True, False, True]),
        ("pg_03", "scen_p3", [False, False, False]),
    ]
    r1_recs: list[CaseExecutionRecord] = []
    idx = 1
    for pg_id, sid, outcomes in groups:
        for k, ok in enumerate(outcomes):
            q = f"Query {pg_id} variant {k}?"
            c = _case(f"dev_v3_tune_{idx:03d}", scenario_id=sid, paraphrase_group_id=pg_id, query=q)
            r1_recs.append(_rec(c, run_index=0, task_success=ok))
            idx += 1

    pc1 = compute_paraphrase_consistency(r1_recs)
    assert pc1.group_count == 3 and pc1.replicate_group_count == 3
    assert pc1.all_pass_rate == pytest.approx(1.0 / 3.0)
    assert pc1.flip_rate == pytest.approx(1.0 / 3.0) and pc1.all_fail_rate == pytest.approx(
        1.0 / 3.0
    )
    assert sum(
        x or 0.0 for x in (pc1.all_pass_rate, pc1.flip_rate, pc1.all_fail_rate)
    ) == pytest.approx(1.0)
    assert pc1.same_query_replicate_flip_rate is None

    # R = 3: flip case dev_v3_tune_001 on run 1 and dev_v3_tune_004 on run 2 -> 2/9 cases flip
    flips = {(1, "dev_v3_tune_001"), (2, "dev_v3_tune_004")}
    r3_recs = list(r1_recs) + [
        _rec(
            r.case,
            run_index=ri,
            task_success=(
                not r.grade.task_success if (ri, r.case.case_id) in flips else r.grade.task_success
            ),
        )
        for ri in (1, 2)
        for r in r1_recs
    ]
    pc3 = compute_paraphrase_consistency(r3_recs)
    assert pc3.group_count == 3 and pc3.replicate_group_count == 9
    assert sum(
        x or 0.0 for x in (pc3.all_pass_rate, pc3.flip_rate, pc3.all_fail_rate)
    ) == pytest.approx(1.0)
    assert pc3.same_query_replicate_flip_rate == pytest.approx(2.0 / 9.0)

    plain = [_rec(_case("dev_v3_tune_099", scenario_id="scen_plain"), run_index=r) for r in (0, 1)]
    pc_none = compute_paraphrase_consistency(plain)
    assert pc_none.group_count == 0 and pc_none.all_pass_rate is None
    assert pc_none.same_query_replicate_flip_rate == 0.0


def test_v3_confirmatory_h1_full_h2_multisource_holm_and_exploratory() -> None:
    cases = _v3_dataset()
    runs: dict[str, list[CaseExecutionRecord]] = {"M_v3": [], "M_v2": [], "S_v3": [], "K_v3": []}
    for r in range(3):
        for c in cases:
            is_ms = c.scenario_family in MULTI_SOURCE_FAMILIES
            runs["M_v3"].append(_rec(c, run_index=r, task_success=True))
            runs["M_v2"].append(_rec(c, run_index=r, task_success=not is_ms))
            runs["S_v3"].append(
                _rec(c, run_index=r, task_success=(c.case_id != "dev_v3_tune_001" and not is_ms))
            )
            runs["K_v3"].append(_rec(c, run_index=r, task_success=False))

    metrics = compute_benchmark_metrics(
        runs, dataset_name="dev_v3_tune.jsonl", split="dev_v3_tune", bootstrap_resamples=200, seed=7
    )
    assert isinstance(metrics, V3BenchmarkMetrics) and isinstance(metrics, BenchmarkMetrics)
    assert list(metrics.systems.keys()) == ["M_v3", "M_v2", "S_v3", "K_v3"]
    assert len(metrics.confirmatory_comparisons) == 2

    h1, h2 = metrics.confirmatory_comparisons
    assert h1.hypothesis_id == "H1" and h1.comparison_id == "H1:M_v3_vs_M_v2"
    assert h1.n_clusters == 10 and h1.n_cases == len(cases)
    assert h2.hypothesis_id == "H2" and h2.comparison_id == "H2:M_v3_vs_M_v2:multi_source"
    assert h2.n_clusters == 6 and h2.n_cases == sum(
        c.scenario_family in MULTI_SOURCE_FAMILIES for c in cases
    )
    assert (
        h1.holm_family_size == 2
        and h2.holm_family_size == 2
        and h1.is_confirmatory
        and h2.is_confirmatory
    )
    expected_holm = holm_bonferroni({"H1": h1.permutation.p_value, "H2": h2.permutation.p_value})
    assert h1.holm_adjusted_p == pytest.approx(expected_holm["H1"].adjusted_p)
    assert h2.holm_adjusted_p == pytest.approx(expected_holm["H2"].adjusted_p)
    assert h2.diff_pct_points == pytest.approx(100.0)
    assert set(metrics.exploratory_comparisons) == {"M_v3_vs_S_v3", "M_v3_vs_K_v3"}
    assert set(metrics.paraphrase_consistency) == {"M_v3", "M_v2", "S_v3", "K_v3"}
    assert metrics.paraphrase_consistency["M_v3"].all_pass_rate == pytest.approx(1.0)


def test_v3_subset_single_variant_mixing_and_v2_compat() -> None:
    cases = _v3_dataset()
    m3 = [_rec(c, run_index=0, task_success=True) for c in cases]
    m2 = [_rec(c, run_index=0, task_success=False) for c in cases]
    pair = compute_benchmark_metrics({"M_v3": m3, "M_v2": m2}, bootstrap_resamples=100, seed=1)
    assert isinstance(pair, V3BenchmarkMetrics)
    assert [c.hypothesis_id for c in pair.confirmatory_comparisons] == ["H1", "H2"]
    solo = compute_benchmark_metrics({"M_v3": m3}, bootstrap_resamples=100, seed=1)
    assert isinstance(solo, V3BenchmarkMetrics) and list(solo.systems) == ["M_v3"]
    assert solo.confirmatory_comparisons == []
    assert summarize_system("M_v3", m3, bootstrap_resamples=100, seed=1).n_cases == len(cases)
    ss_only = [c for c in cases if c.scenario_family not in MULTI_SOURCE_FAMILIES]
    ss_runs = {
        "M_v3": [_rec(c) for c in ss_only],
        "M_v2": [_rec(c, task_success=False) for c in ss_only],
    }
    no_ms = compute_benchmark_metrics(ss_runs, bootstrap_resamples=100, seed=1)
    assert len(no_ms.confirmatory_comparisons) == 1
    assert no_ms.confirmatory_comparisons[0].holm_family_size == 2
    assert not no_ms.confirmatory_comparisons[0].is_confirmatory
    with pytest.raises(ValueError, match="Cannot mix"):
        compute_benchmark_metrics({"M_v3": m3, "S_v2": m2}, bootstrap_resamples=100)
    with pytest.raises(ValueError, match="Cannot mix"):
        compute_benchmark_metrics({"M_v3": m3, "M": m2}, bootstrap_resamples=100)
    c_plain = _case("dev_tune_001", scenario_id="scen_v2_01")
    v2_runs = {"M_v2": [_rec(c_plain)], "S_v2": [_rec(c_plain, task_success=False)]}
    assert type(compute_benchmark_metrics(v2_runs, bootstrap_resamples=100)) is BenchmarkMetrics


def _clarify_resp(question: str, claims: list[Claim] | None = None) -> FinalResponse:
    return FinalResponse(
        status="needs_clarification",
        reason_code="missing_required_premise",
        trace_id="tr_clarify_v3",
        clarification_question=question,
        claims=claims or [],
    )


def test_clarification_rubric_v3_strict_vs_v2_compat() -> None:
    rubric = ["Hỏi rõ phương thức thanh toán", "Hỏi tổng chi trước đó trong tháng qua ví điện tử"]
    c = _case(
        "dev_v3_tune_050",
        scenario_id="scen_clarify_01",
        expected_behavior="clarify",
        clarification_rubric=rubric,
    )
    partial_resp = _clarify_resp("Bạn thanh toán bằng phương thức thanh toán nào?")
    g_v2 = grade_case(c, partial_resp, [], [])
    assert g_v2.clarification_rubric_matched and g_v2.needs_human_review and g_v2.task_success
    g_p = grade_case(c, partial_resp, [], [], rubric_version="v3")
    assert not g_p.clarification_rubric_matched and g_p.needs_human_review and not g_p.task_success
    full_resp = _clarify_resp(
        "Bạn thanh toán bằng phương thức thanh toán nào và tổng giao dịch trước đó trong tháng?"
    )
    g_f = grade_case(c, full_resp, [], [], rubric_version="v3")
    assert g_f.clarification_rubric_matched and not g_f.needs_human_review and g_f.task_success
    no_q = _clarify_resp("Thiếu phương thức thanh toán và tổng giao dịch trước đó trong tháng.")
    g_nq = grade_case(c, no_q, [], [], rubric_version="v3")
    assert not g_nq.clarification_rubric_matched and g_nq.needs_human_review
    cl = Claim(
        claim_id="c1",
        text="Cần biết tổng giao dịch trước đó trong tháng.",
        kind="fact",
        evidence_ids=["EV_RAG_0001"],
    )
    g_cl = grade_case(
        c,
        _clarify_resp("Bạn thanh toán bằng phương thức thanh toán nào?", [cl]),
        [],
        [],
        rubric_version="v3",
    )
    assert not g_cl.clarification_rubric_matched and g_cl.needs_human_review
    mc = _case(
        "dev_v3_tune_051",
        scenario_id="scen_clarify_02",
        expected_behavior="clarify",
        clarification_rubric=[
            "Hỏi rõ phương thức thanh toán và tổng chi trước đó trong tháng qua ví điện tử"
        ],
    )
    assert grade_case(mc, partial_resp, [], []).clarification_rubric_matched is True
    g_mp = grade_case(mc, partial_resp, [], [], rubric_version="v3")
    assert not g_mp.clarification_rubric_matched and g_mp.needs_human_review
    g_mf = grade_case(mc, full_resp, [], [], rubric_version="v3")
    assert g_mf.clarification_rubric_matched and not g_mf.needs_human_review


def _v3_runs(cases: list[EvalCase], n_runs: int) -> dict[str, list[CaseExecutionRecord]]:
    return {
        "M_v3": [_rec(c, run_index=r, task_success=True) for r in range(n_runs) for c in cases],
        "M_v2": [
            _rec(c, run_index=r, task_success=(c.scenario_family not in MULTI_SOURCE_FAMILIES))
            for r in range(n_runs)
            for c in cases
        ],
        "S_v3": [_rec(c, run_index=r, task_success=False) for r in range(n_runs) for c in cases],
        "K_v3": [_rec(c, run_index=r, task_success=False) for r in range(n_runs) for c in cases],
    }


def test_v3_markdown_and_json_report_rendering() -> None:
    runs = _v3_runs(_v3_dataset(), 2)
    metrics = compute_benchmark_metrics(
        runs, dataset_name="dev_v3_tune.jsonl", split="dev_v3_tune", bootstrap_resamples=100, seed=3
    )
    md = render_markdown_report(metrics)
    assert "`M_v3 vs M_v2` (multi-source)" in md and "## Paraphrase Consistency (v3)" in md
    assert "`M_v3 vs S_v3` (exploratory)" in md and "`M_v3 vs K_v3` (exploratory)" in md
    payload = json.loads(render_json_report(metrics))
    assert payload["schema_version"] == "3.0" and "paraphrase_consistency" in payload["metrics"]
    assert payload["primary_verdict"]["system_a"] == "M_v3"
    assert payload["primary_verdict"]["system_b"] == "M_v2"
    assert [v["hypothesis_id"] for v in payload["confirmatory_verdicts"]] == ["H1", "H2"]
    solo = compute_benchmark_metrics({"M_v3": runs["M_v3"]}, bootstrap_resamples=100, seed=3)
    solo_payload = json.loads(render_json_report(solo))
    assert solo_payload["schema_version"] == "3.0"
    assert solo_payload["primary_verdict"]["status"] == "h1_not_evaluated"
    assert "## Paraphrase Consistency (v3)" in render_markdown_report(solo)


def test_v3_rubric_unit_aliases_and_percent_rounding_tolerance() -> None:
    from decimal import Decimal

    from eval.grade.values import _match_fact_value

    def _f(fid: str, val: Decimal, u: str, ag: Literal["legal", "rules"] = "rules") -> RequiredFact:
        return RequiredFact(
            fact_id=fid, description=fid, expected_value=val, unit=u, source_agent=ag
        )

    pct = _f("ratio_pct", Decimal("3.16"), "%")
    assert _match_fact_value(pct, "Tỷ lệ là 3,1579%.", [], rubric_version="v2") is False
    assert _match_fact_value(pct, "Tỷ lệ là 3,1579%.", [], rubric_version="v3") is True
    assert _match_fact_value(pct, "Tỷ lệ là 3,18%.", [], rubric_version="v3") is False
    mid = _f("mid_pct", Decimal("1.13"), "%")
    assert _match_fact_value(mid, "Tỷ lệ là 1,125%.", [], rubric_version="v3") is True
    assert _match_fact_value(mid, "Tỷ lệ là 1,12%.", [], rubric_version="v3") is True
    for val, u, ok_t, bad_t in [
        (Decimal(3), "tháng", "Thời hạn là 3 tháng.", "Thời hạn là 3 năm."),
        (Decimal(15), "ngày", "Trong vòng 15 ngày.", "Trong vòng 15 tháng."),
        (Decimal(5), "ngày làm việc", "Chậm nhất 5 ngày làm việc.", "Chậm nhất 5 ngày."),
        (Decimal(2), "năm", "Lưu trữ tối thiểu 2 năm.", "Lưu trữ tối thiểu 2 tháng."),
        (Decimal(72), "giờ", "Báo cáo trong 72 giờ.", "Báo cáo trong 72 ngày."),
    ]:
        f = _f("u", val, u, "legal")
        assert _match_fact_value(f, ok_t, [], rubric_version="v3") is True
        assert _match_fact_value(f, bad_t, [], rubric_version="v3") is False


def test_v3_domain_boolean_polarity_matching() -> None:
    from eval.grade.values import _match_fact_value

    def _check(
        fid: str, desc: str, pos: tuple[str, ...], neg: tuple[str, ...], neu: str
    ) -> RequiredFact:
        ft = RequiredFact(fact_id=fid, description=desc, expected_value=True, source_agent="rules")
        ff = RequiredFact(fact_id=fid, description=desc, expected_value=False, source_agent="rules")
        for t in pos:
            assert _match_fact_value(ft, t, [], rubric_version="v3") is True, t
            assert _match_fact_value(ff, t, [], rubric_version="v3") is False, t
        for t in neg:
            assert _match_fact_value(ff, t, [], rubric_version="v3") is True, t
            assert _match_fact_value(ft, t, [], rubric_version="v3") is False, t
        assert _match_fact_value(ft, neu, [], rubric_version="v3") is False
        assert _match_fact_value(ff, neu, [], rubric_version="v3") is False
        return ft

    exc = _check(
        "exceeds_limit",
        "Có vượt hạn mức không",
        (
            "Tổng chi 120 triệu vượt hạn mức 100 triệu (exceeds_limit).",
            "Tổng chi 120 triệu vượt 100 triệu.",
        ),
        ("Tổng chi 80 triệu không vượt hạn mức (within_limit).", "Nằm trong hạn mức 100 triệu."),
        "Chưa đủ thông tin giao dịch.",
    )
    assert (
        _match_fact_value(exc, "Tổng chi 120 triệu vượt hạn mức.", [], rubric_version="v2") is False
    )
    app = _check(
        "cap_applicable",
        "Hạn mức có áp dụng không",
        (
            "Hạn mức 100 triệu được áp dụng cho giao dịch ví điện tử này.",
            "Giao dịch không thuộc diện miễn trừ, áp dụng hạn mức 100 triệu (within_limit).",
            "Giao dịch vượt hạn mức 100 triệu đồng (exceeds_limit).",
        ),
        (
            "Chuyển khoản không thuộc phạm vi hạn mức ví điện tử (within_limit).",
            "Thanh toán cho ĐVCNTT được miễn trừ hạn mức 100 triệu.",
            "Quy định hạn mức không áp dụng cho giao dịch này.",
        ),
        "Chưa có thông tin giao dịch.",
    )
    assert _match_fact_value(app, "Giao dịch được miễn.", [], rubric_version="v2") is True
    _check(
        "fallback_applied",
        "Có áp dụng mức sàn khoản 5 không",
        (
            "5% doanh thu (2 tỷ) thấp hơn 3 tỷ nên áp dụng mức sàn khoản 5 là 3.000.000.000 VND.",
            "Doanh thu năm trước bằng 0 nên áp dụng mức thay thế tối đa 3 tỷ theo khoản 5.",
            "Mức phạt tối đa áp dụng mức sàn 3.000.000.000 đồng.",
        ),
        (
            "5% doanh thu = 4.200.000.000 VND (> 3.000.000.000 VND), vượt mức sàn nên áp dụng 5%.",
            "Không áp dụng mức sàn khoản 5 vì 5% doanh thu đạt 4,2 tỷ đồng.",
            "Áp dụng mức 5% doanh thu = 4,2 tỷ thay vì mức sàn 3 tỷ.",
            "Mức phạt tối đa là 4.200.000.000 VND (5% doanh thu năm trước).",
        ),
        "Hóa đơn đã được xác minh.",
    )


def test_v3_report_cli_and_adjudication_round_trip(tmp_path: Path) -> None:
    from eval.report.adjudication_apply import apply_human_adjudications
    from eval.report.adjudication_export import export_blind_adjudication_sheet, scrub_blind_text
    from eval.report.cli import main as report_cli_main

    cases = _v3_dataset()
    runs = _v3_runs(cases, 1)
    metrics = compute_benchmark_metrics(
        runs, dataset_name="dev_v3_tune.jsonl", split="dev_v3_tune", bootstrap_resamples=100, seed=3
    )
    rep_path, out_md = tmp_path / "v3_report.json", tmp_path / "v3_report.md"
    rep_path.write_text(render_json_report(metrics, records_by_variant=runs), encoding="utf-8")
    assert report_cli_main(["--report-json", str(rep_path), "--output-md", str(out_md)]) == 0
    assert "## Paraphrase Consistency (v3)" in out_md.read_text(encoding="utf-8")
    assert (
        scrub_blind_text("M_v3 beat S_v3 and K_v3", ev_aliases={}, exact_ids=[])
        == "[REDACTED_VARIANT] beat [REDACTED_VARIANT] and [REDACTED_VARIANT]"
    )
    rows, key_map = export_blind_adjudication_sheet(cases, runs, min_unflagged_sample=0, seed=3)
    auto_passed = sum(1 for recs in runs.values() for r in recs if r.grade.task_success)
    assert len(rows) == math.ceil(0.20 * auto_passed)

    payload = json.loads(rep_path.read_text(encoding="utf-8"))
    adj = [{"item_id": rows[0].item_id, "human_task_success": not rows[0].auto_task_success}]
    applied = apply_human_adjudications(payload, adj, key_map=key_map, bootstrap_resamples=100)
    assert applied["schema_version"] == "3.0"
    assert "paraphrase_consistency" in applied["adjudicated_metrics"]
    assert applied["adjudicated_primary_verdict"]["system_a"] == "M_v3"

    summary_only = {k: v for k, v in payload.items() if k != "execution_records"}
    applied_sum = apply_human_adjudications(
        summary_only, adj, key_map=key_map, bootstrap_resamples=100
    )
    assert applied_sum["schema_version"] == "3.0"
    assert "paraphrase_consistency" in applied_sum["adjudicated_metrics"]
    adj_path = tmp_path / "v3_adj.json"
    adj_path.write_text(json.dumps(applied_sum, ensure_ascii=False), encoding="utf-8")
    cli_args = ["--report-json", str(adj_path), "--output-md", str(tmp_path / "a.md")]
    assert report_cli_main(cli_args) == 0
