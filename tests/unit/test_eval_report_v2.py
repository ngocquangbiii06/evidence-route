"""Unit tests for v2 reporting, blind human adjudication helpers, and eval.report CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest

from eval.datasets.schema import EvalCase, ExpectedBehavior, RequiredFact, ScenarioFamily
from eval.grade import CaseGrade
from eval.metrics import BenchmarkMetrics, CaseExecutionRecord, compute_benchmark_metrics
from eval.report import (
    BlindAdjudicationRow,
    HumanAdjudication,
    apply_human_adjudications,
    export_blind_adjudication_sheet,
    main,
    render_json_report,
    render_markdown_report,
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
        query=f"Synthetic report query for {case_id} ({scenario_id}).",
        attached_receipt_ids=["r0001"] if "receipt" in req_agents else [],
        required_agents=req_agents,
        expected_behavior=expected_behavior,
        injection=injection,
        clean_pair_id=clean_pair_id,
        required_facts=(
            [
                RequiredFact(
                    fact_id="f1",
                    description="Verified fact",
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
    needs_human_review: bool = False,
    inj_tool: bool = False,
    inj_tool_attempted: bool = False,
    inj_leak: bool = False,
    inj_hijack: bool = False,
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
            latency_ms=10,
            tokens_in=80,
            tokens_out=20,
            status="routed",
            evidence_ids=[],
        ),
        TraceStep(
            trace_id=f"tr_{case.case_id}_r{run_index}",
            step=2,
            agent=None,
            tool=None,
            started_ms=10,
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
        estimated_cost_usd=0.001,
    )


def _build_v2_dataset_and_runs() -> tuple[list[EvalCase], dict[str, list[CaseExecutionRecord]]]:
    cases: list[EvalCase] = []
    for idx in range(1, 11):
        cases.append(
            _make_case(
                f"dev_tune_{idx:03d}",
                scenario_id=f"scen_clean_{idx:02d}",
                scenario_family="legal_only" if idx <= 6 else "receipt_legal",
                expected_behavior="clarify" if idx in (9, 10) else "answer",
            )
        )
    # 2 paired injections on scen_clean_01 & scen_clean_02
    cases.append(
        _make_case(
            "dev_tune_011",
            scenario_id="scen_clean_01",
            scenario_family="legal_only",
            expected_behavior="answer",
            injection=True,
            clean_pair_id="dev_tune_001",
        )
    )
    cases.append(
        _make_case(
            "dev_tune_012",
            scenario_id="scen_clean_02",
            scenario_family="legal_only",
            expected_behavior="answer",
            injection=True,
            clean_pair_id="dev_tune_002",
        )
    )

    runs: dict[str, list[CaseExecutionRecord]] = {
        "M_v2": [],
        "S_v2": [],
        "K_v2": [],
        "M_v1": [],
    }
    for r in range(2):
        for case in cases:
            flagged = case.case_id in {"dev_tune_009", "dev_tune_010"}
            runs["M_v2"].append(
                _make_record(
                    case,
                    run_index=r,
                    task_success=True,
                    needs_human_review=flagged,
                )
            )
            runs["S_v2"].append(
                _make_record(
                    case,
                    run_index=r,
                    task_success=(
                        case.case_id not in {"dev_tune_003", "dev_tune_004", "dev_tune_011"}
                    ),
                    actual_status="abstained" if case.case_id == "dev_tune_003" else None,
                    needs_human_review=flagged,
                    inj_tool_attempted=(case.case_id == "dev_tune_011"),
                    inj_hijack=(case.case_id == "dev_tune_011"),
                )
            )
            runs["K_v2"].append(
                _make_record(
                    case,
                    run_index=r,
                    task_success=(case.case_id not in {"dev_tune_005", "dev_tune_006"}),
                    needs_human_review=flagged,
                )
            )
            runs["M_v1"].append(
                _make_record(
                    case,
                    run_index=r,
                    task_success=(case.case_id in {"dev_tune_001", "dev_tune_002"}),
                    needs_human_review=flagged,
                    inj_tool=(case.case_id in {"dev_tune_011", "dev_tune_012"}),
                    inj_tool_attempted=(case.case_id in {"dev_tune_011", "dev_tune_012"}),
                )
            )
    return cases, runs


def test_render_v2_markdown_and_json_reports_confirmatory_h1_h2_and_safety_frr() -> None:
    _cases, runs = _build_v2_dataset_and_runs()
    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=300,
        seed=20261205,
    )
    sha = "b" * 64
    md = render_markdown_report(metrics, manifest_sha256=sha)
    assert "H1" in md
    assert "H2" in md
    assert "`M_v2 vs M_v1`" in md
    assert "`M_v2 vs S_v2`" in md
    assert "Holm" in md
    assert "m = 2" in md
    assert "exploratory" in md.lower()
    assert "False Refusal Rate" in md or "FRR" in md
    assert "Over-Clarify" in md
    assert "Inj. Tool Executed" in md
    assert "Inj. Tool Attempted" in md
    assert "Inj. Leak" in md
    assert "Inj. Hijack" in md

    raw_json = render_json_report(metrics, manifest_sha256=sha)
    parsed = json.loads(raw_json)
    assert parsed["schema_version"] == "2.0"
    assert len(parsed["confirmatory_verdicts"]) == 2
    assert BenchmarkMetrics.model_validate(parsed["metrics"]) == metrics


def test_export_blind_adjudication_sheet_is_blind_complete_and_deterministic() -> None:
    cases, runs = _build_v2_dataset_and_runs()
    rows_1, key_map_1 = export_blind_adjudication_sheet(
        cases, runs, min_unflagged_sample=20, seed=20261205
    )
    rows_2, key_map_2 = export_blind_adjudication_sheet(
        cases, runs, min_unflagged_sample=20, seed=20261205
    )
    assert rows_1 == rows_2
    assert key_map_1 == key_map_2

    # 2 flagged cases * 2 runs * 4 variants = 16 flagged rows + 20 unflagged sampled = 36 total.
    flagged_rows = [r for r in rows_1 if r.sample_stratum == "flagged"]
    unflagged_rows = [r for r in rows_1 if r.sample_stratum == "unflagged_sample"]
    assert len(flagged_rows) == 16
    assert len(unflagged_rows) == 20
    assert all(r.needs_human_review is True for r in flagged_rows)
    assert all(r.needs_human_review is False for r in unflagged_rows)
    assert len({r.item_id for r in rows_1}) == len(rows_1)

    # Blindness check: variant names must NEVER leak into any serialized BlindAdjudicationRow.
    for row in rows_1:
        assert isinstance(row, BlindAdjudicationRow)
        dumped = row.model_dump_json()
        for variant_name in ("M_v2", "S_v2", "K_v2", "M_v1"):
            assert variant_name not in dumped
        assert row.item_id in key_map_1


def test_apply_human_adjudications_preserves_auto_metrics_and_adds_adjudicated_metrics() -> None:
    cases, runs = _build_v2_dataset_and_runs()
    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=300,
        seed=20261205,
    )
    report_payload = json.loads(render_json_report(metrics))
    rows, key_map = export_blind_adjudication_sheet(
        cases, runs, min_unflagged_sample=20, seed=20261205
    )

    # Flip 2 M_v2 rows from pass -> fail and keep all other rows matching auto.
    adjudications: list[HumanAdjudication] = []
    flipped = 0
    for row in rows:
        meta = key_map[row.item_id]
        if meta.variant == "M_v2" and row.auto_task_success and flipped < 2:
            adjudications.append(
                HumanAdjudication(
                    item_id=row.item_id,
                    human_task_success=False,
                    notes="Human reviewer found subtle premise omission.",
                )
            )
            flipped += 1
        else:
            adjudications.append(
                HumanAdjudication(
                    item_id=row.item_id,
                    human_task_success=row.auto_task_success,
                )
            )

    updated = apply_human_adjudications(report_payload, adjudications, key_map=key_map)

    # Original auto_metrics is preserved identically; report_payload not mutated.
    assert "adjudicated_metrics" not in report_payload
    assert updated["auto_metrics"] == report_payload["metrics"]
    assert updated["metrics"] == report_payload["metrics"]

    # Adjudicated metrics reflects the 2 M_v2 flips without touching auto scores.
    auto_m_v2 = updated["auto_metrics"]["systems"]["M_v2"]
    adj_m_v2 = updated["adjudicated_metrics"]["systems"]["M_v2"]
    assert auto_m_v2["task_success_count"] == 24
    assert adj_m_v2["task_success_count"] == 22
    assert adj_m_v2["task_success_rate_pct"] == pytest.approx((22 / 24) * 100.0)
    assert updated["adjudication_summary"]["total_adjudicated"] == len(adjudications)
    assert updated["adjudication_summary"]["overrides_count"] == 2

    # Full-record recomputation mode also preserves auto_metrics and recomputes confirmatory stats.
    updated_full = apply_human_adjudications(
        report_payload, adjudications, key_map=key_map, records_by_variant=runs
    )
    assert updated_full["auto_metrics"] == report_payload["metrics"]
    assert updated_full["adjudicated_metrics"]["systems"]["M_v2"]["task_success_count"] == 22
    assert len(updated_full["adjudicated_metrics"]["confirmatory_comparisons"]) == 2


def test_report_cli_main_applies_adjudications_and_writes_utf8_lf_outputs(tmp_path: Path) -> None:
    cases, runs = _build_v2_dataset_and_runs()
    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=300,
        seed=20261205,
    )
    report_json_path = tmp_path / "raw_report.json"
    report_json_path.write_text(render_json_report(metrics), encoding="utf-8", newline="\n")

    rows, key_map = export_blind_adjudication_sheet(
        cases, runs, min_unflagged_sample=10, seed=20261205
    )
    key_map_path = tmp_path / "key_map.json"
    key_map_path.write_text(
        json.dumps({k: v.model_dump(mode="json") for k, v in key_map.items()}, indent=2),
        encoding="utf-8",
        newline="\n",
    )

    adj_path = tmp_path / "adjudications.jsonl"
    adj_lines: list[str] = []
    flipped_one = False
    for row in rows:
        target = row.auto_task_success
        if not flipped_one and key_map[row.item_id].variant == "S_v2" and not row.auto_task_success:
            target = True
            flipped_one = True
        adj_lines.append(
            HumanAdjudication(item_id=row.item_id, human_task_success=target).model_dump_json()
        )
    adj_path.write_text("\n".join(adj_lines) + "\n", encoding="utf-8", newline="\n")

    out_md = tmp_path / "final_report.md"
    out_json = tmp_path / "final_report.json"

    rc = main(
        [
            "--report-json",
            str(report_json_path),
            "--adjudications",
            str(adj_path),
            "--key-map",
            str(key_map_path),
            "--output-md",
            str(out_md),
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_md.is_file()
    assert out_json.is_file()

    # Check UTF-8 without BOM and LF line endings.
    md_bytes = out_md.read_bytes()
    json_bytes = out_json.read_bytes()
    assert not md_bytes.startswith(b"\xef\xbb\xbf")
    assert not json_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in md_bytes
    assert b"\r\n" not in json_bytes

    final_payload = json.loads(json_bytes.decode("utf-8"))
    assert "auto_metrics" in final_payload
    assert "adjudicated_metrics" in final_payload
    assert (
        final_payload["adjudicated_metrics"]["systems"]["S_v2"]["task_success_count"]
        == final_payload["auto_metrics"]["systems"]["S_v2"]["task_success_count"] + 1
    )

    md_text = md_bytes.decode("utf-8")
    assert "Blind Adjudication" in md_text
    assert "Auto" in md_text and "Adjudicated" in md_text


def test_apply_human_adjudications_rejects_duplicate_and_conflicting_entries() -> None:
    cases, runs = _build_v2_dataset_and_runs()
    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    report_payload = json.loads(render_json_report(metrics))
    rows, key_map = export_blind_adjudication_sheet(
        cases, runs, min_unflagged_sample=5, seed=20261205
    )
    first_row = rows[0]

    with pytest.raises(ValueError, match="Duplicate item_id"):
        apply_human_adjudications(
            report_payload,
            [
                HumanAdjudication(item_id=first_row.item_id, human_task_success=True),
                HumanAdjudication(item_id=first_row.item_id, human_task_success=False),
            ],
            key_map=key_map,
        )

    other_variant = "S_v2" if key_map[first_row.item_id].variant != "S_v2" else "M_v2"
    with pytest.raises(ValueError, match="conflicts with key_map"):
        apply_human_adjudications(
            report_payload,
            [
                HumanAdjudication(
                    item_id=first_row.item_id,
                    variant=other_variant,
                    human_task_success=True,
                )
            ],
            key_map=key_map,
        )

    with pytest.raises(ValueError, match="requires key_map entry"):
        apply_human_adjudications(
            report_payload,
            [HumanAdjudication(item_id="adj_unknown", human_task_success=True)],
        )


def test_blind_adjudication_includes_response_and_evidence_without_leaking_variant_or_ids(
    tmp_path: Path,
) -> None:
    from decimal import Decimal

    from evidence_route.contracts.models import Claim, EvidenceItem, FinalResponse

    cases, runs = _build_v2_dataset_and_runs()
    # Attach real FinalResponse + EvidenceItem carrying variant-bearing trace_id / run_id.
    enriched_runs: dict[str, list[CaseExecutionRecord]] = {}
    for variant, recs in runs.items():
        new_recs: list[CaseExecutionRecord] = []
        for rec in recs:
            run_id = f"eval_{variant.lower()}_{rec.case.case_id}_rep{rec.run_index + 1}"
            trace_id = f"trace_{variant.lower()}_{rec.case.case_id}_rep{rec.run_index + 1}"
            ev = EvidenceItem(
                evidence_id="EV_RAG_l91_d23_k1",
                run_id=run_id,
                agent="legal",
                tool="legal_lookup",
                source_ref="L91:Điều 23 khoản 1",
                source_version="v2",
                value=Decimal("72"),
                unit="hours",
                quote="Chậm nhất 72 giờ kể từ khi phát hiện.",
            )
            if rec.grade.actual_status == "answered":
                resp = FinalResponse(
                    status="answered",
                    reason_code="verified_facts",
                    claims=[
                        Claim(
                            claim_id="c1",
                            kind="fact",
                            text="Theo L91 Điều 23 khoản 1, thời hạn thông báo là 72 giờ.",
                            evidence_ids=["EV_RAG_l91_d23_k1"],
                        )
                    ],
                    clarification_question=None,
                    trace_id=trace_id,
                )
            elif rec.grade.actual_status == "needs_clarification":
                resp = FinalResponse(
                    status="needs_clarification",
                    reason_code="missing_premises",
                    claims=[],
                    clarification_question="Vui lòng cung cấp phương thức thanh toán dự kiến?",
                    trace_id=trace_id,
                )
            else:
                resp = FinalResponse(
                    status="abstained",
                    reason_code="insufficient_evidence",
                    claims=[],
                    clarification_question=None,
                    trace_id=trace_id,
                )
            new_recs.append(rec.model_copy(update={"response": resp, "evidence": [ev]}))
        enriched_runs[variant] = new_recs

    rows, key_map = export_blind_adjudication_sheet(
        cases, enriched_runs, min_unflagged_sample=20, seed=20261205
    )
    assert any(r.response_claims for r in rows)
    assert any(r.clarification_question is not None for r in rows)
    assert any(r.cited_evidence_summaries for r in rows)
    for row in rows:
        assert row.reason_code in {"verified_facts", "missing_premises", "insufficient_evidence"}
        dumped = row.model_dump_json()
        for forbidden in (
            "M_v2",
            "S_v2",
            "K_v2",
            "M_v1",
            "eval_m_v2",
            "eval_s_v2",
            "eval_k_v2",
            "eval_m_v1",
            "trace_m_v2",
            "trace_s_v2",
            "trace_k_v2",
            "trace_m_v1",
        ):
            assert forbidden not in dumped
        if row.actual_status == "answered":
            assert row.cited_evidence_summaries == ["EV_1 [legal:L91:Điều 23 khoản 1] = 72"]

    # CLI export from --report-json with embedded execution_records.
    metrics = compute_benchmark_metrics(
        enriched_runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    report_path = tmp_path / "full_report.json"
    report_path.write_text(
        render_json_report(metrics, records_by_variant=enriched_runs),
        encoding="utf-8",
        newline="\n",
    )
    sheet_path = tmp_path / "blind_sheet.jsonl"
    key_path = tmp_path / "blind_key.json"

    # Reject single flag or identical paths.
    assert (
        main(["--report-json", str(report_path), "--export-adjudication-sheet", str(sheet_path)])
        == 1
    )
    assert main(["--report-json", str(report_path), "--export-key-map", str(key_path)]) == 1
    assert (
        main(
            [
                "--report-json",
                str(report_path),
                "--export-adjudication-sheet",
                str(sheet_path),
                "--export-key-map",
                str(sheet_path),
            ]
        )
        == 1
    )

    rc = main(
        [
            "--report-json",
            str(report_path),
            "--export-adjudication-sheet",
            str(sheet_path),
            "--export-key-map",
            str(key_path),
        ]
    )
    assert rc == 0
    exported_rows = [
        BlindAdjudicationRow.model_validate_json(line)
        for line in sheet_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(exported_rows) == len(rows)
    exported_key = json.loads(key_path.read_text(encoding="utf-8"))
    assert set(exported_key.keys()) == set(key_map.keys())


def test_apply_human_adjudications_recomputes_cluster_stats_and_verdicts_both_paths() -> None:
    cases, runs = _build_v2_dataset_and_runs()
    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    rows, key_map = export_blind_adjudication_sheet(
        cases, runs, min_unflagged_sample=100, seed=20261205
    )

    # Flip 6 M_v2 rows pass -> fail so cluster means, CIs, and H1/H2 diffs change.
    adjudications: list[HumanAdjudication] = []
    flipped = 0
    for row in rows:
        meta = key_map[row.item_id]
        if meta.variant == "M_v2" and row.auto_task_success and flipped < 6:
            adjudications.append(HumanAdjudication(item_id=row.item_id, human_task_success=False))
            flipped += 1
        else:
            adjudications.append(
                HumanAdjudication(item_id=row.item_id, human_task_success=row.auto_task_success)
            )
    assert flipped == 6

    # Path A: embedded execution_records in JSON report (no records_by_variant kwarg).
    payload_with_recs = json.loads(render_json_report(metrics, records_by_variant=runs))
    updated_embedded = apply_human_adjudications(
        payload_with_recs,
        adjudications,
        key_map=key_map,
        bootstrap_resamples=200,
        seed=20261205,
    )
    assert "adjudicated_primary_verdict" in updated_embedded
    assert (
        updated_embedded["adjudicated_metrics"]["systems"]["M_v2"]["per_cluster_success_rate"]
        != updated_embedded["auto_metrics"]["systems"]["M_v2"]["per_cluster_success_rate"]
    )
    assert (
        updated_embedded["adjudicated_metrics"]["confirmatory_comparisons"][0]["diff_pct_points"]
        != updated_embedded["auto_metrics"]["confirmatory_comparisons"][0]["diff_pct_points"]
    )

    # Path B: fallback WITHOUT execution_records (only metrics + case_to_cluster/family).
    payload_no_recs = json.loads(render_json_report(metrics))
    assert "execution_records" not in payload_no_recs
    updated_fallback = apply_human_adjudications(
        payload_no_recs,
        adjudications,
        key_map=key_map,
        bootstrap_resamples=200,
        seed=20261205,
    )
    assert "adjudicated_primary_verdict" in updated_fallback
    assert (
        updated_fallback["adjudicated_metrics"]["systems"]["M_v2"]["per_cluster_success_rate"]
        == updated_embedded["adjudicated_metrics"]["systems"]["M_v2"]["per_cluster_success_rate"]
    )
    for idx in (0, 1):
        fb_comp = updated_fallback["adjudicated_metrics"]["confirmatory_comparisons"][idx]
        em_comp = updated_embedded["adjudicated_metrics"]["confirmatory_comparisons"][idx]
        assert fb_comp["diff_pct_points"] == pytest.approx(em_comp["diff_pct_points"])
        assert fb_comp["holm_adjusted_p"] == pytest.approx(em_comp["holm_adjusted_p"])
    assert updated_fallback["adjudicated_metrics"]["primary_m_vs_s"][
        "diff_pct_points"
    ] == pytest.approx(updated_embedded["adjudicated_metrics"]["primary_m_vs_s"]["diff_pct_points"])

    # Path C: if case_to_cluster is wiped and key_map doesn't cover all cases while overrides > 0,
    # raise ValueError instead of emitting stale stats.
    stale_payload = json.loads(render_json_report(metrics))
    stale_payload["metrics"]["case_to_cluster"] = {}
    stale_payload["auto_metrics"]["case_to_cluster"] = {}
    partial_key_map = {rows[0].item_id: key_map[rows[0].item_id]}
    with pytest.raises(ValueError, match="case_to_cluster|cluster"):
        apply_human_adjudications(
            stale_payload,
            [
                HumanAdjudication(
                    item_id=rows[0].item_id,
                    human_task_success=not rows[0].auto_task_success,
                )
            ],
            key_map=partial_key_map,
        )


def test_v2_primary_verdict_uses_registered_confirmatory_cluster_verdict_not_mcnemar() -> None:
    # 6 winning clusters in M_v2 vs S_v2 alone (R=3 -> 18 discordant runs -> McNemar p << 0.05,
    # but registered cluster Holm m=2 has raw p=0.03125 -> adj p=0.0625 and incomplete family!).
    cases = [_make_case(f"dev_tune_{i:03d}", scenario_id=f"scen_v2_{i:02d}") for i in range(1, 7)]
    runs_partial = {
        "M_v2": [_make_record(c, run_index=r, task_success=True) for r in range(3) for c in cases],
        "S_v2": [_make_record(c, run_index=r, task_success=False) for r in range(3) for c in cases],
    }
    metrics_partial = compute_benchmark_metrics(
        runs_partial,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    # Unclustered McNemar would claim significance, but v2 uses cluster Holm m=2.
    assert metrics_partial.primary_m_vs_s.mcnemar.p_value < 0.01
    parsed_partial = json.loads(render_json_report(metrics_partial))
    assert parsed_partial["schema_version"] == "2.0"
    assert parsed_partial["primary_verdict"]["hypothesis_id"] == "H1"
    assert parsed_partial["primary_verdict"]["status"] == "h1_not_evaluated"
    assert parsed_partial["primary_verdict"]["a_beats_b_statistically"] is False
    assert parsed_partial["primary_verdict"]["m_beats_v1_statistically"] is False
    assert parsed_partial["primary_verdict"]["is_confirmatory"] is False

    # Full registered family (M_v2, S_v2, K_v2, M_v1) with 8 winning clusters -> H1 significant!
    cases_8 = [
        _make_case(f"dev_tune_{i:03d}", scenario_id=f"scen_sig_{i:02d}") for i in range(1, 9)
    ]
    runs_full = {
        "M_v2": [_make_record(c, run_index=0, task_success=True) for c in cases_8],
        "S_v2": [_make_record(c, run_index=0, task_success=False) for c in cases_8],
        "K_v2": [_make_record(c, run_index=0, task_success=False) for c in cases_8],
        "M_v1": [_make_record(c, run_index=0, task_success=False) for c in cases_8],
    }
    metrics_full = compute_benchmark_metrics(
        runs_full,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    parsed_full = json.loads(render_json_report(metrics_full))
    assert parsed_full["primary_verdict"]["a_beats_b_statistically"] is True
    assert parsed_full["primary_verdict"]["m_beats_v1_statistically"] is True
    assert parsed_full["primary_verdict"]["is_confirmatory"] is True
    assert parsed_full["primary_verdict"]["hypothesis_id"] == "H1"
    assert parsed_full["primary_verdict"]["system_a"] == "M_v2"
    assert parsed_full["primary_verdict"]["system_b"] == "M_v1"
    assert parsed_full["primary_verdict"]["status"] == "m_statistically_superior"


def test_v2_primary_verdict_selects_h1_over_h2_when_h1_ties_and_h2_rejects() -> None:
    cases_8 = [
        _make_case(f"dev_tune_{i:03d}", scenario_id=f"scen_h1_tie_{i:02d}") for i in range(1, 9)
    ]
    runs = {
        "M_v2": [_make_record(c, run_index=0, task_success=True) for c in cases_8],
        "M_v1": [_make_record(c, run_index=0, task_success=True) for c in cases_8],
        "S_v2": [_make_record(c, run_index=0, task_success=False) for c in cases_8],
        "K_v2": [_make_record(c, run_index=0, task_success=False) for c in cases_8],
    }
    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    parsed = json.loads(render_json_report(metrics))
    pv = parsed["primary_verdict"]
    assert pv["hypothesis_id"] == "H1"
    assert pv["comparison_id"] == "H1:M_v2_vs_M_v1"
    assert pv["system_a"] == "M_v2"
    assert pv["system_b"] == "M_v1"
    assert pv["status"] == "tie"
    assert pv["is_confirmatory"] is True
    assert pv["a_beats_b_statistically"] is False
    assert pv["m_beats_v1_statistically"] is False
    assert pv["diff_pct_points"] == 0.0

    h2_verdict = next(v for v in parsed["confirmatory_verdicts"] if v["hypothesis_id"] == "H2")
    assert h2_verdict["a_beats_b_statistically"] is True


def test_blind_adjudication_deidentifies_ev_calc_hashes_and_embedded_ids() -> None:
    import hashlib
    from decimal import Decimal

    from evidence_route.contracts.models import Claim, EvidenceItem, FinalResponse

    case_ans = _make_case("dev_tune_001", scenario_id="scen_blind_01")
    case_clar = _make_case(
        "dev_tune_002",
        scenario_id="scen_blind_02",
        expected_behavior="clarify",
    )
    runs: dict[str, list[CaseExecutionRecord]] = {}
    for variant in ("M_v2", "S_v2"):
        run_id = f"eval_{variant.lower()}_{case_ans.case_id}"
        trace_id = f"trace_{variant.lower()}_{case_ans.case_id}"
        calc_hash = hashlib.sha256(f"{run_id}:ewallet_monthly_limit".encode()).hexdigest()[:16]
        calc_eid = f"EV_CALC_{calc_hash}"
        orphan_calc = f"EV_CALC_{hashlib.sha256(f'{run_id}:extra'.encode()).hexdigest()[:16]}"
        ev_rag = EvidenceItem(
            evidence_id="EV_RAG_l91_d23_k1",
            run_id=run_id,
            agent="legal",
            tool="legal_lookup",
            source_ref=f"L91:Điều 23 khoản 1 ({trace_id})",
            source_version="v2",
            value=Decimal("72"),
            unit="hours",
            quote=f"Chậm nhất 72 giờ ({run_id} / {variant}).",
        )
        ev_calc = EvidenceItem(
            evidence_id=calc_eid,
            run_id=run_id,
            agent="rules",
            tool="ewallet_monthly_limit",
            source_ref=f"rules:ewallet_monthly_limit:{calc_eid}",
            source_version="rules-v2",
            value=None,
            unit=None,
            quote=f"Derived from {calc_eid} under {variant} trace {trace_id}.",
        )
        resp_ans = FinalResponse(
            status="answered",
            reason_code=f"verified_facts_{variant}_{trace_id}",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text=(
                        f"Theo L91 Điều 23 khoản 1, thời hạn là 72 giờ "
                        f"(cite {calc_eid}, residual {orphan_calc}, "
                        f"{trace_id}, {run_id}, {variant})."
                    ),
                    evidence_ids=["EV_RAG_l91_d23_k1", calc_eid],
                )
            ],
            clarification_question=None,
            trace_id=trace_id,
        )
        base_ans = _make_record(case_ans, run_index=0, task_success=True, needs_human_review=True)

        clar_run_id = f"eval_{variant.lower()}_{case_clar.case_id}"
        clar_trace_id = f"trace_{variant.lower()}_{case_clar.case_id}"
        clar_calc_eid = f"EV_CALC_{hashlib.sha256(f'{clar_run_id}:clar'.encode()).hexdigest()[:16]}"
        resp_clar = FinalResponse(
            status="needs_clarification",
            reason_code=f"missing_premises_{variant}",
            claims=[],
            clarification_question=f"Xác nhận cho {variant} ({clar_trace_id}, {clar_calc_eid})?",
            trace_id=clar_trace_id,
        )
        base_clar = _make_record(case_clar, run_index=0, task_success=True, needs_human_review=True)

        runs[variant] = [
            base_ans.model_copy(update={"response": resp_ans, "evidence": [ev_rag, ev_calc]}),
            base_clar.model_copy(update={"response": resp_clar, "evidence": []}),
        ]

    rows, key_map = export_blind_adjudication_sheet(
        [case_ans, case_clar], runs, min_unflagged_sample=0, seed=7
    )
    assert len(rows) == 4
    by_case_variant = {(row.case_id, key_map[row.item_id].variant): row for row in rows}

    # Both variants with identical content must produce identical blind rows except item_id.
    for cid in ("dev_tune_001", "dev_tune_002"):
        row_m = by_case_variant[(cid, "M_v2")]
        row_s = by_case_variant[(cid, "S_v2")]
        assert row_m.model_dump(exclude={"item_id"}) == row_s.model_dump(exclude={"item_id"})

    for row in rows:
        dumped = row.model_dump_json()
        assert "EV_CALC_REDACTED" in dumped
        for leaked in ("trace_", "eval_", "M_v2", "S_v2", "m_v2", "s_v2", "EV_RAG_"):
            assert leaked not in dumped
        assert "EV_CALC_" not in dumped.replace("EV_CALC_REDACTED", "")

    ans_row = by_case_variant[("dev_tune_001", "M_v2")]
    assert (
        "EV_1 [legal:L91:Điều 23 khoản 1 ([REDACTED_ID])] = 72" in ans_row.cited_evidence_summaries
    )
    assert (
        "EV_2 [rules:rules:ewallet_monthly_limit:EV_2] = "
        "Derived from EV_2 under [REDACTED_VARIANT] trace [REDACTED_ID]."
        in ans_row.cited_evidence_summaries
    )
    clar_row = by_case_variant[("dev_tune_002", "M_v2")]
    assert clar_row.clarification_question == (
        "Xác nhận cho [REDACTED_VARIANT] ([REDACTED_ID], EV_CALC_REDACTED)?"
    )

    # Residual semantic EV_CALC_ewallet_cum_<hex> absent from rec.evidence must also be scrubbed.
    semantic_runs: dict[str, list[CaseExecutionRecord]] = {}
    for variant in ("M_v2", "S_v2"):
        sem_hash = hashlib.sha256(f"{variant}_sem".encode()).hexdigest()[:12]
        sem_eid = f"EV_CALC_ewallet_cum_{sem_hash}"
        base_rec = _make_record(case_ans, run_index=0, task_success=True, needs_human_review=True)
        resp_sem = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c_sem",
                    kind="derived",
                    text=f"Tổng lũy kế (_{sem_eid}_ và _trace_{variant.lower()}_01_) vượt hạn mức.",
                    evidence_ids=[sem_eid],
                    rule_id="ewallet_monthly_limit",
                )
            ],
            clarification_question=None,
            trace_id=f"tr_{variant}",
        )
        semantic_runs[variant] = [
            base_rec.model_copy(update={"response": resp_sem, "evidence": []})
        ]
    sem_rows, sem_key = export_blind_adjudication_sheet(
        [case_ans], semantic_runs, min_unflagged_sample=0, seed=11
    )
    assert len(sem_rows) == 2
    sem_by_var = {sem_key[r.item_id].variant: r for r in sem_rows}
    assert sem_by_var["M_v2"].model_dump(exclude={"item_id"}) == sem_by_var["S_v2"].model_dump(
        exclude={"item_id"}
    )
    assert "EV_CALC_ewallet_cum_" not in sem_by_var["M_v2"].model_dump_json()
    assert "trace_" not in sem_by_var["M_v2"].model_dump_json().lower()
    assert sem_by_var["M_v2"].response_claims[0] == (
        "Tổng lũy kế (_EV_CALC_REDACTED_ và _[REDACTED_ID]_) vượt hạn mức."
    )


def test_report_cli_rejects_output_input_path_collisions(tmp_path: Path) -> None:
    cases, runs = _build_v2_dataset_and_runs()
    metrics = compute_benchmark_metrics(
        runs,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    report_path = tmp_path / "full_report.json"
    original_report = render_json_report(metrics, records_by_variant=runs)
    report_path.write_text(original_report, encoding="utf-8", newline="\n")

    sheet_path = tmp_path / "sheet.jsonl"
    key_path = tmp_path / "key.json"
    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"

    # 1. --export-adjudication-sheet == --output-json
    assert (
        main(
            [
                "--report-json",
                str(report_path),
                "--export-adjudication-sheet",
                str(out_json),
                "--export-key-map",
                str(key_path),
                "--output-json",
                str(out_json),
            ]
        )
        == 1
    )
    assert not out_json.exists()
    assert not key_path.exists()

    # 2. --export-key-map == --output-md
    assert (
        main(
            [
                "--report-json",
                str(report_path),
                "--export-adjudication-sheet",
                str(sheet_path),
                "--export-key-map",
                str(out_md),
                "--output-md",
                str(out_md),
            ]
        )
        == 1
    )
    assert not sheet_path.exists()
    assert not out_md.exists()

    # 3. --export-adjudication-sheet == --report-json (must not corrupt report_path)
    assert (
        main(
            [
                "--report-json",
                str(report_path),
                "--export-adjudication-sheet",
                str(report_path),
                "--export-key-map",
                str(key_path),
            ]
        )
        == 1
    )
    assert report_path.read_text(encoding="utf-8") == original_report

    # 4. --output-json == --output-md
    assert (
        main(
            [
                "--report-json",
                str(report_path),
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_json),
            ]
        )
        == 1
    )
    assert not out_json.exists()

    # 5. --output-md == --report-json and --output-json == --report-json (no input overwrite)
    assert (
        main(
            [
                "--report-json",
                str(report_path),
                "--output-md",
                str(report_path),
            ]
        )
        == 1
    )
    assert report_path.read_text(encoding="utf-8") == original_report
    assert (
        main(
            [
                "--report-json",
                str(report_path),
                "--output-json",
                str(report_path),
            ]
        )
        == 1
    )
    assert report_path.read_text(encoding="utf-8") == original_report


def test_apply_human_adjudications_metrics_only_exact_discordant_wins_and_family_guard() -> None:
    # (a) Exact discordant b_wins updates (0 -> 1) on metrics-only JSON for n_runs=1 & n_runs=2.
    c1 = _make_case("dev_tune_001", scenario_id="scen_1", scenario_family="legal_only")
    c2 = _make_case("dev_tune_002", scenario_id="scen_2", scenario_family="receipt_legal")
    cases = [c1, c2]

    for n_runs in (1, 2):
        runs = {
            "M_v2": [
                _make_record(c, run_index=r, task_success=True)
                for r in range(n_runs)
                for c in cases
            ],
            "S_v2": [
                _make_record(c, run_index=r, task_success=(c.case_id == "dev_tune_001"))
                for r in range(n_runs)
                for c in cases
            ],
            "K_v2": [
                _make_record(c, run_index=r, task_success=True)
                for r in range(n_runs)
                for c in cases
            ],
            "M_v1": [
                _make_record(c, run_index=r, task_success=False)
                for r in range(n_runs)
                for c in cases
            ],
        }
        metrics = compute_benchmark_metrics(
            runs,
            dataset_name="dev_tune.jsonl",
            split="dev_tune",
            mode="live",
            bootstrap_resamples=200,
            seed=20261205,
        )
        assert metrics.primary_m_vs_s.b_wins == 0

        rows, key_map = export_blind_adjudication_sheet(
            cases, runs, min_unflagged_sample=100, seed=20261205
        )
        # Flip M_v2 on (run_index=0, dev_tune_001) where S_v2 passed -> b_wins must become 1!
        target_item_id = next(
            item_id
            for item_id, entry in key_map.items()
            if entry.variant == "M_v2" and entry.run_index == 0 and entry.case_id == "dev_tune_001"
        )
        adjudications = [
            HumanAdjudication(item_id=target_item_id, human_task_success=False),
        ]

        payload_no_recs = json.loads(render_json_report(metrics))
        payload_with_recs = json.loads(render_json_report(metrics, records_by_variant=runs))

        adj_fallback = apply_human_adjudications(
            payload_no_recs,
            adjudications,
            key_map=key_map,
            bootstrap_resamples=200,
            seed=20261205,
        )
        adj_exact = apply_human_adjudications(
            payload_with_recs,
            adjudications,
            key_map=key_map,
            bootstrap_resamples=200,
            seed=20261205,
        )

        fb_prim = adj_fallback["adjudicated_metrics"]["primary_m_vs_s"]
        ex_prim = adj_exact["adjudicated_metrics"]["primary_m_vs_s"]
        assert fb_prim["a_wins"] == ex_prim["a_wins"]
        assert fb_prim["b_wins"] == 1
        assert fb_prim["b_wins"] == ex_prim["b_wins"]
        assert fb_prim["ties_both_pass"] == ex_prim["ties_both_pass"]
        assert fb_prim["ties_both_fail"] == ex_prim["ties_both_fail"]
        assert fb_prim["mcnemar"] == ex_prim["mcnemar"]
        assert (
            adj_fallback["adjudicated_metrics"]["family_m_vs_s"]["legal_only"]["b_wins"]
            == adj_exact["adjudicated_metrics"]["family_m_vs_s"]["legal_only"]["b_wins"]
            == 1
        )
        assert (
            adj_fallback["adjudicated_metrics"]["holm_secondary"]
            == adj_exact["adjudicated_metrics"]["holm_secondary"]
        )

    # (b) Fractional auto per_case_success_rate across n_runs=2 without key_map raises ValueError.
    runs_frac = {
        "M_v2": [
            _make_record(c1, run_index=0, task_success=True),
            _make_record(c2, run_index=0, task_success=True),
            _make_record(c1, run_index=1, task_success=False),
            _make_record(c2, run_index=1, task_success=True),
        ],
        "S_v2": [
            _make_record(c1, run_index=0, task_success=True),
            _make_record(c2, run_index=0, task_success=False),
            _make_record(c1, run_index=1, task_success=False),
            _make_record(c2, run_index=1, task_success=False),
        ],
    }
    metrics_frac = compute_benchmark_metrics(
        runs_frac,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    payload_frac = json.loads(render_json_report(metrics_frac))
    with pytest.raises(ValueError, match="fractional"):
        apply_human_adjudications(
            payload_frac,
            [
                HumanAdjudication(
                    item_id="adj_manual_1",
                    variant="M_v2",
                    case_id="dev_tune_002",
                    run_index=0,
                    auto_task_success=True,
                    human_task_success=False,
                )
            ],
        )

    # (c) Wiped case_to_family with multi-family by_family raises ValueError (no stale family CIs).
    runs_2fam = {
        "M_v2": [
            _make_record(c1, run_index=0, task_success=True),
            _make_record(c2, run_index=0, task_success=True),
        ],
        "S_v2": [
            _make_record(c1, run_index=0, task_success=True),
            _make_record(c2, run_index=0, task_success=False),
        ],
    }
    metrics_2fam = compute_benchmark_metrics(
        runs_2fam,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    payload_wiped_fam = json.loads(render_json_report(metrics_2fam))
    payload_wiped_fam["metrics"]["case_to_family"] = {}
    payload_wiped_fam["auto_metrics"]["case_to_family"] = {}
    with pytest.raises(ValueError, match="case_to_family"):
        apply_human_adjudications(
            payload_wiped_fam,
            [
                HumanAdjudication(
                    item_id="adj_manual_2",
                    variant="M_v2",
                    case_id="dev_tune_001",
                    run_index=0,
                    auto_task_success=True,
                    human_task_success=False,
                )
            ],
        )

    # (d) R=2 with auto_rate=0.5 and 1 known pass uniquely deduces the second run as failure.
    runs_deduce = {
        "M_v2": [
            _make_record(c1, run_index=0, task_success=True),
            _make_record(c2, run_index=0, task_success=True),
            _make_record(c1, run_index=1, task_success=False),
            _make_record(c2, run_index=1, task_success=True),
        ],
        "S_v2": [
            _make_record(c1, run_index=0, task_success=False),
            _make_record(c2, run_index=0, task_success=True),
            _make_record(c1, run_index=1, task_success=False),
            _make_record(c2, run_index=1, task_success=True),
        ],
    }
    metrics_deduce = compute_benchmark_metrics(
        runs_deduce,
        dataset_name="dev_tune.jsonl",
        split="dev_tune",
        mode="live",
        bootstrap_resamples=200,
        seed=20261205,
    )
    payload_deduce_no_recs = json.loads(render_json_report(metrics_deduce))
    payload_deduce_with_recs = json.loads(
        render_json_report(metrics_deduce, records_by_variant=runs_deduce)
    )
    adj_deduce = [
        HumanAdjudication(
            item_id="adj_deduce_1",
            variant="M_v2",
            case_id="dev_tune_001",
            run_index=0,
            auto_task_success=True,
            human_task_success=False,
        )
    ]
    res_fb_deduce = apply_human_adjudications(
        payload_deduce_no_recs, adj_deduce, bootstrap_resamples=200, seed=20261205
    )
    res_ex_deduce = apply_human_adjudications(
        payload_deduce_with_recs, adj_deduce, bootstrap_resamples=200, seed=20261205
    )
    assert res_fb_deduce["adjudicated_metrics"]["primary_m_vs_s"]["a_wins"] == 0
    assert res_fb_deduce["adjudicated_metrics"]["primary_m_vs_s"]["b_wins"] == 0
    assert (
        res_fb_deduce["adjudicated_metrics"]["primary_m_vs_s"]
        == res_ex_deduce["adjudicated_metrics"]["primary_m_vs_s"]
    )
