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
    assert "Human Adjudication" in md_text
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
