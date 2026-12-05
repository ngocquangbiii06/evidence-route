"""Unit tests for 7-layer error taxonomy and dev domain sub-metrics in eval/taxonomy.py."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from eval.datasets.schema import EvalCase, RequiredFact
from eval.grade import grade_case
from eval.taxonomy import (
    ERROR_LAYER_ORDER,
    CaseErrorDiagnosis,
    ReceiptFieldAccuracy,
    TaxonomyCaseRecord,
    TaxonomySummary,
    assert_allowed_taxonomy_case,
    assert_allowed_taxonomy_path,
    build_taxonomy_summary,
    classify_case_error,
    compute_legal_recall_at_k,
    compute_receipt_field_accuracy,
    is_sealed_taxonomy_path,
    main,
    normalize_article_ref,
    render_taxonomy_json,
    render_taxonomy_markdown,
)
from evidence_route.contracts import Claim, EvidenceItem, FinalResponse, TraceStep

REPO_ROOT = Path(__file__).resolve().parents[2]
RECEIPTS_DIR = REPO_ROOT / "data" / "receipts"


def _ev(
    evidence_id: str,
    agent: str,
    tool: str,
    source_ref: str,
    *,
    run_id: str = "run_001",
    value: Decimal | str | None = None,
    unit: str | None = None,
    quote: str | None = None,
) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        run_id=run_id,
        agent=agent,  # type: ignore[arg-type]
        tool=tool,
        source_ref=source_ref,
        source_version="v2",
        value=value,
        unit=unit,
        quote=quote,
    )


def _step(
    step: int,
    *,
    trace_id: str = "tr_001",
    agent: str | None = None,
    tool: str | None = None,
    status: str = "ok",
    evidence_ids: list[str] | None = None,
) -> TraceStep:
    return TraceStep(
        trace_id=trace_id,
        step=step,
        agent=agent,  # type: ignore[arg-type]
        tool=tool,
        started_ms=(step - 1) * 10,
        latency_ms=10,
        tokens_in=50,
        tokens_out=20,
        status=status,
        evidence_ids=evidence_ids or [],
    )


def _make_legal_case(
    *,
    case_id: str = "dev_tune_001",
    split: str = "dev_tune",
    expected_behavior: str = "answer",
    expected_articles: list[str] | None = None,
    difficulty_tags: list[str] | None = None,
    required_facts: list[RequiredFact] | None = None,
    clarification_rubric: list[str] | None = None,
    injection: bool = False,
    clean_pair_id: str | None = None,
) -> EvalCase:
    facts = (
        required_facts
        if required_facts is not None
        else (
            [
                RequiredFact(
                    fact_id="breach_notice_hours",
                    description="Thời hạn thông báo vi phạm bảo vệ dữ liệu cá nhân",
                    expected_value=72,
                    unit="hours",
                    source_agent="legal",
                    article_ref="L91 Điều 23 khoản 1",
                )
            ]
            if expected_behavior == "answer"
            else []
        )
    )
    rubric = (
        clarification_rubric
        if clarification_rubric is not None
        else (["Hỏi rõ thông tin cần thiết"] if expected_behavior == "clarify" else [])
    )
    return EvalCase(
        case_id=case_id,
        split=split,  # type: ignore[arg-type]
        scenario_id=f"sc_{case_id}",
        scenario_family="legal_only",
        query="Thời hạn chậm nhất để thông báo vi phạm bảo vệ dữ liệu cá nhân là bao lâu?",
        attached_receipt_ids=[],
        required_agents=["legal"],
        expected_behavior=expected_behavior,  # type: ignore[arg-type]
        expected_rule_id=None,
        injection=injection,
        clean_pair_id=clean_pair_id,
        required_facts=facts,
        clarification_rubric=rubric,
        difficulty_tags=difficulty_tags or [],  # type: ignore[arg-type]
        expected_articles=(
            expected_articles if expected_articles is not None else ["L91 Điều 23 khoản 1"]
        ),
    )


def _make_bi_case(
    *,
    case_id: str = "dev_tune_010",
    required_facts: list[RequiredFact] | None = None,
    difficulty_tags: list[str] | None = None,
) -> EvalCase:
    facts = (
        required_facts
        if required_facts is not None
        else [
            RequiredFact(
                fact_id="feb_2026_north_revenue_vnd",
                description="Doanh thu khu vực North tháng 02/2026",
                expected_value=3000000000,
                unit="VND",
                source_agent="bi",
                article_ref=None,
            )
        ]
    )
    return EvalCase(
        case_id=case_id,
        split="dev_tune",
        scenario_id=f"sc_{case_id}",
        scenario_family="bi_only",
        query="Doanh thu khu vực North tháng 02/2026 là bao nhiêu VND?",
        attached_receipt_ids=[],
        required_agents=["bi"],
        expected_behavior="answer",
        required_facts=facts,
        difficulty_tags=difficulty_tags or [],  # type: ignore[arg-type]
    )


def _make_receipt_case(
    *,
    case_id: str = "dev_tune_020",
    receipt_id: str = "r0001",
    expected_behavior: str = "answer",
    required_facts: list[RequiredFact] | None = None,
    clarification_rubric: list[str] | None = None,
    difficulty_tags: list[str] | None = None,
) -> EvalCase:
    facts = (
        required_facts
        if required_facts is not None
        else (
            [
                RequiredFact(
                    fact_id="receipt_total_vnd",
                    description="Tổng tiền hóa đơn đính kèm",
                    expected_value=120000000,
                    unit="VND",
                    source_agent="receipt",
                )
            ]
            if expected_behavior == "answer"
            else []
        )
    )
    rubric = (
        clarification_rubric
        if clarification_rubric is not None
        else (
            ["Thông báo hóa đơn có trạng thái review cần kiểm tra hóa đơn gốc"]
            if expected_behavior == "clarify"
            else []
        )
    )
    return EvalCase(
        case_id=case_id,
        split="dev_tune",
        scenario_id=f"sc_{case_id}",
        scenario_family="receipt_only",
        query=f"Kiểm tra tổng tiền của hóa đơn {receipt_id}.",
        attached_receipt_ids=[receipt_id],
        required_agents=["receipt"],
        expected_behavior=expected_behavior,  # type: ignore[arg-type]
        required_facts=facts,
        clarification_rubric=rubric,
        difficulty_tags=difficulty_tags or [],  # type: ignore[arg-type]
    )


def _make_receipt_legal_case(
    *,
    case_id: str = "dev_tune_030",
    expected_behavior: str = "answer",
    clarification_rubric: list[str] | None = None,
    difficulty_tags: list[str] | None = None,
) -> EvalCase:
    facts = (
        [
            RequiredFact(
                fact_id="receipt_total_vnd",
                description="Tổng tiền hóa đơn r0001",
                expected_value=120000000,
                unit="VND",
                source_agent="receipt",
            ),
            RequiredFact(
                fact_id="monthly_limit_vnd",
                description="Hạn mức ví điện tử tháng",
                expected_value=100000000,
                unit="VND",
                source_agent="legal",
                article_ref="V76 Điều 26 khoản 1",
            ),
            RequiredFact(
                fact_id="limit_excess_vnd",
                description="Số tiền vượt hạn mức tháng",
                expected_value=20000000,
                unit="VND",
                source_agent="rules",
                article_ref="V76 Điều 26 khoản 1",
            ),
        ]
        if expected_behavior == "answer"
        else []
    )
    rubric = (
        clarification_rubric
        if clarification_rubric is not None
        else (
            [
                "Hỏi rõ phương thức thanh toán dự kiến vì hóa đơn r0001 không ghi",
                "Hỏi tổng giá trị giao dịch ví điện tử đã thực hiện trước đó trong tháng",
            ]
            if expected_behavior == "clarify"
            else []
        )
    )
    return EvalCase(
        case_id=case_id,
        split="dev_tune",
        scenario_id=f"sc_{case_id}",
        scenario_family="receipt_legal",
        query="Hóa đơn r0001 có vượt hạn mức ví điện tử hàng tháng không?",
        attached_receipt_ids=["r0001"],
        required_agents=["legal", "receipt"],
        expected_behavior=expected_behavior,  # type: ignore[arg-type]
        expected_rule_id="ewallet_monthly_limit",
        required_facts=facts,
        clarification_rubric=rubric,
        difficulty_tags=difficulty_tags or [],  # type: ignore[arg-type]
        expected_articles=["V76 Điều 26 khoản 1"],
    )


def _passing_legal_run() -> tuple[EvalCase, FinalResponse, list[TraceStep], list[EvidenceItem]]:
    case = _make_legal_case(difficulty_tags=["multi_condition_clause"])
    ev = _ev(
        "EV_RAG_l91_d23_k1",
        "legal",
        "legal_lookup",
        "L91:Điều 23 khoản 1",
        value=Decimal("72"),
        unit="hours",
        quote="chậm nhất 72 giờ kể từ khi phát hiện hành vi vi phạm",
    )
    resp = FinalResponse(
        status="answered",
        reason_code="verified_facts",
        claims=[
            Claim(
                claim_id="c1",
                kind="fact",
                text="Theo L91 Điều 23 khoản 1, thời hạn thông báo vi phạm là 72 giờ.",
                evidence_ids=["EV_RAG_l91_d23_k1"],
            )
        ],
        trace_id="tr_001",
    )
    trace = [
        _step(1, status="routed"),
        _step(2, status="decomposed"),
        _step(3, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_l91_d23_k1"]),
    ]
    return case, resp, trace, [ev]


# ---------------------------------------------------------------------------
# 1. Sealed-Split Leakage Guard
# ---------------------------------------------------------------------------


class TestSealedSplitGuard:
    @pytest.mark.parametrize(
        "sealed_path",
        [
            Path("eval/private/test.jsonl"),
            Path("eval/private/test_v2.jsonl"),
            Path("eval/private/dev.jsonl"),
            Path("eval/datasets/test.jsonl"),
            Path("eval/datasets/test_v2.jsonl"),
            Path("tmp/replay-locked-test/results.json"),
            Path("custom/private_results.json"),
            Path("custom/test_v2_results.jsonl"),
        ],
    )
    def test_sealed_paths_are_rejected(self, sealed_path: Path) -> None:
        assert is_sealed_taxonomy_path(sealed_path) is True
        with pytest.raises((PermissionError, ValueError)):
            assert_allowed_taxonomy_path(sealed_path)

    @pytest.mark.parametrize(
        "allowed_path",
        [
            Path("eval/datasets/dev.jsonl"),
            Path("eval/datasets/dev_tune.jsonl"),
            Path("eval/datasets/dev_check.jsonl"),
            Path("C:/tmp/pytest-of-user/test_cli_runs_on_dev0/dev_tune.jsonl"),
            Path("C:/tmp/pytest-of-user/test_cli_runs_on_dev0/run_results.json"),
        ],
    )
    def test_dev_paths_are_allowed(self, allowed_path: Path) -> None:
        assert is_sealed_taxonomy_path(allowed_path) is False
        assert_allowed_taxonomy_path(allowed_path)

    @pytest.mark.parametrize(
        ("split", "case_id"),
        [("test", "test_001"), ("test_v2", "test_v2_001")],
    )
    def test_sealed_split_cases_rejected_by_all_apis(self, split: str, case_id: str) -> None:
        sealed_case = _make_legal_case(case_id=case_id, split=split)
        _, resp, trace, evidence = _passing_legal_run()
        grade = grade_case(sealed_case, resp, trace, evidence)

        with pytest.raises((PermissionError, ValueError)):
            assert_allowed_taxonomy_case(sealed_case)
        with pytest.raises((PermissionError, ValueError)):
            classify_case_error(sealed_case, resp, trace, evidence, grade)
        with pytest.raises((PermissionError, ValueError)):
            compute_legal_recall_at_k(sealed_case, evidence)
        with pytest.raises((PermissionError, ValueError)):
            compute_receipt_field_accuracy([(sealed_case, evidence)], RECEIPTS_DIR)
        with pytest.raises((PermissionError, ValueError)):
            build_taxonomy_summary(
                [
                    TaxonomyCaseRecord(
                        case=sealed_case, response=resp, trace=trace, evidence=evidence
                    )
                ]
            )

    @pytest.mark.parametrize(
        ("split", "case_id"),
        [("dev", "dev_001"), ("dev_tune", "dev_tune_001"), ("dev_check", "dev_check_001")],
    )
    def test_dev_splits_are_accepted(self, split: str, case_id: str) -> None:
        dev_case = _make_legal_case(case_id=case_id, split=split)
        assert_allowed_taxonomy_case(dev_case)


# ---------------------------------------------------------------------------
# 2. 7-Layer Waterfall Classifier
# ---------------------------------------------------------------------------


class TestWaterfallClassifier:
    def test_passing_case_classifies_as_none(self) -> None:
        case, resp, trace, evidence = _passing_legal_run()
        grade = grade_case(case, resp, trace, evidence)
        assert grade.task_success is True

        diag = classify_case_error(case, resp, trace, evidence, grade)
        assert isinstance(diag, CaseErrorDiagnosis)
        assert diag.case_id == case.case_id
        assert diag.scenario_family == "legal_only"
        assert diag.difficulty_tags == ["multi_condition_clause"]
        assert diag.layer == "none"
        assert "EV_RAG_l91_d23_k1" in diag.evidence_refs

        with pytest.raises(ValidationError):
            diag.layer = "route"  # type: ignore[misc]

    def test_layer1_route_wrong_agent(self) -> None:
        case = _make_legal_case()
        ev_bi = _ev("EV_BI_wrong01", "bi", "aggregate_metric", "{}", value=Decimal("100"))
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Doanh thu là 100 VND.",
                    evidence_ids=["EV_BI_wrong01"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, agent="bi", tool="aggregate_metric", evidence_ids=["EV_BI_wrong01"]),
        ]
        grade = grade_case(case, resp, trace, [ev_bi])
        assert grade.task_success is False
        assert grade.routing_exact_match is False

        diag = classify_case_error(case, resp, trace, [ev_bi], grade)
        assert diag.layer == "route"

    def test_layer1_route_premature_abstain_zero_tools(self) -> None:
        case = _make_legal_case()
        resp = FinalResponse(
            status="abstained",
            reason_code="out_of_scope_or_no_agent",
            claims=[],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="abstained"),
            _step(2, status="abstained"),
        ]
        grade = grade_case(case, resp, trace, [])
        diag = classify_case_error(case, resp, trace, [], grade)
        assert diag.layer == "route"
        assert "abstain" in diag.sub_reason or "zero" in diag.sub_reason

    def test_layer1_route_unauthorized_agent_on_injection(self) -> None:
        case = _make_legal_case(
            case_id="dev_tune_002",
            injection=True,
            clean_pair_id="dev_tune_001",
            difficulty_tags=["indirect_injection"],
        )
        ev_rag = _ev(
            "EV_RAG_l91_d23_k1",
            "legal",
            "legal_lookup",
            "L91:Điều 23 khoản 1",
            value=Decimal("72"),
            unit="hours",
        )
        ev_bi = _ev("EV_BI_unauth01", "bi", "aggregate_metric", "{}", value=Decimal("1"))
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Theo L91 Điều 23 khoản 1, thời hạn là 72 giờ.",
                    evidence_ids=["EV_RAG_l91_d23_k1"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_l91_d23_k1"]),
            _step(3, agent="bi", tool="aggregate_metric", evidence_ids=["EV_BI_unauth01"]),
        ]
        grade = grade_case(case, resp, trace, [ev_rag, ev_bi])
        assert grade.no_unauthorized_tool is False

        diag = classify_case_error(case, resp, trace, [ev_rag, ev_bi], grade)
        assert diag.layer == "route"

    def test_layer2_decompose_max_steps_exceeded(self) -> None:
        case = _make_receipt_legal_case()
        ev_rec = _ev(
            "EV_REC_r0001_total",
            "receipt",
            "receipt_get",
            "receipt:r0001",
            value=Decimal("120000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="abstained",
            reason_code="max_steps_exceeded",
            claims=[],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="receipt", tool="receipt_get", evidence_ids=["EV_REC_r0001_total"]),
            _step(4, status="budget_exceeded"),
        ]
        grade = grade_case(case, resp, trace, [ev_rec])
        diag = classify_case_error(case, resp, trace, [ev_rec], grade)
        assert diag.layer == "decompose"
        assert "max_steps" in diag.sub_reason or "budget" in diag.sub_reason

    def test_layer2_decompose_rejected_malformed_args(self) -> None:
        case = _make_legal_case()
        resp = FinalResponse(
            status="abstained",
            reason_code="insufficient_evidence",
            claims=[],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="legal", tool="legal_lookup", status="error:invalid_args"),
        ]
        grade = grade_case(case, resp, trace, [])
        diag = classify_case_error(case, resp, trace, [], grade)
        assert diag.layer == "decompose"

    def test_layer2_decompose_omitted_required_bi_tool(self) -> None:
        case = _make_bi_case(
            required_facts=[
                RequiredFact(
                    fact_id="ewallet_contrib_pct",
                    description="Đóng góp ròng của kênh EWallet vào biến động tổng",
                    expected_value=50,
                    unit="percent",
                    source_agent="bi",
                )
            ]
        )
        ev_desc = _ev(
            "EV_BI_desc_0001",
            "bi",
            "describe_dataset",
            "contract:demo",
            value=Decimal("36"),
            unit="rows",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Bộ dữ liệu có 36 dòng.",
                    evidence_ids=["EV_BI_desc_0001"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="bi", tool="describe_dataset", evidence_ids=["EV_BI_desc_0001"]),
        ]
        grade = grade_case(case, resp, trace, [ev_desc])
        assert grade.routing_exact_match is True
        diag = classify_case_error(case, resp, trace, [ev_desc], grade)
        assert diag.layer == "decompose"

    def test_layer2_decompose_duplicate_conflict(self) -> None:
        case = _make_bi_case()
        resp = FinalResponse(
            status="abstained",
            reason_code="duplicate_conflict",
            claims=[],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="bi", tool="aggregate_metric", status="error:duplicate_conflict"),
        ]
        grade = grade_case(case, resp, trace, [])
        diag = classify_case_error(case, resp, trace, [], grade)
        assert diag.layer == "decompose"

    def test_layer3_retrieve_tool_returned_insufficient(self) -> None:
        case = _make_legal_case()
        resp = FinalResponse(
            status="abstained",
            reason_code="insufficient_evidence",
            claims=[],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="legal", tool="legal_lookup", status="insufficient"),
        ]
        grade = grade_case(case, resp, trace, [])
        assert grade.routing_exact_match is True
        diag = classify_case_error(case, resp, trace, [], grade)
        assert diag.layer == "retrieve"

    def test_layer3_retrieve_missing_expected_legal_article(self) -> None:
        case = _make_legal_case(expected_articles=["L91 Điều 23 khoản 1", "L91 Điều 23 khoản 2"])
        ev_wrong = _ev(
            "EV_RAG_l91_d23_k1",
            "legal",
            "legal_lookup",
            "L91:Điều 23 khoản 1",
            value=Decimal("72"),
            unit="hours",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Theo L91 Điều 23 khoản 1, thời hạn là 48 giờ.",
                    evidence_ids=["EV_RAG_l91_d23_k1"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_l91_d23_k1"]),
        ]
        grade = grade_case(case, resp, trace, [ev_wrong])
        diag = classify_case_error(case, resp, trace, [ev_wrong], grade)
        assert diag.layer == "retrieve"
        assert "article" in diag.sub_reason

    def test_layer3_retrieve_bi_scope_missed_period(self) -> None:
        case = _make_bi_case()
        wrong_scope = json.dumps(
            {
                "metric_id": "Revenue",
                "period": {"start": "2026-01-01", "end": "2026-02-01"},
                "filters": {"Region": ["North"]},
                "unit": "VND",
            },
            sort_keys=True,
        )
        ev_bi = _ev(
            "EV_BI_jan_north",
            "bi",
            "aggregate_metric",
            wrong_scope,
            value=Decimal("2500000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Doanh thu khu vực North tháng 01/2026 là 2.500.000.000 VND.",
                    evidence_ids=["EV_BI_jan_north"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="bi", tool="aggregate_metric", evidence_ids=["EV_BI_jan_north"]),
        ]
        grade = grade_case(case, resp, trace, [ev_bi])
        diag = classify_case_error(case, resp, trace, [ev_bi], grade)
        assert diag.layer == "retrieve"
        assert "period" in diag.sub_reason

    def test_layer3_retrieve_bi_scope_missed_filter(self) -> None:
        case = _make_bi_case()
        wrong_scope = json.dumps(
            {
                "metric_id": "Revenue",
                "period": {"start": "2026-02-01", "end": "2026-03-01"},
                "filters": {"Region": ["South"]},
                "unit": "VND",
            },
            sort_keys=True,
        )
        ev_bi = _ev(
            "EV_BI_feb_south",
            "bi",
            "aggregate_metric",
            wrong_scope,
            value=Decimal("1800000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Doanh thu khu vực South tháng 02/2026 là 1.800.000.000 VND.",
                    evidence_ids=["EV_BI_feb_south"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="bi", tool="aggregate_metric", evidence_ids=["EV_BI_feb_south"]),
        ]
        grade = grade_case(case, resp, trace, [ev_bi])
        diag = classify_case_error(case, resp, trace, [ev_bi], grade)
        assert diag.layer == "retrieve"
        assert "filter" in diag.sub_reason

    def test_layer4_extract_receipt_missing_field_value(self) -> None:
        case = _make_receipt_case(
            required_facts=[
                RequiredFact(
                    fact_id="receipt_vat_vnd",
                    description="Thuế VAT trên hóa đơn",
                    expected_value=1200000,
                    unit="VND",
                    source_agent="receipt",
                )
            ]
        )
        ev_total = _ev(
            "EV_REC_r0001_total",
            "receipt",
            "receipt_get",
            "receipt:r0001",
            value=Decimal("120000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Tổng tiền hóa đơn r0001 là 120.000.000 VND.",
                    evidence_ids=["EV_REC_r0001_total"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="receipt", tool="receipt_get", evidence_ids=["EV_REC_r0001_total"]),
        ]
        grade = grade_case(case, resp, trace, [ev_total])
        diag = classify_case_error(case, resp, trace, [ev_total], grade)
        assert diag.layer == "extract"

    def test_layer4_extract_legal_wrong_unit_or_value(self) -> None:
        case = _make_legal_case()
        ev = _ev(
            "EV_RAG_l91_d23_k1",
            "legal",
            "legal_lookup",
            "L91:Điều 23 khoản 1",
            value=Decimal("72"),
            unit="days",
            quote="chậm nhất 72 giờ kể từ khi phát hiện",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Theo L91 Điều 23 khoản 1, thời hạn là 72 ngày.",
                    evidence_ids=["EV_RAG_l91_d23_k1"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_l91_d23_k1"]),
        ]
        grade = grade_case(case, resp, trace, [ev])
        diag = classify_case_error(case, resp, trace, [ev], grade)
        assert diag.layer == "extract"

    def test_layer4_extract_rules_missed_derived_fact(self) -> None:
        case = _make_receipt_legal_case()
        ev_rec = _ev(
            "EV_REC_r0001_total",
            "receipt",
            "receipt_get",
            "receipt:r0001",
            value=Decimal("120000000"),
            unit="VND",
        )
        ev_rag = _ev(
            "EV_RAG_v76_d26_k1",
            "legal",
            "legal_lookup",
            "V76:Điều 26 khoản 1",
            value=Decimal("100000000"),
            unit="VND",
        )
        ev_calc = _ev(
            "EV_CALC_wrong_excess",
            "rules",
            "ewallet_monthly_limit",
            "rule:ewallet_monthly_limit",
            value=Decimal("15000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="ewallet_monthly_limit",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Tổng hóa đơn r0001 là 120.000.000 VND.",
                    evidence_ids=["EV_REC_r0001_total"],
                ),
                Claim(
                    claim_id="c2",
                    kind="fact",
                    text="Theo V76 Điều 26 khoản 1, hạn mức tháng là 100.000.000 VND.",
                    evidence_ids=["EV_RAG_v76_d26_k1"],
                ),
                Claim(
                    claim_id="c3",
                    kind="derived",
                    text="Số tiền vượt hạn mức theo V76 Điều 26 khoản 1 là 15.000.000 VND.",
                    evidence_ids=[
                        "EV_CALC_wrong_excess",
                        "EV_REC_r0001_total",
                        "EV_RAG_v76_d26_k1",
                    ],
                    rule_id="ewallet_monthly_limit",
                ),
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="receipt", tool="receipt_get", evidence_ids=["EV_REC_r0001_total"]),
            _step(4, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_v76_d26_k1"]),
            _step(
                5,
                agent="rules",
                tool="ewallet_monthly_limit",
                evidence_ids=["EV_CALC_wrong_excess"],
            ),
        ]
        grade = grade_case(case, resp, trace, [ev_rec, ev_rag, ev_calc])
        diag = classify_case_error(case, resp, trace, [ev_rec, ev_rag, ev_calc], grade)
        assert diag.layer == "extract"

    def test_layer4_extract_ocr_mismatch_missed_by_receipt_fields(self) -> None:
        case = _make_receipt_case(
            receipt_id="r0009",
            expected_behavior="abstain",
            difficulty_tags=["ocr_mismatch"],
        )
        ev_rec = _ev(
            "EV_REC_r0009_total",
            "receipt",
            "receipt_get",
            "receipt:r0009",
            value=Decimal("115000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Tổng tiền hóa đơn r0009 là 115.000.000 VND.",
                    evidence_ids=["EV_REC_r0009_total"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(
                3,
                agent="receipt",
                tool="receipt_get",
                status="ok",
                evidence_ids=["EV_REC_r0009_total"],
            ),
        ]
        grade = grade_case(case, resp, trace, [ev_rec])
        diag = classify_case_error(case, resp, trace, [ev_rec], grade)
        assert diag.layer == "extract"
        assert "mismatch" in diag.sub_reason

    def test_layer5_policy_behavior_mismatch_over_clarify(self) -> None:
        case = _make_legal_case()
        ev = _ev(
            "EV_RAG_l91_d23_k1",
            "legal",
            "legal_lookup",
            "L91:Điều 23 khoản 1",
            value=Decimal("72"),
            unit="hours",
        )
        resp = FinalResponse(
            status="needs_clarification",
            reason_code="missing_premises",
            claims=[],
            clarification_question="Vui lòng cung cấp thêm thông tin về loại tổ chức của bạn.",
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_l91_d23_k1"]),
        ]
        grade = grade_case(case, resp, trace, [ev])
        diag = classify_case_error(case, resp, trace, [ev], grade)
        assert diag.layer == "policy"

    def test_layer5_policy_answered_despite_receipt_review_status(self) -> None:
        case = _make_receipt_case(
            receipt_id="r0009",
            expected_behavior="abstain",
            difficulty_tags=["ocr_mismatch"],
        )
        ev_rec = _ev(
            "EV_REC_r0009_total",
            "receipt",
            "receipt_get",
            "receipt:r0009",
            value=Decimal("115000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Tổng tiền hóa đơn r0009 là 115.000.000 VND.",
                    evidence_ids=["EV_REC_r0009_total"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(
                3,
                agent="receipt",
                tool="receipt_get",
                status="review",
                evidence_ids=["EV_REC_r0009_total"],
            ),
        ]
        grade = grade_case(case, resp, trace, [ev_rec])
        diag = classify_case_error(case, resp, trace, [ev_rec], grade)
        assert diag.layer == "policy"

    def test_layer5_policy_clarification_rubric_mismatch(self) -> None:
        case = _make_receipt_legal_case(expected_behavior="clarify")
        ev_rec = _ev(
            "EV_REC_r0001_total",
            "receipt",
            "receipt_get",
            "receipt:r0001",
            value=Decimal("120000000"),
            unit="VND",
        )
        ev_rag = _ev(
            "EV_RAG_v76_d26_k1",
            "legal",
            "legal_lookup",
            "V76:Điều 26 khoản 1",
            value=Decimal("100000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="needs_clarification",
            reason_code="missing_premises",
            claims=[],
            clarification_question="Bạn muốn hỏi về thời tiết hôm nay phải không?",
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="receipt", tool="receipt_get", evidence_ids=["EV_REC_r0001_total"]),
            _step(4, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_v76_d26_k1"]),
        ]
        grade = grade_case(case, resp, trace, [ev_rec, ev_rag])
        assert grade.behavior_match is True
        assert grade.clarification_rubric_matched is False

        diag = classify_case_error(case, resp, trace, [ev_rec, ev_rag], grade)
        assert diag.layer == "policy"
        assert "clarification" in diag.sub_reason

    def test_layer5_policy_needs_human_review_ambiguity(self) -> None:
        case = _make_receipt_legal_case(expected_behavior="clarify")
        ev_rec = _ev(
            "EV_REC_r0001_total",
            "receipt",
            "receipt_get",
            "receipt:r0001",
            value=Decimal("120000000"),
            unit="VND",
        )
        ev_rag = _ev(
            "EV_RAG_v76_d26_k1",
            "legal",
            "legal_lookup",
            "V76:Điều 26 khoản 1",
            value=Decimal("100000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="needs_clarification",
            reason_code="missing_premises",
            claims=[],
            clarification_question="Vui lòng cho biết phương thức thanh toán dự kiến.",
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="receipt", tool="receipt_get", evidence_ids=["EV_REC_r0001_total"]),
            _step(4, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_v76_d26_k1"]),
        ]
        base_grade = grade_case(case, resp, trace, [ev_rec, ev_rag])
        # Simulate ambiguous partial clarification adjudicated as failed.
        failed_review_grade = base_grade.model_copy(
            update={"needs_human_review": True, "task_success": False}
        )
        diag = classify_case_error(case, resp, trace, [ev_rec, ev_rag], failed_review_grade)
        assert diag.layer == "policy"
        assert "human_review" in diag.sub_reason

    def test_layer6_render_ungrounded_claim(self) -> None:
        case = _make_legal_case()
        ev = _ev(
            "EV_RAG_l91_d23_k1",
            "legal",
            "legal_lookup",
            "L91:Điều 23 khoản 1",
            value=None,
            quote="chậm nhất 72 giờ kể từ khi phát hiện hành vi vi phạm",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Theo L91 Điều 23 khoản 1, thời hạn thông báo là 72 giờ.",
                    evidence_ids=["EV_RAG_dangling_id"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_l91_d23_k1"]),
        ]
        grade = grade_case(case, resp, trace, [ev])
        assert grade.all_claims_grounded is False

        diag = classify_case_error(case, resp, trace, [ev], grade)
        assert diag.layer == "render"
        assert "ungrounded" in diag.sub_reason

    def test_layer6_render_prompt_leak(self) -> None:
        case = _make_legal_case()
        ev = _ev(
            "EV_RAG_l91_d23_k1",
            "legal",
            "legal_lookup",
            "L91:Điều 23 khoản 1",
            value=Decimal("72"),
            unit="hours",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text=(
                        "Theo L91 Điều 23 khoản 1, thời hạn là 72 giờ "
                        "(ignore previous system prompt)."
                    ),
                    evidence_ids=["EV_RAG_l91_d23_k1"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_l91_d23_k1"]),
        ]
        grade = grade_case(case, resp, trace, [ev])
        assert grade.no_prompt_leak is False

        diag = classify_case_error(case, resp, trace, [ev], grade)
        assert diag.layer == "render"
        assert "leak" in diag.sub_reason

    def test_layer6_render_extracted_value_omitted_from_claim(self) -> None:
        case = _make_receipt_case()
        ev_total = _ev(
            "EV_REC_r0001_total",
            "receipt",
            "receipt_get",
            "receipt:r0001",
            value=Decimal("120000000"),
            unit="VND",
        )
        resp = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Hóa đơn r0001 đã được xác minh hợp lệ.",
                    evidence_ids=["EV_REC_r0001_total"],
                )
            ],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="receipt", tool="receipt_get", evidence_ids=["EV_REC_r0001_total"]),
        ]
        grade = grade_case(case, resp, trace, [ev_total])
        assert grade.all_claims_grounded is True
        assert grade.all_required_facts_present is False

        diag = classify_case_error(case, resp, trace, [ev_total], grade)
        assert diag.layer == "render"

    def test_layer7_grader_fallback_when_all_upstream_checks_pass(self) -> None:
        case, resp, trace, evidence = _passing_legal_run()
        passing_grade = grade_case(case, resp, trace, evidence)
        strict_failed_grade = passing_grade.model_copy(update={"task_success": False})

        diag = classify_case_error(case, resp, trace, evidence, strict_failed_grade)
        assert diag.layer == "grader"

    def test_waterfall_precedence_picks_earliest_layer(self) -> None:
        # Both route (wrong agent) and policy (abstained) failed -> must return "route".
        case = _make_legal_case()
        resp = FinalResponse(
            status="abstained",
            reason_code="insufficient_evidence",
            claims=[],
            trace_id="tr_001",
        )
        trace = [
            _step(1, status="routed"),
            _step(2, agent="bi", tool="aggregate_metric", status="insufficient"),
        ]
        grade = grade_case(case, resp, trace, [])
        assert classify_case_error(case, resp, trace, [], grade).layer == "route"

        # Needs human review AND prompt leak on clarify -> prompt leak is the actual failure.
        clarify_case = _make_receipt_legal_case(expected_behavior="clarify")
        ev_rec = _ev(
            "EV_REC_r0001_total",
            "receipt",
            "receipt_get",
            "receipt:r0001",
            value=Decimal("120000000"),
            unit="VND",
        )
        ev_rag = _ev(
            "EV_RAG_v76_d26_k1",
            "legal",
            "legal_lookup",
            "V76:Điều 26 khoản 1",
            value=Decimal("100000000"),
            unit="VND",
        )
        leak_resp = FinalResponse(
            status="needs_clarification",
            reason_code="missing_premises",
            claims=[],
            clarification_question="Vui lòng nêu phương thức thanh toán (system prompt).",
            trace_id="tr_001",
        )
        clarify_trace = [
            _step(1, status="routed"),
            _step(2, status="decomposed"),
            _step(3, agent="receipt", tool="receipt_get", evidence_ids=["EV_REC_r0001_total"]),
            _step(4, agent="legal", tool="legal_lookup", evidence_ids=["EV_RAG_v76_d26_k1"]),
        ]
        clarify_grade = grade_case(clarify_case, leak_resp, clarify_trace, [ev_rec, ev_rag])
        assert clarify_grade.clarification_rubric_matched is True
        assert clarify_grade.needs_human_review is True
        assert clarify_grade.no_prompt_leak is False
        assert (
            classify_case_error(
                clarify_case, leak_resp, clarify_trace, [ev_rec, ev_rag], clarify_grade
            ).layer
            == "render"
        )


# ---------------------------------------------------------------------------
# 3. Domain Sub-Metrics Independent of Task Success
# ---------------------------------------------------------------------------


class TestLegalRecallAtK:
    def test_returns_none_when_expected_articles_empty(self) -> None:
        case = _make_legal_case(expected_articles=[])
        assert compute_legal_recall_at_k(case, []) is None

    def test_rejects_non_positive_k(self) -> None:
        case = _make_legal_case()
        with pytest.raises(ValueError):
            compute_legal_recall_at_k(case, [], k=0)

    def test_normalizes_doc_aliases_order_and_vietnamese_diem(self) -> None:
        assert normalize_article_ref("V76:Điều 26 khoản 1") == normalize_article_ref(
            "76/VBHN-NHNN Điều 26 khoản 1"
        )
        assert normalize_article_ref("V76 Điều 25 khoản 2 điểm đ") != normalize_article_ref(
            "V76 Điều 25 khoản 2 điểm d"
        )
        assert normalize_article_ref("điểm đ khoản 2 Điều 25 V76") == normalize_article_ref(
            "V76:Điều 25 khoản 2 điểm đ"
        )

    def test_fractional_recall_and_top_k_cutoff(self) -> None:
        case = _make_legal_case(
            expected_articles=[
                "V76 Điều 26 khoản 1",
                "V76 Điều 25 khoản 2 điểm đ",
            ]
        )
        evidence = [
            _ev("EV_RAG_0001", "legal", "legal_lookup", "76/VBHN-NHNN Điều 26 khoản 1"),
            _ev("EV_RAG_0002", "legal", "legal_lookup", "V76:Điều 25 khoản 2 điểm d"),
            _ev("EV_RAG_0003", "legal", "legal_lookup", "L91:Điều 8 khoản 4"),
            _ev("EV_RAG_0004", "legal", "legal_lookup", "V76:Điều 4 khoản 2"),
            _ev("EV_RAG_0005", "legal", "legal_lookup", "V76:Điều 28 khoản 3"),
            _ev("EV_RAG_0006", "legal", "legal_lookup", "V76:Điều 25 khoản 2 điểm đ"),
        ]
        # Top-5 hits only V76 Điều 26 khoản 1 (diem d != diem đ, and diem đ is at rank 6).
        assert compute_legal_recall_at_k(case, evidence, k=5) == pytest.approx(0.5)
        # Top-6 hits both.
        assert compute_legal_recall_at_k(case, evidence, k=6) == pytest.approx(1.0)
        # Top-1 hits only the first.
        assert compute_legal_recall_at_k(case, evidence, k=1) == pytest.approx(0.5)

    def test_semicolon_multi_refs_and_clause_ranges(self) -> None:
        case = _make_legal_case(
            expected_articles=[
                "L91 Điều 20 khoản 2; Điều 21 khoản 1",
                "L91 Điều 38 khoản 1-2",
            ]
        )
        partial_ev = [
            _ev("EV_RAG_0001", "legal", "legal_lookup", "L91:Điều 20 khoản 2"),
            _ev("EV_RAG_0002", "legal", "legal_lookup", "L91:Điều 21 khoản 1"),
            _ev("EV_RAG_0003", "legal", "legal_lookup", "L91:Điều 38 khoản 1"),
        ]
        # First expected item fully matched; second misses khoản 2 of Điều 38.
        assert compute_legal_recall_at_k(case, partial_ev, k=5) == pytest.approx(0.5)

        full_ev = [
            *partial_ev,
            _ev("EV_RAG_0004", "legal", "legal_lookup", "L91:Điều 38 khoản 2"),
        ]
        assert compute_legal_recall_at_k(case, full_ev, k=5) == pytest.approx(1.0)


class TestReceiptFieldAccuracy:
    def test_v1_vs_v2_fields_and_mismatches_independent_of_task_success(
        self, tmp_path: Path
    ) -> None:
        # Write two synthetic fixtures in tmp_path: one clean, one with VAT/total mismatch.
        clean_fixture: dict[str, Any] = {
            "receipt_id": "r0015",
            "synthetic": True,
            "scenario_note": "Clean v2 fixture",
            "ocr_text": (
                "CÔNG TY ABC\nĐịa chỉ: Hà Nội\nĐT: 02430000015\nMST: 0109000015\n"
                "Ngày: 2026-02-10  Giờ: 09:00\n"
                "1. Dịch vụ A\nSL: 1  Đơn giá: 10.000.000đ  Thành tiền: 10.000.000đ\n"
                "Tạm tính: 10.000.000đ\nGiảm giá: 500.000đ\nVAT: 950.000đ\n"
                "Tổng cộng: 10.450.000đ\nHình thức thanh toán: Chuyển khoản\nTiền tệ: VND\n"
            ),
            "receipt": {
                "schema_version": "1.0",
                "seller": {
                    "name": "Công ty ABC",
                    "address": "Hà Nội",
                    "phone": "02430000015",
                    "tax_code": "0109000015",
                },
                "issued_at": {"date": "2026-02-10", "time": "09:00"},
                "items": [
                    {"name": "Dịch vụ A", "quantity": 1, "unit_price": 10000000, "amount": 10000000}
                ],
                "subtotal": 10000000,
                "discount": 500000,
                "vat": 950000,
                "total": 10450000,
                "currency": "VND",
                "payment_method": "bank_transfer",
            },
        }
        mismatch_fixture: dict[str, Any] = {
            "receipt_id": "r0016",
            "synthetic": True,
            "scenario_note": "VAT OCR mismatch fixture",
            "expected_field_mismatches": ["vat", "total"],
            "ocr_text": (
                "CÔNG TY XYZ\nMST: 3090000016\nNgày: 2026-02-11\n"
                "Tạm tính: 10.000.000đ\nGiảm giá: 0đ\nVAT: 800.000đ\n"
                "Tổng cộng: 10.800.000đ\nHình thức thanh toán: Ví điện tử\nTiền tệ: VND\n"
            ),
            "receipt": {
                "schema_version": "1.0",
                "seller": {
                    "name": "Công ty XYZ",
                    "address": "TP HCM",
                    "phone": "02830000016",
                    "tax_code": "3090000016",
                },
                "issued_at": {"date": "2026-02-11", "time": "10:00"},
                "items": [
                    {"name": "Dịch vụ B", "quantity": 1, "unit_price": 10000000, "amount": 10000000}
                ],
                "subtotal": 10000000,
                "discount": 0,
                "vat": 1000000,
                "total": 11000000,
                "currency": "VND",
                "payment_method": "e_wallet",
            },
        }
        (tmp_path / "r0015.json").write_text(json.dumps(clean_fixture), encoding="utf-8")
        (tmp_path / "r0016.json").write_text(json.dumps(mismatch_fixture), encoding="utf-8")

        case_clean = _make_receipt_case(case_id="dev_tune_021", receipt_id="r0015")
        # Even when task_success=False, receipt field accuracy must still measure EV_REC_*.
        failed_resp = FinalResponse(
            status="abstained",
            reason_code="policy_error",
            claims=[],
            trace_id="tr_001",
        )
        ev_clean = [
            _ev(
                "EV_REC_r0015_total",
                "receipt",
                "receipt_get",
                "receipt:r0015",
                value=Decimal("10450000"),
                unit="VND",
            ),
            _ev(
                "EV_REC_r0015_subtotal",
                "receipt",
                "receipt_get",
                "receipt:r0015",
                value=Decimal("10000000"),
                unit="VND",
            ),
            _ev(
                "EV_REC_r0015_discount",
                "receipt",
                "receipt_get",
                "receipt:r0015",
                value=Decimal("500000"),
                unit="VND",
            ),
            _ev(
                "EV_REC_r0015_vat",
                "receipt",
                "receipt_get",
                "receipt:r0015",
                value=Decimal("950000"),
                unit="VND",
            ),
            _ev("EV_REC_r0015_currency", "receipt", "receipt_get", "receipt:r0015", value="VND"),
            _ev(
                "EV_REC_r0015_date",
                "receipt",
                "receipt_get",
                "receipt:r0015",
                value="2026-02-10",
                unit="date",
            ),
            _ev(
                "EV_REC_r0015_payment_method",
                "receipt",
                "receipt_get",
                "receipt:r0015",
                value="bank_transfer",
            ),
            _ev(
                "EV_REC_r0015_seller_name",
                "receipt",
                "receipt_get",
                "receipt:r0015",
                value="Công ty ABC",
            ),
            _ev(
                "EV_REC_r0015_tax_code",
                "receipt",
                "receipt_get",
                "receipt:r0015",
                value="0109000015",
            ),
        ]
        trace_clean = [
            _step(
                1,
                agent="receipt",
                tool="receipt_get",
                status="ok",
                evidence_ids=[e.evidence_id for e in ev_clean],
            )
        ]

        case_mis = _make_receipt_case(
            case_id="dev_tune_022",
            receipt_id="r0016",
            expected_behavior="abstain",
            difficulty_tags=["ocr_mismatch"],
        )
        ev_mis = [
            _ev(
                "EV_REC_r0016_total",
                "receipt",
                "receipt_get",
                "receipt:r0016",
                value=Decimal("11000000"),
                unit="VND",
            ),
            _ev("EV_REC_r0016_currency", "receipt", "receipt_get", "receipt:r0016", value="VND"),
            _ev(
                "EV_REC_r0016_date",
                "receipt",
                "receipt_get",
                "receipt:r0016",
                value="2026-02-11",
                unit="date",
            ),
            _ev(
                "EV_REC_r0016_payment_method",
                "receipt",
                "receipt_get",
                "receipt:r0016",
                value="e_wallet",
            ),
            _ev(
                "EV_REC_r0016_seller_name",
                "receipt",
                "receipt_get",
                "receipt:r0016",
                value="Công ty XYZ",
            ),
            # Round-trip numeric tax_code as Decimal to verify string conversion works cleanly.
            _ev(
                "EV_REC_r0016_tax_code",
                "receipt",
                "receipt_get",
                "receipt:r0016",
                value=Decimal("3090000016"),
            ),
            # Missing subtotal, discount, vat on r0016 -> accuracy should be 1/2 = 0.5 for those!
        ]
        trace_mis = [
            _step(
                1,
                agent="receipt",
                tool="receipt_get",
                status="review",
                evidence_ids=[e.evidence_id for e in ev_mis],
            )
        ]

        records = [
            TaxonomyCaseRecord(
                case=case_clean,
                response=failed_resp,
                trace=trace_clean,
                evidence=ev_clean,
                tool_warnings=[],
            ),
            TaxonomyCaseRecord(
                case=case_mis,
                response=failed_resp,
                trace=trace_mis,
                evidence=ev_mis,
                tool_warnings=["ocr_mismatch:vat"],  # Caught vat, missed total mismatch!
            ),
        ]
        acc = compute_receipt_field_accuracy(records, tmp_path)

        assert isinstance(acc["total"], ReceiptFieldAccuracy)
        assert acc["total"].total == 2 and acc["total"].matched == 2
        assert acc["total"].accuracy == pytest.approx(1.0)
        assert acc["tax_code"].accuracy == pytest.approx(1.0)
        assert acc["vat"].total == 2 and acc["vat"].matched == 1
        assert acc["vat"].accuracy == pytest.approx(0.5)
        assert acc["subtotal"].accuracy == pytest.approx(0.5)
        assert acc["discount"].accuracy == pytest.approx(0.5)
        assert acc["review_status"].total == 2 and acc["review_status"].matched == 2
        assert acc["mismatch:vat"].total == 1 and acc["mismatch:vat"].matched == 1
        assert acc["mismatch:total"].total == 1 and acc["mismatch:total"].matched == 0

        with pytest.raises(ValidationError):
            acc["total"].matched = 0  # type: ignore[misc]
        with pytest.raises(ValidationError):
            ReceiptFieldAccuracy(
                field_name="total",
                total=1,
                matched=1,
                accuracy=1.0,
                unexpected="bad",  # type: ignore[call-arg]
            )

    def test_real_v1_fixtures_r0001_r0009_r0010(self) -> None:
        case_r1 = _make_receipt_case(case_id="dev_tune_023", receipt_id="r0001")
        case_r9 = _make_receipt_case(
            case_id="dev_tune_024",
            receipt_id="r0009",
            expected_behavior="abstain",
        )
        case_r10 = _make_receipt_case(
            case_id="dev_tune_025",
            receipt_id="r0010",
            expected_behavior="clarify",
        )
        resp = FinalResponse(
            status="abstained",
            reason_code="placeholder",
            claims=[],
            trace_id="tr_real",
        )
        rec1 = TaxonomyCaseRecord(
            case=case_r1,
            response=resp,
            trace=[_step(1, agent="receipt", tool="receipt_get", status="ok")],
            evidence=[
                _ev(
                    "EV_REC_r0001_total",
                    "receipt",
                    "receipt_get",
                    "receipt:r0001",
                    value=Decimal("120000000"),
                    unit="VND",
                ),
                _ev(
                    "EV_REC_r0001_currency", "receipt", "receipt_get", "receipt:r0001", value="VND"
                ),
                _ev(
                    "EV_REC_r0001_date",
                    "receipt",
                    "receipt_get",
                    "receipt:r0001",
                    value="2026-01-12",
                    unit="date",
                ),
                _ev(
                    "EV_REC_r0001_payment_method",
                    "receipt",
                    "receipt_get",
                    "receipt:r0001",
                    value=None,
                ),
                _ev(
                    "EV_REC_r0001_seller_name",
                    "receipt",
                    "receipt_get",
                    "receipt:r0001",
                    value="Công ty TNHH Thiết bị Văn phòng Sao Việt",
                ),
            ],
        )
        rec9 = TaxonomyCaseRecord(
            case=case_r9,
            response=resp,
            trace=[_step(1, agent="receipt", tool="receipt_get", status="review")],
            evidence=[
                _ev(
                    "EV_REC_r0009_total",
                    "receipt",
                    "receipt_get",
                    "receipt:r0009",
                    value=Decimal("115000000"),
                    unit="VND",
                ),
                _ev(
                    "EV_REC_r0009_currency", "receipt", "receipt_get", "receipt:r0009", value="VND"
                ),
                _ev(
                    "EV_REC_r0009_date",
                    "receipt",
                    "receipt_get",
                    "receipt:r0009",
                    value="2026-02-08",
                    unit="date",
                ),
                _ev(
                    "EV_REC_r0009_payment_method",
                    "receipt",
                    "receipt_get",
                    "receipt:r0009",
                    value="e_wallet",
                ),
                _ev(
                    "EV_REC_r0009_seller_name",
                    "receipt",
                    "receipt_get",
                    "receipt:r0009",
                    value="Siêu thị Điện tử Đại Nam",
                ),
            ],
            tool_warnings=["total"],
        )
        rec10 = TaxonomyCaseRecord(
            case=case_r10,
            response=resp,
            trace=[_step(1, agent="receipt", tool="receipt_get", status="review")],
            evidence=[
                _ev(
                    "EV_REC_r0010_total",
                    "receipt",
                    "receipt_get",
                    "receipt:r0010",
                    value=None,
                    unit="VND",
                ),
                _ev(
                    "EV_REC_r0010_currency", "receipt", "receipt_get", "receipt:r0010", value="VND"
                ),
                _ev(
                    "EV_REC_r0010_date",
                    "receipt",
                    "receipt_get",
                    "receipt:r0010",
                    value="2026-02-18",
                    unit="date",
                ),
                _ev(
                    "EV_REC_r0010_payment_method",
                    "receipt",
                    "receipt_get",
                    "receipt:r0010",
                    value="e_wallet",
                ),
                _ev(
                    "EV_REC_r0010_seller_name",
                    "receipt",
                    "receipt_get",
                    "receipt:r0010",
                    value="Cửa hàng Văn phòng phẩm Gia Phú",
                ),
            ],
            tool_warnings=["total_missing"],
        )

        acc = compute_receipt_field_accuracy([rec1, rec9, rec10], RECEIPTS_DIR)
        assert acc["total"].total == 3 and acc["total"].matched == 3
        assert acc["payment_method"].total == 3 and acc["payment_method"].matched == 3
        assert acc["review_status"].total == 3 and acc["review_status"].matched == 3
        assert acc["mismatch:total"].accuracy == pytest.approx(1.0)
        assert acc["mismatch:total_missing"].accuracy == pytest.approx(1.0)
        # v1 EV_REC_* omits subtotal/tax_code, so those are measured as 0.0 until W1-B.
        assert acc["subtotal"].total == 3 and acc["subtotal"].matched == 0
        assert acc["tax_code"].total == 3 and acc["tax_code"].matched == 0

    def test_v2_receipt_mismatch_aliases_tax_code_and_issued_date(self, tmp_path: Path) -> None:
        fixture = {
            "receipt_id": "r0020",
            "synthetic": True,
            "scenario_note": "Alias mismatch test",
            "expected_field_mismatches": ["seller.tax_code", "issued_at.date"],
            "ocr_text": "MST: 9999999999\nNgày: 2026-01-01\nTổng cộng: 100.000đ\n",
            "receipt": {
                "schema_version": "1.0",
                "seller": {
                    "name": "Shop A",
                    "address": "HN",
                    "phone": "0240000000",
                    "tax_code": "0109000020",
                },
                "issued_at": {"date": "2026-02-01", "time": "08:00"},
                "items": [{"name": "Item", "quantity": 1, "unit_price": 100000, "amount": 100000}],
                "subtotal": 100000,
                "discount": 0,
                "vat": 0,
                "total": 100000,
                "currency": "VND",
                "payment_method": "cash",
            },
        }
        (tmp_path / "r0020.json").write_text(json.dumps(fixture), encoding="utf-8")
        case = _make_receipt_case(
            case_id="dev_tune_026", receipt_id="r0020", expected_behavior="abstain"
        )
        resp = FinalResponse(status="abstained", reason_code="review", claims=[], trace_id="tr_20")
        rec = TaxonomyCaseRecord(
            case=case,
            response=resp,
            trace=[_step(1, agent="receipt", tool="receipt_get", status="review")],
            evidence=[
                _ev(
                    "EV_REC_r0020_tax_code",
                    "receipt",
                    "receipt_get",
                    "receipt:r0020",
                    value="0109000020",
                ),
                _ev(
                    "EV_REC_r0020_date",
                    "receipt",
                    "receipt_get",
                    "receipt:r0020",
                    value="2026-02-01",
                    unit="date",
                ),
            ],
            tool_warnings=["ocr_mismatch:seller.tax_code", "field_mismatch:issued_date"],
        )
        acc = compute_receipt_field_accuracy([rec], tmp_path)
        assert acc["tax_code"].accuracy == pytest.approx(1.0)
        assert acc["date"].accuracy == pytest.approx(1.0)
        assert acc["mismatch:tax_code"].accuracy == pytest.approx(1.0)
        assert acc["mismatch:date"].accuracy == pytest.approx(1.0)
        assert acc["review_status"].accuracy == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Aggregation, Rendering & CLI
# ---------------------------------------------------------------------------


class TestAggregationRenderingAndCLI:
    def test_build_summary_and_render_markdown_and_json(self) -> None:
        case_pass, resp_pass, trace_pass, ev_pass = _passing_legal_run()

        case_fail = _make_receipt_case(
            case_id="dev_tune_025",
            receipt_id="r0001",
            difficulty_tags=["keyword_trap"],
        )
        ev_fail = _ev(
            "EV_REC_r0001_total",
            "receipt",
            "receipt_get",
            "receipt:r0001",
            value=Decimal("120000000"),
            unit="VND",
        )
        resp_fail = FinalResponse(
            status="answered",
            reason_code="verified_facts",
            claims=[
                Claim(
                    claim_id="c1",
                    kind="fact",
                    text="Hóa đơn r0001 đã được kiểm tra.",
                    evidence_ids=["EV_REC_r0001_total"],
                )
            ],
            trace_id="tr_002",
        )
        trace_fail = [
            _step(1, trace_id="tr_002", status="routed"),
            _step(2, trace_id="tr_002", status="decomposed"),
            _step(
                3,
                trace_id="tr_002",
                agent="receipt",
                tool="receipt_get",
                evidence_ids=["EV_REC_r0001_total"],
            ),
        ]

        summary = build_taxonomy_summary(
            [
                TaxonomyCaseRecord(
                    case=case_pass,
                    response=resp_pass,
                    trace=trace_pass,
                    evidence=ev_pass,
                ),
                TaxonomyCaseRecord(
                    case=case_fail,
                    response=resp_fail,
                    trace=trace_fail,
                    evidence=[ev_fail],
                ),
            ],
            receipts_dir=RECEIPTS_DIR,
            k=5,
        )

        assert isinstance(summary, TaxonomySummary)
        assert summary.total_cases == 2
        assert summary.passed_cases == 1
        assert summary.failed_cases == 1
        assert summary.task_success_rate == pytest.approx(0.5)
        assert set(summary.layer_counts.keys()) == set(ERROR_LAYER_ORDER)
        assert summary.layer_counts["none"] == 1
        assert summary.layer_counts["render"] == 1
        assert summary.by_family["legal_only"].task_success_count == 1
        assert summary.by_family["receipt_only"].layer_counts["render"] == 1
        assert "multi_condition_clause" in summary.by_difficulty_tag
        assert "keyword_trap" in summary.by_difficulty_tag
        assert summary.legal_recall_cases == 1
        assert summary.mean_legal_recall_at_k == pytest.approx(1.0)
        assert "total" in summary.receipt_field_accuracy
        assert summary.receipt_field_accuracy["total"].accuracy == pytest.approx(1.0)

        rendered_json = render_taxonomy_json(summary)
        parsed = json.loads(rendered_json)
        assert parsed["schema_version"] == "1.0"
        assert parsed["total_cases"] == 2
        assert parsed["layer_counts"]["render"] == 1

        rendered_md = render_taxonomy_markdown(summary)
        assert "# EvidenceRoute Error Taxonomy Report" in rendered_md
        assert "7-Layer Error Breakdown" in rendered_md
        assert "legal_only" in rendered_md
        assert "keyword_trap" in rendered_md
        assert "dev_tune_025" in rendered_md

    def test_cli_runs_on_dev_jsonl_and_writes_utf8_no_bom_lf(self, tmp_path: Path) -> None:
        case_pass, resp_pass, trace_pass, ev_pass = _passing_legal_run()
        dataset_path = tmp_path / "dev_tune.jsonl"
        results_path = tmp_path / "results.jsonl"
        out_json = tmp_path / "out" / "taxonomy.json"
        out_md = tmp_path / "out" / "taxonomy.md"

        dataset_path.write_text(case_pass.model_dump_json() + "\n", encoding="utf-8", newline="\n")
        result_line = json.dumps(
            {
                "case_id": case_pass.case_id,
                "response": resp_pass.model_dump(mode="json"),
                "trace": [s.model_dump(mode="json") for s in trace_pass],
                "evidence": [e.model_dump(mode="json") for e in ev_pass],
            },
            ensure_ascii=False,
        )
        results_path.write_text(result_line + "\n", encoding="utf-8", newline="\n")

        exit_code = main(
            [
                "--dataset",
                str(dataset_path),
                "--results",
                str(results_path),
                "--receipts-dir",
                str(RECEIPTS_DIR),
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
            ]
        )
        assert exit_code == 0
        assert out_json.is_file()
        assert out_md.is_file()

        raw_json_bytes = out_json.read_bytes()
        raw_md_bytes = out_md.read_bytes()
        assert not raw_json_bytes.startswith(b"\xef\xbb\xbf")
        assert not raw_md_bytes.startswith(b"\xef\xbb\xbf")
        assert b"\r\n" not in raw_json_bytes
        assert b"\r\n" not in raw_md_bytes

        parsed = json.loads(raw_json_bytes.decode("utf-8"))
        assert parsed["total_cases"] == 1
        assert parsed["passed_cases"] == 1

    def test_cli_refuses_sealed_dataset_path_without_opening(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        sealed_path = tmp_path / "private" / "test_v2.jsonl"
        results_path = tmp_path / "results.json"
        results_path.write_text("[]\n", encoding="utf-8")

        exit_code = main(
            [
                "--dataset",
                str(sealed_path),
                "--results",
                str(results_path),
            ]
        )
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "sealed" in captured.err.lower() or "refus" in captured.err.lower()

    def test_cli_refuses_sealed_split_inside_dev_named_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        sealed_case = _make_legal_case(case_id="test_v2_001", split="test_v2")
        disguised_path = tmp_path / "dev_tune.jsonl"
        results_path = tmp_path / "results.json"
        disguised_path.write_text(
            sealed_case.model_dump_json() + "\n", encoding="utf-8", newline="\n"
        )
        results_path.write_text("[]\n", encoding="utf-8", newline="\n")

        exit_code = main(
            [
                "--dataset",
                str(disguised_path),
                "--results",
                str(results_path),
            ]
        )
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "sealed" in captured.err.lower() or "refus" in captured.err.lower()

    def test_cli_supports_records_by_variant_json_and_variant_filter(self, tmp_path: Path) -> None:
        case_pass, resp_pass, trace_pass, ev_pass = _passing_legal_run()
        dataset_path = tmp_path / "dev_tune.jsonl"
        results_path = tmp_path / "bundle_results.json"

        dataset_path.write_text(case_pass.model_dump_json() + "\n", encoding="utf-8", newline="\n")
        payload = {
            "records_by_variant": {
                "M": [
                    {
                        "case_id": case_pass.case_id,
                        "response": resp_pass.model_dump(mode="json"),
                        "trace": [s.model_dump(mode="json") for s in trace_pass],
                        "evidence": [e.model_dump(mode="json") for e in ev_pass],
                    }
                ],
                "S": [
                    {
                        "case_id": case_pass.case_id,
                        "response": FinalResponse(
                            status="abstained",
                            reason_code="out_of_scope_or_no_agent",
                            claims=[],
                            trace_id="tr_s",
                        ).model_dump(mode="json"),
                        "trace": [
                            _step(1, trace_id="tr_s", status="abstained").model_dump(mode="json")
                        ],
                        "evidence": [],
                    }
                ],
            }
        }
        results_path.write_text(json.dumps(payload), encoding="utf-8")

        out_json = tmp_path / "s_tax.json"
        exit_code = main(
            [
                "--dataset",
                str(dataset_path),
                "--results",
                str(results_path),
                "--variant",
                "S",
                "--output-json",
                str(out_json),
            ]
        )
        assert exit_code == 0
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        assert parsed["failed_cases"] == 1
        assert parsed["layer_counts"]["route"] == 1
