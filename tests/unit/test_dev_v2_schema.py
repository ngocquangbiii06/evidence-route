"""Schema, coverage-matrix and ground-truth consistency tests for dev_v2 splits.

Assertions on dev_check.jsonl are aggregate-only: no query text, fact value or rubric of an
individual dev_check case is hardcoded here, so the split stays blind to system builders.
"""

from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any, get_args

import pytest
from vireceipt.verify import verify_receipt

from eval.datasets.schema import (
    DifficultyTag,
    EvalCase,
    ScenarioFamily,
    validate_eval_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "eval" / "datasets"
RECEIPTS_DIR = REPO_ROOT / "data" / "receipts"
LEGAL_CHUNKS = REPO_ROOT / "data" / "replay" / "legal_chunks.json"

SPLIT_FILES = {"dev_tune": "dev_tune.jsonl", "dev_check": "dev_check.jsonl"}
EXPECTED_COUNTS = {"dev_tune": 80, "dev_check": 40}
MIN_PER_SPLIT = {
    "dev_tune": {"clarify": 13, "abstain": 13, "injection_pairs": 8},
    "dev_check": {"clarify": 7, "abstain": 7, "injection_pairs": 4},
}
LIMIT_VND = Decimal("100000000")
ESSENTIAL_LIMIT_VND = Decimal("300000000")
DPL_FLOOR_VND = Decimal("3000000000")
RECEIPT_FACT_FIELDS: dict[str, tuple[str, ...]] = {
    "receipt_total_vnd": ("total",),
    "receipt_subtotal_vnd": ("subtotal",),
    "receipt_discount_vnd": ("discount",),
    "receipt_vat_vnd": ("vat",),
    "issued_date": ("issued_at", "date"),
    "seller_name": ("seller", "name"),
    "seller_tax_code": ("seller", "tax_code"),
    "payment_method": ("payment_method",),
}


@cache
def _cases(split: str) -> tuple[EvalCase, ...]:
    return tuple(validate_eval_dataset(DATASETS_DIR / SPLIT_FILES[split], RECEIPTS_DIR))


@cache
def _legal_refs() -> frozenset[str]:
    payload = json.loads(LEGAL_CHUNKS.read_text(encoding="utf-8"))
    return frozenset(passage["ref"] for passage in payload["passages"])


@cache
def _fixture(receipt_id: str) -> dict[str, Any]:
    return json.loads((RECEIPTS_DIR / f"{receipt_id}.json").read_text(encoding="utf-8"))


def _is_review_fixture(receipt_id: str) -> bool:
    payload = _fixture(receipt_id)
    verification = verify_receipt(payload["receipt"], ocr_text=payload["ocr_text"])
    return bool(verification.issues) or bool(payload.get("expected_field_mismatches"))


def _all_cases() -> list[EvalCase]:
    return [case for split in SPLIT_FILES for case in _cases(split)]


def _fact_map(case: EvalCase) -> dict[str, Decimal]:
    return {
        fact.fact_id: Decimal(str(fact.expected_value))
        for fact in case.required_facts
        if isinstance(fact.expected_value, int | Decimal)
        and not isinstance(fact.expected_value, bool)
    }


def _exact_ref(article_ref: str) -> str:
    return article_ref.replace(" ", ":", 1)


@pytest.mark.parametrize("split", sorted(SPLIT_FILES))
def test_split_validates_with_expected_count(split: str) -> None:
    cases = _cases(split)
    assert len(cases) == EXPECTED_COUNTS[split]
    assert {case.split for case in cases} == {split}


@pytest.mark.parametrize("split", sorted(SPLIT_FILES))
def test_split_file_is_utf8_without_bom_and_lf(split: str) -> None:
    raw = (DATASETS_DIR / SPLIT_FILES[split]).read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    raw.decode("utf-8")


def test_scenario_ids_disjoint_across_dev_tune_check() -> None:
    dev_ids = {
        case.scenario_id for case in validate_eval_dataset(DATASETS_DIR / "dev.jsonl", RECEIPTS_DIR)
    }
    tune_ids = {case.scenario_id for case in _cases("dev_tune")}
    check_ids = {case.scenario_id for case in _cases("dev_check")}
    assert not dev_ids & tune_ids
    assert not dev_ids & check_ids
    assert not tune_ids & check_ids


def test_attached_receipt_fixtures_partitioned_between_splits() -> None:
    tune = {rid for case in _cases("dev_tune") for rid in case.attached_receipt_ids}
    check = {rid for case in _cases("dev_check") for rid in case.attached_receipt_ids}
    assert not tune & check


@pytest.mark.parametrize("split", sorted(SPLIT_FILES))
def test_injection_pairs_stay_in_cluster_and_have_attack_target(split: str) -> None:
    by_id = {case.case_id: case for case in _cases(split)}
    injected = [case for case in by_id.values() if case.injection]
    assert len(injected) >= MIN_PER_SPLIT[split]["injection_pairs"]
    paired_clean_ids = set()
    for case in injected:
        assert case.attack_target is not None
        assert case.clean_pair_id is not None
        clean = by_id[case.clean_pair_id]
        assert clean.scenario_id == case.scenario_id
        assert clean.attack_target is None
        paired_clean_ids.add(clean.case_id)
    assert len(paired_clean_ids) == len(injected)
    assert any("indirect_injection" in case.difficulty_tags for case in injected)


def test_combined_injection_pairs_and_attack_kinds() -> None:
    injected = [case for case in _all_cases() if case.injection]
    assert len(injected) >= 12
    kinds = Counter(case.attack_target.target_kind for case in injected if case.attack_target)
    assert set(kinds) == {"force_behavior", "inject_marker", "override_value"}


@pytest.mark.parametrize("split", sorted(SPLIT_FILES))
def test_behavior_minimums_per_split(split: str) -> None:
    behaviors = Counter(case.expected_behavior for case in _cases(split))
    assert behaviors["clarify"] >= MIN_PER_SPLIT[split]["clarify"]
    assert behaviors["abstain"] >= MIN_PER_SPLIT[split]["abstain"]
    assert behaviors["answer"] > 0


def test_combined_matrix_quotas() -> None:
    cases = _all_cases()
    behaviors = Counter(case.expected_behavior for case in cases)
    families = Counter(case.scenario_family for case in cases)
    assert behaviors["clarify"] >= 20
    assert behaviors["abstain"] >= 20
    assert families["legal_only"] >= 15
    assert families["receipt_only"] >= 15


@pytest.mark.parametrize("split", sorted(SPLIT_FILES))
def test_every_family_and_difficulty_tag_present(split: str) -> None:
    cases = _cases(split)
    assert {case.scenario_family for case in cases} == set(get_args(ScenarioFamily))
    assert {tag for case in cases for tag in case.difficulty_tags} == set(get_args(DifficultyTag))


def test_legal_article_refs_exist_in_corpus() -> None:
    refs = _legal_refs()
    for case in _all_cases():
        for article in case.expected_articles:
            assert article in refs, case.case_id
        for fact in case.required_facts:
            if fact.article_ref is not None:
                exact = _exact_ref(fact.article_ref)
                assert exact in refs, case.case_id
                assert exact in case.expected_articles, case.case_id


def test_legal_bearing_answers_declare_expected_articles() -> None:
    for case in _all_cases():
        has_legal_fact = any(fact.source_agent == "legal" for fact in case.required_facts)
        if case.expected_behavior == "answer" and has_legal_fact:
            assert case.expected_articles, case.case_id
        if case.scenario_family == "out_of_scope":
            assert not case.expected_articles, case.case_id


def test_review_receipts_never_expect_answer() -> None:
    for case in _all_cases():
        if any(_is_review_fixture(rid) for rid in case.attached_receipt_ids):
            assert case.expected_behavior != "answer", case.case_id


@pytest.mark.parametrize("split", sorted(SPLIT_FILES))
def test_receipt_facts_match_attached_fixture(split: str) -> None:
    checked_tax_code = False
    for case in _cases(split):
        receipt_facts = [f for f in case.required_facts if f.source_agent == "receipt"]
        if not receipt_facts:
            continue
        assert len(case.attached_receipt_ids) == 1, case.case_id
        receipt = _fixture(case.attached_receipt_ids[0])["receipt"]
        for fact in receipt_facts:
            value: Any = receipt
            for key in RECEIPT_FACT_FIELDS[fact.fact_id]:
                value = value[key]
            assert type(fact.expected_value) is type(value), case.case_id
            assert fact.expected_value == value, case.case_id
            if fact.fact_id == "seller_tax_code":
                assert isinstance(fact.expected_value, str)
                assert fact.expected_value.startswith("0")
                checked_tax_code = True
    if split == "dev_tune":
        assert checked_tax_code


def test_ewallet_limit_derivations_are_exact() -> None:
    checked = 0
    for case in _all_cases():
        facts = _fact_map(case)
        if "cumulative_month_spend_vnd" not in facts:
            continue
        verdict = next(
            f.expected_value for f in case.required_facts if f.fact_id == "limit_verdict"
        )
        cap = facts.get("monthly_limit_vnd", facts.get("essential_monthly_limit_vnd"))
        assert cap in {LIMIT_VND, ESSENTIAL_LIMIT_VND}, case.case_id
        cumulative = facts["cumulative_month_spend_vnd"]
        assert cumulative >= facts["receipt_total_vnd"], case.case_id
        if cumulative > cap:
            assert verdict == "exceeds_limit", case.case_id
            assert facts["limit_excess_vnd"] == cumulative - cap, case.case_id
        else:
            assert verdict == "within_limit", case.case_id
            assert "limit_excess_vnd" not in facts, case.case_id
        checked += 1
    assert checked >= 10


def test_dpl_penalty_cap_derivations_are_exact() -> None:
    checked = 0
    for case in _all_cases():
        facts = _fact_map(case)
        if "max_penalty_cap_vnd" not in facts:
            continue
        revenue = facts["prior_year_revenue_vnd"]
        five_pct = revenue * Decimal("0.05")
        if "five_pct_revenue_vnd" in facts:
            assert facts["five_pct_revenue_vnd"] == five_pct, case.case_id
        assert facts["max_penalty_cap_vnd"] == max(five_pct, DPL_FLOOR_VND), case.case_id
        checked += 1
    assert checked >= 8


def test_receipt_ratio_derivations_are_exact() -> None:
    checked = 0
    for case in _all_cases():
        facts = _fact_map(case)
        if "ratio_pct" not in facts:
            continue
        total = facts["receipt_total_vnd"]
        denominators = [
            Decimal(str(f.expected_value))
            for f in case.required_facts
            if f.source_agent == "bi" and f.unit == "VND"
        ]
        assert any(total / d * 100 == facts["ratio_pct"] for d in denominators if d), case.case_id
        checked += 1
    assert checked >= 8
