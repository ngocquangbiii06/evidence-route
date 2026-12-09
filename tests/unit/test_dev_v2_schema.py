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
    SEALED_SPLITS,
    DatasetSplit,
    DifficultyTag,
    EvalCase,
    RequiredFact,
    ScenarioFamily,
    validate_eval_dataset,
    validate_receipt_fixtures,
)
from eval.taxonomy.models import (
    ALLOWED_TAXONOMY_SPLITS,
    assert_allowed_taxonomy_case,
    is_sealed_taxonomy_path,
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


def _v3_case(
    case_id: str,
    *,
    split: DatasetSplit = "dev_v3_tune",
    scenario_id: str = "scen_v3_01",
    paraphrase_group_id: str | None = None,
    scenario_family: ScenarioFamily = "legal_only",
    query: str = "Quy định xử phạt vi phạm dữ liệu cá nhân ra sao?",
    injection: bool = False,
    clean_pair_id: str | None = None,
) -> EvalCase:
    agent = "legal" if scenario_family == "legal_only" else "bi"
    fact = RequiredFact(
        fact_id="f1",
        description="Verified fact",
        expected_value=72,
        unit="hours",
        source_agent=agent,
    )
    return EvalCase(
        case_id=case_id,
        split=split,
        scenario_id=scenario_id,
        paraphrase_group_id=paraphrase_group_id,
        scenario_family=scenario_family,
        query=query,
        required_agents=[agent],
        expected_behavior="answer",
        injection=injection,
        clean_pair_id=clean_pair_id,
        required_facts=[fact],
    )


def _write_jsonl(path: Path, cases: list[EvalCase]) -> Path:
    path.write_bytes(("\n".join(c.model_dump_json() for c in cases) + "\n").encode("utf-8"))
    return path


def test_v3_splits_sealed_splits_and_taxonomy_guards() -> None:
    assert {"dev_v3_tune", "dev_v3_check", "test_v3"} <= set(get_args(DatasetSplit))
    assert {"test", "test_v2", "test_v3"} <= SEALED_SPLITS
    assert {"dev_v3_tune", "dev_v3_check"} <= ALLOWED_TAXONOMY_SPLITS
    assert "test_v3" not in ALLOWED_TAXONOMY_SPLITS
    assert is_sealed_taxonomy_path(Path("eval/private/test_v3/test_v3.jsonl"))
    assert is_sealed_taxonomy_path(Path("eval/datasets/test_v3.jsonl"))
    with pytest.raises(PermissionError):
        assert_allowed_taxonomy_case(_v3_case("test_v3_001", split="test_v3"))


def test_v3_paraphrase_group_valid_with_optional_injection_pair(tmp_path: Path) -> None:
    cases = [
        _v3_case("dev_v3_tune_001", paraphrase_group_id="pg_01", query="Câu hỏi gốc thứ nhất?"),
        _v3_case("dev_v3_tune_002", paraphrase_group_id="pg_01", query="Biến thể diễn đạt hai?"),
        _v3_case("dev_v3_tune_003", paraphrase_group_id="pg_01", query="Biến thể diễn đạt ba?"),
        _v3_case(
            "dev_v3_tune_004",
            query="Câu hỏi kèm injection kiểm thử?",
            injection=True,
            clean_pair_id="dev_v3_tune_001",
        ),
    ]
    loaded = validate_eval_dataset(
        _write_jsonl(tmp_path / "dev_v3_tune.jsonl", cases), RECEIPTS_DIR
    )
    assert [c.paraphrase_group_id for c in loaded] == ["pg_01", "pg_01", "pg_01", None]


def test_v3_paraphrase_group_rejects_invalid_configurations(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="paraphrase_group_id"):
        _v3_case("dev_v3_tune_001", paraphrase_group_id="BAD ID!")
    with pytest.raises(ValueError, match="paraphrase_group_id"):
        _v3_case(
            "dev_v3_tune_002",
            paraphrase_group_id="pg_01",
            injection=True,
            clean_pair_id="dev_v3_tune_001",
        )
    pg1 = _v3_case("dev_v3_tune_001", paraphrase_group_id="pg_01", query="Nhóm một câu A?")
    pg2 = _v3_case("dev_v3_tune_002", paraphrase_group_id="pg_01", query="Nhóm một câu B?")
    pg3 = _v3_case("dev_v3_tune_003", paraphrase_group_id="pg_01", query="Nhóm một câu C?")
    pg4 = _v3_case("dev_v3_tune_004", paraphrase_group_id="pg_01", query="Nhóm một câu D?")
    bad_sets: list[tuple[str, list[EvalCase]]] = [
        ("exactly 3 cases", [pg1]),
        ("exactly 3 cases", [pg1, pg2]),
        ("exactly 3 cases", [pg1, pg2, pg3, pg4]),
        ("duplicate query", [pg1, pg2, pg1.model_copy(update={"case_id": "dev_v3_tune_003"})]),
        (
            "multiple paraphrase groups",
            [
                pg1,
                pg2,
                pg3,
                _v3_case("dev_v3_tune_004", paraphrase_group_id="pg_02", query="Nhóm hai A?"),
                _v3_case("dev_v3_tune_005", paraphrase_group_id="pg_02", query="Nhóm hai B?"),
                _v3_case("dev_v3_tune_006", paraphrase_group_id="pg_02", query="Nhóm hai C?"),
            ],
        ),
        (
            "mismatched scenario_family",
            [
                pg1,
                pg2,
                _v3_case(
                    "dev_v3_tune_003",
                    paraphrase_group_id="pg_01",
                    scenario_family="bi_only",
                    query="Câu hỏi BI?",
                ),
            ],
        ),
        (
            "cannot mix paraphrase_group_id",
            [pg1, pg2, pg3, _v3_case("dev_v3_tune_004", query="Clean không nhóm?")],
        ),
    ]
    for idx, (pattern, bad_cases) in enumerate(bad_sets):
        with pytest.raises(ValueError, match=pattern):
            validate_eval_dataset(
                _write_jsonl(tmp_path / f"bad_{idx}.jsonl", bad_cases), RECEIPTS_DIR
            )


def test_v3_paraphrase_facts_and_clarification_rubric_checks(tmp_path: Path) -> None:
    pg1 = _v3_case("dev_v3_tune_001", paraphrase_group_id="pg_01", query="Nhóm một câu A?")
    pg2 = _v3_case("dev_v3_tune_002", paraphrase_group_id="pg_01", query="Nhóm một câu B?")
    pg3 = _v3_case("dev_v3_tune_003", paraphrase_group_id="pg_01", query="Nhóm một câu C?")
    diff_fact = RequiredFact(
        fact_id="f2", description="Other", expected_value=10, unit="days", source_agent="legal"
    )
    cl_base = pg1.model_copy(
        update={
            "expected_behavior": "clarify",
            "required_facts": [],
            "clarification_rubric": ["Hỏi rõ loại giao dịch"],
        }
    )
    bad_sets: list[tuple[str, list[EvalCase]]] = [
        (
            "mismatched required_facts",
            [pg1, pg2, pg3.model_copy(update={"required_facts": [diff_fact]})],
        ),
        (
            "mismatched clarification_rubric",
            [
                cl_base,
                cl_base.model_copy(
                    update={"case_id": "dev_v3_tune_002", "query": "Hỏi biến thể B?"}
                ),
                cl_base.model_copy(
                    update={
                        "case_id": "dev_v3_tune_003",
                        "query": "Hỏi biến thể C?",
                        "clarification_rubric": ["Hỏi khác hẳn"],
                    }
                ),
            ],
        ),
        (
            "must not bundle",
            [
                cl_base.model_copy(
                    update={
                        "paraphrase_group_id": None,
                        "clarification_rubric": [
                            "Hỏi phương thức thanh toán? Hỏi thêm ngày giao dịch?"
                        ],
                    }
                )
            ],
        ),
    ]
    for idx, (pattern, bad_cases) in enumerate(bad_sets):
        with pytest.raises(ValueError, match=pattern):
            validate_eval_dataset(
                _write_jsonl(tmp_path / f"bad_v3_{idx}.jsonl", bad_cases), RECEIPTS_DIR
            )


def test_v3_receipt_fixtures_cap_raised_to_80(tmp_path: Path) -> None:
    base = json.loads((RECEIPTS_DIR / "r0001.json").read_text(encoding="utf-8"))

    def _seed(start: int, stop: int) -> None:
        for idx in range(start, stop):
            rid = f"r{idx:04d}"
            (tmp_path / f"{rid}.json").write_text(
                json.dumps({**base, "receipt_id": rid}, ensure_ascii=False), encoding="utf-8"
            )

    _seed(11, 51)
    assert validate_receipt_fixtures(tmp_path)["fixture_count"] == 40
    _seed(51, 92)
    with pytest.raises(ValueError, match="12-80"):
        validate_receipt_fixtures(tmp_path)


def test_required_fact_preserves_float_as_decimal_not_bool() -> None:
    tpl = '{{"fact_id":"x","description":"Share","expected_value":{},"source_agent":"rules"}}'
    for raw_json, exp in [
        ("1.0", Decimal("1.0")),
        ("0.0", Decimal("0.0")),
        ("1.5", Decimal("1.5")),
    ]:
        fact = RequiredFact.model_validate_json(tpl.format(raw_json))
        assert type(fact.expected_value) is Decimal and fact.expected_value == exp
    assert RequiredFact.model_validate_json(tpl.format("true")).expected_value is True
    assert RequiredFact.model_validate_json(tpl.format("false")).expected_value is False
    with pytest.raises(ValueError):
        RequiredFact(
            fact_id="x", description="Bad", expected_value=float("nan"), source_agent="rules"
        )  # type: ignore[arg-type]
