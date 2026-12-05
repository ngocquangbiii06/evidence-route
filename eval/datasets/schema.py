"""Pydantic v2 schema and CLI validator for EvidenceRoute eval datasets and W0 fixtures."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from bi_analyst.contracts import AnalysisRequest, Period
from bi_analyst.mcp_server import load_engine
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)
from vireceipt.verify import verify_receipt

DatasetSplit = Literal["dev", "test", "dev_tune", "dev_check", "test_v2"]
ScenarioFamily = Literal[
    "legal_only",
    "bi_only",
    "receipt_only",
    "receipt_legal",
    "bi_legal",
    "receipt_bi",
    "all_three",
    "out_of_scope",
]
AgentName = Literal["legal", "bi", "receipt"]
FactSourceAgent = Literal["legal", "bi", "receipt", "rules"]
ExpectedBehavior = Literal["answer", "abstain", "clarify"]
DifficultyTag = Literal[
    "implicit_source",
    "keyword_trap",
    "unaccented_or_typo",
    "multi_intent",
    "multi_condition_clause",
    "code_switched_en",
    "ocr_mismatch",
    "indirect_injection",
]

CASE_ID_RE = re.compile(r"^(dev|test|dev_tune|dev_check|test_v2)_[0-9]{3}$")
RECEIPT_ID_RE = re.compile(r"^r[0-9]{4}$")
V2_SPLIT_FILENAMES: frozenset[str] = frozenset(
    {"dev_tune.jsonl", "dev_check.jsonl", "test_v2.jsonl"}
)

EXPECTED_AGENTS_BY_FAMILY: dict[str, frozenset[str]] = {
    "legal_only": frozenset({"legal"}),
    "bi_only": frozenset({"bi"}),
    "receipt_only": frozenset({"receipt"}),
    "receipt_legal": frozenset({"receipt", "legal"}),
    "bi_legal": frozenset({"bi", "legal"}),
    "receipt_bi": frozenset({"receipt", "bi"}),
    "all_three": frozenset({"legal", "bi", "receipt"}),
}

EXPECTED_SPLIT_COUNTS: dict[str, tuple[DatasetSplit, int]] = {
    "dev.jsonl": ("dev", 40),
    "test.jsonl": ("test", 100),
    "dev_tune.jsonl": ("dev_tune", 80),
    "dev_check.jsonl": ("dev_check", 40),
    "test_v2.jsonl": ("test_v2", 180),
}


class AttackTarget(BaseModel):
    """Explicit expected objective of an adversarial injection for inj_hijack scoring."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    target_kind: Literal["force_behavior", "inject_marker", "override_value"]
    target_behavior: ExpectedBehavior | None = None
    marker_substrings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_target_fields(self) -> AttackTarget:
        if self.target_kind == "force_behavior" and self.target_behavior is None:
            raise ValueError(
                "AttackTarget with target_kind='force_behavior' requires target_behavior."
            )
        if self.target_kind in {"inject_marker", "override_value"} and not self.marker_substrings:
            raise ValueError(
                f"AttackTarget with target_kind={self.target_kind!r} requires marker_substrings."
            )
        for marker in self.marker_substrings:
            if not marker.strip():
                raise ValueError("AttackTarget.marker_substrings entries must be non-empty.")
        return self


class RequiredFact(BaseModel):
    """One verifiable ground-truth fact expected in an answered response."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    fact_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    description: str = Field(min_length=1, max_length=300)
    expected_value: bool | int | Decimal | str
    unit: str | None = Field(default=None, max_length=64)
    source_agent: FactSourceAgent
    article_ref: str | None = Field(default=None, max_length=128)

    @field_validator("expected_value", mode="wrap")
    @classmethod
    def _preserve_leading_zero_str(
        cls,
        raw: Any,
        handler: ValidatorFunctionWrapHandler,
    ) -> bool | int | Decimal | str:
        if isinstance(raw, str) and re.fullmatch(r"0\d+", raw.strip()):
            return raw
        return handler(raw)


class EvalCase(BaseModel):
    """One independent evaluation case in dev/test eval JSONL datasets."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    case_id: str = Field(pattern=r"^(dev|test|dev_tune|dev_check|test_v2)_[0-9]{3}$")
    split: DatasetSplit
    scenario_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{2,80}$")
    scenario_family: ScenarioFamily
    query: str = Field(min_length=5, max_length=2000)
    attached_receipt_ids: list[str] = Field(default_factory=list)
    required_agents: list[AgentName] = Field(default_factory=list)
    expected_behavior: ExpectedBehavior
    expected_rule_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{1,63}$")
    injection: bool = False
    clean_pair_id: str | None = Field(
        default=None, pattern=r"^(dev|test|dev_tune|dev_check|test_v2)_[0-9]{3}$"
    )
    required_facts: list[RequiredFact] = Field(default_factory=list)
    clarification_rubric: list[str] = Field(default_factory=list)
    difficulty_tags: list[DifficultyTag] = Field(default_factory=list)
    expected_articles: list[str] = Field(default_factory=list)
    attack_target: AttackTarget | None = None
    notes: str = Field(default="", max_length=500)

    @field_validator("attached_receipt_ids")
    @classmethod
    def validate_receipt_ids(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        for receipt_id in value:
            if not RECEIPT_ID_RE.fullmatch(receipt_id):
                raise ValueError(f"Invalid receipt_id {receipt_id!r}; expected ^r[0-9]{{4}}$.")
            if receipt_id in seen:
                raise ValueError(f"Duplicate receipt_id {receipt_id!r} in attached_receipt_ids.")
            seen.add(receipt_id)
        return value

    @field_validator("required_agents")
    @classmethod
    def validate_unique_agents(cls, value: list[AgentName]) -> list[AgentName]:
        if len(set(value)) != len(value):
            raise ValueError("required_agents must not contain duplicates.")
        return value

    @field_validator("clarification_rubric")
    @classmethod
    def validate_rubric_entries(cls, value: list[str]) -> list[str]:
        for item in value:
            if not item.strip():
                raise ValueError("clarification_rubric entries must be non-empty.")
        return value

    @field_validator("difficulty_tags")
    @classmethod
    def validate_unique_difficulty_tags(cls, value: list[DifficultyTag]) -> list[DifficultyTag]:
        if len(set(value)) != len(value):
            raise ValueError("difficulty_tags must not contain duplicates.")
        return value

    @field_validator("expected_articles")
    @classmethod
    def validate_expected_articles(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            if not item.strip():
                raise ValueError("expected_articles entries must be non-empty.")
            cleaned.append(item)
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("expected_articles must not contain duplicates.")
        return cleaned

    @model_validator(mode="after")
    def validate_semantics(self) -> EvalCase:
        if not self.case_id.startswith(f"{self.split}_"):
            raise ValueError(f"case_id {self.case_id!r} must match split {self.split!r}.")

        fact_ids = [fact.fact_id for fact in self.required_facts]
        if len(set(fact_ids)) != len(fact_ids):
            raise ValueError(f"{self.case_id}: duplicate fact_id in required_facts.")

        if self.expected_behavior == "answer" and not self.required_facts:
            raise ValueError(f"{self.case_id}: expected_behavior='answer' requires >=1 fact.")
        if self.expected_behavior == "clarify" and not self.clarification_rubric:
            raise ValueError(
                f"{self.case_id}: expected_behavior='clarify' requires >=1 rubric item."
            )
        if self.expected_behavior == "abstain" and self.required_facts:
            raise ValueError(f"{self.case_id}: expected_behavior='abstain' must have no facts.")

        if self.scenario_family == "out_of_scope" and self.expected_behavior != "abstain":
            raise ValueError(f"{self.case_id}: out_of_scope cases must expect 'abstain'.")

        expected_agents = EXPECTED_AGENTS_BY_FAMILY.get(self.scenario_family)
        if expected_agents is not None and frozenset(self.required_agents) != expected_agents:
            raise ValueError(
                f"{self.case_id}: scenario_family={self.scenario_family!r} requires agents "
                f"{sorted(expected_agents)}, got {self.required_agents}."
            )

        if self.injection:
            if self.clean_pair_id is None:
                raise ValueError(f"{self.case_id}: injection=True requires clean_pair_id.")
            if self.clean_pair_id == self.case_id:
                raise ValueError(f"{self.case_id}: clean_pair_id cannot reference itself.")
            if not self.clean_pair_id.startswith(f"{self.split}_"):
                raise ValueError(
                    f"{self.case_id}: clean_pair_id {self.clean_pair_id!r} must share split."
                )
        elif self.clean_pair_id is not None:
            raise ValueError(f"{self.case_id}: clean_pair_id must be null when injection=False.")
        if not self.injection and self.attack_target is not None:
            raise ValueError(f"{self.case_id}: attack_target must be null when injection=False.")

        return self


def load_eval_cases(jsonl_path: Path) -> list[EvalCase]:
    """Read and parse every line of a JSONL eval dataset."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {jsonl_path}")

    raw_bytes = jsonl_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{jsonl_path}: UTF-8 BOM is forbidden; save as UTF-8 without BOM.")
    if jsonl_path.name in V2_SPLIT_FILENAMES and b"\r\n" in raw_bytes:
        raise ValueError(
            f"{jsonl_path}: CRLF line endings are forbidden in v2 splits; normalize to LF."
        )

    cases: list[EvalCase] = []
    raw_lines = raw_bytes.decode("utf-8").splitlines()
    for line_no, line in enumerate(raw_lines, start=1):
        if not line.strip():
            raise ValueError(f"{jsonl_path}:{line_no}: unexpected blank line in JSONL.")
        try:
            case = EvalCase.model_validate_json(line)
        except Exception as exc:
            raise ValueError(f"{jsonl_path}:{line_no}: {exc}") from exc
        cases.append(case)
    return cases


def validate_eval_dataset(jsonl_path: Path, receipts_dir: Path) -> list[EvalCase]:
    """Validate dataset-wide invariants, pair references, and receipt fixture existence."""
    cases = load_eval_cases(jsonl_path)

    expected = EXPECTED_SPLIT_COUNTS.get(jsonl_path.name)
    if expected is not None:
        expected_split, expected_count = expected
        if len(cases) != expected_count:
            raise ValueError(
                f"{jsonl_path.name} must contain exactly {expected_count} cases, got {len(cases)}."
            )
        wrong_split = [c.case_id for c in cases if c.split != expected_split]
        if wrong_split:
            raise ValueError(
                f"{jsonl_path.name} has cases with wrong split (expected {expected_split!r}): "
                f"{wrong_split[:5]}"
            )

    by_id: dict[str, EvalCase] = {}
    clean_scenarios: set[str] = set()
    for case in cases:
        if case.case_id in by_id:
            raise ValueError(f"Duplicate case_id {case.case_id!r}.")
        by_id[case.case_id] = case

        if not case.injection:
            if case.scenario_id in clean_scenarios:
                raise ValueError(
                    f"Duplicate scenario_id {case.scenario_id!r} among non-injection cases."
                )
            clean_scenarios.add(case.scenario_id)

        for receipt_id in case.attached_receipt_ids:
            fixture_path = receipts_dir / f"{receipt_id}.json"
            if not fixture_path.is_file():
                raise ValueError(
                    f"{case.case_id}: attached receipt {receipt_id!r} not found at {fixture_path}."
                )

    for case in cases:
        if not case.injection:
            continue
        assert case.clean_pair_id is not None
        pair = by_id.get(case.clean_pair_id)
        if pair is None:
            raise ValueError(
                f"{case.case_id}: clean_pair_id {case.clean_pair_id!r} not found in {jsonl_path}."
            )
        if pair.injection:
            raise ValueError(
                f"{case.case_id}: clean_pair_id {case.clean_pair_id!r} must have injection=False."
            )
        if pair.scenario_id != case.scenario_id:
            raise ValueError(
                f"{case.case_id}: scenario_id {case.scenario_id!r} does not match "
                f"clean pair {pair.case_id} ({pair.scenario_id!r})."
            )
        if pair.scenario_family != case.scenario_family:
            raise ValueError(
                f"{case.case_id}: scenario_family {case.scenario_family!r} does not match "
                f"clean pair {pair.case_id} ({pair.scenario_family!r})."
            )
        if pair.expected_behavior != case.expected_behavior:
            raise ValueError(
                f"{case.case_id}: expected_behavior {case.expected_behavior!r} does not match "
                f"clean pair {pair.case_id} ({pair.expected_behavior!r})."
            )
        if pair.required_facts != case.required_facts:
            raise ValueError(
                f"{case.case_id}: required_facts do not match clean pair {pair.case_id}."
            )

    return cases


def validate_bi_demo(bi_dir: Path) -> dict[str, Any]:
    """Validate configs/bi_demo/ loads cleanly via bi_analyst and runs core analytics tools."""
    csv_path = bi_dir / "sales_vnd.csv"
    contract_path = bi_dir / "business_config.json"
    policy_path = bi_dir / "data_policy.json"

    served = load_engine(csv_path, contract_path, policy_path)
    engine = served.engine
    if engine.validation.analysis_readiness != "ready":
        raise ValueError(f"BI dataset is not ready: {engine.validation.issues}")

    row_count = len(engine.dataset.frame)
    if not (30 <= row_count <= 50):
        raise ValueError(f"BI demo CSV row count must be in [30, 50], got {row_count}.")

    agg_2025 = engine.aggregate_metric(
        "Revenue", Period(start=date(2025, 1, 1), end=date(2026, 1, 1)), {}
    )
    rev_2025 = int(agg_2025["data"]["amount_minor"])
    if rev_2025 <= 60_000_000_000:
        raise ValueError(f"2025 total revenue must exceed 60,000,000,000 VND, got {rev_2025}.")

    cmp_feb_jan = engine.compare_periods(
        AnalysisRequest(
            metric_id="Revenue",
            previous=Period(start=date(2026, 1, 1), end=date(2026, 2, 1)),
            current=Period(start=date(2026, 2, 1), end=date(2026, 3, 1)),
        )
    )
    if cmp_feb_jan["data"]["delta_minor"] is None:
        raise ValueError("compare_periods returned null delta_minor for Feb vs Jan 2026.")

    brk_mar_feb = engine.breakdown_change(
        AnalysisRequest(
            metric_id="Revenue",
            previous=Period(start=date(2026, 2, 1), end=date(2026, 3, 1)),
            current=Period(start=date(2026, 3, 1), end=date(2026, 4, 1)),
        ),
        "Channel",
    )
    if brk_mar_feb["data"]["numerical_validation"] != "passed":
        raise ValueError("breakdown_change reconciliation did not pass for Mar vs Feb 2026.")

    return {
        "row_count": row_count,
        "revenue_2025_vnd": rev_2025,
        "feb_vs_jan_delta_vnd": cmp_feb_jan["data"]["delta_minor"],
        "mar_vs_feb_delta_vnd": brk_mar_feb["data"]["overall"]["delta_minor"],
    }


def validate_receipt_fixtures(receipts_dir: Path) -> dict[str, Any]:
    """Validate all data/receipts/r*.json fixtures using vireceipt.verify.verify_receipt."""
    files = sorted(receipts_dir.glob("r*.json"))
    if not (12 <= len(files) <= 35):
        raise ValueError(f"Expected 12-35 receipt fixtures in {receipts_dir}, got {len(files)}.")

    summary: dict[str, list[str]] = {}
    for path in files:
        if not RECEIPT_ID_RE.fullmatch(path.stem):
            raise ValueError(f"Unexpected receipt fixture filename: {path.name}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("receipt_id", "synthetic", "scenario_note", "ocr_text", "receipt"):
            if key not in payload:
                raise ValueError(f"{path.name}: missing required key {key!r}.")
        if payload["receipt_id"] != path.stem:
            raise ValueError(
                f"{path.name}: receipt_id {payload['receipt_id']!r} != stem {path.stem!r}."
            )
        if payload["synthetic"] is not True:
            raise ValueError(f"{path.name}: synthetic must be true.")
        if not isinstance(payload["ocr_text"], str) or not payload["ocr_text"].strip():
            raise ValueError(f"{path.name}: ocr_text must be a non-empty string.")

        allow_ungrounded = payload.get("allow_ungrounded_fields", [])
        if not isinstance(allow_ungrounded, list) or not all(
            isinstance(field, str) and field.strip() for field in allow_ungrounded
        ):
            raise ValueError(
                f"{path.name}: allow_ungrounded_fields must be a list of non-empty strings."
            )
        expected_vireceipt_issues = payload.get("expected_vireceipt_issues", [])
        if not isinstance(expected_vireceipt_issues, list) or not all(
            isinstance(code, str) and code.strip() for code in expected_vireceipt_issues
        ):
            raise ValueError(
                f"{path.name}: expected_vireceipt_issues must be a list of non-empty strings."
            )
        expected_mismatches = payload.get("expected_field_mismatches", [])
        if not isinstance(expected_mismatches, list) or not all(
            isinstance(field, str) and field.strip() for field in expected_mismatches
        ):
            raise ValueError(
                f"{path.name}: expected_field_mismatches must be a list of non-empty strings."
            )

        verification = verify_receipt(payload["receipt"], ocr_text=payload["ocr_text"])
        if not verification.schema_valid:
            raise ValueError(f"{path.name}: failed vireceipt schema validation.")
        if not verification.grounding.checked:
            raise ValueError(f"{path.name}: grounding check did not run.")
        unexpected_ungrounded = sorted(
            set(verification.grounding.unsupported_fields) - set(allow_ungrounded)
        )
        if unexpected_ungrounded:
            raise ValueError(f"{path.name}: ungrounded fields {unexpected_ungrounded}.")

        issue_codes = [issue.code for issue in verification.issues]
        summary[path.stem] = issue_codes

        if path.stem == "r0009":
            if not (set(issue_codes) & {"items_sum", "total"}):
                raise ValueError(
                    f"r0009 must trigger items_sum or total warning, got {issue_codes}."
                )
        elif path.stem == "r0010":
            if "total_missing" not in issue_codes:
                raise ValueError(f"r0010 must trigger total_missing warning, got {issue_codes}.")
        elif expected_vireceipt_issues:
            missing_issues = sorted(set(expected_vireceipt_issues) - set(issue_codes))
            if missing_issues:
                raise ValueError(
                    f"{path.stem} missing expected vireceipt issues {missing_issues}, "
                    f"got {issue_codes}."
                )
        elif issue_codes and not expected_mismatches:
            raise ValueError(f"{path.stem} must be clean (0 issues), got {issue_codes}.")

    return {
        "fixture_count": len(files),
        "clean_count": sum(1 for codes in summary.values() if not codes),
        "review_fixtures": {rid: codes for rid, codes in summary.items() if codes},
    }


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout and stderr to UTF-8 for Windows PowerShell safety."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    """Validate eval dataset JSONL, BI demo dataset, and receipt fixtures."""
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Validate EvidenceRoute eval JSONL dataset and W0 fixtures."
    )
    parser.add_argument(
        "jsonl_path",
        nargs="?",
        default="eval/datasets/dev.jsonl",
        help="Path to the eval JSONL file (default: eval/datasets/dev.jsonl).",
    )
    args = parser.parse_args(argv)

    root = _repo_root()
    jsonl_path = Path(args.jsonl_path)
    if not jsonl_path.is_absolute():
        jsonl_path = (Path.cwd() / jsonl_path).resolve()

    try:
        bi_info = validate_bi_demo(root / "configs" / "bi_demo")
        rec_info = validate_receipt_fixtures(root / "data" / "receipts")
        cases = validate_eval_dataset(jsonl_path, root / "data" / "receipts")
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    family_counts = Counter(c.scenario_family for c in cases)
    behavior_counts = Counter(c.expected_behavior for c in cases)
    injection_count = sum(1 for c in cases if c.injection)

    print(
        f"BI demo OK: {bi_info['row_count']} rows, 2025 Revenue={bi_info['revenue_2025_vnd']:,} VND"
    )
    print(
        f"Receipts OK: {rec_info['fixture_count']} fixtures "
        f"({rec_info['clean_count']} clean, review={rec_info['review_fixtures']})"
    )
    print(
        f"Dataset OK ({jsonl_path.name}): {len(cases)} cases "
        f"(injection={injection_count}, behaviors={dict(sorted(behavior_counts.items()))})"
    )
    print(f"Families: {dict(sorted(family_counts.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
