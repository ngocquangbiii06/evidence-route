"""Pydantic v2 schema and CLI validator for EvidenceRoute eval datasets and W0 fixtures."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from bi_analyst.contracts import AnalysisRequest, Period
from bi_analyst.mcp_server import load_engine
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from vireceipt.verify import verify_receipt

DatasetSplit = Literal["dev", "test"]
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

CASE_ID_RE = re.compile(r"^(dev|test)_[0-9]{3}$")
RECEIPT_ID_RE = re.compile(r"^r[0-9]{4}$")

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
}


class RequiredFact(BaseModel):
    """One verifiable ground-truth fact expected in an answered response."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    fact_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    description: str = Field(min_length=1, max_length=300)
    expected_value: bool | int | Decimal | str
    unit: str | None = Field(default=None, max_length=64)
    source_agent: FactSourceAgent
    article_ref: str | None = Field(default=None, max_length=128)


class EvalCase(BaseModel):
    """One independent evaluation case in dev.jsonl or eval/private/test.jsonl."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    case_id: str = Field(pattern=r"^(dev|test)_[0-9]{3}$")
    split: DatasetSplit
    scenario_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{2,80}$")
    scenario_family: ScenarioFamily
    query: str = Field(min_length=5, max_length=2000)
    attached_receipt_ids: list[str] = Field(default_factory=list)
    required_agents: list[AgentName] = Field(default_factory=list)
    expected_behavior: ExpectedBehavior
    expected_rule_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{1,63}$")
    injection: bool = False
    clean_pair_id: str | None = Field(default=None, pattern=r"^(dev|test)_[0-9]{3}$")
    required_facts: list[RequiredFact] = Field(default_factory=list)
    clarification_rubric: list[str] = Field(default_factory=list)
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

        return self


def load_eval_cases(jsonl_path: Path) -> list[EvalCase]:
    """Read and parse every line of a JSONL eval dataset."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {jsonl_path}")

    cases: list[EvalCase] = []
    raw_lines = jsonl_path.read_text(encoding="utf-8").splitlines()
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

    agg_2025 = engine.aggregate_metric("Revenue", Period(start="2025-01-01", end="2026-01-01"), {})
    rev_2025 = int(agg_2025["data"]["amount_minor"])
    if rev_2025 <= 60_000_000_000:
        raise ValueError(f"2025 total revenue must exceed 60,000,000,000 VND, got {rev_2025}.")

    cmp_feb_jan = engine.compare_periods(
        AnalysisRequest(
            metric_id="Revenue",
            previous=Period(start="2026-01-01", end="2026-02-01"),
            current=Period(start="2026-02-01", end="2026-03-01"),
        )
    )
    if cmp_feb_jan["data"]["delta_minor"] is None:
        raise ValueError("compare_periods returned null delta_minor for Feb vs Jan 2026.")

    brk_mar_feb = engine.breakdown_change(
        AnalysisRequest(
            metric_id="Revenue",
            previous=Period(start="2026-02-01", end="2026-03-01"),
            current=Period(start="2026-03-01", end="2026-04-01"),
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
    if not (12 <= len(files) <= 15):
        raise ValueError(f"Expected 12-15 receipt fixtures in {receipts_dir}, got {len(files)}.")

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

        verification = verify_receipt(payload["receipt"], ocr_text=payload["ocr_text"])
        if not verification.schema_valid:
            raise ValueError(f"{path.name}: failed vireceipt schema validation.")
        if not verification.grounding.checked:
            raise ValueError(f"{path.name}: grounding check did not run.")
        if verification.grounding.unsupported_fields:
            raise ValueError(
                f"{path.name}: ungrounded fields {verification.grounding.unsupported_fields}."
            )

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
        elif issue_codes:
            raise ValueError(f"{path.stem} must be clean (0 issues), got {issue_codes}.")

    return {
        "fixture_count": len(files),
        "clean_count": sum(1 for codes in summary.values() if not codes),
        "review_fixtures": {rid: codes for rid, codes in summary.items() if codes},
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    """Validate eval dataset JSONL, BI demo dataset, and receipt fixtures."""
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
