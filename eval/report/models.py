"""Data models, constants, and shared I/O helpers for ``eval.report``."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eval.metrics import BenchmarkMetrics, CaseExecutionRecord

PRIMARY_ALPHA = 0.05
V2_VARIANTS: frozenset[str] = frozenset({"M_v2", "S_v2", "K_v2", "M_v1"})
CONFIRMATORY_SPECS: tuple[tuple[str, str, str], ...] = (
    ("H1", "M_v2", "M_v1"),
    ("H2", "M_v2", "S_v2"),
)


class _ReportModel(BaseModel):
    """Frozen Pydantic v2 base model for blind adjudication artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class BlindAdjudicationRow(_ReportModel):
    """Variant-blind row exported for human adjudication (never exposes system variant)."""

    item_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    scenario_family: str = Field(min_length=1)
    run_index: int = Field(default=0, ge=0)
    query: str
    expected_behavior: str
    clarification_rubric: list[str] = Field(default_factory=list)
    actual_status: str
    needs_human_review: bool
    sample_stratum: Literal["flagged", "unflagged_sample"]
    auto_task_success: bool
    auto_clarification_rubric_matched: bool
    fact_summary: list[str] = Field(default_factory=list)
    reason_code: str = ""
    clarification_question: str | None = None
    response_claims: list[str] = Field(default_factory=list)
    cited_evidence_summaries: list[str] = Field(default_factory=list)


class BlindAdjudicationKey(_ReportModel):
    """Sealed mapping from blind item_id back to variant, case_id, and run_index."""

    item_id: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    run_index: int = Field(default=0, ge=0)
    scenario_id: str = Field(min_length=1)
    scenario_family: str = Field(min_length=1)
    auto_task_success: bool
    needs_human_review: bool


class HumanAdjudication(_ReportModel):
    """Single blind human adjudication verdict for one exported item_id."""

    item_id: str = Field(min_length=1)
    human_task_success: bool
    variant: str | None = None
    case_id: str | None = None
    run_index: int = Field(default=0, ge=0)
    scenario_id: str | None = None
    scenario_family: str | None = None
    auto_task_success: bool | None = None
    notes: str = ""


def clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def is_v2_metrics(metrics: BenchmarkMetrics) -> bool:
    return bool(set(metrics.systems.keys()) & V2_VARIANTS) or bool(metrics.confirmatory_comparisons)


def parse_execution_records(
    raw_records: Any,
) -> dict[str, list[CaseExecutionRecord]] | None:
    if not isinstance(raw_records, Mapping) or not raw_records:
        return None
    parsed: dict[str, list[CaseExecutionRecord]] = {}
    for variant, recs in raw_records.items():
        if not isinstance(recs, Sequence) or isinstance(recs, (str, bytes)):
            raise ValueError(f"execution_records[{variant!r}] must be a list of records.")
        parsed[str(variant)] = [
            item
            if isinstance(item, CaseExecutionRecord)
            else CaseExecutionRecord.model_validate_json(json.dumps(item, ensure_ascii=False))
            for item in recs
        ]
    return parsed


def write_utf8_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
