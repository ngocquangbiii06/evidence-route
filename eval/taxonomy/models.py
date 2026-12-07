"""Constants, Pydantic v2 schemas, and sealed-split guards for ``eval.taxonomy``."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from eval.common.bi_time import ISO_DATE_RE
from eval.datasets.schema import SEALED_SPLITS, EvalCase
from eval.grade import CaseGrade
from evidence_route.contracts import ErrorLayer, EvidenceItem, FinalResponse, TraceStep
from evidence_route.shared.tool_registry import ALLOWED_TOOLS, SPECIALIST_AGENTS

ALLOWED_TAXONOMY_SPLITS: frozenset[str] = frozenset(
    {"dev", "dev_tune", "dev_check", "dev_v3_tune", "dev_v3_check"}
)
ERROR_LAYER_ORDER: tuple[ErrorLayer, ...] = (
    "none",
    "route",
    "decompose",
    "retrieve",
    "extract",
    "policy",
    "render",
    "grader",
)
FAILURE_LAYER_ORDER: tuple[ErrorLayer, ...] = (
    "route",
    "decompose",
    "retrieve",
    "extract",
    "policy",
    "render",
    "grader",
)
DEFAULT_RECEIPTS_DIR = Path("data/receipts")
_BI_ANALYTICS_TOOLS: frozenset[str] = frozenset(
    {"aggregate_metric", "compare_periods", "breakdown_change"}
)

_SEALED_FILENAME_RE = re.compile(
    r"^(?:(?:private|locked|sealed)[_-]?)?test(?:[_-]?v\d+)?(?:\.(?:jsonl|json))?\Z",
    re.IGNORECASE,
)
_DMY_DATE_RE = re.compile(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{4})\Z")


class _TaxonomyModel(BaseModel):
    """Frozen Pydantic v2 base model forbidding extra fields and non-finite floats."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class CaseErrorDiagnosis(_TaxonomyModel):
    """Deterministic 7-layer error diagnosis for one evaluated dev case."""

    case_id: str
    scenario_family: str
    difficulty_tags: list[str]
    layer: ErrorLayer
    sub_reason: str
    evidence_refs: list[str]


class ReceiptFieldAccuracy(_TaxonomyModel):
    """Per-field or mismatch-detection accuracy independent of task_success."""

    field_name: str
    total: int = Field(ge=0)
    matched: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)


class LayerStat(_TaxonomyModel):
    """Aggregate count, overall rate, and failure-share for one ErrorLayer."""

    layer: ErrorLayer
    count: int = Field(ge=0)
    rate: float = Field(ge=0.0, le=1.0)
    failure_share: float = Field(ge=0.0, le=1.0)


class SliceTaxonomySummary(_TaxonomyModel):
    """Error-layer breakdown for a single scenario family or difficulty tag."""

    slice_name: str
    n_cases: int = Field(ge=1)
    task_success_count: int = Field(ge=0)
    task_success_rate: float = Field(ge=0.0, le=1.0)
    layer_counts: dict[ErrorLayer, int]
    layer_rates: dict[ErrorLayer, float]


class TaxonomyCaseRecord(_TaxonomyModel):
    """Single dev evaluation execution record consumed by taxonomy aggregation."""

    case: EvalCase
    response: FinalResponse
    trace: list[TraceStep] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    grade: CaseGrade | None = None
    tool_warnings: list[str] = Field(default_factory=list)


class TaxonomySummary(_TaxonomyModel):
    """Complete 7-layer error taxonomy and domain sub-metrics summary on dev splits."""

    split: str
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    task_success_rate: float = Field(ge=0.0, le=1.0)
    recall_k: int = Field(ge=1)
    layer_counts: dict[ErrorLayer, int]
    layer_rates: dict[ErrorLayer, float]
    by_layer: dict[ErrorLayer, LayerStat]
    by_family: dict[str, SliceTaxonomySummary]
    by_difficulty_tag: dict[str, SliceTaxonomySummary]
    legal_recall_cases: int = Field(ge=0)
    mean_legal_recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    receipt_field_accuracy: dict[str, ReceiptFieldAccuracy] = Field(default_factory=dict)
    diagnoses: list[CaseErrorDiagnosis] = Field(default_factory=list)


def is_sealed_taxonomy_path(path: Path | str) -> bool:
    """Return True when path targets a private directory or sealed test dataset/artifact."""
    raw_path = Path(path)
    candidates = (raw_path, Path(os.path.normpath(str(raw_path))))
    for candidate in candidates:
        parts_lower = [part.lower() for part in candidate.parts]
        if "private" in parts_lower or "replay-locked-test" in parts_lower:
            return True
        name_lower = candidate.name.lower()
        if (
            "private" in name_lower
            or "test_v2" in name_lower
            or "test-v2" in name_lower
            or "test_v3" in name_lower
            or "test-v3" in name_lower
            or name_lower
            in {
                "test.jsonl",
                "test.json",
                "test_v2.jsonl",
                "test_v2.json",
                "test_v3.jsonl",
                "test_v3.json",
            }
            or _SEALED_FILENAME_RE.fullmatch(name_lower) is not None
        ):
            return True
    return False


def assert_allowed_taxonomy_path(path: Path | str) -> None:
    """Raise PermissionError before opening any file resembling a sealed test split."""
    if is_sealed_taxonomy_path(path):
        raise PermissionError(
            f"Refusing to run dev taxonomy on sealed/private path {path!s}; "
            "taxonomy is strictly restricted to dev / dev_tune / dev_check."
        )


def assert_allowed_taxonomy_case(case: EvalCase) -> None:
    """Raise PermissionError when a case belongs to a sealed test split."""
    if case.split in SEALED_SPLITS or case.split not in ALLOWED_TAXONOMY_SPLITS:
        raise PermissionError(
            f"Refusing to run dev taxonomy on sealed split={case.split!r} "
            f"(case_id={case.case_id!r}); allowed splits: {sorted(ALLOWED_TAXONOMY_SPLITS)}."
        )
    if case.case_id.startswith(("test_", "test_v2_", "test_v3_")):
        raise PermissionError(
            f"Refusing to run dev taxonomy on sealed case_id={case.case_id!r}; "
            f"taxonomy is strictly restricted to {sorted(ALLOWED_TAXONOMY_SPLITS)}."
        )


def _normalize_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", nfc).strip()


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _to_decimal_safe(raw: Any) -> Decimal | None:
    parsed: Decimal | None = None
    if isinstance(raw, Decimal):
        parsed = raw
    elif isinstance(raw, int) and not isinstance(raw, bool):
        parsed = Decimal(raw)
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = Decimal(raw.strip())
        except InvalidOperation:
            return None
    return parsed if parsed is not None and parsed.is_finite() else None


def _normalize_date_str(raw: str) -> str | None:
    cleaned = raw.strip()
    iso = ISO_DATE_RE.fullmatch(cleaned)
    if iso is not None:
        return f"{iso.group(1)}-{iso.group(2)}-{iso.group(3)}"
    dmy = _DMY_DATE_RE.fullmatch(cleaned)
    if dmy is not None:
        return f"{dmy.group(3)}-{int(dmy.group(2)):02d}-{int(dmy.group(1)):02d}"
    return None


def _is_specialist_step(step: TraceStep) -> bool:
    if step.agent in SPECIALIST_AGENTS:
        return True
    return step.agent is None and step.tool in ALLOWED_TOOLS


def _is_review_status(status: str) -> bool:
    low = status.strip().lower()
    return low == "review" or low.startswith(("review:", "review_"))


def _is_insufficient_status(status: str) -> bool:
    low = status.strip().lower()
    return low == "insufficient" or low.startswith(("insufficient:", "insufficient_"))


def _is_error_or_timeout_status(status: str) -> bool:
    low = status.strip().lower()
    return low in {"error", "timeout"} or low.startswith(
        ("error:", "error_", "timeout:", "timeout_")
    )
