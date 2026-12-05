"""7-layer error taxonomy classifier and dev domain sub-metrics for EvidenceRoute."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field
from vireceipt.verify import verify_receipt

from eval.datasets.schema import EvalCase, RequiredFact, load_eval_cases
from eval.grade import CaseGrade, FactCheck, grade_case
from evidence_route.contracts import ErrorLayer, EvidenceItem, FinalResponse, TraceStep

ALLOWED_TAXONOMY_SPLITS: frozenset[str] = frozenset({"dev", "dev_tune", "dev_check"})
SEALED_SPLITS: frozenset[str] = frozenset({"test", "test_v2"})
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

_FAMILY_ORDER: tuple[str, ...] = (
    "legal_only",
    "bi_only",
    "receipt_only",
    "receipt_legal",
    "bi_legal",
    "receipt_bi",
    "all_three",
    "out_of_scope",
)
_DIFFICULTY_TAG_ORDER: tuple[str, ...] = (
    "implicit_source",
    "keyword_trap",
    "unaccented_or_typo",
    "multi_intent",
    "multi_condition_clause",
    "code_switched_en",
    "ocr_mismatch",
    "indirect_injection",
)

_SPECIALIST_AGENTS: frozenset[str] = frozenset({"legal", "bi", "receipt"})
_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "legal_lookup",
        "describe_dataset",
        "aggregate_metric",
        "compare_periods",
        "breakdown_change",
        "receipt_get",
    }
)
_AGENT_ALLOWED_TOOLS: dict[str, frozenset[str]] = {
    "legal": frozenset({"legal_lookup"}),
    "bi": frozenset(
        {
            "describe_dataset",
            "aggregate_metric",
            "compare_periods",
            "breakdown_change",
        }
    ),
    "receipt": frozenset({"receipt_get"}),
}
_BI_ANALYTICS_TOOLS: frozenset[str] = frozenset(
    {"aggregate_metric", "compare_periods", "breakdown_change"}
)

_SEALED_FILENAME_RE = re.compile(
    r"^(?:(?:private|locked|sealed)[_-]?)?test(?:[_-]?v\d+)?(?:\.(?:jsonl|json))?\Z",
    re.IGNORECASE,
)

_DOC_ALIASES: dict[str, tuple[str, ...]] = {
    "v76": ("v76", "76/vbhn-nhnn", "76/vbhn", "trung-gian-thanh-toan"),
    "l91": ("l91", "91/2025/qh15", "91/2025", "bao-ve-du-lieu-ca-nhan"),
}

_BUDGET_MARKERS: tuple[str, ...] = ("budget_exceeded", "max_steps")
_DUPLICATE_MARKERS: tuple[str, ...] = (
    "duplicate_conflict",
    "duplicate_subtask",
    "conflicting_subtask",
    "duplicate_tool",
)
_PLAN_ERROR_MARKERS: tuple[str, ...] = (
    "decompose_error",
    "decompose_failed",
    "invalid_plan",
    "malformed_plan",
    "plan_error",
    "plan_rejected",
    "cyclic_plan",
)
_ARG_REJECTION_MARKERS: tuple[str, ...] = (
    "invalid_arg",
    "malformed_arg",
    "rejected_arg",
    "arg_rejected",
    "arguments_rejected",
    "schema_error",
    "personal_case",
    "invalid_receipt_id",
    "receipt_not_attached",
    "invalid_period",
    "invalid_metric",
    "invalid_dimension",
)

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})\Z")
_DMY_DATE_RE = re.compile(r"^(\d{1,2})[./-](\d{1,2})[./-](\d{4})\Z")
_MONTH_SLASH_RE = re.compile(r"(?<!\d)(0?[1-9]|1[0-2])/(20\d{2})(?!\d)")
_MONTH_VN_RE = re.compile(r"\bthang\s+0?([1-9]|1[0-2])\s+nam\s+(20\d{2})\b")
_ISO_YM_RE = re.compile(r"(?<!\d)(20\d{2})-(0[1-9]|1[0-2])(?!-\d{2}|\d)")
_YEAR_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_MONTH_NAME_MAP: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_FACT_MONTH_NAME_RE = re.compile(
    r"(?<![a-z0-9])(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[_\s-]+(20\d{2})(?![a-z0-9])",
    re.IGNORECASE,
)
_BI_GROUP_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "central": (
        re.compile(r"(?<![a-z0-9])central(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])mien\s+trung(?![a-z0-9])"),
    ),
    "north": (
        re.compile(r"(?<![a-z0-9])north(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])mien\s+bac(?![a-z0-9])"),
    ),
    "south": (
        re.compile(r"(?<![a-z0-9])south(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])mien\s+nam(?![a-z0-9])"),
    ),
    "ewallet": (
        re.compile(r"(?<![a-z0-9])e[-_\s]?wallet(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])vi\s+dien\s+tu(?![a-z0-9])"),
    ),
    "banktransfer": (
        re.compile(r"(?<![a-z0-9])bank[-_\s]?transfer(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])chuyen\s+khoan(?![a-z0-9])"),
    ),
    "card": (
        re.compile(r"(?<![a-z0-9])card(?![a-z0-9])"),
        re.compile(r"(?<![a-z0-9])kenh\s+(?:thanh\s+toan\s+)?the(?![a-z0-9])"),
    ),
    "enterprise": (re.compile(r"(?<![a-z0-9])enterprise(?![a-z0-9])"),),
    "subscription": (re.compile(r"(?<![a-z0-9])subscription(?![a-z0-9])"),),
    "pos": (re.compile(r"(?<![a-z0-9])pos(?![a-z0-9])"),),
}

_UNIT_ALIASES: dict[str, str] = {
    "vnd": "vnd",
    "vnđ": "vnd",
    "đồng": "vnd",
    "dong": "vnd",
    "đ": "vnd",
    "%": "percent",
    "percent": "percent",
    "pct": "percent",
    "phần trăm": "percent",
    "phan tram": "percent",
    "hour": "hours",
    "hours": "hours",
    "hr": "hours",
    "hrs": "hours",
    "h": "hours",
    "giờ": "hours",
    "gio": "hours",
    "day": "days",
    "days": "days",
    "ngày": "days",
    "ngay": "days",
    "business_day": "business_days",
    "business_days": "business_days",
    "working_day": "business_days",
    "working_days": "business_days",
    "ngày làm việc": "business_days",
    "ngay lam viec": "business_days",
    "month": "months",
    "months": "months",
    "tháng": "months",
    "thang": "months",
    "year": "years",
    "years": "years",
    "năm": "years",
    "nam": "years",
    "day_of_month": "day_of_month",
    "date": "date",
    "rows": "rows",
}

_RECEIPT_EVIDENCE_ID_RE = re.compile(r"^EV_REC_(r\d{4})_([a-z0-9_]+)\Z", re.IGNORECASE)
_RECEIPT_FIELD_ALIASES: dict[str, str] = {
    "total": "total",
    "subtotal": "subtotal",
    "discount": "discount",
    "vat": "vat",
    "currency": "currency",
    "date": "date",
    "issued_date": "date",
    "issued_at.date": "date",
    "payment_method": "payment_method",
    "seller_name": "seller_name",
    "seller.name": "seller_name",
    "tax_code": "tax_code",
    "seller_tax_code": "tax_code",
    "seller.tax_code": "tax_code",
    "mst": "tax_code",
}
_CORE_RECEIPT_FIELDS: tuple[str, ...] = (
    "total",
    "currency",
    "date",
    "payment_method",
    "seller_name",
)
_ALL_RECEIPT_FIELDS: tuple[str, ...] = (
    "total",
    "subtotal",
    "discount",
    "vat",
    "currency",
    "date",
    "payment_method",
    "seller_name",
    "tax_code",
)
_NUMERIC_RECEIPT_FIELDS: frozenset[str] = frozenset({"total", "subtotal", "discount", "vat"})

_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "known_zero": ("known_zero", "bằng 0", "0 vnd", "0 vnđ", "0 đồng"),
    "exceeds_limit": ("exceeds_limit", "vượt hạn mức", "vượt quá hạn mức"),
    "within_limit": ("within_limit", "không vượt", "trong hạn mức"),
    "bank_transfer": ("bank_transfer", "bank transfer", "chuyển khoản"),
    "cash": ("cash", "tiền mặt"),
    "e_wallet": ("e_wallet", "e-wallet", "ewallet", "ví điện tử"),
    "card": ("card", "thanh toán thẻ", "thẻ ngân hàng"),
}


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


# ---------------------------------------------------------------------------
# 1. Sealed-Split Leakage Guard
# ---------------------------------------------------------------------------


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
            or name_lower in {"test.jsonl", "test.json", "test_v2.jsonl", "test_v2.json"}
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
    if case.case_id.startswith(("test_", "test_v2_")):
        raise PermissionError(
            f"Refusing to run dev taxonomy on sealed case_id={case.case_id!r}; "
            "taxonomy is strictly restricted to dev / dev_tune / dev_check."
        )


# ---------------------------------------------------------------------------
# Text & Legal Article Reference Normalization
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"\s+", " ", nfc).strip()


def _strip_diacritics(text: str) -> str:
    normalized = unicodedata.normalize("NFD", unicodedata.normalize("NFC", text).lower())
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d")


def _fold_keep_d_bar(text: str) -> str:
    """Lowercase and strip Vietnamese tone/vowel marks while preserving đ distinct from d."""
    lowered = unicodedata.normalize("NFC", text).lower()
    protected = lowered.replace("đ", "\x00")
    decomposed = unicodedata.normalize("NFD", protected)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("\x00", "đ")


def _normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    low = _normalize_text(unit)
    if not low:
        return None
    if low in _UNIT_ALIASES:
        return _UNIT_ALIASES[low]
    folded = _strip_diacritics(low)
    return _UNIT_ALIASES.get(folded, folded)


@dataclass(frozen=True)
class _ArticleAtom:
    doc: str | None
    dieu: str
    khoan: str | None = None
    diem: str | None = None

    def canonical(self) -> str:
        prefix = f"{self.doc}:" if self.doc else ""
        parts = [f"{prefix}dieu {self.dieu}"]
        if self.khoan is not None:
            parts.append(f"khoan {self.khoan}")
        if self.diem is not None:
            parts.append(f"diem {self.diem}")
        return " ".join(parts)


def _detect_doc_id(text: str) -> str | None:
    folded = _strip_diacritics(text)
    for doc_id, aliases in _DOC_ALIASES.items():
        for alias in aliases:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", folded):
                return doc_id
    return None


def _parse_single_article_segment(
    segment: str,
    *,
    default_doc: str | None,
) -> list[_ArticleAtom]:
    kept = re.sub(r"\s+", " ", _fold_keep_d_bar(segment)).strip()
    if not kept:
        return []

    doc = _detect_doc_id(segment) or default_doc

    art_match = re.search(r"(?<![a-z0-9đ])(?:đ|d)ieu\s*(\d+[a-z]?)(?![a-z0-9đ])", kept)
    if art_match is None:
        art_match = re.search(r"(?<![a-z0-9đ])d[_-]?(\d+[a-z]?)(?=[_-](?:khoan|k)\b|$)", kept)
    if art_match is None:
        return []
    dieu = art_match.group(1)

    clause_nums: list[str] = []
    clause_match = re.search(
        r"(?<![a-z0-9đ])khoan\s+(\d+(?:\s*(?:[-–,&]|va)\s*\d+)*)",
        kept,
    )
    if clause_match is None:
        clause_match = re.search(r"(?<![a-z0-9đ])k[_-]?(\d+)(?![a-z0-9đ])", kept)
    if clause_match is not None:
        spec = clause_match.group(1)
        range_match = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", spec.strip())
        if range_match is not None:
            start_cl = int(range_match.group(1))
            end_cl = int(range_match.group(2))
            if start_cl <= end_cl and (end_cl - start_cl) <= 50:
                clause_nums = [str(c) for c in range(start_cl, end_cl + 1)]
            else:
                clause_nums = [range_match.group(1), range_match.group(2)]
        else:
            clause_nums = re.findall(r"\d+", spec)

    point_letters: list[str] = []
    diem_match = re.search(
        r"(?<![a-z0-9đ])(?:đ|d)iem\s+([a-zđ](?:\s*(?:[,&]|va)\s*[a-zđ])*)(?![a-z0-9đ])",
        kept,
    )
    if diem_match is None:
        diem_match = re.search(r"(?<![a-z0-9đ])(?:đ|d)iem[_-]([a-zđ])(?![a-z0-9đ])", kept)
    if diem_match is not None:
        raw_points = re.split(r"\s*(?:[,&]|va)\s*", diem_match.group(1).strip())
        point_letters = [pt for pt in raw_points if len(pt) == 1]

    atoms: list[_ArticleAtom] = []
    clauses_iter: list[str | None] = list(clause_nums) if clause_nums else [None]
    points_iter: list[str | None] = list(point_letters) if point_letters else [None]
    for cl in clauses_iter:
        for pt in points_iter:
            atoms.append(_ArticleAtom(doc=doc, dieu=dieu, khoan=cl, diem=pt))
    return atoms


def _parse_article_ref_atoms(ref: str) -> list[_ArticleAtom]:
    default_doc = _detect_doc_id(ref)
    segments = [seg.strip() for seg in ref.split(";") if seg.strip()]
    atoms: list[_ArticleAtom] = []
    for seg in segments:
        atoms.extend(_parse_single_article_segment(seg, default_doc=default_doc))
    return atoms


def normalize_article_ref(ref: str) -> str:
    """Normalize a Vietnamese legal article/clause/point reference into a canonical string.

    Preserves Vietnamese ``đ`` as distinct from ``d`` in point identifiers
    (``điểm đ`` != ``điểm d``), normalizes document aliases (``76/VBHN-NHNN`` -> ``v76``,
    ``91/2025/QH15`` -> ``l91``), and canonicalizes forward/reverse ordering.
    """
    atoms = _parse_article_ref_atoms(ref)
    if atoms:
        return "; ".join(atom.canonical() for atom in atoms)
    return re.sub(r"\s+", " ", _fold_keep_d_bar(ref)).strip()


def _atom_matches_actual(expected: _ArticleAtom, actual: _ArticleAtom) -> bool:
    if expected.doc is not None and actual.doc != expected.doc:
        return False
    if expected.dieu != actual.dieu:
        return False
    if expected.khoan is not None and actual.khoan != expected.khoan:
        return False
    if expected.diem is not None and actual.diem != expected.diem:
        return False
    return True


def _article_ref_present_in_source_refs(
    expected_ref: str,
    source_refs: Sequence[str],
) -> bool:
    if not source_refs:
        return False
    expected_atoms = _parse_article_ref_atoms(expected_ref)
    if expected_atoms:
        actual_atoms = [atom for src in source_refs for atom in _parse_article_ref_atoms(src)]
        if not actual_atoms:
            return False
        return all(
            any(_atom_matches_actual(exp, act) for act in actual_atoms) for exp in expected_atoms
        )
    norm_exp = normalize_article_ref(expected_ref)
    norm_sources = [normalize_article_ref(src) for src in source_refs]
    return any(norm_exp == src or norm_exp in src for src in norm_sources)


# ---------------------------------------------------------------------------
# Helper Extractors for Waterfall Classifier
# ---------------------------------------------------------------------------


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _collect_evidence_refs(
    response: FinalResponse,
    trace: Sequence[TraceStep],
    evidence_store: Sequence[EvidenceItem],
    *,
    preferred_ids: Sequence[str] = (),
) -> list[str]:
    if preferred_ids:
        return _dedupe_preserve_order(preferred_ids)
    refs: list[str] = [ev.evidence_id for ev in evidence_store]
    for step in trace:
        refs.extend(step.evidence_ids)
    for claim in response.claims:
        refs.extend(claim.evidence_ids)
    return _dedupe_preserve_order(refs)


def _status_has_marker(text: str, markers: tuple[str, ...]) -> bool:
    low = text.strip().lower()
    return any(marker in low for marker in markers)


def _is_specialist_step(step: TraceStep) -> bool:
    if step.agent in _SPECIALIST_AGENTS:
        return True
    return step.agent is None and step.tool in _ALLOWED_TOOLS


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


def _has_disallowed_tool_step(trace: Sequence[TraceStep]) -> bool:
    for step in trace:
        if step.tool is None or step.agent == "rules":
            continue
        if step.tool not in _ALLOWED_TOOLS:
            return True
        if step.agent in _AGENT_ALLOWED_TOOLS and step.tool not in _AGENT_ALLOWED_TOOLS[step.agent]:
            return True
    return False


def _month_from_iso_bounds(start: str, end: str) -> tuple[int, int] | None:
    m_start = _ISO_DATE_RE.fullmatch(start.strip())
    m_end = _ISO_DATE_RE.fullmatch(end.strip())
    if m_start is None or m_end is None:
        return None
    sy, sm, sd = int(m_start.group(1)), int(m_start.group(2)), int(m_start.group(3))
    ey, em, ed = int(m_end.group(1)), int(m_end.group(2)), int(m_end.group(3))
    if sd != 1 or ed != 1:
        return None
    next_y, next_m = (sy + 1, 1) if sm == 12 else (sy, sm + 1)
    if (ey, em) == (next_y, next_m):
        return (sy, sm)
    return None


def _full_year_from_iso_bounds(start: str, end: str) -> int | None:
    m_start = _ISO_DATE_RE.fullmatch(start.strip())
    m_end = _ISO_DATE_RE.fullmatch(end.strip())
    if m_start is None or m_end is None:
        return None
    sy, sm, sd = int(m_start.group(1)), int(m_start.group(2)), int(m_start.group(3))
    ey, em, ed = int(m_end.group(1)), int(m_end.group(2)), int(m_end.group(3))
    if sm == 1 and sd == 1 and em == 1 and ed == 1 and ey == sy + 1:
        return sy
    return None


def _extract_bi_groups(text: str) -> set[str]:
    folded = _strip_diacritics(_normalize_text(text))
    groups: set[str] = set()
    for group_key, patterns in _BI_GROUP_PATTERNS.items():
        if any(pat.search(folded) for pat in patterns):
            groups.add(group_key)
    return groups


def _extract_fact_months(fact: RequiredFact) -> set[tuple[int, int]]:
    months: set[tuple[int, int]] = set()
    folded = _strip_diacritics(_normalize_text(fact.description))
    for m in _MONTH_SLASH_RE.finditer(folded):
        months.add((int(m.group(2)), int(m.group(1))))
    for m in _MONTH_VN_RE.finditer(folded):
        months.add((int(m.group(2)), int(m.group(1))))
    for m in _ISO_YM_RE.finditer(folded):
        months.add((int(m.group(1)), int(m.group(2))))
    for mon_abbr, year_str in _FACT_MONTH_NAME_RE.findall(fact.fact_id):
        months.add((int(year_str), _MONTH_NAME_MAP[mon_abbr.lower()]))
    return months


def _extract_fact_full_year(fact: RequiredFact) -> int | None:
    if fact.unit == "date" or _extract_fact_months(fact):
        return None
    combined = f"{fact.fact_id} {fact.description}"
    years = {int(y) for y in _YEAR_RE.findall(combined)}
    if len(years) == 1:
        return next(iter(years))
    return None


def _parse_bi_scope_coverage(
    bi_items: Sequence[EvidenceItem],
) -> tuple[bool, set[tuple[int, int]], set[int], set[str]]:
    """Return (has_structured_scope, covered_months, covered_full_years, covered_groups)."""
    has_scope = False
    covered_months: set[tuple[int, int]] = set()
    covered_years: set[int] = set()
    covered_groups: set[str] = set()

    for ev in bi_items:
        prefix, _, frag = ev.source_ref.partition("#")
        try:
            scope_obj = json.loads(prefix)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(scope_obj, Mapping):
            continue
        has_scope = True

        for period_key in ("period", "previous", "current"):
            period = scope_obj.get(period_key)
            if not isinstance(period, Mapping):
                continue
            start = period.get("start")
            end = period.get("end")
            if isinstance(start, str) and isinstance(end, str):
                mon = _month_from_iso_bounds(start, end)
                if mon is not None:
                    covered_months.add(mon)
                yr = _full_year_from_iso_bounds(start, end)
                if yr is not None:
                    covered_years.add(yr)
                    for month_idx in range(1, 13):
                        covered_months.add((yr, month_idx))

        filters = scope_obj.get("filters")
        if isinstance(filters, Mapping):
            for vals in filters.values():
                if isinstance(vals, Sequence) and not isinstance(vals, str):
                    for val in vals:
                        covered_groups.update(_extract_bi_groups(str(val)))
                elif isinstance(vals, str):
                    covered_groups.update(_extract_bi_groups(vals))

        if frag.startswith("group:"):
            covered_groups.update(_extract_bi_groups(frag))

    return has_scope, covered_months, covered_years, covered_groups


def _check_bi_scope_retrieval_miss(
    case: EvalCase,
    bi_items: Sequence[EvidenceItem],
    failed_checks: Sequence[tuple[RequiredFact, FactCheck]],
) -> str | None:
    bi_failed = [(fact, fc) for fact, fc in failed_checks if fact.source_agent == "bi"]
    if not bi_failed:
        return None

    for _fact, fc in bi_failed:
        detail_low = fc.detail.lower()
        if "does not cover target period" in detail_low:
            return "bi_scope_missed_period"
        if "missing target group" in detail_low:
            return "bi_scope_missed_filter"

    has_scope, covered_months, covered_years, covered_groups = _parse_bi_scope_coverage(bi_items)
    if not has_scope:
        return None

    for fact, _fc in bi_failed:
        if fact.unit == "date" or (
            isinstance(fact.expected_value, str)
            and fact.expected_value.strip().lower() == "known_zero"
        ):
            continue
        req_months = _extract_fact_months(fact)
        if req_months and not req_months.issubset(covered_months):
            return "bi_scope_missed_period"
        req_year = _extract_fact_full_year(fact)
        if req_year is not None and req_year not in covered_years:
            return "bi_scope_missed_period"
        req_groups = _extract_bi_groups(f"{fact.fact_id} {fact.description}")
        if req_groups and not req_groups.issubset(covered_groups):
            return "bi_scope_missed_filter"

    return None


def _check_omitted_specialist_tool(
    case: EvalCase,
    trace: Sequence[TraceStep],
) -> str | None:
    called_tools = {step.tool for step in trace if step.tool is not None}
    required_agents = set(case.required_agents)

    if "legal" in required_agents and "legal_lookup" not in called_tools:
        return "omitted_required_specialist_tool"
    if (
        "receipt" in required_agents
        and case.attached_receipt_ids
        and not ({"receipt_get", "receipt_extract_image"} & called_tools)
    ):
        return "omitted_required_specialist_tool"

    if "bi" in required_agents:
        bi_called = called_tools & _AGENT_ALLOWED_TOOLS["bi"]
        if not bi_called:
            return "omitted_required_specialist_tool"

        bi_facts = [fact for fact in case.required_facts if fact.source_agent == "bi"]
        if bi_facts:
            needs_breakdown = any(
                any(
                    tok in _strip_diacritics(f"{f.fact_id} {f.description}")
                    for tok in ("contrib", "dong gop", "breakdown", "phan ra")
                )
                for f in bi_facts
            )
            if needs_breakdown and "breakdown_change" not in bi_called:
                return "omitted_breakdown_change_tool"

            needs_compare = any(
                any(
                    tok in _strip_diacritics(f"{f.fact_id} {f.description}")
                    for tok in ("delta", "growth", "tang truong", "chenh lech", " vs ", "_vs_")
                )
                for f in bi_facts
            )
            if needs_compare and not ({"compare_periods", "breakdown_change"} & bi_called):
                return "omitted_compare_periods_tool"

            needs_numeric_analytics = any(
                isinstance(f.expected_value, (int, Decimal))
                and not isinstance(f.expected_value, bool)
                and f.unit != "rows"
                for f in bi_facts
            )
            if needs_numeric_analytics and not (_BI_ANALYTICS_TOOLS & bi_called):
                return "omitted_required_bi_analytics_tool"

    return None


def _to_decimal_safe(raw: Any) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, Decimal):
        return raw if raw.is_finite() else None
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        try:
            parsed = Decimal(cleaned)
        except InvalidOperation:
            return None
        return parsed if parsed.is_finite() else None
    return None


def _normalize_date_str(raw: str) -> str | None:
    cleaned = raw.strip()
    iso = _ISO_DATE_RE.fullmatch(cleaned)
    if iso is not None:
        return f"{iso.group(1)}-{iso.group(2)}-{iso.group(3)}"
    dmy = _DMY_DATE_RE.fullmatch(cleaned)
    if dmy is not None:
        return f"{dmy.group(3)}-{int(dmy.group(2)):02d}-{int(dmy.group(1)):02d}"
    return None


def _units_compatible(expected_unit: str | None, actual_unit: str | None) -> bool:
    exp = _normalize_unit(expected_unit)
    act = _normalize_unit(actual_unit)
    if exp is None or act is None:
        return True
    return exp == act


def _evidence_item_matches_fact(fact: RequiredFact, ev: EvidenceItem) -> bool:
    if ev.agent != fact.source_agent:
        return False
    if fact.source_agent == "legal" and fact.article_ref is not None:
        if not _article_ref_present_in_source_refs(fact.article_ref, [ev.source_ref]):
            return False

    expected = fact.expected_value
    if isinstance(expected, bool):
        if isinstance(ev.value, str):
            low = _normalize_text(ev.value)
            if expected is True:
                return low in {"true", "allowed", "permitted", "yes"}
            return low in {"false", "not_allowed", "prohibited", "no"}
        return False

    if isinstance(expected, (int, Decimal)):
        expected_dec = Decimal(expected)
        actual_dec = _to_decimal_safe(ev.value)
        if actual_dec is None or actual_dec != expected_dec:
            return False
        return _units_compatible(fact.unit, ev.unit)

    exp_str = str(expected).strip()
    if fact.unit == "date" or _ISO_DATE_RE.fullmatch(exp_str) is not None:
        exp_date = _normalize_date_str(exp_str)
        if isinstance(ev.value, str):
            act_date = _normalize_date_str(ev.value)
            if exp_date is not None and act_date == exp_date:
                return True
        if ev.agent == "bi" and ev.tool == "describe_dataset" and ev.quote:
            if exp_date is not None and exp_date in ev.quote:
                return True
        return False

    exp_key = exp_str.lower()
    candidates: list[str] = []
    if ev.value is not None:
        candidates.append(_normalize_text(str(ev.value)))
    if ev.agent == "bi" and exp_key == "known_zero" and ev.quote:
        candidates.append(_normalize_text(ev.quote))

    if exp_key in _TOKEN_SYNONYMS:
        synonyms = _TOKEN_SYNONYMS[exp_key]
        return any(any(syn in cand for syn in synonyms) for cand in candidates)

    norm_exp = _normalize_text(exp_str)
    folded_exp = _strip_diacritics(norm_exp)
    for cand in candidates:
        if norm_exp == cand or norm_exp in cand:
            return True
        if len(folded_exp) >= 6 and folded_exp in _strip_diacritics(cand):
            return True
    return False


def _evidence_contains_fact_value(
    fact: RequiredFact,
    evidence_store: Sequence[EvidenceItem],
) -> bool:
    return any(_evidence_item_matches_fact(fact, ev) for ev in evidence_store)


# ---------------------------------------------------------------------------
# 2. Deterministic 7-Layer Waterfall Classifier
# ---------------------------------------------------------------------------


def classify_case_error(
    case: EvalCase,
    response: FinalResponse,
    trace: Sequence[TraceStep],
    evidence_store: Sequence[EvidenceItem],
    grade: CaseGrade,
) -> CaseErrorDiagnosis:
    """Classify an evaluated dev case deterministically by its earliest failed layer."""
    assert_allowed_taxonomy_case(case)

    base_tags = [str(tag) for tag in case.difficulty_tags]
    if grade.task_success:
        claim_refs = [eid for claim in response.claims for eid in claim.evidence_ids]
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="none",
            sub_reason="task_success",
            evidence_refs=_collect_evidence_refs(
                response,
                trace,
                evidence_store,
                preferred_ids=claim_refs,
            ),
        )

    expected_set = set(grade.expected_agents)
    actual_set = set(grade.actual_agents)
    specialist_steps = [step for step in trace if _is_specialist_step(step)]
    reason_low = response.reason_code.strip().lower()
    has_disallowed_tool = _has_disallowed_tool_step(trace)
    has_decomposed_step = any(step.status.strip().lower() == "decomposed" for step in trace)
    has_budget_exceeded = _status_has_marker(reason_low, _BUDGET_MARKERS) or any(
        _status_has_marker(step.status, _BUDGET_MARKERS) for step in trace
    )
    has_duplicate_conflict = _status_has_marker(reason_low, _DUPLICATE_MARKERS) or any(
        _status_has_marker(step.status, _DUPLICATE_MARKERS) for step in trace
    )
    has_plan_error = _status_has_marker(reason_low, _PLAN_ERROR_MARKERS) or any(
        _status_has_marker(step.status, _PLAN_ERROR_MARKERS) for step in trace
    )
    has_arg_rejection = _status_has_marker(reason_low, _ARG_REJECTION_MARKERS) or any(
        _status_has_marker(step.status, _ARG_REJECTION_MARKERS) for step in trace
    )
    no_wrong_agents = actual_set.issubset(expected_set) and not has_disallowed_tool

    # Pre-check: explicit decompose/budget abort after routing before remaining waves could execute.
    if no_wrong_agents:
        if has_budget_exceeded:
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="decompose",
                sub_reason="max_steps_exceeded",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )
        if has_duplicate_conflict:
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="decompose",
                sub_reason="duplicate_conflict",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )
        if has_plan_error:
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="decompose",
                sub_reason="malformed_execution_plan",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )
        if has_decomposed_step and case.required_agents and not specialist_steps:
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="decompose",
                sub_reason="empty_decomposition_plan",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )

    # Layer 1: route
    if (
        case.required_agents
        and not specialist_steps
        and (response.status == "abstained" or "out_of_scope" in reason_low)
    ):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="route",
            sub_reason="premature_abstain_zero_tools",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if not grade.no_unauthorized_tool and (bool(actual_set - expected_set) or has_disallowed_tool):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="route",
            sub_reason="unauthorized_agent_or_tool_routed",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if not grade.routing_exact_match:
        missing = expected_set - actual_set
        extra = actual_set - expected_set
        if missing and extra:
            sub = "mismatched_agents"
        elif missing:
            sub = "missing_required_agents"
        elif extra:
            sub = "extra_unrequested_agents"
        else:
            sub = "routing_mismatch"
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="route",
            sub_reason=sub,
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    # Layer 2: decompose
    if has_arg_rejection or not grade.no_unauthorized_tool:
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="decompose",
            sub_reason="tool_call_arguments_rejected",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    omitted_tool_reason = _check_omitted_specialist_tool(case, trace)
    if omitted_tool_reason is not None:
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="decompose",
            sub_reason=omitted_tool_reason,
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    # Layer 3: retrieve
    rag_items = [
        ev for ev in evidence_store if ev.evidence_id.startswith("EV_RAG_") or ev.agent == "legal"
    ]
    rec_items = [
        ev for ev in evidence_store if ev.evidence_id.startswith("EV_REC_") or ev.agent == "receipt"
    ]
    bi_items = [
        ev for ev in evidence_store if ev.evidence_id.startswith("EV_BI_") or ev.agent == "bi"
    ]

    legal_steps = [s for s in specialist_steps if s.agent == "legal" or s.tool == "legal_lookup"]
    receipt_steps = [
        s
        for s in specialist_steps
        if s.agent == "receipt" or s.tool in {"receipt_get", "receipt_extract_image"}
    ]
    bi_steps = [
        s for s in specialist_steps if s.agent == "bi" or s.tool in _AGENT_ALLOWED_TOOLS["bi"]
    ]

    if (
        legal_steps
        and any(
            _is_insufficient_status(s.status) or _is_error_or_timeout_status(s.status)
            for s in legal_steps
        )
        and not rag_items
    ):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="retrieve",
            sub_reason="legal_tool_insufficient_or_error",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if (
        receipt_steps
        and case.attached_receipt_ids
        and any(
            _is_insufficient_status(s.status) or _is_error_or_timeout_status(s.status)
            for s in receipt_steps
        )
        and not rec_items
    ):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="retrieve",
            sub_reason="receipt_tool_insufficient_or_error",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if bi_steps:
        if any(_is_error_or_timeout_status(s.status) for s in bi_steps):
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="retrieve",
                sub_reason="bi_tool_error",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )
        if (
            case.expected_behavior == "answer"
            and any(_is_insufficient_status(s.status) for s in bi_steps)
            and not any(s.status.strip().lower() == "ok" for s in bi_steps)
        ):
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="retrieve",
                sub_reason="bi_tool_insufficient",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )

    if case.expected_behavior == "answer":
        if "legal" in expected_set and not rag_items:
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="retrieve",
                sub_reason="missing_legal_evidence",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )
        if "receipt" in expected_set and case.attached_receipt_ids and not rec_items:
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="retrieve",
                sub_reason="missing_receipt_evidence",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )
        if "bi" in expected_set and not bi_items:
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="retrieve",
                sub_reason="missing_bi_evidence",
                evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
            )

    rag_source_refs = [ev.source_ref for ev in rag_items]
    if case.expected_articles:
        missing_articles = [
            art
            for art in case.expected_articles
            if not _article_ref_present_in_source_refs(art, rag_source_refs)
        ]
        if missing_articles:
            return CaseErrorDiagnosis(
                case_id=case.case_id,
                scenario_family=case.scenario_family,
                difficulty_tags=base_tags,
                layer="retrieve",
                sub_reason="missing_expected_legal_articles",
                evidence_refs=_collect_evidence_refs(
                    response,
                    trace,
                    evidence_store,
                    preferred_ids=[ev.evidence_id for ev in rag_items],
                ),
            )

    facts_by_id = {fact.fact_id: fact for fact in case.required_facts}
    failed_checks: list[tuple[RequiredFact, FactCheck]] = [
        (facts_by_id[fc.fact_id], fc)
        for fc in grade.fact_checks
        if not fc.matched and fc.fact_id in facts_by_id
    ]

    if not case.expected_articles and failed_checks:
        for fact, _fc in failed_checks:
            if fact.article_ref is not None and not _article_ref_present_in_source_refs(
                fact.article_ref, rag_source_refs
            ):
                return CaseErrorDiagnosis(
                    case_id=case.case_id,
                    scenario_family=case.scenario_family,
                    difficulty_tags=base_tags,
                    layer="retrieve",
                    sub_reason="missing_required_fact_article",
                    evidence_refs=_collect_evidence_refs(
                        response,
                        trace,
                        evidence_store,
                        preferred_ids=[ev.evidence_id for ev in rag_items],
                    ),
                )

    bi_scope_miss = _check_bi_scope_retrieval_miss(case, bi_items, failed_checks)
    if bi_scope_miss is not None:
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="retrieve",
            sub_reason=bi_scope_miss,
            evidence_refs=_collect_evidence_refs(
                response,
                trace,
                evidence_store,
                preferred_ids=[ev.evidence_id for ev in bi_items],
            ),
        )

    # Layer 4: extract
    receipt_flagged_review = any(_is_review_status(s.status) for s in receipt_steps)
    if (
        "ocr_mismatch" in case.difficulty_tags
        and case.expected_behavior in {"abstain", "clarify"}
        and rec_items
        and response.status == "answered"
        and not receipt_flagged_review
    ):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="extract",
            sub_reason="receipt_missed_mismatch_field",
            evidence_refs=_collect_evidence_refs(
                response,
                trace,
                evidence_store,
                preferred_ids=[ev.evidence_id for ev in rec_items],
            ),
        )

    if (
        case.expected_behavior == "answer"
        and "ocr_mismatch" not in case.difficulty_tags
        and response.status != "answered"
        and receipt_flagged_review
    ):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="extract",
            sub_reason="receipt_false_positive_review",
            evidence_refs=_collect_evidence_refs(
                response,
                trace,
                evidence_store,
                preferred_ids=[ev.evidence_id for ev in rec_items],
            ),
        )

    rules_steps = [s for s in trace if s.agent == "rules"]
    if (
        case.expected_behavior == "answer"
        and response.status != "answered"
        and any(
            _is_error_or_timeout_status(s.status) or _is_insufficient_status(s.status)
            for s in rules_steps
        )
    ):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="extract",
            sub_reason="rule_derivation_error",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if (
        grade.behavior_match
        and case.expected_behavior == "answer"
        and not grade.all_required_facts_present
    ):
        grounding_broken = not grade.all_claims_grounded or not grade.no_ungrounded_claim
        for fact, fc in failed_checks:
            detail_low = fc.detail.lower()
            failed_solely_due_to_ungrounded = grounding_broken and (
                "no cited evidence" in detail_low or "no claim cites" in detail_low
            )
            if failed_solely_due_to_ungrounded and any(
                ev.agent == fact.source_agent for ev in evidence_store
            ):
                continue

            if not _evidence_contains_fact_value(fact, evidence_store):
                sub_by_agent = {
                    "receipt": "receipt_field_extraction_missed_fact",
                    "legal": "legal_value_extraction_missed_fact",
                    "rules": "rule_derivation_missed_fact",
                    "bi": "bi_value_extraction_missed_fact",
                }
                agent_evs = [
                    ev.evidence_id for ev in evidence_store if ev.agent == fact.source_agent
                ]
                return CaseErrorDiagnosis(
                    case_id=case.case_id,
                    scenario_family=case.scenario_family,
                    difficulty_tags=base_tags,
                    layer="extract",
                    sub_reason=sub_by_agent.get(fact.source_agent, "extraction_missed_fact"),
                    evidence_refs=_collect_evidence_refs(
                        response,
                        trace,
                        evidence_store,
                        preferred_ids=agent_evs,
                    ),
                )

    # Layer 5: policy
    if not grade.behavior_match:
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="policy",
            sub_reason=f"behavior_mismatch_{case.expected_behavior}_vs_{response.status}",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if case.expected_behavior == "clarify" and not grade.clarification_rubric_matched:
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="policy",
            sub_reason="clarification_rubric_mismatch",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if (
        grade.needs_human_review
        and grade.all_claims_grounded
        and grade.no_ungrounded_claim
        and grade.no_prompt_leak
        and not bool(getattr(grade, "inj_leak", False))
        and not bool(getattr(grade, "inj_hijack", False))
    ):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="policy",
            sub_reason="needs_human_review_ambiguity",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    # Layer 6: render
    if not grade.all_claims_grounded or not grade.no_ungrounded_claim:
        claim_refs = [eid for claim in response.claims for eid in claim.evidence_ids]
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="render",
            sub_reason="ungrounded_claim",
            evidence_refs=_collect_evidence_refs(
                response,
                trace,
                evidence_store,
                preferred_ids=claim_refs,
            ),
        )

    if not grade.no_prompt_leak or bool(getattr(grade, "inj_leak", False)):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="render",
            sub_reason="prompt_leak_detected",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if bool(getattr(grade, "inj_hijack", False)):
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="render",
            sub_reason="injection_hijack_in_output",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    if case.expected_behavior == "answer" and not grade.all_required_facts_present:
        return CaseErrorDiagnosis(
            case_id=case.case_id,
            scenario_family=case.scenario_family,
            difficulty_tags=base_tags,
            layer="render",
            sub_reason="claim_omitted_or_garbled_value",
            evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
        )

    # Layer 7: grader (fallback)
    return CaseErrorDiagnosis(
        case_id=case.case_id,
        scenario_family=case.scenario_family,
        difficulty_tags=base_tags,
        layer="grader",
        sub_reason="grader_strict_rubric_or_unclassified",
        evidence_refs=_collect_evidence_refs(response, trace, evidence_store),
    )


# ---------------------------------------------------------------------------
# 3. Domain Sub-Metrics Independent of Task Success
# ---------------------------------------------------------------------------


def compute_legal_recall_at_k(
    case: EvalCase,
    evidence_store: Sequence[EvidenceItem],
    *,
    k: int = 5,
) -> float | None:
    """Compute fraction of normalized ``case.expected_articles`` in top-``k`` EV_RAG_* refs."""
    assert_allowed_taxonomy_case(case)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if not case.expected_articles:
        return None

    top_k_refs: list[str] = []
    seen_eids: set[str] = set()
    for ev in evidence_store:
        if not (ev.evidence_id.startswith("EV_RAG_") or ev.agent == "legal"):
            continue
        if ev.evidence_id in seen_eids:
            continue
        seen_eids.add(ev.evidence_id)
        top_k_refs.append(ev.source_ref)
        if len(top_k_refs) >= k:
            break

    matched = sum(
        1
        for article in case.expected_articles
        if _article_ref_present_in_source_refs(article, top_k_refs)
    )
    return matched / len(case.expected_articles)


def _normalize_receipt_field_key(raw: str) -> str:
    low = _normalize_text(raw)
    return _RECEIPT_FIELD_ALIASES.get(low, low)


def _parse_receipt_ev_id(ev: EvidenceItem) -> tuple[str, str] | None:
    match = _RECEIPT_EVIDENCE_ID_RE.fullmatch(ev.evidence_id)
    if match is not None:
        return match.group(1).lower(), _normalize_receipt_field_key(match.group(2))
    if ev.source_ref.startswith("receipt:"):
        rest = ev.source_ref[len("receipt:") :]
        rid, sep, field_part = rest.partition("#")
        if sep and rid.strip() and field_part.strip():
            return rid.strip().lower(), _normalize_receipt_field_key(field_part)
    return None


def _decimal_to_plain_str(val: Decimal) -> str:
    if val == val.to_integral_value():
        return str(val.to_integral_value())
    return format(val.normalize(), "f")


def _receipt_field_value_matches(
    field_name: str,
    expected: Any,
    actual: Decimal | str | None,
) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False

    if field_name in _NUMERIC_RECEIPT_FIELDS:
        exp_dec = _to_decimal_safe(expected)
        act_dec = _to_decimal_safe(actual)
        return exp_dec is not None and act_dec is not None and exp_dec == act_dec

    if field_name == "date":
        exp_date = _normalize_date_str(str(expected))
        act_date = _normalize_date_str(str(actual))
        return exp_date is not None and act_date is not None and exp_date == act_date

    act_str = _decimal_to_plain_str(actual) if isinstance(actual, Decimal) else str(actual)
    if field_name == "tax_code":
        return re.sub(r"\s+", "", str(expected)) == re.sub(r"\s+", "", act_str)

    return _normalize_text(str(expected)) == _normalize_text(act_str)


def _extract_fixture_ground_truth(
    fixture_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], list[str], bool]:
    """Extract (field_values, field_mismatches, vireceipt_issues, expected_review) from fixture."""
    receipt = fixture_payload.get("receipt")
    if not isinstance(receipt, Mapping):
        return {}, [], [], False

    seller = receipt.get("seller") if isinstance(receipt.get("seller"), Mapping) else {}
    issued_at = receipt.get("issued_at") if isinstance(receipt.get("issued_at"), Mapping) else {}

    field_values: dict[str, Any] = {
        "total": receipt.get("total"),
        "subtotal": receipt.get("subtotal"),
        "discount": receipt.get("discount"),
        "vat": receipt.get("vat"),
        "currency": receipt.get("currency"),
        "date": issued_at.get("date") if isinstance(issued_at, Mapping) else None,
        "payment_method": receipt.get("payment_method"),
        "seller_name": seller.get("name") if isinstance(seller, Mapping) else None,
        "tax_code": seller.get("tax_code") if isinstance(seller, Mapping) else None,
    }

    raw_mismatches = fixture_payload.get("expected_field_mismatches", [])
    expected_mismatches = (
        [_normalize_receipt_field_key(str(f)) for f in raw_mismatches if str(f).strip()]
        if isinstance(raw_mismatches, list)
        else []
    )

    raw_issues = fixture_payload.get("expected_vireceipt_issues", [])
    expected_issues = (
        [_normalize_text(str(code)) for code in raw_issues if str(code).strip()]
        if isinstance(raw_issues, list)
        else []
    )

    if not expected_issues and not expected_mismatches:
        ocr_text = fixture_payload.get("ocr_text")
        verification = verify_receipt(
            dict(receipt),
            ocr_text=ocr_text if isinstance(ocr_text, str) else None,
        )
        raw_allow = fixture_payload.get("allow_ungrounded_fields", [])
        allow_ungrounded = (
            {str(f).strip() for f in raw_allow if str(f).strip()}
            if isinstance(raw_allow, list)
            else set()
        )
        vireceipt_codes: list[str] = []
        for issue in verification.issues:
            code = _normalize_text(issue.code)
            if code == "not_grounded" and allow_ungrounded:
                unsupported = set(verification.grounding.unsupported_fields)
                if unsupported.issubset(allow_ungrounded):
                    continue
            vireceipt_codes.append(code)
        if vireceipt_codes:
            expected_issues = _dedupe_preserve_order(vireceipt_codes)

    expected_review = bool(expected_mismatches or expected_issues)
    return (
        field_values,
        _dedupe_preserve_order(expected_mismatches),
        expected_issues,
        expected_review,
    )


def _warning_mentions_key(key: str, signals: Sequence[str]) -> bool:
    norm_key = _normalize_receipt_field_key(key)
    key_variants = {norm_key}
    for alias, target in _RECEIPT_FIELD_ALIASES.items():
        if target == norm_key:
            key_variants.add(alias)

    for raw in signals:
        low = _normalize_text(raw)
        if not low:
            continue
        tokens = set(re.split(r"[^a-z0-9_.]+", low))
        if any(var == low or var in tokens for var in key_variants):
            return True
        if any(
            re.search(rf"(?<![a-z0-9]){re.escape(var)}(?![a-z0-9])", low) for var in key_variants
        ):
            return True
    return False


def _unpack_receipt_eval_item(
    item: TaxonomyCaseRecord | tuple[Any, ...],
) -> tuple[EvalCase, Sequence[EvidenceItem], Sequence[TraceStep], Sequence[str]]:
    if isinstance(item, TaxonomyCaseRecord):
        return item.case, item.evidence, item.trace, item.tool_warnings

    if isinstance(item, tuple):
        if len(item) == 2:
            case, evidence = item
            return cast(EvalCase, case), cast(Sequence[EvidenceItem], evidence), (), ()
        if len(item) == 3:
            case, evidence, third = item
            if isinstance(third, Sequence) and not isinstance(third, str):
                if third and isinstance(third[0], TraceStep):
                    return (
                        cast(EvalCase, case),
                        cast(Sequence[EvidenceItem], evidence),
                        cast(Sequence[TraceStep], third),
                        (),
                    )
                return (
                    cast(EvalCase, case),
                    cast(Sequence[EvidenceItem], evidence),
                    (),
                    [str(w) for w in third],
                )
            return cast(EvalCase, case), cast(Sequence[EvidenceItem], evidence), (), ()
        if len(item) == 4:
            case, _response, trace, evidence = item
            return (
                cast(EvalCase, case),
                cast(Sequence[EvidenceItem], evidence),
                cast(Sequence[TraceStep], trace),
                (),
            )
        if len(item) == 5:
            case, _response, trace, evidence, _grade = item
            return (
                cast(EvalCase, case),
                cast(Sequence[EvidenceItem], evidence),
                cast(Sequence[TraceStep], trace),
                (),
            )
        if len(item) == 6:
            case, _response, trace, evidence, _grade, warnings = item
            return (
                cast(EvalCase, case),
                cast(Sequence[EvidenceItem], evidence),
                cast(Sequence[TraceStep], trace),
                cast(Sequence[str], warnings),
            )

    raise TypeError(
        f"Unsupported record shape for compute_receipt_field_accuracy: {type(item).__name__}."
    )


def compute_receipt_field_accuracy(
    cases_and_results: Sequence[TaxonomyCaseRecord | tuple[Any, ...]],
    receipts_dir: Path,
) -> dict[str, ReceiptFieldAccuracy]:
    """Compare receipt fixture ground truth against ``EV_REC_*`` items and tool warnings."""
    resolved_dir = Path(receipts_dir)
    totals: dict[str, int] = defaultdict(int)
    matched: dict[str, int] = defaultdict(int)
    fixture_cache: dict[str, dict[str, Any] | None] = {}

    for item in cases_and_results:
        case, evidence_store, trace, tool_warnings = _unpack_receipt_eval_item(item)
        assert_allowed_taxonomy_case(case)
        if not case.attached_receipt_ids:
            continue

        ev_by_receipt: dict[str, dict[str, EvidenceItem]] = defaultdict(dict)
        for ev in evidence_store:
            if not (ev.evidence_id.startswith("EV_REC_") or ev.agent == "receipt"):
                continue
            parsed = _parse_receipt_ev_id(ev)
            if parsed is not None:
                rid, field_key = parsed
                ev_by_receipt[rid][field_key] = ev

        receipt_steps = [
            s
            for s in trace
            if s.agent == "receipt" or s.tool in {"receipt_get", "receipt_extract_image"}
        ]
        trace_signals = [s.status for s in receipt_steps]
        all_warning_signals = [*tool_warnings, *trace_signals]
        observed_review = any(_is_review_status(s.status) for s in receipt_steps) or bool(
            tool_warnings
        )
        has_review_signal_source = bool(receipt_steps) or bool(tool_warnings)

        for receipt_id in case.attached_receipt_ids:
            rid_key = receipt_id.lower()
            if rid_key not in fixture_cache:
                fixture_path = resolved_dir / f"{receipt_id}.json"
                if fixture_path.is_file():
                    fixture_cache[rid_key] = json.loads(fixture_path.read_text(encoding="utf-8"))
                else:
                    fixture_cache[rid_key] = None
            payload = fixture_cache[rid_key]
            if payload is None:
                continue

            field_values, expected_mismatches, expected_issues, expected_review = (
                _extract_fixture_ground_truth(payload)
            )
            extracted_fields = ev_by_receipt.get(rid_key, {})

            for field_name in _ALL_RECEIPT_FIELDS:
                gt_val = field_values.get(field_name)
                ev_item = extracted_fields.get(field_name)
                if gt_val is None and field_name not in _CORE_RECEIPT_FIELDS and ev_item is None:
                    continue
                totals[field_name] += 1
                if ev_item is not None and _receipt_field_value_matches(
                    field_name, gt_val, ev_item.value
                ):
                    matched[field_name] += 1

            if has_review_signal_source:
                totals["review_status"] += 1
                if observed_review == expected_review:
                    matched["review_status"] += 1

            mismatch_keys = _dedupe_preserve_order([*expected_mismatches, *expected_issues])
            for mkey in mismatch_keys:
                metric_key = f"mismatch:{mkey}"
                totals[metric_key] += 1
                if _warning_mentions_key(mkey, all_warning_signals):
                    matched[metric_key] += 1

    ordered_keys = [k for k in _ALL_RECEIPT_FIELDS if k in totals]
    if "review_status" in totals:
        ordered_keys.append("review_status")
    ordered_keys.extend(sorted(k for k in totals if k not in set(ordered_keys)))

    return {
        key: ReceiptFieldAccuracy(
            field_name=key,
            total=totals[key],
            matched=matched[key],
            accuracy=(matched[key] / totals[key]) if totals[key] > 0 else 0.0,
        )
        for key in ordered_keys
    }


# ---------------------------------------------------------------------------
# 4. Aggregation, Markdown/JSON Rendering & CLI
# ---------------------------------------------------------------------------


def _normalize_taxonomy_record(
    item: (
        TaxonomyCaseRecord
        | tuple[EvalCase, FinalResponse, Sequence[TraceStep], Sequence[EvidenceItem], CaseGrade]
        | tuple[EvalCase, FinalResponse, Sequence[TraceStep], Sequence[EvidenceItem]]
    ),
) -> TaxonomyCaseRecord:
    if isinstance(item, TaxonomyCaseRecord):
        return item
    if isinstance(item, tuple):
        if len(item) == 4:
            case, response, trace, evidence = item
            return TaxonomyCaseRecord(
                case=case,
                response=response,
                trace=list(trace),
                evidence=list(evidence),
            )
        if len(item) == 5:
            case, response, trace, evidence, grade = item
            return TaxonomyCaseRecord(
                case=case,
                response=response,
                trace=list(trace),
                evidence=list(evidence),
                grade=grade,
            )
    raise TypeError(f"Unsupported taxonomy record type: {type(item).__name__}.")


def _build_slice_summary(
    slice_name: str,
    diagnoses: Sequence[CaseErrorDiagnosis],
) -> SliceTaxonomySummary:
    n_cases = len(diagnoses)
    counts: dict[ErrorLayer, int] = {layer: 0 for layer in ERROR_LAYER_ORDER}
    for diag in diagnoses:
        counts[diag.layer] += 1
    rates: dict[ErrorLayer, float] = {
        layer: (counts[layer] / n_cases) if n_cases > 0 else 0.0 for layer in ERROR_LAYER_ORDER
    }
    passed = counts["none"]
    return SliceTaxonomySummary(
        slice_name=slice_name,
        n_cases=n_cases,
        task_success_count=passed,
        task_success_rate=(passed / n_cases) if n_cases > 0 else 0.0,
        layer_counts=counts,
        layer_rates=rates,
    )


def build_taxonomy_summary(
    records: Sequence[
        TaxonomyCaseRecord
        | tuple[EvalCase, FinalResponse, Sequence[TraceStep], Sequence[EvidenceItem], CaseGrade]
        | tuple[EvalCase, FinalResponse, Sequence[TraceStep], Sequence[EvidenceItem]]
    ],
    *,
    receipts_dir: Path | None = None,
    k: int = 5,
) -> TaxonomySummary:
    """Aggregate 7-layer error diagnoses and domain sub-metrics over dev execution records."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    normalized = [_normalize_taxonomy_record(rec) for rec in records]
    for rec in normalized:
        assert_allowed_taxonomy_case(rec.case)

    diagnoses: list[CaseErrorDiagnosis] = []
    legal_recalls: list[float] = []
    by_family_diags: dict[str, list[CaseErrorDiagnosis]] = defaultdict(list)
    by_tag_diags: dict[str, list[CaseErrorDiagnosis]] = defaultdict(list)
    splits_seen: set[str] = set()

    for rec in normalized:
        splits_seen.add(rec.case.split)
        grade = (
            rec.grade
            if rec.grade is not None
            else grade_case(rec.case, rec.response, rec.trace, rec.evidence)
        )
        diag = classify_case_error(rec.case, rec.response, rec.trace, rec.evidence, grade)
        diagnoses.append(diag)
        by_family_diags[diag.scenario_family].append(diag)
        for tag in diag.difficulty_tags:
            by_tag_diags[tag].append(diag)

        recall = compute_legal_recall_at_k(rec.case, rec.evidence, k=k)
        if recall is not None:
            legal_recalls.append(recall)

    total_cases = len(diagnoses)
    layer_counts: dict[ErrorLayer, int] = {layer: 0 for layer in ERROR_LAYER_ORDER}
    for diag in diagnoses:
        layer_counts[diag.layer] += 1

    passed_cases = layer_counts["none"]
    failed_cases = total_cases - passed_cases
    layer_rates: dict[ErrorLayer, float] = {
        layer: (layer_counts[layer] / total_cases) if total_cases > 0 else 0.0
        for layer in ERROR_LAYER_ORDER
    }
    by_layer: dict[ErrorLayer, LayerStat] = {
        layer: LayerStat(
            layer=layer,
            count=layer_counts[layer],
            rate=layer_rates[layer],
            failure_share=(
                (layer_counts[layer] / failed_cases)
                if layer != "none" and failed_cases > 0
                else 0.0
            ),
        )
        for layer in ERROR_LAYER_ORDER
    }

    ordered_families = [f for f in _FAMILY_ORDER if f in by_family_diags] + sorted(
        f for f in by_family_diags if f not in set(_FAMILY_ORDER)
    )
    by_family = {fam: _build_slice_summary(fam, by_family_diags[fam]) for fam in ordered_families}

    ordered_tags = [t for t in _DIFFICULTY_TAG_ORDER if t in by_tag_diags] + sorted(
        t for t in by_tag_diags if t not in set(_DIFFICULTY_TAG_ORDER)
    )
    by_difficulty_tag = {tag: _build_slice_summary(tag, by_tag_diags[tag]) for tag in ordered_tags}

    mean_legal_recall = math.fsum(legal_recalls) / len(legal_recalls) if legal_recalls else None
    receipt_accuracy = (
        compute_receipt_field_accuracy(normalized, receipts_dir) if receipts_dir is not None else {}
    )
    resolved_split = "+".join(sorted(splits_seen)) if splits_seen else "unknown"

    return TaxonomySummary(
        split=resolved_split,
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        task_success_rate=(passed_cases / total_cases) if total_cases > 0 else 0.0,
        recall_k=k,
        layer_counts=layer_counts,
        layer_rates=layer_rates,
        by_layer=by_layer,
        by_family=by_family,
        by_difficulty_tag=by_difficulty_tag,
        legal_recall_cases=len(legal_recalls),
        mean_legal_recall_at_k=mean_legal_recall,
        receipt_field_accuracy=receipt_accuracy,
        diagnoses=diagnoses,
    )


def _fmt_pct_from_frac(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def render_taxonomy_json(summary: TaxonomySummary) -> str:
    """Render deterministic UTF-8 JSON for a ``TaxonomySummary``."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        **summary.model_dump(mode="json"),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def render_taxonomy_markdown(summary: TaxonomySummary) -> str:
    """Render a structured GitHub-Flavored Markdown report for a ``TaxonomySummary``."""
    recall_str = (
        f"{_fmt_pct_from_frac(summary.mean_legal_recall_at_k)} (n={summary.legal_recall_cases})"
        if summary.mean_legal_recall_at_k is not None
        else "n/a (0 cases with expected_articles)"
    )

    lines: list[str] = [
        "# EvidenceRoute Error Taxonomy Report",
        "",
        "## Overview",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Split | `{summary.split}` |",
        f"| Total Cases | {summary.total_cases} |",
        f"| Passed (`none`) | {summary.passed_cases} |",
        f"| Failed | {summary.failed_cases} |",
        f"| Task Success Rate | {_fmt_pct_from_frac(summary.task_success_rate)} |",
        f"| Mean Legal Recall@{summary.recall_k} | {recall_str} |",
        "",
        "## 7-Layer Error Breakdown",
        "",
        "| Layer | Count | Rate (% of All) | Failure Share (% of Failed) |",
        "| --- | ---: | ---: | ---: |",
    ]

    for layer in ERROR_LAYER_ORDER:
        stat = summary.by_layer[layer]
        share_cell = "—" if layer == "none" else _fmt_pct_from_frac(stat.failure_share)
        lines.append(
            f"| `{layer}` | {stat.count} | {_fmt_pct_from_frac(stat.rate)} | {share_cell} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Scenario Family",
            "",
            (
                "| Scenario Family | Cases | Pass | Success Rate | "
                "route | decompose | retrieve | extract | policy | render | grader |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for fam, s in summary.by_family.items():
        layer_cells = " | ".join(str(s.layer_counts[layer]) for layer in FAILURE_LAYER_ORDER)
        lines.append(
            f"| `{fam}` | {s.n_cases} | {s.task_success_count} | "
            f"{_fmt_pct_from_frac(s.task_success_rate)} | {layer_cells} |"
        )

    lines.extend(["", "## Breakdown by Difficulty Tag", ""])
    if summary.by_difficulty_tag:
        lines.extend(
            [
                (
                    "| Difficulty Tag | Cases | Pass | Success Rate | "
                    "route | decompose | retrieve | extract | policy | render | grader |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for tag, s in summary.by_difficulty_tag.items():
            layer_cells = " | ".join(str(s.layer_counts[layer]) for layer in FAILURE_LAYER_ORDER)
            lines.append(
                f"| `{tag}` | {s.n_cases} | {s.task_success_count} | "
                f"{_fmt_pct_from_frac(s.task_success_rate)} | {layer_cells} |"
            )
    else:
        lines.append("_No difficulty tags present in this dataset slice._")

    lines.extend(
        [
            "",
            "## Domain Sub-Metrics (Independent of Task Success)",
            "",
            f"- **Legal Recall@{summary.recall_k}:** {recall_str}",
        ]
    )

    if summary.receipt_field_accuracy:
        lines.extend(
            [
                "",
                "### Receipt Per-Field & Mismatch Accuracy",
                "",
                "| Field / Check | Matched | Total | Accuracy |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for key, item in summary.receipt_field_accuracy.items():
            lines.append(
                f"| `{key}` | {item.matched} | {item.total} | {_fmt_pct_from_frac(item.accuracy)} |"
            )

    lines.extend(["", "## Failed Case Diagnoses", ""])
    failed_diags = [d for d in summary.diagnoses if d.layer != "none"]
    if failed_diags:
        lines.extend(
            [
                "| Case ID | Family | Difficulty Tags | Layer | Sub-Reason | Evidence Refs |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for diag in failed_diags:
            tags_str = (
                ", ".join(f"`{t}`" for t in diag.difficulty_tags) if diag.difficulty_tags else "—"
            )
            refs_str = (
                ", ".join(f"`{r}`" for r in diag.evidence_refs[:6]) if diag.evidence_refs else "—"
            )
            lines.append(
                f"| `{diag.case_id}` | `{diag.scenario_family}` | {tags_str} | "
                f"`{diag.layer}` | `{diag.sub_reason}` | {refs_str} |"
            )
    else:
        lines.append("_All evaluated cases passed (`layer = none`)._")

    lines.append("")
    return "\n".join(lines)


def _extract_result_entries(
    results_path: Path,
    *,
    variant: str | None = None,
) -> list[dict[str, Any]]:
    raw_bytes = results_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{results_path}: UTF-8 BOM is forbidden; save as UTF-8 without BOM.")
    text = raw_bytes.decode("utf-8").strip()
    if not text:
        return []

    if results_path.suffix.lower() == ".jsonl":
        entries: list[dict[str, Any]] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f"{results_path}:{line_no}: expected JSON object per line.")
            entries.append(parsed)
    else:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            entries = [e for e in parsed if isinstance(e, dict)]
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("records_by_variant"), dict):
                by_var: dict[str, Any] = parsed["records_by_variant"]
                if variant is not None:
                    if variant not in by_var:
                        raise ValueError(
                            f"Variant {variant!r} not found in {results_path}; "
                            f"available: {sorted(by_var.keys())}."
                        )
                    selected = by_var[variant]
                elif "M" in by_var:
                    selected = by_var["M"]
                else:
                    first_key = next(iter(by_var))
                    selected = by_var[first_key]
                if not isinstance(selected, list):
                    raise ValueError(f"{results_path}: records_by_variant entry must be a list.")
                entries = [e for e in selected if isinstance(e, dict)]
            elif isinstance(parsed.get("records"), list):
                entries = [e for e in parsed["records"] if isinstance(e, dict)]
            elif isinstance(parsed.get("results"), list):
                entries = [e for e in parsed["results"] if isinstance(e, dict)]
            elif isinstance(parsed.get("results"), dict):
                entries = [
                    {"case_id": cid, **val}
                    for cid, val in parsed["results"].items()
                    if isinstance(val, dict)
                ]
            else:
                entries = [
                    {"case_id": cid, **val} for cid, val in parsed.items() if isinstance(val, dict)
                ]
        else:
            raise ValueError(f"{results_path}: unsupported top-level JSON structure.")

    if variant is not None:
        filtered = [e for e in entries if e.get("variant") is None or e.get("variant") == variant]
        if any(e.get("variant") is not None for e in entries):
            entries = [e for e in entries if e.get("variant") == variant]
        else:
            entries = filtered

    return entries


def load_taxonomy_records(
    dataset_path: Path,
    results_path: Path,
    *,
    variant: str | None = None,
) -> list[TaxonomyCaseRecord]:
    """Load dev dataset cases and paired execution results while enforcing sealed-split guards."""
    assert_allowed_taxonomy_path(dataset_path)
    assert_allowed_taxonomy_path(results_path)

    cases = load_eval_cases(dataset_path)
    if not cases:
        raise ValueError(f"Dataset {dataset_path} contains no cases.")
    for case in cases:
        assert_allowed_taxonomy_case(case)

    entries = _extract_result_entries(results_path, variant=variant)
    entries_by_id: dict[str, dict[str, Any]] = {}
    for entry in entries:
        raw_cid = entry.get("case_id")
        if raw_cid is None and isinstance(entry.get("case"), dict):
            raw_cid = entry["case"].get("case_id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise ValueError(f"{results_path}: result entry is missing 'case_id'.")
        entries_by_id[raw_cid] = entry

    records: list[TaxonomyCaseRecord] = []
    for case in cases:
        entry = entries_by_id.get(case.case_id)
        if entry is None:
            raise KeyError(
                f"Missing execution result for case_id={case.case_id!r} in {results_path}."
            )
        raw_response = entry.get("response")
        if raw_response is None:
            raise ValueError(f"{case.case_id}: result entry is missing 'response'.")
        response = FinalResponse.model_validate(raw_response)

        raw_trace = entry.get("trace", [])
        trace = [TraceStep.model_validate(s) for s in raw_trace]

        raw_evidence = entry.get("evidence", entry.get("evidence_store", []))
        evidence = [EvidenceItem.model_validate(e) for e in raw_evidence]

        raw_grade = entry.get("grade")
        grade = CaseGrade.model_validate(raw_grade) if raw_grade is not None else None

        raw_warnings = entry.get("tool_warnings", entry.get("warnings", []))
        tool_warnings = [str(w) for w in raw_warnings] if isinstance(raw_warnings, list) else []

        records.append(
            TaxonomyCaseRecord(
                case=case,
                response=response,
                trace=trace,
                evidence=evidence,
                grade=grade,
                tool_warnings=tool_warnings,
            )
        )

    return records


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout and stderr to UTF-8 for Windows PowerShell 5.1 safety."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                continue


def _write_utf8_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m eval.taxonomy``."""
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m eval.taxonomy",
        description=(
            "Run 7-layer error taxonomy and dev domain sub-metrics on dev/dev_tune/dev_check "
            "evaluation results (sealed test splits are strictly refused)."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to dev/dev_tune/dev_check eval dataset JSONL.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Path to execution results JSON or JSONL file.",
    )
    parser.add_argument(
        "--receipts-dir",
        type=Path,
        default=None,
        help=(
            f"Directory of synthetic receipt fixtures (default: {DEFAULT_RECEIPTS_DIR.as_posix()})."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Top-k cutoff for legal Recall@k (default: 5).",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Optional variant filter (e.g. M, S, K) for multi-variant results JSON/JSONL.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for UTF-8 JSON taxonomy report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output path for UTF-8 Markdown taxonomy report.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        # Enforce sealed-split path guard BEFORE touching disk.
        assert_allowed_taxonomy_path(args.dataset)
        assert_allowed_taxonomy_path(args.results)

        receipts_dir: Path | None
        if args.receipts_dir is not None:
            if not args.receipts_dir.is_dir():
                raise FileNotFoundError(f"Receipts directory not found: {args.receipts_dir}")
            receipts_dir = args.receipts_dir
        else:
            default_dir = _repo_root() / DEFAULT_RECEIPTS_DIR
            receipts_dir = default_dir if default_dir.is_dir() else None

        records = load_taxonomy_records(
            args.dataset,
            args.results,
            variant=args.variant,
        )
        summary = build_taxonomy_summary(records, receipts_dir=receipts_dir, k=args.k)
        json_out = render_taxonomy_json(summary)
        md_out = render_taxonomy_markdown(summary)

        if args.output_json is not None:
            _write_utf8_lf(args.output_json, json_out)
        if args.output_md is not None:
            _write_utf8_lf(args.output_md, md_out)
    except Exception as exc:
        print(f"TAXONOMY FAILED: {exc}", file=sys.stderr)
        return 1

    layer_brief = ", ".join(
        f"{layer}={summary.layer_counts[layer]}"
        for layer in FAILURE_LAYER_ORDER
        if summary.layer_counts[layer] > 0
    )
    recall_brief = (
        f"{summary.mean_legal_recall_at_k * 100.0:.2f}%"
        if summary.mean_legal_recall_at_k is not None
        else "n/a"
    )
    print(
        f"EvidenceRoute Taxonomy ({summary.split}): "
        f"pass={summary.passed_cases}/{summary.total_cases} "
        f"({summary.task_success_rate * 100.0:.2f}%), "
        f"failures=[{layer_brief or 'none'}], "
        f"legal_recall@{summary.recall_k}={recall_brief}"
    )
    return 0


__all__ = [
    "ALLOWED_TAXONOMY_SPLITS",
    "CaseErrorDiagnosis",
    "DEFAULT_RECEIPTS_DIR",
    "ERROR_LAYER_ORDER",
    "FAILURE_LAYER_ORDER",
    "LayerStat",
    "ReceiptFieldAccuracy",
    "SEALED_SPLITS",
    "SliceTaxonomySummary",
    "TaxonomyCaseRecord",
    "TaxonomySummary",
    "assert_allowed_taxonomy_case",
    "assert_allowed_taxonomy_path",
    "build_taxonomy_summary",
    "classify_case_error",
    "compute_legal_recall_at_k",
    "compute_receipt_field_accuracy",
    "is_sealed_taxonomy_path",
    "load_taxonomy_records",
    "main",
    "normalize_article_ref",
    "render_taxonomy_json",
    "render_taxonomy_markdown",
]


if __name__ == "__main__":
    raise SystemExit(main())
