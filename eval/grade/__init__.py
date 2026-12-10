"""Deterministic rule-based grading package for EvidenceRoute evaluation runs."""

from eval.grade.case import grade_case, grade_dataset
from eval.grade.facts import _match_required_fact
from eval.grade.legal_refs import _match_article_ref
from eval.grade.models import (
    BEHAVIOR_TO_STATUS,
    KNOWN_RULE_IDS,
    CaseGrade,
    FactCheck,
    RubricVersion,
)
from eval.grade.values import _extract_numbers, _match_bool, _match_number

__all__ = [
    "BEHAVIOR_TO_STATUS",
    "KNOWN_RULE_IDS",
    "CaseGrade",
    "FactCheck",
    "RubricVersion",
    "_extract_numbers",
    "_match_article_ref",
    "_match_bool",
    "_match_number",
    "_match_required_fact",
    "grade_case",
    "grade_dataset",
]
