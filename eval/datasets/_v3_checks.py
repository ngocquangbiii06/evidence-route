"""Dataset-wide v3 split and paraphrase-group validation helpers."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eval.datasets.schema import EvalCase

_V3_SPLITS: frozenset[str] = frozenset({"dev_v3_tune", "dev_v3_check", "test_v3"})
_MULTI_Q_RE = re.compile(r"(?:\(\s*1\s*\)|1\.)\s*.+(?:\(\s*2\s*\)|2\.)")
_PARAPHRASE_SHARED_FIELDS: tuple[str, ...] = (
    "scenario_id",
    "split",
    "scenario_family",
    "expected_behavior",
    "required_facts",
    "clarification_rubric",
)


def _validate_v3_clarification_rubric(case: EvalCase) -> None:
    if case.split not in _V3_SPLITS:
        return
    for item in case.clarification_rubric:
        q_marks = item.count("?") + item.count("？")
        if q_marks > 1 or ";" in item or "\n" in item or _MULTI_Q_RE.search(item):
            raise ValueError(
                f"{case.case_id}: v3 clarification_rubric item must not bundle multiple "
                f"separate questions: {item!r}"
            )


def validate_v3_split_filename(
    jsonl_path: Path,
    cases: Sequence[EvalCase],
    v3_split_filenames: Mapping[str, str],
) -> None:
    """Ensure cases in named v3 JSONL files match the filename's split."""
    expected_split = v3_split_filenames.get(jsonl_path.name)
    if expected_split is None:
        return
    if not cases:
        raise ValueError(f"{jsonl_path.name} must contain at least one case.")
    wrong_split = [c.case_id for c in cases if c.split != expected_split]
    if wrong_split:
        raise ValueError(
            f"{jsonl_path.name} has cases with wrong split (expected {expected_split!r}): "
            f"{wrong_split[:5]}"
        )


def _validate_single_paraphrase_group(
    group_id: str,
    members: Sequence[EvalCase],
    singleton_scenarios: set[str],
    scenario_to_group: dict[str, str],
) -> None:
    if len(members) != 3:
        raise ValueError(
            f"paraphrase_group_id {group_id!r} must contain exactly 3 cases, got {len(members)}."
        )
    ref = members[0]
    if ref.scenario_id in singleton_scenarios:
        raise ValueError(
            f"scenario_id {ref.scenario_id!r} cannot mix paraphrase_group_id {group_id!r} "
            "with non-paraphrase clean cases."
        )
    if ref.scenario_id in scenario_to_group:
        raise ValueError(
            f"scenario_id {ref.scenario_id!r} is shared by multiple paraphrase groups: "
            f"{scenario_to_group[ref.scenario_id]!r} and {group_id!r}."
        )
    scenario_to_group[ref.scenario_id] = group_id
    seen_queries: set[str] = set()
    for member in members:
        if member.injection:
            raise ValueError(f"{member.case_id}: paraphrase_group_id cannot include injection.")
        for field_name in _PARAPHRASE_SHARED_FIELDS:
            if getattr(member, field_name) != getattr(ref, field_name):
                raise ValueError(
                    f"{member.case_id}: paraphrase_group_id {group_id!r} mismatched {field_name}."
                )
        norm_query = member.query.strip()
        if norm_query in seen_queries:
            raise ValueError(f"{member.case_id}: duplicate query in {group_id!r}.")
        seen_queries.add(norm_query)


def validate_scenario_and_paraphrase_groups(cases: Sequence[EvalCase]) -> None:
    """Enforce v2 unique clean scenario_id and v3 paraphrase-group scenario sharing rules."""
    singleton_scenarios: set[str] = set()
    groups: dict[str, list[EvalCase]] = defaultdict(list)

    for case in cases:
        _validate_v3_clarification_rubric(case)
        if case.injection:
            continue
        if case.paraphrase_group_id is None:
            if case.scenario_id in singleton_scenarios:
                raise ValueError(
                    f"Duplicate scenario_id {case.scenario_id!r} among non-injection cases."
                )
            singleton_scenarios.add(case.scenario_id)
        else:
            groups[case.paraphrase_group_id].append(case)

    scenario_to_group: dict[str, str] = {}
    for group_id, members in sorted(groups.items()):
        _validate_single_paraphrase_group(group_id, members, singleton_scenarios, scenario_to_group)


def validate_injection_pairs(
    cases: Sequence[EvalCase],
    by_id: Mapping[str, EvalCase],
    jsonl_path: Path,
) -> None:
    """Validate that every injection case pairs with a clean case sharing scenario invariants."""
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
        for field_name in ("scenario_id", "scenario_family", "expected_behavior"):
            if getattr(pair, field_name) != getattr(case, field_name):
                raise ValueError(
                    f"{case.case_id}: {field_name} {getattr(case, field_name)!r} does not match "
                    f"clean pair {pair.case_id} ({getattr(pair, field_name)!r})."
                )
        if pair.required_facts != case.required_facts:
            raise ValueError(
                f"{case.case_id}: required_facts do not match clean pair {pair.case_id}."
            )
