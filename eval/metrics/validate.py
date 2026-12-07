"""Variant run indexing, alignment, and cross-variant consistency validation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from eval.datasets.schema import EvalCase
from eval.metrics.models import (
    _V1_VARIANT_ORDER,
    _V2_VARIANT_ORDER,
    _V3_VARIANT_ORDER,
    CaseExecutionRecord,
)


def _resolve_variant_mode(keys: set[str]) -> tuple[tuple[str, ...], str, str]:
    v1_set, v2_set, v3_set = set(_V1_VARIANT_ORDER), set(_V2_VARIANT_ORDER), set(_V3_VARIANT_ORDER)
    unknown = sorted(keys - (v1_set | v2_set | v3_set))
    if unknown:
        raise ValueError(
            f"Unsupported system variant(s): {unknown}. Allowed variants: "
            f"{list(_V1_VARIANT_ORDER)}, {list(_V2_VARIANT_ORDER)}, or {list(_V3_VARIANT_ORDER)}."
        )
    has_v1 = bool(keys & v1_set)
    has_v3_only = bool(keys & (v3_set - v2_set))
    has_v2_only = bool(keys & (v2_set - v3_set))
    if has_v1 and (has_v3_only or bool(keys & v2_set)):
        raise ValueError(f"Cannot mix v1 and v2/v3 system variants in one run: {sorted(keys)}.")
    if has_v3_only and has_v2_only:
        raise ValueError(f"Cannot mix v2 and v3 system variants in one run: {sorted(keys)}.")
    if has_v3_only:
        ref = "M_v3" if "M_v3" in keys else next(v for v in _V3_VARIANT_ORDER if v in keys)
        return _V3_VARIANT_ORDER, "v3", ref
    if not (keys & v2_set):
        for required in ("M", "S"):
            if required not in keys:
                raise ValueError(f"runs_by_variant must include required variant {required!r}.")
        return _V1_VARIANT_ORDER, "v1", "M"
    if "M_v2" not in keys:
        raise ValueError("runs_by_variant must include required variant 'M_v2'.")
    if len(keys) < 2:
        raise ValueError(
            "v2 runs_by_variant must include 'M_v2' and at least one comparison variant "
            "('S_v2', 'K_v2', or 'M_v1')."
        )
    return _V2_VARIANT_ORDER, "v2", "M_v2"


def _index_single_variant(
    variant: str, records: Sequence[CaseExecutionRecord]
) -> tuple[dict[tuple[int, str], CaseExecutionRecord], set[str], set[int]]:
    if not records:
        raise ValueError(f"Variant {variant!r} must contain at least one CaseExecutionRecord.")
    by_key: dict[tuple[int, str], CaseExecutionRecord] = {}
    cases_per_run: dict[int, set[str]] = defaultdict(set)
    for rec in records:
        key = (rec.run_index, rec.case.case_id)
        if key in by_key:
            raise ValueError(
                f"Variant {variant!r} duplicate case_id {rec.case.case_id!r} run {rec.run_index}."
            )
        by_key[key] = rec
        cases_per_run[rec.run_index].add(rec.case.case_id)
    run_ids = sorted(cases_per_run)
    first = cases_per_run[run_ids[0]]
    for r_idx in run_ids[1:]:
        if cases_per_run[r_idx] != first:
            miss = sorted(first - cases_per_run[r_idx])[:5]
            ext = sorted(cases_per_run[r_idx] - first)[:5]
            raise ValueError(
                f"Variant {variant!r} run {r_idx} not consistent (missing={miss}, extra={ext})."
            )
    return by_key, set(first), set(run_ids)


def _validate_cross_variant_coverage(
    indexed: Mapping[str, Mapping[tuple[int, str], CaseExecutionRecord]],
    case_ids: Mapping[str, set[str]],
    ref: str,
) -> tuple[set[str], set[tuple[int, str]]]:
    ref_cids, ref_keys = case_ids[ref], set(indexed[ref])
    for v, by_key in indexed.items():
        if case_ids[v] != ref_cids:
            m, e = sorted(ref_cids - case_ids[v])[:5], sorted(case_ids[v] - ref_cids)[:5]
            raise ValueError(f"{v!r} case_id set does not match {ref!r} (missing={m}, extra={e}).")
        if set(by_key) != ref_keys:
            m, e = sorted(ref_keys - set(by_key))[:5], sorted(set(by_key) - ref_keys)[:5]
            raise ValueError(f"{v!r} coverage does not match {ref!r} (missing={m}, extra={e}).")
    return ref_cids, ref_keys


def _validate_run_injection_pairs(
    variant: str, r_idx: int, run_cases: Mapping[str, EvalCase]
) -> None:
    for cid in sorted(run_cases):
        case = run_cases[cid]
        if not case.injection or case.clean_pair_id is None:
            continue
        pair = run_cases.get(case.clean_pair_id)
        if pair is None:
            continue
        if pair.injection:
            raise ValueError(f"{variant!r} r{r_idx}: clean_pair_id {pair.case_id!r} is injection.")
        if pair.scenario_id != case.scenario_id:
            raise ValueError(
                f"{variant!r} r{r_idx}: {case.case_id!r} scenario_id != {pair.scenario_id!r}."
            )


def _validate_case_metadata_alignment(
    variant: str, ref_variant: str, rec: CaseExecutionRecord, ref: CaseExecutionRecord
) -> None:
    for f in (
        "scenario_id",
        "paraphrase_group_id",
        "scenario_family",
        "expected_behavior",
        "injection",
        "clean_pair_id",
    ):
        if getattr(rec.case, f) != getattr(ref.case, f):
            raise ValueError(
                f"Variant {variant!r} case {rec.case.case_id!r} {f} != {ref_variant!r}."
            )


def _index_and_validate_runs(
    runs_by_variant: Mapping[str, Sequence[CaseExecutionRecord]],
) -> tuple[dict[str, list[CaseExecutionRecord]], tuple[str, ...], str, str, int]:
    if not runs_by_variant:
        raise ValueError("runs_by_variant must contain at least one system variant.")
    order, suite, ref = _resolve_variant_mode(set(runs_by_variant))
    indexed: dict[str, dict[tuple[int, str], CaseExecutionRecord]] = {}
    cids_map: dict[str, set[str]] = {}
    runs_map: dict[str, set[int]] = {}
    for v in order:
        if v in runs_by_variant:
            indexed[v], cids_map[v], runs_map[v] = _index_single_variant(v, runs_by_variant[v])
    ref_cids, ref_keys = _validate_cross_variant_coverage(indexed, cids_map, ref)
    ordered_keys, ref_by_key, ref_first = sorted(ref_keys), indexed[ref], min(runs_map[ref])
    aligned: dict[str, list[CaseExecutionRecord]] = {}
    for v, by_key in indexed.items():
        for r_idx in sorted(runs_map[v]):
            _validate_run_injection_pairs(v, r_idx, {c: by_key[(r_idx, c)].case for c in ref_cids})
        recs: list[CaseExecutionRecord] = []
        for r_idx, cid in ordered_keys:
            rec = by_key[(r_idx, cid)]
            _validate_case_metadata_alignment(v, ref, rec, ref_by_key[(ref_first, cid)])
            recs.append(rec)
        aligned[v] = recs
    return aligned, order, suite, ref, len(runs_map[ref])
