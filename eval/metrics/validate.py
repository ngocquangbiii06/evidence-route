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
    variant: str,
    records: Sequence[CaseExecutionRecord],
) -> tuple[dict[tuple[int, str], CaseExecutionRecord], set[str], set[int]]:
    if not records:
        raise ValueError(f"Variant {variant!r} must contain at least one CaseExecutionRecord.")

    by_key: dict[tuple[int, str], CaseExecutionRecord] = {}
    cases_per_run: dict[int, set[str]] = defaultdict(set)
    for rec in records:
        key = (rec.run_index, rec.case.case_id)
        if key in by_key:
            raise ValueError(
                f"Variant {variant!r} contains duplicate case_id {rec.case.case_id!r} "
                f"for run_index={rec.run_index}."
            )
        by_key[key] = rec
        cases_per_run[rec.run_index].add(rec.case.case_id)

    sorted_run_indices = sorted(cases_per_run.keys())
    first_run_cases = cases_per_run[sorted_run_indices[0]]
    for r_idx in sorted_run_indices[1:]:
        if cases_per_run[r_idx] != first_run_cases:
            missing = sorted(first_run_cases - cases_per_run[r_idx])
            extra = sorted(cases_per_run[r_idx] - first_run_cases)
            raise ValueError(
                f"Variant {variant!r} does not have consistent case_id coverage across "
                f"run_index={sorted_run_indices[0]} and run_index={r_idx} "
                f"(missing={missing[:5]}, extra={extra[:5]})."
            )

    return by_key, set(first_run_cases), set(sorted_run_indices)


def _validate_cross_variant_coverage(
    indexed_by_variant: Mapping[str, Mapping[tuple[int, str], CaseExecutionRecord]],
    case_ids_by_variant: Mapping[str, set[str]],
    ref_variant: str,
) -> tuple[set[str], set[tuple[int, str]]]:
    ref_case_ids = case_ids_by_variant[ref_variant]
    ref_keys = set(indexed_by_variant[ref_variant].keys())
    for variant, by_key in indexed_by_variant.items():
        if case_ids_by_variant[variant] != ref_case_ids:
            missing = sorted(ref_case_ids - case_ids_by_variant[variant])
            extra = sorted(case_ids_by_variant[variant] - ref_case_ids)
            raise ValueError(
                f"Variant {variant!r} case_id set does not match {ref_variant!r} "
                f"(missing={missing[:5]}, extra={extra[:5]})."
            )
        if set(by_key.keys()) != ref_keys:
            missing_k = sorted(ref_keys - set(by_key.keys()))
            extra_k = sorted(set(by_key.keys()) - ref_keys)
            raise ValueError(
                f"Variant {variant!r} (run_index, case_id) coverage does not match "
                f"{ref_variant!r} (missing={missing_k[:5]}, extra={extra_k[:5]})."
            )
    return ref_case_ids, ref_keys


def _validate_run_injection_pairs(
    variant: str,
    r_idx: int,
    run_cases: Mapping[str, EvalCase],
) -> None:
    for cid in sorted(run_cases.keys()):
        case = run_cases[cid]
        if not case.injection or case.clean_pair_id is None:
            continue
        clean_pair = run_cases.get(case.clean_pair_id)
        if clean_pair is None:
            continue
        if clean_pair.injection:
            raise ValueError(
                f"Variant {variant!r} run_index={r_idx}: injection case "
                f"{case.case_id!r} references clean_pair_id "
                f"{clean_pair.case_id!r} which is itself an injection case."
            )
        if clean_pair.scenario_id != case.scenario_id:
            raise ValueError(
                f"Variant {variant!r} run_index={r_idx}: injection case "
                f"{case.case_id!r} has scenario_id {case.scenario_id!r} "
                f"!= clean pair {clean_pair.case_id!r} scenario_id "
                f"{clean_pair.scenario_id!r}."
            )


def _validate_case_metadata_alignment(
    variant: str,
    ref_variant: str,
    rec: CaseExecutionRecord,
    ref: CaseExecutionRecord,
) -> None:
    cid = rec.case.case_id
    for field_name in (
        "scenario_id",
        "paraphrase_group_id",
        "scenario_family",
        "expected_behavior",
        "injection",
        "clean_pair_id",
    ):
        rec_val = getattr(rec.case, field_name)
        ref_val = getattr(ref.case, field_name)
        if rec_val != ref_val:
            raise ValueError(
                f"Variant {variant!r} case {cid!r} has {field_name} "
                f"{rec_val!r} != {ref_variant!r} {field_name} {ref_val!r}."
            )


def _index_and_validate_runs(
    runs_by_variant: Mapping[str, Sequence[CaseExecutionRecord]],
) -> tuple[dict[str, list[CaseExecutionRecord]], tuple[str, ...], str, str, int]:
    if not runs_by_variant:
        raise ValueError("runs_by_variant must contain at least one system variant.")

    variant_order, suite_version, ref_variant = _resolve_variant_mode(set(runs_by_variant.keys()))

    indexed_by_variant: dict[str, dict[tuple[int, str], CaseExecutionRecord]] = {}
    case_ids_by_variant: dict[str, set[str]] = {}
    run_indices_by_variant: dict[str, set[int]] = {}
    for variant in variant_order:
        if variant in runs_by_variant:
            by_key, case_ids, run_indices = _index_single_variant(variant, runs_by_variant[variant])
            indexed_by_variant[variant] = by_key
            case_ids_by_variant[variant] = case_ids
            run_indices_by_variant[variant] = run_indices

    ref_case_ids, ref_keys = _validate_cross_variant_coverage(
        indexed_by_variant, case_ids_by_variant, ref_variant
    )
    ordered_keys = sorted(ref_keys)
    ref_by_key = indexed_by_variant[ref_variant]
    ref_first_run = min(run_indices_by_variant[ref_variant])

    aligned: dict[str, list[CaseExecutionRecord]] = {}
    for variant, by_key in indexed_by_variant.items():
        for r_idx in sorted(run_indices_by_variant[variant]):
            run_cases = {cid: by_key[(r_idx, cid)].case for cid in ref_case_ids}
            _validate_run_injection_pairs(variant, r_idx, run_cases)

        ordered_recs: list[CaseExecutionRecord] = []
        for r_idx, cid in ordered_keys:
            rec = by_key[(r_idx, cid)]
            _validate_case_metadata_alignment(
                variant, ref_variant, rec, ref_by_key[(ref_first_run, cid)]
            )
            ordered_recs.append(rec)
        aligned[variant] = ordered_recs

    return (
        aligned,
        variant_order,
        suite_version,
        ref_variant,
        len(run_indices_by_variant[ref_variant]),
    )
