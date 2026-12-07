"""Blind human adjudication resolution, summary stats, and application."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from eval._report_parts.adjudication_recompute import (
    recompute_confirmatory_comparisons,
    recompute_paired_and_holm,
    recompute_variant_system_stats,
    reconstruct_exec_outcomes,
)
from eval._report_parts.models import (
    BlindAdjudicationKey,
    HumanAdjudication,
    is_v2_metrics,
    parse_execution_records,
)
from eval._report_parts.verdicts import (
    cluster_hypothesis_verdict,
    primary_verdict,
    v2_primary_verdict,
)
from eval.metrics import BenchmarkMetrics, CaseExecutionRecord, compute_benchmark_metrics

ResolvedAdjudication = tuple[str, int, str, str | None, str | None, bool, bool]


def normalize_key_map(
    raw_key_map: Mapping[str, Any] | None,
) -> dict[str, BlindAdjudicationKey]:
    if not raw_key_map:
        return {}
    normalized: dict[str, BlindAdjudicationKey] = {}
    for item_id, entry in raw_key_map.items():
        if isinstance(entry, BlindAdjudicationKey):
            normalized[item_id] = entry
        elif isinstance(entry, Mapping):
            payload = dict(entry)
            payload.setdefault("item_id", item_id)
            normalized[item_id] = BlindAdjudicationKey.model_validate(payload)
        else:
            raise ValueError(f"Invalid key_map entry for {item_id!r}: {type(entry).__name__}.")
    return normalized


def _resolve_from_key_entry(
    adj: HumanAdjudication,
    key_entry: BlindAdjudicationKey,
) -> ResolvedAdjudication:
    if adj.variant is not None and adj.variant != key_entry.variant:
        raise ValueError(
            f"Adjudication {adj.item_id!r} variant {adj.variant!r} conflicts with "
            f"key_map variant {key_entry.variant!r}."
        )
    if adj.case_id is not None and adj.case_id != key_entry.case_id:
        raise ValueError(
            f"Adjudication {adj.item_id!r} case_id {adj.case_id!r} conflicts with "
            f"key_map case_id {key_entry.case_id!r}."
        )
    return (
        key_entry.variant,
        key_entry.run_index,
        key_entry.case_id,
        key_entry.scenario_id,
        key_entry.scenario_family,
        key_entry.auto_task_success,
        adj.human_task_success,
    )


def _resolve_explicit_adjudication(
    adj: HumanAdjudication,
    auto_metrics_model: BenchmarkMetrics,
) -> ResolvedAdjudication:
    if not adj.variant or not adj.case_id:
        raise ValueError(
            f"Adjudication {adj.item_id!r} requires key_map entry or explicit "
            "'variant' and 'case_id'."
        )
    if adj.auto_task_success is not None:
        auto_ts = adj.auto_task_success
    else:
        sys_auto = auto_metrics_model.systems.get(adj.variant)
        if (
            sys_auto is not None
            and sys_auto.n_runs == 1
            and adj.case_id in sys_auto.per_case_success_rate
        ):
            auto_ts = sys_auto.per_case_success_rate[adj.case_id] >= 0.5
        else:
            raise ValueError(
                f"Adjudication {adj.item_id!r} missing 'auto_task_success' and no "
                "key_map entry was provided."
            )
    return (
        adj.variant,
        adj.run_index,
        adj.case_id,
        adj.scenario_id,
        adj.scenario_family,
        auto_ts,
        adj.human_task_success,
    )


def resolve_adjudications(
    adjudications: Sequence[HumanAdjudication | Mapping[str, Any]],
    effective_key_map: Mapping[str, BlindAdjudicationKey],
    auto_metrics_model: BenchmarkMetrics,
) -> list[ResolvedAdjudication]:
    seen_item_ids: set[str] = set()
    seen_targets: set[tuple[str, int, str]] = set()
    resolved: list[ResolvedAdjudication] = []

    for raw_adj in adjudications:
        adj = (
            raw_adj
            if isinstance(raw_adj, HumanAdjudication)
            else HumanAdjudication.model_validate(raw_adj)
        )
        if adj.item_id in seen_item_ids:
            raise ValueError(f"Duplicate item_id {adj.item_id!r} in adjudications.")
        seen_item_ids.add(adj.item_id)

        key_entry = effective_key_map.get(adj.item_id)
        item = (
            _resolve_from_key_entry(adj, key_entry)
            if key_entry is not None
            else _resolve_explicit_adjudication(adj, auto_metrics_model)
        )
        variant, run_index, case_id = item[0], item[1], item[2]
        if variant not in auto_metrics_model.systems:
            raise ValueError(
                f"Adjudication {adj.item_id!r} references unknown variant {variant!r}."
            )
        target_key = (variant, run_index, case_id)
        if target_key in seen_targets:
            raise ValueError(
                f"Duplicate adjudication targeting variant={variant!r}, run_index={run_index}, "
                f"case_id={case_id!r}."
            )
        seen_targets.add(target_key)
        resolved.append(item)
    return resolved


def summarize_adjudications(resolved: Sequence[ResolvedAdjudication]) -> dict[str, Any]:
    total_adjudicated = len(resolved)
    overrides_count = 0
    agreement_count = 0
    by_variant_stats: dict[str, dict[str, int]] = {}
    for variant, _r_idx, _cid, _sid, _fam, auto_ts, human_ts in resolved:
        v_stats = by_variant_stats.setdefault(
            variant,
            {"adjudicated": 0, "overrides": 0, "flipped_to_pass": 0, "flipped_to_fail": 0},
        )
        v_stats["adjudicated"] += 1
        if human_ts == auto_ts:
            agreement_count += 1
        else:
            overrides_count += 1
            v_stats["overrides"] += 1
            if human_ts:
                v_stats["flipped_to_pass"] += 1
            else:
                v_stats["flipped_to_fail"] += 1

    agreement_rate_pct = (
        (agreement_count / total_adjudicated) * 100.0 if total_adjudicated > 0 else 100.0
    )
    return {
        "total_adjudicated": total_adjudicated,
        "overrides_count": overrides_count,
        "agreement_count": agreement_count,
        "agreement_rate_pct": agreement_rate_pct,
        "by_variant": by_variant_stats,
    }


def recompute_metrics_from_records(
    effective_records: Mapping[str, Sequence[CaseExecutionRecord]],
    resolved: Sequence[ResolvedAdjudication],
    auto_metrics_model: BenchmarkMetrics,
    *,
    bootstrap_resamples: int,
    seed: int,
) -> BenchmarkMetrics:
    overrides_by_key: dict[tuple[str, int, str], bool] = {
        (variant, r_idx, cid): human_ts
        for variant, r_idx, cid, _sid, _fam, _auto_ts, human_ts in resolved
    }
    updated_records: dict[str, list[CaseExecutionRecord]] = {}
    for variant, recs in effective_records.items():
        adj_recs: list[CaseExecutionRecord] = []
        for rec in recs:
            override = overrides_by_key.get((variant, rec.run_index, rec.case.case_id))
            if override is not None and override != rec.grade.task_success:
                new_grade = rec.grade.model_copy(update={"task_success": override})
                adj_recs.append(rec.model_copy(update={"grade": new_grade}))
            else:
                adj_recs.append(rec)
        updated_records[variant] = adj_recs

    return compute_benchmark_metrics(
        updated_records,
        dataset_name=auto_metrics_model.dataset_name,
        split=auto_metrics_model.split,
        mode=auto_metrics_model.mode,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )


def _prepare_case_mappings(
    adj_dict: Mapping[str, Any],
    case_to_cluster: dict[str, str],
    case_to_family: dict[str, str],
) -> tuple[set[str], bool]:
    all_case_ids: set[str] = set()
    for sys_dict in adj_dict["systems"].values():
        per_case = sys_dict.get("per_case_success_rate")
        if not isinstance(per_case, dict) or not per_case:
            raise ValueError(
                "Cannot recompute adjudicated cluster statistics without "
                "per_case_success_rate coverage."
            )
        all_case_ids.update(per_case.keys())

    missing_clusters = sorted(cid for cid in all_case_ids if cid not in case_to_cluster)
    if missing_clusters:
        raise ValueError(
            "Cannot recompute adjudicated cluster statistics: missing case_to_cluster "
            f"mapping for {missing_clusters[:5]}."
        )

    for sys_dict in adj_dict["systems"].values():
        by_family = sys_dict.get("by_family")
        if isinstance(by_family, Mapping) and len(by_family) == 1:
            single_fam = str(next(iter(by_family.keys())))
            for cid in all_case_ids:
                case_to_family.setdefault(cid, single_fam)

    has_full_families = all(cid in case_to_family for cid in all_case_ids)
    has_family_stats = any(
        bool(sys_dict.get("by_family")) for sys_dict in adj_dict["systems"].values()
    ) or bool(adj_dict.get("family_m_vs_s"))
    if not has_full_families and has_family_stats:
        missing_families = sorted(cid for cid in all_case_ids if cid not in case_to_family)
        raise ValueError(
            "Cannot recompute adjudicated family statistics: missing case_to_family "
            f"mapping for {missing_families[:5]}."
        )
    return all_case_ids, has_full_families


def _build_known_auto_exec(
    effective_key_map: Mapping[str, BlindAdjudicationKey],
    resolved: Sequence[ResolvedAdjudication],
) -> dict[tuple[str, int, str], bool]:
    known: dict[tuple[str, int, str], bool] = {
        (entry.variant, entry.run_index, entry.case_id): entry.auto_task_success
        for entry in effective_key_map.values()
    }
    for variant, r_idx, cid, _sid, _fam, auto_ts, _human_ts in resolved:
        tkey = (variant, r_idx, cid)
        if tkey in known and known[tkey] != auto_ts:
            raise ValueError(
                f"Conflicting auto_task_success for {tkey!r}: "
                f"key_map={known[tkey]!r} != adjudication={auto_ts!r}."
            )
        known[tkey] = auto_ts
    return known


def _recompute_metrics_from_summary_dict(
    auto_metrics_model: BenchmarkMetrics,
    auto_metrics_dict: Mapping[str, Any],
    effective_key_map: Mapping[str, BlindAdjudicationKey],
    resolved: Sequence[ResolvedAdjudication],
    *,
    overrides_count: int,
    bootstrap_resamples: int,
    seed: int,
) -> BenchmarkMetrics:
    adj_dict = copy.deepcopy(dict(auto_metrics_dict))
    case_to_cluster = dict(auto_metrics_model.case_to_cluster)
    case_to_family = dict(auto_metrics_model.case_to_family)
    for entry in effective_key_map.values():
        case_to_cluster.setdefault(entry.case_id, entry.scenario_id)
        case_to_family.setdefault(entry.case_id, entry.scenario_family)
    for _v, _r_idx, cid, sid, fam, _auto_ts, _human_ts in resolved:
        if sid:
            case_to_cluster.setdefault(cid, sid)
        if fam:
            case_to_family.setdefault(cid, fam)

    if overrides_count == 0:
        return BenchmarkMetrics.model_validate(adj_dict)

    all_case_ids, has_full_families = _prepare_case_mappings(
        adj_dict, case_to_cluster, case_to_family
    )
    ordered_all_cids = sorted(all_case_ids)
    known_auto_exec = _build_known_auto_exec(effective_key_map, resolved)
    exec_outcomes = reconstruct_exec_outcomes(
        auto_metrics_model, all_case_ids, ordered_all_cids, known_auto_exec
    )
    for variant, r_idx, cid, _sid, _fam, _auto_ts, human_ts in resolved:
        if (r_idx, cid) not in exec_outcomes[variant]:
            raise ValueError(
                f"Adjudication target (variant={variant!r}, run_index={r_idx}, "
                f"case_id={cid!r}) is outside the evaluated run grid."
            )
        exec_outcomes[variant][(r_idx, cid)] = human_ts

    adj_dict["case_to_cluster"] = {cid: case_to_cluster[cid] for cid in ordered_all_cids}
    if has_full_families:
        adj_dict["case_to_family"] = {cid: case_to_family[cid] for cid in ordered_all_cids}

    modified_variants = {v for v, _, _, _, _, auto_ts, human_ts in resolved if human_ts != auto_ts}
    for variant in modified_variants:
        recompute_variant_system_stats(
            adj_dict["systems"][variant],
            exec_outcomes[variant],
            ordered_all_cids,
            case_to_cluster,
            case_to_family,
            has_full_families=has_full_families,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
    recompute_confirmatory_comparisons(adj_dict, bootstrap_resamples=bootstrap_resamples, seed=seed)
    recompute_paired_and_holm(
        adj_dict,
        exec_outcomes,
        ordered_all_cids,
        case_to_cluster,
        case_to_family,
        has_full_families=has_full_families,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    return BenchmarkMetrics.model_validate(adj_dict)


def apply_human_adjudications(
    report_payload: Mapping[str, Any],
    adjudications: Sequence[HumanAdjudication | Mapping[str, Any]],
    *,
    key_map: Mapping[str, Any] | None = None,
    records_by_variant: Mapping[str, Sequence[CaseExecutionRecord]] | None = None,
    bootstrap_resamples: int = 1_000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Apply blind human adjudications without overwriting automatic benchmark scores.

    Preserves ``"auto_metrics"`` (and ``"metrics"``) verbatim, and attaches
    ``"adjudicated_metrics"``, ``"adjudicated_primary_verdict"``, and
    ``"adjudication_summary"`` alongside them.
    """
    if "metrics" not in report_payload and "auto_metrics" not in report_payload:
        raise ValueError("report_payload must contain 'metrics' or 'auto_metrics'.")

    updated: dict[str, Any] = copy.deepcopy(dict(report_payload))
    raw_auto = (
        updated["auto_metrics"] if "auto_metrics" in updated else copy.deepcopy(updated["metrics"])
    )
    auto_metrics_model = BenchmarkMetrics.model_validate(raw_auto)
    auto_metrics_dict = auto_metrics_model.model_dump(mode="json")
    updated["auto_metrics"] = copy.deepcopy(auto_metrics_dict)
    if "metrics" not in updated:
        updated["metrics"] = copy.deepcopy(auto_metrics_dict)

    effective_key_map = normalize_key_map(
        key_map if key_map is not None else updated.get("adjudication_key_map")
    )
    resolved = resolve_adjudications(adjudications, effective_key_map, auto_metrics_model)
    adjudication_summary = summarize_adjudications(resolved)
    overrides_count = int(adjudication_summary["overrides_count"])

    effective_records = records_by_variant
    if effective_records is None and isinstance(updated.get("execution_records"), Mapping):
        effective_records = parse_execution_records(updated.get("execution_records"))

    if effective_records is not None:
        adjudicated_model = recompute_metrics_from_records(
            effective_records,
            resolved,
            auto_metrics_model,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
    else:
        adjudicated_model = _recompute_metrics_from_summary_dict(
            auto_metrics_model,
            auto_metrics_dict,
            effective_key_map,
            resolved,
            overrides_count=overrides_count,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )

    updated["adjudicated_metrics"] = adjudicated_model.model_dump(mode="json")
    updated["adjudication_summary"] = adjudication_summary
    is_v2_adj = is_v2_metrics(adjudicated_model)
    updated["adjudicated_primary_verdict"] = (
        v2_primary_verdict(adjudicated_model)
        if is_v2_adj
        else primary_verdict(adjudicated_model.primary_m_vs_s)
    )
    if adjudicated_model.confirmatory_comparisons:
        updated["adjudicated_confirmatory_verdicts"] = [
            cluster_hypothesis_verdict(comp) for comp in adjudicated_model.confirmatory_comparisons
        ]
    return updated
