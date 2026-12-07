"""Blind human adjudication resolution, summary stats, and application."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from eval._report_parts.models import BlindAdjudicationKey, HumanAdjudication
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
