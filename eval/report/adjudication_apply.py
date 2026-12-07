"""Blind human adjudication resolution, summary stats, and application."""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from eval.metrics import (
    MULTI_SOURCE_FAMILIES,
    BenchmarkMetrics,
    CaseExecutionRecord,
    ClusterHypothesisComparison,
    compute_benchmark_metrics,
)
from eval.report.adjudication_recompute import (
    RecomputeContext,
    recompute_confirmatory_comparisons,
    recompute_paired_and_holm,
    recompute_variant_system_stats,
    reconstruct_exec_outcomes,
)
from eval.report.models import (
    PRIMARY_ALPHA,
    BlindAdjudicationKey,
    HumanAdjudication,
    clean_zero,
    is_v2_metrics,
    parse_execution_records,
)
from eval.report.verdicts import (
    cluster_hypothesis_verdict,
    is_v3_metrics,
    primary_verdict,
    v2_primary_verdict,
    validate_benchmark_metrics,
)
from eval.stats import (
    cluster_bootstrap_diff_ci,
    holm_bonferroni,
    paired_cluster_permutation_test,
)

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
    adj: HumanAdjudication, k: BlindAdjudicationKey
) -> ResolvedAdjudication:
    if adj.variant is not None and adj.variant != k.variant:
        raise ValueError(f"{adj.item_id!r} variant conflicts with key_map ({k.variant!r}).")
    if adj.case_id is not None and adj.case_id != k.case_id:
        raise ValueError(f"{adj.item_id!r} case_id conflicts with key_map ({k.case_id!r}).")
    return (
        k.variant,
        k.run_index,
        k.case_id,
        k.scenario_id,
        k.scenario_family,
        k.auto_task_success,
        adj.human_task_success,
    )


def _resolve_explicit_adjudication(
    adj: HumanAdjudication, auto_metrics_model: BenchmarkMetrics
) -> ResolvedAdjudication:
    if not adj.variant or not adj.case_id:
        raise ValueError(
            f"Adjudication {adj.item_id!r} requires key_map entry or explicit 'variant'/'case_id'."
        )
    auto_ts = adj.auto_task_success
    if auto_ts is None:
        sys_auto = auto_metrics_model.systems.get(adj.variant)
        if (
            sys_auto is not None
            and sys_auto.n_runs == 1
            and adj.case_id in sys_auto.per_case_success_rate
        ):
            auto_ts = sys_auto.per_case_success_rate[adj.case_id] >= 0.5
        else:
            raise ValueError(
                f"Adjudication {adj.item_id!r} missing 'auto_task_success' and no key_map entry."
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
    seen_ids: set[str] = set()
    seen_targets: set[tuple[str, int, str]] = set()
    resolved: list[ResolvedAdjudication] = []
    for raw_adj in adjudications:
        adj = (
            raw_adj
            if isinstance(raw_adj, HumanAdjudication)
            else HumanAdjudication.model_validate(raw_adj)
        )
        if adj.item_id in seen_ids:
            raise ValueError(f"Duplicate item_id {adj.item_id!r} in adjudications.")
        seen_ids.add(adj.item_id)
        k = effective_key_map.get(adj.item_id)
        item = (
            _resolve_from_key_entry(adj, k)
            if k is not None
            else _resolve_explicit_adjudication(adj, auto_metrics_model)
        )
        variant, run_index, case_id = item[0], item[1], item[2]
        if variant not in auto_metrics_model.systems:
            raise ValueError(f"Adjudication {adj.item_id!r} unknown variant {variant!r}.")
        tkey = (variant, run_index, case_id)
        if tkey in seen_targets:
            raise ValueError(f"Duplicate adjudication for {tkey!r}.")
        seen_targets.add(tkey)
        resolved.append(item)
    return resolved


def summarize_adjudications(resolved: Sequence[ResolvedAdjudication]) -> dict[str, Any]:
    total = len(resolved)
    overrides = agree = 0
    by_variant: dict[str, dict[str, int]] = {}
    for variant, _r, _c, _s, _f, auto_ts, human_ts in resolved:
        st = by_variant.setdefault(
            variant, {"adjudicated": 0, "overrides": 0, "flipped_to_pass": 0, "flipped_to_fail": 0}
        )
        st["adjudicated"] += 1
        if human_ts == auto_ts:
            agree += 1
        else:
            overrides += 1
            st["overrides"] += 1
            st["flipped_to_pass" if human_ts else "flipped_to_fail"] += 1
    return {
        "total_adjudicated": total,
        "overrides_count": overrides,
        "agreement_count": agree,
        "agreement_rate_pct": (agree / total) * 100.0 if total > 0 else 100.0,
        "by_variant": by_variant,
    }


def recompute_metrics_from_records(
    effective_records: Mapping[str, Sequence[CaseExecutionRecord]],
    resolved: Sequence[ResolvedAdjudication],
    auto_metrics_model: BenchmarkMetrics,
    *,
    bootstrap_resamples: int,
    seed: int,
) -> BenchmarkMetrics:
    overrides_by_key = {(v, r_idx, cid): human_ts for v, r_idx, cid, _, _, _, human_ts in resolved}

    def _override_rec(variant: str, rec: CaseExecutionRecord) -> CaseExecutionRecord:
        override = overrides_by_key.get((variant, rec.run_index, rec.case.case_id))
        if override is not None and override != rec.grade.task_success:
            return rec.model_copy(
                update={"grade": rec.grade.model_copy(update={"task_success": override})}
            )
        return rec

    updated_records = {
        variant: [_override_rec(variant, rec) for rec in recs]
        for variant, recs in effective_records.items()
    }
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
            raise ValueError("Cannot recompute without per_case_success_rate coverage.")
        all_case_ids.update(per_case.keys())
    missing = sorted(cid for cid in all_case_ids if cid not in case_to_cluster)
    if missing:
        raise ValueError(f"Missing case_to_cluster mapping for {missing[:5]}.")
    for sys_dict in adj_dict["systems"].values():
        by_family = sys_dict.get("by_family")
        if isinstance(by_family, Mapping) and len(by_family) == 1:
            single_fam = str(next(iter(by_family)))
            for cid in all_case_ids:
                case_to_family.setdefault(cid, single_fam)
    has_full = all(cid in case_to_family for cid in all_case_ids)
    has_fam = any(bool(s.get("by_family")) for s in adj_dict["systems"].values()) or bool(
        adj_dict.get("family_m_vs_s")
    )
    if not has_full and has_fam:
        missing_fams = sorted(cid for cid in all_case_ids if cid not in case_to_family)
        raise ValueError(f"Missing case_to_family mapping for {missing_fams[:5]}.")
    return all_case_ids, has_full


def _build_known_auto_exec(
    effective_key_map: Mapping[str, BlindAdjudicationKey],
    resolved: Sequence[ResolvedAdjudication],
) -> dict[tuple[str, int, str], bool]:
    known = {
        (e.variant, e.run_index, e.case_id): e.auto_task_success for e in effective_key_map.values()
    }
    for variant, r_idx, cid, _sid, _fam, auto_ts, _human_ts in resolved:
        tkey = (variant, r_idx, cid)
        if tkey in known and known[tkey] != auto_ts:
            raise ValueError(f"Conflicting auto_task_success for {tkey!r}.")
        known[tkey] = auto_ts
    return known


def _recompute_v3_confirmatory(adj_dict: dict[str, Any], ctx: RecomputeContext) -> None:
    if not adj_dict.get("confirmatory_comparisons") or not {"M_v3", "M_v2"} <= set(
        adj_dict["systems"]
    ):
        return
    ra_map = adj_dict["systems"]["M_v3"]["per_case_success_rate"]
    rb_map = adj_dict["systems"]["M_v2"]["per_case_success_rate"]
    specs: tuple[tuple[str, str, frozenset[str] | None], ...] = (
        ("H1", "H1:M_v3_vs_M_v2", None),
        ("H2", "H2:M_v3_vs_M_v2:multi_source", frozenset(MULTI_SOURCE_FAMILIES)),
    )
    rows: list[tuple[str, str, int, float, float, Any, float, float]] = []
    for hid, cid, fams in specs:
        cids = [
            c
            for c in ctx.ordered_cids
            if fams is None or (ctx.has_full_families and ctx.case_to_family[c] in fams)
        ]
        if not cids:
            continue
        ga: dict[str, list[float]] = defaultdict(list)
        gb: dict[str, list[float]] = defaultdict(list)
        for c in cids:
            ga[ctx.case_to_cluster[c]].append(float(ra_map[c]))
            gb[ctx.case_to_cluster[c]].append(float(rb_map[c]))
        ca = {s: math.fsum(v) / len(v) for s, v in sorted(ga.items())}
        cb = {s: math.fsum(v) / len(v) for s, v in sorted(gb.items())}
        ra = clean_zero((math.fsum(ca.values()) / len(ca)) * 100.0)
        rb = clean_zero((math.fsum(cb.values()) / len(cb)) * 100.0)
        perm = paired_cluster_permutation_test(ca, cb, seed=ctx.seed)
        boot = cluster_bootstrap_diff_ci(
            {k: [v] for k, v in ca.items()},
            {k: [v] for k, v in cb.items()},
            n_resamples=ctx.bootstrap_resamples,
            confidence=0.95,
            seed=ctx.seed,
        )
        rows.append((hid, cid, len(cids), ra, rb, perm, boot.ci_low_pct, boot.ci_high_pct))
    if not rows:
        return
    p_map = {hid: perm.p_value for hid, _, _, _, _, perm, _, _ in rows}
    holm = holm_bonferroni({hid: p_map.get(hid, 1.0) for hid, _, _ in specs}, alpha=PRIMARY_ALPHA)
    n_runs, complete = int(adj_dict.get("n_runs", 1)), len(rows) == len(specs)
    adj_dict["confirmatory_comparisons"] = [
        ClusterHypothesisComparison(
            hypothesis_id=hid,
            comparison_id=cid,
            system_a="M_v3",
            system_b="M_v2",
            is_confirmatory=complete,
            n_cases=n_c,
            n_runs=n_runs,
            n_clusters=perm.n_clusters,
            rate_a_pct=ra,
            rate_b_pct=rb,
            diff_pct_points=clean_zero(ra - rb),
            ci_95_low_pct=ci_lo,
            ci_95_high_pct=ci_hi,
            permutation=perm,
            holm_family_size=len(specs),
            holm_adjusted_p=holm[hid].adjusted_p,
            holm_reject_null=holm[hid].reject_null,
        ).model_dump(mode="json")
        for hid, cid, n_c, ra, rb, perm, ci_lo, ci_hi in rows
    ]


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
        return validate_benchmark_metrics(adj_dict)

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

    ctx = RecomputeContext(
        ordered_cids=tuple(ordered_all_cids),
        case_to_cluster=case_to_cluster,
        case_to_family=case_to_family,
        has_full_families=has_full_families,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    modified_variants = {v for v, _, _, _, _, auto_ts, human_ts in resolved if human_ts != auto_ts}
    for variant in modified_variants:
        recompute_variant_system_stats(adj_dict["systems"][variant], exec_outcomes[variant], ctx)
    if is_v3_metrics(auto_metrics_model):
        _recompute_v3_confirmatory(adj_dict, ctx)
    else:
        recompute_confirmatory_comparisons(
            adj_dict, bootstrap_resamples=bootstrap_resamples, seed=seed
        )
    recompute_paired_and_holm(adj_dict, exec_outcomes, ctx)
    return validate_benchmark_metrics(adj_dict)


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
    raw_auto = updated.get("auto_metrics")
    if "auto_metrics" not in updated:
        raw_auto = copy.deepcopy(updated["metrics"])
    auto_metrics_model = validate_benchmark_metrics(
        raw_auto, schema_version=updated.get("schema_version")
    )
    auto_metrics_dict = auto_metrics_model.model_dump(mode="json")
    updated["auto_metrics"] = copy.deepcopy(auto_metrics_dict)
    updated.setdefault("metrics", copy.deepcopy(auto_metrics_dict))

    effective_key_map = normalize_key_map(
        key_map if key_map is not None else updated.get("adjudication_key_map")
    )
    resolved = resolve_adjudications(adjudications, effective_key_map, auto_metrics_model)
    adjudication_summary = summarize_adjudications(resolved)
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
            overrides_count=int(adjudication_summary["overrides_count"]),
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )

    updated["adjudicated_metrics"] = adjudicated_model.model_dump(mode="json")
    updated["adjudication_summary"] = adjudication_summary
    updated["adjudicated_primary_verdict"] = (
        v2_primary_verdict(adjudicated_model)
        if (is_v2_metrics(adjudicated_model) or is_v3_metrics(adjudicated_model))
        else primary_verdict(adjudicated_model.primary_m_vs_s)
    )
    if adjudicated_model.confirmatory_comparisons:
        updated["adjudicated_confirmatory_verdicts"] = [
            cluster_hypothesis_verdict(comp) for comp in adjudicated_model.confirmatory_comparisons
        ]
    return updated
