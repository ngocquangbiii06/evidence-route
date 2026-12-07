"""Summary-level statistical recomputation for blind human adjudications."""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from eval._report_parts.models import CONFIRMATORY_SPECS, PRIMARY_ALPHA, clean_zero
from eval.metrics import BenchmarkMetrics, ClusterHypothesisComparison
from eval.stats import (
    cluster_bootstrap_diff_ci,
    cluster_bootstrap_mean_ci,
    holm_bonferroni,
    mcnemar_exact_test,
    paired_cluster_permutation_test,
)


def recompute_paired_from_case_rates(
    old_comp: Mapping[str, Any],
    *,
    rates_a: Mapping[str, float],
    rates_b: Mapping[str, float],
    exec_a: Mapping[tuple[int, str], bool],
    exec_b: Mapping[tuple[int, str], bool],
    case_ids: Sequence[str],
    case_to_cluster: Mapping[str, str],
    n_runs: int,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, Any]:
    ordered_cids = sorted(case_ids)
    clusters_a: dict[str, list[float]] = defaultdict(list)
    clusters_b: dict[str, list[float]] = defaultdict(list)
    for cid in ordered_cids:
        sid = case_to_cluster[cid]
        clusters_a[sid].append(float(rates_a[cid]))
        clusters_b[sid].append(float(rates_b[cid]))

    boot = cluster_bootstrap_diff_ci(
        clusters_a,
        clusters_b,
        n_resamples=bootstrap_resamples,
        confidence=0.95,
        seed=seed,
    )
    a_wins = b_wins = ties_pass = ties_fail = 0
    for r_idx in range(n_runs):
        for cid in ordered_cids:
            pa = bool(exec_a[(r_idx, cid)])
            pb = bool(exec_b[(r_idx, cid)])
            if pa and not pb:
                a_wins += 1
            elif not pa and pb:
                b_wins += 1
            elif pa and pb:
                ties_pass += 1
            else:
                ties_fail += 1

    n_c = len(ordered_cids)
    n_execs = n_c * n_runs
    mcnemar = mcnemar_exact_test(a_wins, b_wins)
    updated_comp = copy.deepcopy(dict(old_comp))
    updated_comp.update(
        {
            "n_cases": n_c,
            "n_clusters": boot.n_clusters,
            "rate_a_pct": clean_zero(((a_wins + ties_pass) / n_execs) * 100.0),
            "rate_b_pct": clean_zero(((b_wins + ties_pass) / n_execs) * 100.0),
            "diff_pct_points": clean_zero(((a_wins - b_wins) / n_execs) * 100.0),
            "a_wins": a_wins,
            "b_wins": b_wins,
            "ties_both_pass": ties_pass,
            "ties_both_fail": ties_fail,
            "ci_95_low_pct": boot.ci_low_pct,
            "ci_95_high_pct": boot.ci_high_pct,
            "mcnemar": mcnemar.model_dump(mode="json"),
        }
    )
    return updated_comp


def _resolve_fractional_case_runs(
    sys_name: str,
    cid: str,
    auto_rate: float,
    sys_n_runs: int,
    known_auto_exec: Mapping[tuple[str, int, str], bool],
) -> dict[int, bool]:
    expected_passes = round(auto_rate * sys_n_runs)
    if not (0 <= expected_passes <= sys_n_runs) or not math.isclose(
        expected_passes / sys_n_runs, auto_rate, rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError(
            f"Invalid per_case_success_rate={auto_rate!r} for n_runs={sys_n_runs} on {cid!r}."
        )
    known_for_case: dict[int, bool] = {
        r_idx: known_auto_exec[(sys_name, r_idx, cid)]
        for r_idx in range(sys_n_runs)
        if (sys_name, r_idx, cid) in known_auto_exec
    }
    known_passes = sum(1 for v in known_for_case.values() if v)
    unknown_runs = [r_idx for r_idx in range(sys_n_runs) if r_idx not in known_for_case]
    remaining_passes = expected_passes - known_passes
    if remaining_passes < 0 or remaining_passes > len(unknown_runs):
        raise ValueError(f"Inconsistent known auto_task_success for {sys_name!r}/{cid!r}.")
    if remaining_passes == 0:
        for r_idx in unknown_runs:
            known_for_case[r_idx] = False
    elif remaining_passes == len(unknown_runs):
        for r_idx in unknown_runs:
            known_for_case[r_idx] = True
    else:
        raise ValueError(
            "Cannot recompute exact multi-run paired win counts without "
            "execution_records when auto per_case_success_rate is fractional."
        )
    return known_for_case


def reconstruct_exec_outcomes(
    auto_metrics_model: BenchmarkMetrics,
    all_case_ids: set[str],
    ordered_all_cids: Sequence[str],
    known_auto_exec: Mapping[tuple[str, int, str], bool],
) -> dict[str, dict[tuple[int, str], bool]]:
    exec_outcomes: dict[str, dict[tuple[int, str], bool]] = {}
    for sys_name, auto_sys in auto_metrics_model.systems.items():
        sys_n_runs = int(auto_sys.n_runs)
        per_case_auto = auto_sys.per_case_success_rate
        if set(per_case_auto.keys()) != all_case_ids:
            raise ValueError(
                f"Cannot recompute exact paired win counts: variant {sys_name!r} "
                "per_case_success_rate does not cover all cases."
            )
        sys_exec: dict[tuple[int, str], bool] = {}
        for cid in ordered_all_cids:
            auto_rate = float(per_case_auto[cid])
            if sys_n_runs == 1:
                sys_exec[(0, cid)] = auto_rate >= 0.5
            elif auto_rate in (0.0, 1.0):
                passed = auto_rate == 1.0
                for r_idx in range(sys_n_runs):
                    sys_exec[(r_idx, cid)] = passed
            else:
                case_runs = _resolve_fractional_case_runs(
                    sys_name, cid, auto_rate, sys_n_runs, known_auto_exec
                )
                for r_idx in range(sys_n_runs):
                    sys_exec[(r_idx, cid)] = case_runs[r_idx]
        exec_outcomes[sys_name] = sys_exec
    return exec_outcomes


def recompute_variant_system_stats(
    sys_dict: dict[str, Any],
    sys_exec: Mapping[tuple[int, str], bool],
    ordered_all_cids: Sequence[str],
    case_to_cluster: Mapping[str, str],
    case_to_family: Mapping[str, str],
    *,
    has_full_families: bool,
    bootstrap_resamples: int,
    seed: int,
) -> None:
    sys_n_runs = int(sys_dict.get("n_runs", 1))
    total_execs = len(ordered_all_cids) * sys_n_runs
    new_count = sum(1 for val in sys_exec.values() if val)
    sys_dict["task_success_count"] = new_count
    sys_dict["task_success_rate_pct"] = (new_count / total_execs) * 100.0
    per_case = {
        cid: sum(1 for r_idx in range(sys_n_runs) if sys_exec[(r_idx, cid)]) / sys_n_runs
        for cid in ordered_all_cids
    }
    sys_dict["per_case_success_rate"] = per_case

    clusters_grouped: dict[str, list[float]] = defaultdict(list)
    for cid in ordered_all_cids:
        clusters_grouped[case_to_cluster[cid]].append(float(per_case[cid]))
    sys_dict["per_cluster_success_rate"] = {
        sid: math.fsum(vals) / len(vals) for sid, vals in sorted(clusters_grouped.items())
    }
    sys_boot = cluster_bootstrap_mean_ci(
        clusters_grouped, n_resamples=bootstrap_resamples, confidence=0.95, seed=seed
    )
    sys_dict["ci_95_low_pct"] = sys_boot.ci_low_pct
    sys_dict["ci_95_high_pct"] = sys_boot.ci_high_pct

    if not has_full_families:
        return
    for fam_name, fam_dict in sys_dict.get("by_family", {}).items():
        fam_cids = [cid for cid in ordered_all_cids if case_to_family[cid] == fam_name]
        if not fam_cids:
            continue
        fam_execs = len(fam_cids) * sys_n_runs
        fam_success = sum(
            1 for r_idx in range(sys_n_runs) for cid in fam_cids if sys_exec[(r_idx, cid)]
        )
        fam_dict["task_success_count"] = fam_success
        fam_dict["task_success_rate_pct"] = (fam_success / fam_execs) * 100.0
        fam_clusters: dict[str, list[float]] = defaultdict(list)
        for cid in fam_cids:
            fam_clusters[case_to_cluster[cid]].append(float(per_case[cid]))
        fam_boot = cluster_bootstrap_mean_ci(
            fam_clusters, n_resamples=bootstrap_resamples, confidence=0.95, seed=seed
        )
        fam_dict["ci_95_low_pct"] = fam_boot.ci_low_pct
        fam_dict["ci_95_high_pct"] = fam_boot.ci_high_pct


def recompute_confirmatory_comparisons(
    adj_dict: dict[str, Any],
    *,
    bootstrap_resamples: int,
    seed: int,
) -> None:
    if not adj_dict.get("confirmatory_comparisons"):
        return
    active_specs = [
        (hid, sys_a, sys_b)
        for hid, sys_a, sys_b in CONFIRMATORY_SPECS
        if sys_a in adj_dict["systems"] and sys_b in adj_dict["systems"]
    ]
    is_complete_family = len(active_specs) == len(CONFIRMATORY_SPECS)
    raw_items: list[tuple[str, str, str, float, float, Any, float, float]] = []
    raw_p_values: dict[str, float] = {}
    for hid, sys_a, sys_b in active_specs:
        cluster_a = adj_dict["systems"][sys_a]["per_cluster_success_rate"]
        cluster_b = adj_dict["systems"][sys_b]["per_cluster_success_rate"]
        n_cl = len(cluster_a)
        rate_a_pct = clean_zero((math.fsum(cluster_a.values()) / n_cl) * 100.0)
        rate_b_pct = clean_zero((math.fsum(cluster_b.values()) / n_cl) * 100.0)
        perm = paired_cluster_permutation_test(cluster_a, cluster_b, seed=seed)
        boot = cluster_bootstrap_diff_ci(
            {sid: [val] for sid, val in cluster_a.items()},
            {sid: [val] for sid, val in cluster_b.items()},
            n_resamples=bootstrap_resamples,
            confidence=0.95,
            seed=seed,
        )
        raw_p_values[hid] = perm.p_value
        raw_items.append(
            (hid, sys_a, sys_b, rate_a_pct, rate_b_pct, perm, boot.ci_low_pct, boot.ci_high_pct)
        )

    holm_inputs = {hid: raw_p_values.get(hid, 1.0) for hid, _, _ in CONFIRMATORY_SPECS}
    holm_adj = holm_bonferroni(holm_inputs, alpha=PRIMARY_ALPHA)
    n_cases_total = int(adj_dict["n_cases"])
    n_runs_total = int(adj_dict.get("n_runs", 1))
    adj_dict["confirmatory_comparisons"] = [
        ClusterHypothesisComparison(
            hypothesis_id=hid,
            comparison_id=f"{hid}:{sys_a}_vs_{sys_b}",
            system_a=sys_a,
            system_b=sys_b,
            is_confirmatory=is_complete_family,
            n_cases=n_cases_total,
            n_runs=n_runs_total,
            n_clusters=perm.n_clusters,
            rate_a_pct=rate_a_pct,
            rate_b_pct=rate_b_pct,
            diff_pct_points=perm.observed_mean_diff_pct,
            ci_95_low_pct=ci_lo,
            ci_95_high_pct=ci_hi,
            permutation=perm,
            holm_adjusted_p=holm_adj[hid].adjusted_p,
            holm_reject_null=bool(holm_adj[hid].reject_null and is_complete_family),
            holm_family_size=len(CONFIRMATORY_SPECS),
        ).model_dump(mode="json")
        for hid, sys_a, sys_b, rate_a_pct, rate_b_pct, perm, ci_lo, ci_hi in raw_items
    ]


def _apply_secondary_holm(
    adj_dict: dict[str, Any],
    secondary_p_inputs: Mapping[str, float],
) -> None:
    holm_sec = holm_bonferroni(secondary_p_inputs, alpha=PRIMARY_ALPHA)
    adj_dict["holm_secondary"] = {k: v.model_dump(mode="json") for k, v in holm_sec.items()}
    desc = adj_dict.get("descriptive_m_vs_k")
    if isinstance(desc, dict) and str(desc["comparison_id"]) in holm_sec:
        entry = holm_sec[str(desc["comparison_id"])]
        desc["holm_adjusted_p"] = entry.adjusted_p
        desc["holm_reject_null"] = entry.reject_null
    fam_comps = adj_dict.get("family_m_vs_s")
    if isinstance(fam_comps, dict):
        for fam_comp in fam_comps.values():
            cid_key = str(fam_comp["comparison_id"])
            if cid_key in holm_sec:
                fam_comp["holm_adjusted_p"] = holm_sec[cid_key].adjusted_p
                fam_comp["holm_reject_null"] = holm_sec[cid_key].reject_null


def recompute_paired_and_holm(
    adj_dict: dict[str, Any],
    exec_outcomes: Mapping[str, Mapping[tuple[int, str], bool]],
    ordered_all_cids: Sequence[str],
    case_to_cluster: Mapping[str, str],
    case_to_family: Mapping[str, str],
    *,
    has_full_families: bool,
    bootstrap_resamples: int,
    seed: int,
) -> None:
    n_runs_global = int(adj_dict.get("n_runs", 1))

    def _recompute_entry(old_comp: Mapping[str, Any], cids: Sequence[str]) -> dict[str, Any]:
        sys_a = old_comp["system_a"]
        sys_b = old_comp["system_b"]
        return recompute_paired_from_case_rates(
            old_comp,
            rates_a=adj_dict["systems"][sys_a]["per_case_success_rate"],
            rates_b=adj_dict["systems"][sys_b]["per_case_success_rate"],
            exec_a=exec_outcomes[sys_a],
            exec_b=exec_outcomes[sys_b],
            case_ids=cids,
            case_to_cluster=case_to_cluster,
            n_runs=n_runs_global,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )

    adj_dict["primary_m_vs_s"] = _recompute_entry(adj_dict["primary_m_vs_s"], ordered_all_cids)
    secondary_p_inputs: dict[str, float] = {}
    desc_old = adj_dict.get("descriptive_m_vs_k")
    if isinstance(desc_old, dict):
        desc_new = _recompute_entry(desc_old, ordered_all_cids)
        adj_dict["descriptive_m_vs_k"] = desc_new
        secondary_p_inputs[str(desc_new["comparison_id"])] = float(desc_new["mcnemar"]["p_value"])

    fam_comps_old = adj_dict.get("family_m_vs_s")
    if isinstance(fam_comps_old, dict) and fam_comps_old and has_full_families:
        new_fam_comps: dict[str, Any] = {}
        for fam_name, fam_comp_old in fam_comps_old.items():
            fam_cids = [cid for cid in ordered_all_cids if case_to_family[cid] == fam_name]
            if not fam_cids:
                new_fam_comps[fam_name] = fam_comp_old
                continue
            fam_new = _recompute_entry(fam_comp_old, fam_cids)
            new_fam_comps[fam_name] = fam_new
            secondary_p_inputs[str(fam_new["comparison_id"])] = float(fam_new["mcnemar"]["p_value"])
        adj_dict["family_m_vs_s"] = new_fam_comps

    if secondary_p_inputs and (n_runs_global == 1 or "holm_secondary" in adj_dict):
        _apply_secondary_holm(adj_dict, secondary_p_inputs)
