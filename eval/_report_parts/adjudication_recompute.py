"""Summary-level statistical recomputation for blind human adjudications."""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from eval._report_parts.models import clean_zero
from eval.metrics import BenchmarkMetrics
from eval.stats import (
    cluster_bootstrap_diff_ci,
    cluster_bootstrap_mean_ci,
    mcnemar_exact_test,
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
