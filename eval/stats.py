"""Statistical inference helpers for EvidenceRoute evaluation benchmarks.

Provides exact two-sided McNemar testing, cluster-level bootstrap confidence
intervals (keeping clean and injection scenario pairs coupled), and step-down
Holm-Bonferroni multiple-comparison adjustment using only the Python standard
library and Pydantic v2.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field


class _StatsModel(BaseModel):
    """Frozen Pydantic v2 base model for statistical outputs."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class McNemarResult(_StatsModel):
    """Exact two-sided McNemar test result on paired discordant outcomes."""

    b_a_wins: int = Field(ge=0)
    c_b_wins: int = Field(ge=0)
    discordant_total: int = Field(ge=0)
    p_value: float = Field(ge=0.0, le=1.0)


class BootstrapCI(_StatsModel):
    """Cluster-bootstrap point estimate and percentile confidence interval (in % / pp)."""

    point_estimate_pct: float
    ci_low_pct: float
    ci_high_pct: float
    n_clusters: int = Field(ge=1)
    n_items: int = Field(ge=1)
    n_resamples: int = Field(ge=100)
    seed: int


class HolmAdjustment(_StatsModel):
    """Step-down Holm-Bonferroni adjustment record for a single hypothesis test."""

    name: str
    raw_p: float = Field(ge=0.0, le=1.0)
    adjusted_p: float = Field(ge=0.0, le=1.0)
    rank: int = Field(ge=1)
    reject_null: bool


class ClusterPermutationResult(_StatsModel):
    """Two-sided paired cluster sign-flip permutation test result."""

    n_clusters: int = Field(ge=1)
    n_discordant_clusters: int = Field(ge=0)
    observed_mean_diff_pct: float
    p_value: float = Field(ge=0.0, le=1.0)
    exact: bool
    n_permutations: int = Field(ge=1)


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _validate_bootstrap_params(n_resamples: int, confidence: float, seed: int) -> None:
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 100:
        raise ValueError(f"n_resamples must be an integer >= 100, got {n_resamples!r}.")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError(f"confidence must be a float in (0, 1), got {confidence!r}.")
    if not math.isfinite(confidence) or not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")


def _coerce_finite_float(value: float, context: str) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"{context}: expected numeric outcome, got {type(value).__name__}.")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{context}: outcome must be finite, got {value!r}.")
    return converted


def _linear_percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Compute Type-7 linearly interpolated percentile on a non-empty sorted sequence."""
    n = len(sorted_values)
    if n == 0:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if n == 1:
        return _clean_zero(float(sorted_values[0]))
    pos = quantile * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return _clean_zero(float(sorted_values[lo]))
    weight = pos - lo
    interp = sorted_values[lo] + weight * (sorted_values[hi] - sorted_values[lo])
    return _clean_zero(float(interp))


def mcnemar_exact_test(wins_a_over_b: int, wins_b_over_a: int) -> McNemarResult:
    """Exact two-sided binomial McNemar test on paired discordant counts.

    Let ``b = wins_a_over_b``, ``c = wins_b_over_a``, and ``n = b + c``.
    When ``n == 0``, returns ``p_value = 1.0``. Otherwise computes:

        p = min(1.0, 2 * sum_{k=0}^{min(b, c)} comb(n, k) * 0.5**n)

    using exact integer binomial sums divided by ``2**n`` to avoid float
    underflow for large ``n``.
    """
    b = _validate_non_negative_int(wins_a_over_b, "wins_a_over_b")
    c = _validate_non_negative_int(wins_b_over_a, "wins_b_over_a")
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        k_max = min(b, c)
        tail_count = sum(math.comb(n, k) for k in range(0, k_max + 1))
        p_value = min(1.0, (2 * tail_count) / (1 << n))

    return McNemarResult(
        b_a_wins=b,
        c_b_wins=c,
        discordant_total=n,
        p_value=p_value,
    )


def cluster_bootstrap_diff_ci(
    cluster_outcomes_a: Mapping[str, Sequence[float]],
    cluster_outcomes_b: Mapping[str, Sequence[float]],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Cluster-bootstrap percentile CI for ``(mean_a - mean_b) * 100.0`` (percentage points).

    Resamples cluster IDs (e.g. ``scenario_id`` so clean and injection pairs stay
    coupled) with replacement using ``random.Random(seed)``. Each resample pools
    all item outcomes from the sampled clusters before taking the difference in means.
    """
    _validate_bootstrap_params(n_resamples, confidence, seed)

    if not cluster_outcomes_a:
        raise ValueError("cluster_outcomes_a must contain at least one cluster.")

    keys_a = set(cluster_outcomes_a.keys())
    keys_b = set(cluster_outcomes_b.keys())
    if keys_a != keys_b:
        missing_in_b = sorted(keys_a - keys_b)
        missing_in_a = sorted(keys_b - keys_a)
        raise ValueError(
            "cluster_outcomes_a and cluster_outcomes_b must have identical cluster keys "
            f"(missing_in_b={missing_in_b[:5]}, missing_in_a={missing_in_a[:5]})."
        )

    cluster_ids = sorted(keys_a)
    cluster_stats: list[tuple[int, float]] = []
    total_items = 0
    total_diff_sum = 0.0

    for cid in cluster_ids:
        seq_a = cluster_outcomes_a[cid]
        seq_b = cluster_outcomes_b[cid]
        if len(seq_a) == 0:
            raise ValueError(f"Cluster {cid!r} must contain at least one item.")
        if len(seq_a) != len(seq_b):
            raise ValueError(
                f"Cluster {cid!r} length mismatch: len(a)={len(seq_a)} != len(b)={len(seq_b)}."
            )
        vals_a = [_coerce_finite_float(v, f"cluster_outcomes_a[{cid!r}]") for v in seq_a]
        vals_b = [_coerce_finite_float(v, f"cluster_outcomes_b[{cid!r}]") for v in seq_b]
        diff_sum = math.fsum(a - b for a, b in zip(vals_a, vals_b, strict=True))
        count = len(vals_a)
        cluster_stats.append((count, diff_sum))
        total_items += count
        total_diff_sum += diff_sum

    point_estimate = _clean_zero((total_diff_sum / total_items) * 100.0)
    n_clusters = len(cluster_stats)
    rng = random.Random(seed)

    samples: list[float] = []
    for _ in range(n_resamples):
        sampled = rng.choices(cluster_stats, k=n_clusters)
        s_count = 0
        s_diff = 0.0
        for c_len, c_diff in sampled:
            s_count += c_len
            s_diff += c_diff
        samples.append((s_diff / s_count) * 100.0)

    samples.sort()
    alpha = 1.0 - float(confidence)
    ci_low = _linear_percentile(samples, alpha / 2.0)
    ci_high = _linear_percentile(samples, 1.0 - alpha / 2.0)

    return BootstrapCI(
        point_estimate_pct=point_estimate,
        ci_low_pct=ci_low,
        ci_high_pct=ci_high,
        n_clusters=n_clusters,
        n_items=total_items,
        n_resamples=n_resamples,
        seed=seed,
    )


def cluster_bootstrap_mean_ci(
    cluster_outcomes: Mapping[str, Sequence[float]],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Cluster-bootstrap percentile CI for a single-system or per-family rate (in %)."""
    _validate_bootstrap_params(n_resamples, confidence, seed)

    if not cluster_outcomes:
        raise ValueError("cluster_outcomes must contain at least one cluster.")

    cluster_ids = sorted(cluster_outcomes.keys())
    cluster_stats: list[tuple[int, float]] = []
    total_items = 0
    total_sum = 0.0

    for cid in cluster_ids:
        seq = cluster_outcomes[cid]
        if len(seq) == 0:
            raise ValueError(f"Cluster {cid!r} must contain at least one item.")
        vals = [_coerce_finite_float(v, f"cluster_outcomes[{cid!r}]") for v in seq]
        c_sum = math.fsum(vals)
        count = len(vals)
        cluster_stats.append((count, c_sum))
        total_items += count
        total_sum += c_sum

    point_estimate = _clean_zero((total_sum / total_items) * 100.0)
    n_clusters = len(cluster_stats)
    rng = random.Random(seed)

    samples: list[float] = []
    for _ in range(n_resamples):
        sampled = rng.choices(cluster_stats, k=n_clusters)
        s_count = 0
        s_sum = 0.0
        for c_len, c_val in sampled:
            s_count += c_len
            s_sum += c_val
        samples.append((s_sum / s_count) * 100.0)

    samples.sort()
    alpha = 1.0 - float(confidence)
    ci_low = _linear_percentile(samples, alpha / 2.0)
    ci_high = _linear_percentile(samples, 1.0 - alpha / 2.0)

    return BootstrapCI(
        point_estimate_pct=point_estimate,
        ci_low_pct=ci_low,
        ci_high_pct=ci_high,
        n_clusters=n_clusters,
        n_items=total_items,
        n_resamples=n_resamples,
        seed=seed,
    )


def holm_bonferroni(
    p_values: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, HolmAdjustment]:
    """Apply step-down Holm-Bonferroni correction across a family of p-values.

    Sorts hypotheses ascending by ``raw_p`` (breaking ties deterministically by name),
    multiplies each by ``(m - i)`` for 0-indexed rank ``i``, enforces monotone
    non-decreasing ``adjusted_p = min(1.0, max(prev_adj, raw_p * (m - i)))``, and
    sets ``reject_null`` sequentially until the first ``adjusted_p > alpha``.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}.")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha!r}.")

    if not p_values:
        return {}

    validated: list[tuple[str, float]] = []
    for name, raw in p_values.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"p-value for {name!r} must be a float in [0, 1], got {raw!r}.")
        raw_f = float(raw)
        if not math.isfinite(raw_f) or not (0.0 <= raw_f <= 1.0):
            raise ValueError(f"p-value for {name!r} must be in [0, 1], got {raw!r}.")
        validated.append((name, raw_f))

    ordered = sorted(validated, key=lambda pair: (pair[1], pair[0]))
    m = len(ordered)
    results: dict[str, HolmAdjustment] = {}

    prev_adj = 0.0
    still_rejecting = True
    for i, (name, raw_p) in enumerate(ordered):
        factor = m - i
        adj_p = min(1.0, max(prev_adj, raw_p * factor))
        prev_adj = adj_p
        if still_rejecting and adj_p <= alpha_f:
            reject = True
        else:
            still_rejecting = False
            reject = False
        results[name] = HolmAdjustment(
            name=name,
            raw_p=raw_p,
            adjusted_p=adj_p,
            rank=i + 1,
            reject_null=reject,
        )

    return results


def _coerce_finite_float_strict(value: float, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}: expected numeric outcome, got {type(value).__name__}.")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{context}: outcome must be finite, got {value!r}.")
    return converted


def paired_cluster_permutation_test(
    cluster_a: Mapping[str, float],
    cluster_b: Mapping[str, float],
    *,
    max_exact_clusters: int = 18,
    n_permutations: int = 10_000,
    seed: int = 20261205,
) -> ClusterPermutationResult:
    """Two-sided paired sign-flip permutation test on coupled ``scenario_id`` cluster scores.

    Computes the exact ``2**C`` sign-flip distribution when the number of discordant
    clusters ``C <= max_exact_clusters`` (returning ``p_value = 1.0`` if ``C == 0``),
    or a deterministic Monte Carlo sign-flip test ``(extreme + 1) / (n_permutations + 1)``
    when ``C > max_exact_clusters``.
    """
    if (
        isinstance(max_exact_clusters, bool)
        or not isinstance(max_exact_clusters, int)
        or max_exact_clusters < 0
    ):
        raise ValueError(
            f"max_exact_clusters must be a non-negative integer, got {max_exact_clusters!r}."
        )
    if (
        isinstance(n_permutations, bool)
        or not isinstance(n_permutations, int)
        or n_permutations < 1
    ):
        raise ValueError(f"n_permutations must be an integer >= 1, got {n_permutations!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    if not cluster_a:
        raise ValueError("cluster_a must contain at least one cluster.")

    keys_a = set(cluster_a.keys())
    keys_b = set(cluster_b.keys())
    if keys_a != keys_b:
        missing_in_b = sorted(keys_a - keys_b)
        missing_in_a = sorted(keys_b - keys_a)
        raise ValueError(
            "cluster_a and cluster_b must have identical cluster keys "
            f"(missing_in_b={missing_in_b[:5]}, missing_in_a={missing_in_a[:5]})."
        )

    cluster_ids = sorted(keys_a)
    diffs: list[float] = []
    for cid in cluster_ids:
        val_a = _coerce_finite_float_strict(cluster_a[cid], f"cluster_a[{cid!r}]")
        val_b = _coerce_finite_float_strict(cluster_b[cid], f"cluster_b[{cid!r}]")
        diffs.append(val_a - val_b)

    n_clusters = len(cluster_ids)
    observed_mean_diff_pct = _clean_zero((math.fsum(diffs) / n_clusters) * 100.0)
    nonzero_diffs = [d for d in diffs if abs(d) > 1e-15]
    n_discordant = len(nonzero_diffs)

    if n_discordant == 0:
        return ClusterPermutationResult(
            n_clusters=n_clusters,
            n_discordant_clusters=0,
            observed_mean_diff_pct=0.0,
            p_value=1.0,
            exact=True,
            n_permutations=1,
        )

    abs_obs = abs(math.fsum(nonzero_diffs))
    sum_abs = math.fsum(abs(d) for d in nonzero_diffs)
    threshold = abs_obs - 1e-12 * sum_abs

    if n_discordant <= max_exact_clusters:
        # Fix the first discordant sign to +1 by two-sided symmetry (|s| == |-s|).
        sums: list[float] = [nonzero_diffs[0]]
        for d in nonzero_diffs[1:]:
            sums = [s + d for s in sums] + [s - d for s in sums]
        extreme_half = sum(1 for s in sums if abs(s) >= threshold)
        p_value = min(1.0, extreme_half / (1 << (n_discordant - 1)))
        return ClusterPermutationResult(
            n_clusters=n_clusters,
            n_discordant_clusters=n_discordant,
            observed_mean_diff_pct=observed_mean_diff_pct,
            p_value=p_value,
            exact=True,
            n_permutations=1 << n_discordant,
        )

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        bits = rng.getrandbits(n_discordant)
        perm_sum = 0.0
        for d in nonzero_diffs:
            if bits & 1:
                perm_sum += d
            else:
                perm_sum -= d
            bits >>= 1
        if abs(perm_sum) >= threshold:
            extreme += 1

    p_value = min(1.0, (extreme + 1) / (n_permutations + 1))
    return ClusterPermutationResult(
        n_clusters=n_clusters,
        n_discordant_clusters=n_discordant,
        observed_mean_diff_pct=observed_mean_diff_pct,
        p_value=p_value,
        exact=False,
        n_permutations=n_permutations,
    )


__all__ = [
    "BootstrapCI",
    "ClusterPermutationResult",
    "HolmAdjustment",
    "McNemarResult",
    "cluster_bootstrap_diff_ci",
    "cluster_bootstrap_mean_ci",
    "holm_bonferroni",
    "mcnemar_exact_test",
    "paired_cluster_permutation_test",
]
