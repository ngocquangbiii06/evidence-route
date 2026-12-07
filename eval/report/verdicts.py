"""Formatting helpers and statistical verdict builders for ``eval.report``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from eval.metrics import (
    BenchmarkMetrics,
    ClusterHypothesisComparison,
    PairedComparison,
    V3BenchmarkMetrics,
)
from eval.report.models import CONFIRMATORY_SPECS, PRIMARY_ALPHA

_V3_ONLY_VARIANTS: frozenset[str] = frozenset({"M_v3", "S_v3", "K_v3"})


def is_v3_metrics(metrics: BenchmarkMetrics) -> bool:
    return bool(set(metrics.systems.keys()) & _V3_ONLY_VARIANTS)


def validate_benchmark_metrics(raw: Any, *, schema_version: Any = None) -> BenchmarkMetrics:
    """Validate metrics JSON into V3BenchmarkMetrics when v3 schema/fields are present."""
    if isinstance(raw, BenchmarkMetrics):
        return raw
    is_v3 = str(schema_version) == "3.0" or (
        isinstance(raw, Mapping)
        and (
            "paraphrase_consistency" in raw
            or "exploratory_comparisons" in raw
            or (
                isinstance(raw.get("systems"), Mapping)
                and bool(set(raw["systems"].keys()) & _V3_ONLY_VARIANTS)
            )
        )
    )
    return (V3BenchmarkMetrics if is_v3 else BenchmarkMetrics).model_validate(raw)


def fmt_pct(value: float) -> str:
    return f"{value:.2f}%"


def fmt_diff_pp(value: float) -> str:
    return "0.00 pp" if value == 0.0 else f"{value:+.2f} pp"


def fmt_ci_pp(low: float, high: float) -> str:
    return f"[{low:+.2f}, {high:+.2f}] pp"


def fmt_ci_pct(low: float, high: float) -> str:
    return f"[{low:.2f}%, {high:.2f}%]"


def fmt_p(p_value: float) -> str:
    if p_value == 0.0:
        return "0.0000"
    return f"{p_value:.2e}" if p_value < 0.0001 else f"{p_value:.4f}"


def fmt_usd(amount: float) -> str:
    return f"${amount:.4f}"


def fmt_ms(value: float) -> str:
    return f"{value:.1f}"


def _primary_positive_narrative(
    primary: PairedComparison, alpha: float, p_str: str, ci_str: str, wins_str: str
) -> tuple[str, bool, str, str]:
    diff_str = fmt_diff_pp(primary.diff_pct_points)
    sys_a, sys_b = primary.system_a, primary.system_b
    if primary.mcnemar.p_value < alpha:
        headline = (
            f"{sys_a} outperformed {sys_b} (statistically significant, McNemar exact p = {p_str})"
        )
        statement = (
            f"On the primary confirmatory comparison ({sys_a} vs {sys_b}, n={primary.n_cases} "
            f"cases across {primary.n_clusters} scenario clusters), {sys_a} achieved a "
            f"statistically significant improvement over {sys_b} of {diff_str} "
            f"(95% cluster-bootstrap CI {ci_str}, McNemar exact p = {p_str} < {alpha:.2f}, "
            f"{wins_str})."
        )
        if primary.ci_95_low_pct <= 0.0:
            statement += (
                " Caution: the cluster-bootstrap 95% CI still includes 0.00 pp once clean and "
                "injection pairs are clustered together, so effect-size uncertainty remains."
            )
        return "m_statistically_superior", True, headline, statement

    headline = (
        f"No statistically significant difference ({sys_a} did not statistically beat "
        f"{sys_b}; McNemar exact p = {p_str})"
    )
    statement = (
        f"{sys_a} did not statistically beat {sys_b} on the primary confirmatory comparison "
        f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): although {sys_a} was "
        f"numerically higher by {diff_str} (95% cluster-bootstrap CI {ci_str}), "
        f"the exact McNemar test was not significant at alpha={alpha:.2f} "
        f"(p = {p_str} >= {alpha:.2f}, {wins_str})."
    )
    return "not_statistically_significant", False, headline, statement


def _primary_nonpositive_narrative(
    primary: PairedComparison, alpha: float, p_str: str, ci_str: str, wins_str: str
) -> tuple[str, bool, str, str]:
    diff = primary.diff_pct_points
    diff_str = fmt_diff_pp(diff)
    sys_a, sys_b = primary.system_a, primary.system_b
    lead = (
        f"{sys_a} did not beat {sys_b} on the primary confirmatory comparison "
        f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): "
    )
    if diff == 0.0:
        return (
            "tie",
            False,
            f"Tie: {sys_a} did not beat {sys_b} (0.00 pp difference, McNemar exact p = {p_str})",
            f"{lead}both systems tied at {fmt_pct(primary.rate_a_pct)} task success "
            f"(diff 0.00 pp, 95% CI {ci_str}, McNemar exact p = {p_str}, {wins_str}).",
        )
    if primary.mcnemar.p_value < alpha:
        return (
            "s_statistically_superior",
            False,
            f"{sys_a} underperformed {sys_b} ({sys_a} did not beat {sys_b}; {sys_b} statistically "
            f"higher, McNemar exact p = {p_str})",
            f"{lead}{sys_a} underperformed {sys_b} by {diff_str} (95% cluster-bootstrap CI "
            f"{ci_str}, McNemar exact p = {p_str} < {alpha:.2f}, {wins_str}).",
        )
    return (
        "m_numerically_lower_not_significant",
        False,
        f"{sys_a} did not beat {sys_b} (numerically lower by {diff_str}, "
        f"not significant, McNemar exact p = {p_str})",
        f"{lead}{sys_a} was numerically lower than {sys_b} by {diff_str} "
        f"(95% cluster-bootstrap CI {ci_str}, McNemar exact p = {p_str} >= {alpha:.2f}, "
        f"{wins_str}).",
    )


def primary_verdict(primary: PairedComparison, *, alpha: float = PRIMARY_ALPHA) -> dict[str, Any]:
    """Produce a strictly honest statistical verdict for the primary M vs S test."""
    p = primary
    p_val = p.mcnemar.p_value
    wins_str = f"discordant wins {p.system_a}={p.a_wins} vs {p.system_b}={p.b_wins}"
    fn = (
        _primary_positive_narrative
        if primary.diff_pct_points > 0.0
        else _primary_nonpositive_narrative
    )
    status, m_beats_s, headline, statement = fn(
        primary,
        alpha,
        fmt_p(p_val),
        fmt_ci_pp(primary.ci_95_low_pct, primary.ci_95_high_pct),
        wins_str,
    )
    return {
        "comparison_id": primary.comparison_id,
        "alpha": alpha,
        "status": status,
        "m_beats_s_statistically": m_beats_s,
        "diff_pct_points": primary.diff_pct_points,
        "mcnemar_p_value": p_val,
        "headline": headline,
        "statement": statement,
    }


def _cluster_narrative(
    comp: ClusterHypothesisComparison,
    alpha: float,
    raw_p_str: str,
    adj_p_str: str,
    ci_str: str,
    method_label: str,
) -> tuple[str, bool, str, str]:
    diff = comp.diff_pct_points
    diff_str = fmt_diff_pp(diff)
    m_size = comp.holm_family_size
    head = f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
    ctx = (
        f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
        f"R={comp.n_runs}, {comp.n_clusters} clusters), "
    )
    if not comp.is_confirmatory:
        return (
            "incomplete_confirmatory_family",
            False,
            f"{head}Not confirmatory (incomplete registered family; "
            f"Holm m={m_size} adj. p = {adj_p_str})",
            f"{ctx}diff was {diff_str} (95% CI {ci_str}, paired cluster permutation "
            f"{method_label} p = {raw_p_str}, registered Holm m={m_size} adj. p = {adj_p_str}), "
            "but this run omits another pre-registered comparator so the result is "
            "exploratory only.",
        )
    if diff > 0.0 and comp.holm_reject_null:
        return (
            "a_statistically_superior",
            True,
            f"{head}{comp.system_a} outperformed {comp.system_b} (statistically significant, "
            f"Holm m={m_size} adj. p = {adj_p_str})",
            f"On pre-registered confirmatory hypothesis {comp.hypothesis_id} "
            f"({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, R={comp.n_runs} runs, "
            f"{comp.n_clusters} scenario clusters), {comp.system_a} outperformed {comp.system_b} "
            f"by {diff_str} (95% cluster-bootstrap CI {ci_str}, paired cluster permutation "
            f"{method_label} p = {raw_p_str}, Holm m={m_size} "
            f"adj. p = {adj_p_str} <= {alpha:.2f}).",
        )
    if diff > 0.0:
        return (
            "not_statistically_significant",
            False,
            f"{head}No statistically significant difference ({comp.system_a} did not statistically "
            f"beat {comp.system_b}; Holm m={m_size} adj. p = {adj_p_str})",
            f"{ctx}{comp.system_a} was numerically higher by {diff_str} (95% CI {ci_str}), but "
            f"did not reach significance after Holm m={m_size} adjustment "
            f"(raw perm p = {raw_p_str}, adj. p = {adj_p_str} > {alpha:.2f}).",
        )
    if diff == 0.0:
        return (
            "tie",
            False,
            f"{head}Tie (0.00 pp, Holm m={m_size} adj. p = {adj_p_str})",
            f"{ctx}both systems tied at {fmt_pct(comp.rate_a_pct)} cluster mean task success "
            f"(95% CI {ci_str}, raw perm p = {raw_p_str}, Holm adj. p = {adj_p_str}).",
        )
    if comp.holm_reject_null:
        return (
            "b_statistically_superior",
            False,
            f"{head}{comp.system_a} underperformed {comp.system_b} "
            f"(Holm m={m_size} adj. p = {adj_p_str})",
            f"{ctx}{comp.system_a} underperformed {comp.system_b} by {diff_str} (95% CI {ci_str}, "
            f"raw perm p = {raw_p_str}, Holm adj. p = {adj_p_str} <= {alpha:.2f}).",
        )
    return (
        "a_numerically_lower_not_significant",
        False,
        f"{head}{comp.system_a} did not beat {comp.system_b} (numerically lower by "
        f"{diff_str}, not significant, Holm adj. p = {adj_p_str})",
        f"{ctx}{comp.system_a} was numerically lower by {diff_str} (95% CI {ci_str}, "
        f"raw perm p = {raw_p_str}, Holm adj. p = {adj_p_str} > {alpha:.2f}).",
    )


def cluster_hypothesis_verdict(
    comp: ClusterHypothesisComparison, *, alpha: float = PRIMARY_ALPHA
) -> dict[str, Any]:
    """Produce a strictly honest statistical verdict for a v2 confirmatory cluster hypothesis."""
    raw_p, adj_p = comp.permutation.p_value, comp.holm_adjusted_p
    method_label = "exact" if comp.permutation.exact else f"MC ({comp.permutation.n_permutations})"
    status, a_beats_b, headline, statement = _cluster_narrative(
        comp,
        alpha,
        fmt_p(raw_p),
        fmt_p(adj_p),
        fmt_ci_pp(comp.ci_95_low_pct, comp.ci_95_high_pct),
        method_label,
    )
    return {
        "hypothesis_id": comp.hypothesis_id,
        "comparison_id": comp.comparison_id,
        "system_a": comp.system_a,
        "system_b": comp.system_b,
        "alpha": alpha,
        "is_confirmatory": comp.is_confirmatory,
        "holm_family_size": comp.holm_family_size,
        "status": status,
        "a_beats_b_statistically": a_beats_b,
        "diff_pct_points": comp.diff_pct_points,
        "raw_p_value": raw_p,
        "holm_adjusted_p": adj_p,
        "headline": headline,
        "statement": statement,
    }


def _v2_primary_status(comp: ClusterHypothesisComparison, a_beats_b: bool) -> str:
    if not comp.is_confirmatory:
        return "incomplete_confirmatory_family"
    if a_beats_b:
        return "m_statistically_superior"
    if comp.diff_pct_points > 0.0:
        return "not_statistically_significant"
    if comp.diff_pct_points == 0.0:
        return "tie"
    return (
        "b_statistically_superior"
        if comp.holm_reject_null
        else "m_numerically_lower_not_significant"
    )


def v2_primary_verdict(
    metrics: BenchmarkMetrics,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Derive v2/v3 primary_verdict from registered primary cluster hypothesis H1."""
    is_v3 = is_v3_metrics(metrics)
    sys_a, sys_b = ("M_v3", "M_v2") if is_v3 else ("M_v2", "M_v1")
    beats_key = "m_beats_v2_statistically" if is_v3 else "m_beats_v1_statistically"
    h1_comp = next((c for c in metrics.confirmatory_comparisons if c.hypothesis_id == "H1"), None)
    if h1_comp is not None:
        h1_verdict = cluster_hypothesis_verdict(h1_comp, alpha=alpha)
        a_beats_b = bool(
            h1_comp.is_confirmatory and h1_comp.diff_pct_points > 0.0 and h1_comp.holm_reject_null
        )
        return {
            **h1_verdict,
            "hypothesis_id": "H1",
            "status": _v2_primary_status(h1_comp, a_beats_b),
            "a_beats_b_statistically": a_beats_b,
            beats_key: a_beats_b,
        }
    return {
        "hypothesis_id": "H1",
        "comparison_id": f"H1:{sys_a}_vs_{sys_b}",
        "system_a": sys_a,
        "system_b": sys_b,
        "alpha": alpha,
        "is_confirmatory": False,
        "holm_family_size": len(CONFIRMATORY_SPECS),
        "status": "h1_not_evaluated",
        "a_beats_b_statistically": False,
        beats_key: False,
        "diff_pct_points": 0.0,
        "raw_p_value": 1.0,
        "holm_adjusted_p": 1.0,
        "headline": f"Primary confirmatory hypothesis H1 (`{sys_a} vs {sys_b}`) was not evaluated.",
        "statement": (
            f"Primary confirmatory hypothesis H1 ({sys_a} vs {sys_b}) was not evaluated in this "
            "variant subset."
        ),
    }
