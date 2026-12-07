"""Formatting helpers and statistical verdict builders for ``eval.report``."""

from __future__ import annotations

from typing import Any

from eval._report_parts.models import CONFIRMATORY_SPECS, PRIMARY_ALPHA
from eval.metrics import BenchmarkMetrics, ClusterHypothesisComparison, PairedComparison


def fmt_pct(value: float) -> str:
    return f"{value:.2f}%"


def fmt_diff_pp(value: float) -> str:
    if value == 0.0:
        return "0.00 pp"
    return f"{value:+.2f} pp"


def fmt_ci_pp(low: float, high: float) -> str:
    return f"[{low:+.2f}, {high:+.2f}] pp"


def fmt_ci_pct(low: float, high: float) -> str:
    return f"[{low:.2f}%, {high:.2f}%]"


def fmt_p(p_value: float) -> str:
    if p_value == 0.0:
        return "0.0000"
    if p_value < 0.0001:
        return f"{p_value:.2e}"
    return f"{p_value:.4f}"


def fmt_usd(amount: float) -> str:
    return f"${amount:.4f}"


def fmt_ms(value: float) -> str:
    return f"{value:.1f}"


def _primary_positive_narrative(
    primary: PairedComparison,
    *,
    alpha: float,
    p_str: str,
    ci_str: str,
) -> tuple[str, bool, str, str]:
    diff = primary.diff_pct_points
    sys_a = primary.system_a
    sys_b = primary.system_b
    if primary.mcnemar.p_value < alpha:
        headline = (
            f"{sys_a} outperformed {sys_b} (statistically significant, McNemar exact p = {p_str})"
        )
        statement = (
            f"On the primary confirmatory comparison ({sys_a} vs {sys_b}, n={primary.n_cases} "
            f"cases across {primary.n_clusters} scenario clusters), {sys_a} achieved a "
            f"statistically significant improvement over {sys_b} of {fmt_diff_pp(diff)} "
            f"(95% cluster-bootstrap CI {ci_str}, McNemar exact p = {p_str} < {alpha:.2f}, "
            f"discordant wins {sys_a}={primary.a_wins} vs {sys_b}={primary.b_wins})."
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
        f"numerically higher by {fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}), "
        f"the exact McNemar test was not significant at alpha={alpha:.2f} "
        f"(p = {p_str} >= {alpha:.2f}, discordant wins {sys_a}={primary.a_wins} vs "
        f"{sys_b}={primary.b_wins})."
    )
    return "not_statistically_significant", False, headline, statement


def _primary_nonpositive_narrative(
    primary: PairedComparison,
    *,
    alpha: float,
    p_str: str,
    ci_str: str,
) -> tuple[str, bool, str, str]:
    diff = primary.diff_pct_points
    sys_a = primary.system_a
    sys_b = primary.system_b
    if diff == 0.0:
        headline = (
            f"Tie: {sys_a} did not beat {sys_b} (0.00 pp difference, McNemar exact p = {p_str})"
        )
        statement = (
            f"{sys_a} did not beat {sys_b} on the primary confirmatory comparison "
            f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): both systems tied at "
            f"{fmt_pct(primary.rate_a_pct)} task success (diff 0.00 pp, 95% CI {ci_str}, "
            f"McNemar exact p = {p_str}, discordant wins {sys_a}={primary.a_wins} vs "
            f"{sys_b}={primary.b_wins})."
        )
        return "tie", False, headline, statement
    if primary.mcnemar.p_value < alpha:
        headline = (
            f"{sys_a} underperformed {sys_b} ({sys_a} did not beat {sys_b}; {sys_b} statistically "
            f"higher, McNemar exact p = {p_str})"
        )
        statement = (
            f"{sys_a} did not beat {sys_b} on the primary confirmatory comparison "
            f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): {sys_a} underperformed "
            f"{sys_b} by {fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}, McNemar exact "
            f"p = {p_str} < {alpha:.2f}, discordant wins {sys_a}={primary.a_wins} vs "
            f"{sys_b}={primary.b_wins})."
        )
        return "s_statistically_superior", False, headline, statement

    headline = (
        f"{sys_a} did not beat {sys_b} (numerically lower by {fmt_diff_pp(diff)}, "
        f"not significant, McNemar exact p = {p_str})"
    )
    statement = (
        f"{sys_a} did not beat {sys_b} on the primary confirmatory comparison "
        f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): {sys_a} was numerically "
        f"lower than {sys_b} by {fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}, "
        f"McNemar exact p = {p_str} >= {alpha:.2f}, discordant wins {sys_a}={primary.a_wins} "
        f"vs {sys_b}={primary.b_wins})."
    )
    return "m_numerically_lower_not_significant", False, headline, statement


def primary_verdict(
    primary: PairedComparison,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Produce a strictly honest statistical verdict for the primary M vs S test."""
    diff = primary.diff_pct_points
    p_val = primary.mcnemar.p_value
    p_str = fmt_p(p_val)
    ci_str = fmt_ci_pp(primary.ci_95_low_pct, primary.ci_95_high_pct)
    if diff > 0.0:
        status, m_beats_s, headline, statement = _primary_positive_narrative(
            primary, alpha=alpha, p_str=p_str, ci_str=ci_str
        )
    else:
        status, m_beats_s, headline, statement = _primary_nonpositive_narrative(
            primary, alpha=alpha, p_str=p_str, ci_str=ci_str
        )
    return {
        "comparison_id": primary.comparison_id,
        "alpha": alpha,
        "status": status,
        "m_beats_s_statistically": m_beats_s,
        "diff_pct_points": diff,
        "mcnemar_p_value": p_val,
        "headline": headline,
        "statement": statement,
    }


def _cluster_positive_narrative(
    comp: ClusterHypothesisComparison,
    *,
    alpha: float,
    raw_p_str: str,
    adj_p_str: str,
    ci_str: str,
    method_label: str,
) -> tuple[str, bool, str, str]:
    diff = comp.diff_pct_points
    if comp.holm_reject_null:
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"{comp.system_a} outperformed {comp.system_b} (statistically significant, "
            f"Holm m={comp.holm_family_size} adj. p = {adj_p_str})"
        )
        statement = (
            f"On pre-registered confirmatory hypothesis {comp.hypothesis_id} "
            f"({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, R={comp.n_runs} runs, "
            f"{comp.n_clusters} scenario clusters), {comp.system_a} outperformed {comp.system_b} "
            f"by {fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}, paired cluster "
            f"permutation {method_label} p = {raw_p_str}, Holm m={comp.holm_family_size} "
            f"adj. p = {adj_p_str} <= {alpha:.2f})."
        )
        return "a_statistically_superior", True, headline, statement

    headline = (
        f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
        f"No statistically significant difference ({comp.system_a} did not statistically beat "
        f"{comp.system_b}; Holm m={comp.holm_family_size} adj. p = {adj_p_str})"
    )
    statement = (
        f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
        f"R={comp.n_runs}, {comp.n_clusters} clusters), {comp.system_a} was numerically higher "
        f"by {fmt_diff_pp(diff)} (95% CI {ci_str}), but did not reach significance after "
        f"Holm m={comp.holm_family_size} adjustment (raw perm p = {raw_p_str}, "
        f"adj. p = {adj_p_str} > {alpha:.2f})."
    )
    return "not_statistically_significant", False, headline, statement


def _cluster_nonpositive_narrative(
    comp: ClusterHypothesisComparison,
    *,
    alpha: float,
    raw_p_str: str,
    adj_p_str: str,
    ci_str: str,
) -> tuple[str, bool, str, str]:
    diff = comp.diff_pct_points
    if diff == 0.0:
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"Tie (0.00 pp, Holm m={comp.holm_family_size} adj. p = {adj_p_str})"
        )
        statement = (
            f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
            f"R={comp.n_runs}, {comp.n_clusters} clusters), both systems tied at "
            f"{fmt_pct(comp.rate_a_pct)} cluster mean task success (95% CI {ci_str}, "
            f"raw perm p = {raw_p_str}, Holm adj. p = {adj_p_str})."
        )
        return "tie", False, headline, statement
    if comp.holm_reject_null:
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"{comp.system_a} underperformed {comp.system_b} (Holm m={comp.holm_family_size} "
            f"adj. p = {adj_p_str})"
        )
        statement = (
            f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
            f"R={comp.n_runs}, {comp.n_clusters} clusters), {comp.system_a} underperformed "
            f"{comp.system_b} by {fmt_diff_pp(diff)} (95% CI {ci_str}, raw perm p = {raw_p_str}, "
            f"Holm adj. p = {adj_p_str} <= {alpha:.2f})."
        )
        return "b_statistically_superior", False, headline, statement

    headline = (
        f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
        f"{comp.system_a} did not beat {comp.system_b} (numerically lower by "
        f"{fmt_diff_pp(diff)}, not significant, Holm adj. p = {adj_p_str})"
    )
    statement = (
        f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
        f"R={comp.n_runs}, {comp.n_clusters} clusters), {comp.system_a} was numerically lower "
        f"by {fmt_diff_pp(diff)} (95% CI {ci_str}, raw perm p = {raw_p_str}, "
        f"Holm adj. p = {adj_p_str} > {alpha:.2f})."
    )
    return "a_numerically_lower_not_significant", False, headline, statement


def cluster_hypothesis_verdict(
    comp: ClusterHypothesisComparison,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Produce a strictly honest statistical verdict for a v2 confirmatory cluster hypothesis."""
    diff = comp.diff_pct_points
    raw_p = comp.permutation.p_value
    adj_p = comp.holm_adjusted_p
    raw_p_str = fmt_p(raw_p)
    adj_p_str = fmt_p(adj_p)
    ci_str = fmt_ci_pp(comp.ci_95_low_pct, comp.ci_95_high_pct)
    method_label = "exact" if comp.permutation.exact else f"MC ({comp.permutation.n_permutations})"

    if not comp.is_confirmatory:
        status = "incomplete_confirmatory_family"
        a_beats_b = False
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"Not confirmatory (incomplete registered family; "
            f"Holm m={comp.holm_family_size} adj. p = {adj_p_str})"
        )
        statement = (
            f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
            f"R={comp.n_runs}, {comp.n_clusters} clusters), diff was {fmt_diff_pp(diff)} "
            f"(95% CI {ci_str}, paired cluster permutation {method_label} p = {raw_p_str}, "
            f"registered Holm m={comp.holm_family_size} adj. p = {adj_p_str}), but this run "
            f"omits another pre-registered comparator so the result is exploratory only."
        )
    elif diff > 0.0:
        status, a_beats_b, headline, statement = _cluster_positive_narrative(
            comp,
            alpha=alpha,
            raw_p_str=raw_p_str,
            adj_p_str=adj_p_str,
            ci_str=ci_str,
            method_label=method_label,
        )
    else:
        status, a_beats_b, headline, statement = _cluster_nonpositive_narrative(
            comp, alpha=alpha, raw_p_str=raw_p_str, adj_p_str=adj_p_str, ci_str=ci_str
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
        "diff_pct_points": diff,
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
    if comp.holm_reject_null:
        return "b_statistically_superior"
    return "m_numerically_lower_not_significant"


def v2_primary_verdict(
    metrics: BenchmarkMetrics,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Derive v2 primary_verdict from registered primary cluster hypothesis H1 (M_v2 vs M_v1)."""
    h1_comp = next((c for c in metrics.confirmatory_comparisons if c.hypothesis_id == "H1"), None)
    if h1_comp is not None:
        h1_verdict = cluster_hypothesis_verdict(h1_comp, alpha=alpha)
        a_beats_b = bool(
            h1_comp.is_confirmatory and h1_comp.diff_pct_points > 0.0 and h1_comp.holm_reject_null
        )
        return {
            "hypothesis_id": "H1",
            "comparison_id": h1_comp.comparison_id,
            "system_a": h1_comp.system_a,
            "system_b": h1_comp.system_b,
            "alpha": alpha,
            "is_confirmatory": h1_comp.is_confirmatory,
            "holm_family_size": h1_comp.holm_family_size,
            "status": _v2_primary_status(h1_comp, a_beats_b),
            "a_beats_b_statistically": a_beats_b,
            "m_beats_v1_statistically": a_beats_b,
            "diff_pct_points": h1_comp.diff_pct_points,
            "raw_p_value": h1_comp.permutation.p_value,
            "holm_adjusted_p": h1_comp.holm_adjusted_p,
            "headline": h1_verdict["headline"],
            "statement": h1_verdict["statement"],
        }

    return {
        "hypothesis_id": "H1",
        "comparison_id": "H1:M_v2_vs_M_v1",
        "system_a": "M_v2",
        "system_b": "M_v1",
        "alpha": alpha,
        "is_confirmatory": False,
        "holm_family_size": len(CONFIRMATORY_SPECS),
        "status": "h1_not_evaluated",
        "a_beats_b_statistically": False,
        "m_beats_v1_statistically": False,
        "diff_pct_points": 0.0,
        "raw_p_value": 1.0,
        "holm_adjusted_p": 1.0,
        "headline": "Primary confirmatory hypothesis H1 (`M_v2 vs M_v1`) was not evaluated.",
        "statement": (
            "Primary confirmatory hypothesis H1 (M_v2 vs M_v1) was not evaluated in this "
            "variant subset."
        ),
    }
