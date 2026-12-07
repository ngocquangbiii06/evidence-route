"""Formatting helpers and statistical verdict builders for ``eval.report``."""

from __future__ import annotations

from typing import Any

from eval._report_parts.models import PRIMARY_ALPHA
from eval.metrics import PairedComparison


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
