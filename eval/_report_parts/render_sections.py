"""Markdown section builders for ``eval.report``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from eval._report_parts.models import CONFIRMATORY_SPECS
from eval._report_parts.verdicts import (
    cluster_hypothesis_verdict,
    fmt_ci_pp,
    fmt_diff_pp,
    fmt_p,
    fmt_pct,
)
from eval.metrics import BenchmarkMetrics, PairedComparison

_SECONDARY_TABLE_HEADER = (
    "| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | "
    "95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |"
)
_SECONDARY_TABLE_ALIGN = (
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
)


def _secondary_row(label: str, comp: PairedComparison) -> str:
    holm_p = fmt_p(comp.holm_adjusted_p) if comp.holm_adjusted_p is not None else "n/a"
    if comp.holm_reject_null is None:
        reject_str = "n/a"
    else:
        reject_str = "Yes" if comp.holm_reject_null else "No"
    return (
        f"| {label} | {comp.n_cases} | {comp.n_clusters} | "
        f"{fmt_pct(comp.rate_a_pct)} | {fmt_pct(comp.rate_b_pct)} | "
        f"{fmt_diff_pp(comp.diff_pct_points)} | "
        f"{fmt_ci_pp(comp.ci_95_low_pct, comp.ci_95_high_pct)} | "
        f"{comp.a_wins} / {comp.b_wins} | "
        f"{fmt_p(comp.mcnemar.p_value)} | {holm_p} | {reject_str} |"
    )


def _render_v2_confirmatory_block(metrics: BenchmarkMetrics) -> list[str]:
    m_conf = (
        metrics.confirmatory_comparisons[0].holm_family_size
        if metrics.confirmatory_comparisons
        else len(CONFIRMATORY_SPECS)
    )
    lines: list[str] = [
        f"## Confirmatory Cluster Comparisons (Holm m = {m_conf})",
        "",
        (
            f"Pre-registered confirmatory hypotheses evaluated on coupled `scenario_id` "
            f"cluster means across `R = {metrics.n_runs}` independent runs per variant "
            f"using a two-sided **paired cluster sign-flip permutation test** + 95% "
            f"cluster-bootstrap CI + step-down **Holm-Bonferroni** adjustment "
            f"(`m = {m_conf}`, `alpha = 0.05`)."
        ),
        "",
    ]
    if not metrics.confirmatory_comparisons:
        lines.append(
            "_No registered confirmatory cluster comparisons (H1/H2) were included in this "
            "variant subset._"
        )
        return lines

    lines.extend(
        [
            (
                "| Hypothesis | Comparison | Cases (R) | Clusters | Sys A % | Sys B % | "
                "Diff (A - B) | 95% Cluster CI | Discordant Clusters | Raw Perm p | "
                "Holm Adj. p | Holm Reject |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    conf_verdicts: list[dict[str, Any]] = []
    for comp in metrics.confirmatory_comparisons:
        conf_verdicts.append(cluster_hypothesis_verdict(comp))
        reject_str = "Yes" if comp.holm_reject_null else "No"
        lines.append(
            f"| `{comp.hypothesis_id}` | `{comp.system_a} vs {comp.system_b}` | "
            f"{comp.n_cases} (R={comp.n_runs}) | {comp.n_clusters} | "
            f"{fmt_pct(comp.rate_a_pct)} | {fmt_pct(comp.rate_b_pct)} | "
            f"{fmt_diff_pp(comp.diff_pct_points)} | "
            f"{fmt_ci_pp(comp.ci_95_low_pct, comp.ci_95_high_pct)} | "
            f"{comp.permutation.n_discordant_clusters} | "
            f"{fmt_p(comp.permutation.p_value)} | {fmt_p(comp.holm_adjusted_p)} | "
            f"{reject_str} |"
        )
    lines.append("")
    for cv in conf_verdicts:
        lines.append(f"- **Confirmatory Verdict:** {cv['headline']}")
    return lines


def _render_v2_exploratory_block(metrics: BenchmarkMetrics) -> list[str]:
    lines: list[str] = [
        "",
        "## Secondary & Exploratory Comparisons",
        "",
        (
            "All non-confirmatory slices below (including `M_v2 vs K_v2` and "
            "per-`scenario_family` breakdowns) are **exploratory** only and must not "
            "be treated as confirmatory claims."
        ),
        "",
    ]
    if metrics.descriptive_m_vs_k is None and not metrics.family_m_vs_s:
        lines.append("_No additional exploratory slice comparisons in this run._")
        return lines

    lines.extend([_SECONDARY_TABLE_HEADER, _SECONDARY_TABLE_ALIGN])
    if metrics.descriptive_m_vs_k is not None:
        lines.append(
            _secondary_row(
                f"`{metrics.descriptive_m_vs_k.system_a} vs "
                f"{metrics.descriptive_m_vs_k.system_b}` (exploratory)",
                metrics.descriptive_m_vs_k,
            )
        )
    for family, comp in metrics.family_m_vs_s.items():
        lines.append(
            _secondary_row(
                f"`{family}` (`{comp.system_a} vs {comp.system_b}`, exploratory)",
                comp,
            )
        )
    return lines


def render_v2_comparisons(metrics: BenchmarkMetrics) -> list[str]:
    return [*_render_v2_confirmatory_block(metrics), *_render_v2_exploratory_block(metrics)]


def render_v1_comparisons(metrics: BenchmarkMetrics, verdict: Mapping[str, Any]) -> list[str]:
    primary = metrics.primary_m_vs_s
    lines: list[str] = [
        "## Primary Confirmatory Comparison (`M vs S`)",
        "",
        (
            "This is the **sole pre-registered confirmatory comparison** (unadjusted exact "
            "two-sided McNemar test at `alpha = 0.05`, accompanied by a 95% "
            "cluster-bootstrap CI resampling `scenario_id` clusters so clean and injection "
            "pairs stay coupled)."
        ),
        "",
        (
            "| Comparison | Cases | Clusters | M Rate | S Rate | Diff (M - S) | "
            "95% Cluster CI | M Wins / S Wins | Ties (Pass / Fail) | McNemar Exact p |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| `M vs S` | {primary.n_cases} | {primary.n_clusters} | "
            f"{fmt_pct(primary.rate_a_pct)} | {fmt_pct(primary.rate_b_pct)} | "
            f"{fmt_diff_pp(primary.diff_pct_points)} | "
            f"{fmt_ci_pp(primary.ci_95_low_pct, primary.ci_95_high_pct)} | "
            f"{primary.a_wins} / {primary.b_wins} | "
            f"{primary.ties_both_pass} / {primary.ties_both_fail} | "
            f"{fmt_p(primary.mcnemar.p_value)} |"
        ),
        "",
        f"**Primary Verdict:** {verdict['headline']}",
        "",
        "## Secondary & Descriptive Comparisons",
        "",
        (
            f"All secondary comparisons below (`M vs K` and per-`scenario_family` "
            f"`M vs S`) are **descriptive / exploratory**. Step-down **Holm-Bonferroni** "
            f"adjustment is applied across all `m = {len(metrics.holm_secondary)}` "
            f"secondary tests at `alpha = 0.05`."
        ),
        "",
        _SECONDARY_TABLE_HEADER,
        _SECONDARY_TABLE_ALIGN,
    ]
    if metrics.descriptive_m_vs_k is not None:
        lines.append(_secondary_row("`M vs K` (overall)", metrics.descriptive_m_vs_k))
    for family, comp in metrics.family_m_vs_s.items():
        lines.append(_secondary_row(f"`{family}` (`M vs S`)", comp))
    if metrics.descriptive_m_vs_k is None:
        lines.extend(
            [
                "",
                "_Note: Keyword-router baseline `K` was not included in this evaluation run._",
            ]
        )
    return lines
