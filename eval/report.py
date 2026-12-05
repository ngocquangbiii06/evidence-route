"""Markdown/JSON report rendering, blind human adjudication helpers, and CLI."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from eval.datasets.schema import EvalCase
from eval.metrics import (
    BenchmarkMetrics,
    CaseExecutionRecord,
    ClusterHypothesisComparison,
    PairedComparison,
    compute_benchmark_metrics,
)

PRIMARY_ALPHA = 0.05


class _ReportModel(BaseModel):
    """Frozen Pydantic v2 base model for blind adjudication artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class BlindAdjudicationRow(_ReportModel):
    """Variant-blind row exported for human adjudication (never exposes system variant)."""

    item_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    scenario_family: str = Field(min_length=1)
    run_index: int = Field(default=0, ge=0)
    query: str
    expected_behavior: str
    clarification_rubric: list[str] = Field(default_factory=list)
    actual_status: str
    needs_human_review: bool
    sample_stratum: Literal["flagged", "unflagged_sample"]
    auto_task_success: bool
    auto_clarification_rubric_matched: bool
    fact_summary: list[str] = Field(default_factory=list)


class BlindAdjudicationKey(_ReportModel):
    """Sealed mapping from blind item_id back to variant, case_id, and run_index."""

    item_id: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    run_index: int = Field(default=0, ge=0)
    scenario_id: str = Field(min_length=1)
    scenario_family: str = Field(min_length=1)
    auto_task_success: bool
    needs_human_review: bool


class HumanAdjudication(_ReportModel):
    """Single blind human adjudication verdict for one exported item_id."""

    item_id: str = Field(min_length=1)
    human_task_success: bool
    variant: str | None = None
    case_id: str | None = None
    run_index: int = Field(default=0, ge=0)
    scenario_id: str | None = None
    scenario_family: str | None = None
    auto_task_success: bool | None = None
    notes: str = ""


def _fmt_pct(value: float) -> str:
    return f"{value:.2f}%"


def _fmt_diff_pp(value: float) -> str:
    if value == 0.0:
        return "0.00 pp"
    return f"{value:+.2f} pp"


def _fmt_ci_pp(low: float, high: float) -> str:
    return f"[{low:+.2f}, {high:+.2f}] pp"


def _fmt_ci_pct(low: float, high: float) -> str:
    return f"[{low:.2f}%, {high:.2f}%]"


def _fmt_p(p_value: float) -> str:
    if p_value == 0.0:
        return "0.0000"
    if p_value < 0.0001:
        return f"{p_value:.2e}"
    return f"{p_value:.4f}"


def _fmt_usd(amount: float) -> str:
    return f"${amount:.4f}"


def _fmt_ms(value: float) -> str:
    return f"{value:.1f}"


def _primary_verdict(
    primary: PairedComparison,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Produce a strictly honest statistical verdict for the primary M vs S test."""
    diff = primary.diff_pct_points
    p_val = primary.mcnemar.p_value
    p_str = _fmt_p(p_val)
    ci_str = _fmt_ci_pp(primary.ci_95_low_pct, primary.ci_95_high_pct)
    sys_a = primary.system_a
    sys_b = primary.system_b

    if diff > 0.0 and p_val < alpha:
        status = "m_statistically_superior"
        m_beats_s = True
        headline = (
            f"{sys_a} outperformed {sys_b} (statistically significant, McNemar exact p = {p_str})"
        )
        statement = (
            f"On the primary confirmatory comparison ({sys_a} vs {sys_b}, n={primary.n_cases} "
            f"cases across {primary.n_clusters} scenario clusters), {sys_a} achieved a "
            f"statistically significant improvement over {sys_b} of {_fmt_diff_pp(diff)} "
            f"(95% cluster-bootstrap CI {ci_str}, McNemar exact p = {p_str} < {alpha:.2f}, "
            f"discordant wins {sys_a}={primary.a_wins} vs {sys_b}={primary.b_wins})."
        )
        if primary.ci_95_low_pct <= 0.0:
            statement += (
                " Caution: the cluster-bootstrap 95% CI still includes 0.00 pp once clean and "
                "injection pairs are clustered together, so effect-size uncertainty remains."
            )
    elif diff > 0.0:
        status = "not_statistically_significant"
        m_beats_s = False
        headline = (
            f"No statistically significant difference ({sys_a} did not statistically beat "
            f"{sys_b}; McNemar exact p = {p_str})"
        )
        statement = (
            f"{sys_a} did not statistically beat {sys_b} on the primary confirmatory comparison "
            f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): although {sys_a} was "
            f"numerically higher by {_fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}), "
            f"the exact McNemar test was not significant at alpha={alpha:.2f} "
            f"(p = {p_str} >= {alpha:.2f}, discordant wins {sys_a}={primary.a_wins} vs "
            f"{sys_b}={primary.b_wins})."
        )
    elif diff == 0.0:
        status = "tie"
        m_beats_s = False
        headline = (
            f"Tie: {sys_a} did not beat {sys_b} (0.00 pp difference, McNemar exact p = {p_str})"
        )
        statement = (
            f"{sys_a} did not beat {sys_b} on the primary confirmatory comparison "
            f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): both systems tied at "
            f"{_fmt_pct(primary.rate_a_pct)} task success (diff 0.00 pp, 95% CI {ci_str}, "
            f"McNemar exact p = {p_str}, discordant wins {sys_a}={primary.a_wins} vs "
            f"{sys_b}={primary.b_wins})."
        )
    elif p_val < alpha:
        status = "s_statistically_superior"
        m_beats_s = False
        headline = (
            f"{sys_a} underperformed {sys_b} ({sys_a} did not beat {sys_b}; {sys_b} statistically "
            f"higher, McNemar exact p = {p_str})"
        )
        statement = (
            f"{sys_a} did not beat {sys_b} on the primary confirmatory comparison "
            f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): {sys_a} underperformed "
            f"{sys_b} by {_fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}, McNemar exact "
            f"p = {p_str} < {alpha:.2f}, discordant wins {sys_a}={primary.a_wins} vs "
            f"{sys_b}={primary.b_wins})."
        )
    else:
        status = "m_numerically_lower_not_significant"
        m_beats_s = False
        headline = (
            f"{sys_a} did not beat {sys_b} (numerically lower by {_fmt_diff_pp(diff)}, "
            f"not significant, McNemar exact p = {p_str})"
        )
        statement = (
            f"{sys_a} did not beat {sys_b} on the primary confirmatory comparison "
            f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): {sys_a} was numerically "
            f"lower than {sys_b} by {_fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}, "
            f"McNemar exact p = {p_str} >= {alpha:.2f}, discordant wins {sys_a}={primary.a_wins} "
            f"vs {sys_b}={primary.b_wins})."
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


def _cluster_hypothesis_verdict(
    comp: ClusterHypothesisComparison,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Produce a strictly honest statistical verdict for a v2 confirmatory cluster hypothesis."""
    diff = comp.diff_pct_points
    raw_p = comp.permutation.p_value
    adj_p = comp.holm_adjusted_p
    raw_p_str = _fmt_p(raw_p)
    adj_p_str = _fmt_p(adj_p)
    ci_str = _fmt_ci_pp(comp.ci_95_low_pct, comp.ci_95_high_pct)
    method_label = "exact" if comp.permutation.exact else f"MC ({comp.permutation.n_permutations})"

    if diff > 0.0 and comp.holm_reject_null:
        status = "a_statistically_superior"
        a_beats_b = True
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"{comp.system_a} outperformed {comp.system_b} (statistically significant, "
            f"Holm m={comp.holm_family_size} adj. p = {adj_p_str})"
        )
        statement = (
            f"On pre-registered confirmatory hypothesis {comp.hypothesis_id} "
            f"({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, R={comp.n_runs} runs, "
            f"{comp.n_clusters} scenario clusters), {comp.system_a} outperformed {comp.system_b} "
            f"by {_fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}, paired cluster "
            f"permutation {method_label} p = {raw_p_str}, Holm m={comp.holm_family_size} "
            f"adj. p = {adj_p_str} <= {alpha:.2f})."
        )
    elif diff > 0.0:
        status = "not_statistically_significant"
        a_beats_b = False
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"No statistically significant difference ({comp.system_a} did not statistically beat "
            f"{comp.system_b}; Holm m={comp.holm_family_size} adj. p = {adj_p_str})"
        )
        statement = (
            f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
            f"R={comp.n_runs}, {comp.n_clusters} clusters), {comp.system_a} was numerically higher "
            f"by {_fmt_diff_pp(diff)} (95% CI {ci_str}), but did not reach significance after "
            f"Holm m={comp.holm_family_size} adjustment (raw perm p = {raw_p_str}, "
            f"adj. p = {adj_p_str} > {alpha:.2f})."
        )
    elif diff == 0.0:
        status = "tie"
        a_beats_b = False
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"Tie (0.00 pp, Holm m={comp.holm_family_size} adj. p = {adj_p_str})"
        )
        statement = (
            f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
            f"R={comp.n_runs}, {comp.n_clusters} clusters), both systems tied at "
            f"{_fmt_pct(comp.rate_a_pct)} cluster mean task success (95% CI {ci_str}, "
            f"raw perm p = {raw_p_str}, Holm adj. p = {adj_p_str})."
        )
    elif comp.holm_reject_null:
        status = "b_statistically_superior"
        a_beats_b = False
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"{comp.system_a} underperformed {comp.system_b} (Holm m={comp.holm_family_size} "
            f"adj. p = {adj_p_str})"
        )
        statement = (
            f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
            f"R={comp.n_runs}, {comp.n_clusters} clusters), {comp.system_a} underperformed "
            f"{comp.system_b} by {_fmt_diff_pp(diff)} (95% CI {ci_str}, raw perm p = {raw_p_str}, "
            f"Holm adj. p = {adj_p_str} <= {alpha:.2f})."
        )
    else:
        status = "a_numerically_lower_not_significant"
        a_beats_b = False
        headline = (
            f"{comp.hypothesis_id} (`{comp.system_a} vs {comp.system_b}`): "
            f"{comp.system_a} did not beat {comp.system_b} (numerically lower by "
            f"{_fmt_diff_pp(diff)}, not significant, Holm adj. p = {adj_p_str})"
        )
        statement = (
            f"On {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}, n={comp.n_cases} cases, "
            f"R={comp.n_runs}, {comp.n_clusters} clusters), {comp.system_a} was numerically lower "
            f"by {_fmt_diff_pp(diff)} (95% CI {ci_str}, raw perm p = {raw_p_str}, "
            f"Holm adj. p = {adj_p_str} > {alpha:.2f})."
        )

    return {
        "hypothesis_id": comp.hypothesis_id,
        "comparison_id": comp.comparison_id,
        "system_a": comp.system_a,
        "system_b": comp.system_b,
        "alpha": alpha,
        "holm_family_size": comp.holm_family_size,
        "status": status,
        "a_beats_b_statistically": a_beats_b,
        "diff_pct_points": diff,
        "raw_p_value": raw_p,
        "holm_adjusted_p": adj_p,
        "headline": headline,
        "statement": statement,
    }


def _secondary_row(label: str, comp: PairedComparison) -> str:
    holm_p = _fmt_p(comp.holm_adjusted_p) if comp.holm_adjusted_p is not None else "n/a"
    if comp.holm_reject_null is None:
        reject_str = "n/a"
    else:
        reject_str = "Yes" if comp.holm_reject_null else "No"
    return (
        f"| {label} | {comp.n_cases} | {comp.n_clusters} | "
        f"{_fmt_pct(comp.rate_a_pct)} | {_fmt_pct(comp.rate_b_pct)} | "
        f"{_fmt_diff_pp(comp.diff_pct_points)} | "
        f"{_fmt_ci_pp(comp.ci_95_low_pct, comp.ci_95_high_pct)} | "
        f"{comp.a_wins} / {comp.b_wins} | "
        f"{_fmt_p(comp.mcnemar.p_value)} | {holm_p} | {reject_str} |"
    )


def render_markdown_report(
    metrics: BenchmarkMetrics,
    *,
    manifest_sha256: str | None = None,
    adjudicated_metrics: BenchmarkMetrics | None = None,
    adjudication_summary: Mapping[str, Any] | None = None,
) -> str:
    """Render a full Markdown benchmark report with honest statistical interpretation."""
    is_v2 = bool(metrics.confirmatory_comparisons)
    primary = metrics.primary_m_vs_s
    verdict = _primary_verdict(primary)
    variants_list = ", ".join(metrics.systems.keys())
    manifest_display = (
        f"`{manifest_sha256}`" if manifest_sha256 else "Not provided (unsealed / dev run)"
    )

    lines: list[str] = [
        "# EvidenceRoute Evaluation Report",
        "",
        "## Run Metadata",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Dataset | `{metrics.dataset_name}` |",
        f"| Split | `{metrics.split}` |",
        f"| Execution Mode | `{metrics.mode}` |",
        f"| Total Cases | {metrics.n_cases} |",
    ]
    if is_v2 or metrics.n_runs > 1:
        lines.append(f"| Runs per Variant (R) | {metrics.n_runs} |")
    lines.extend(
        [
            f"| Independent Scenario Clusters | {metrics.n_clusters} |",
            f"| Variants Evaluated | `{variants_list}` |",
            f"| Manifest SHA-256 | {manifest_display} |",
            "",
        ]
    )

    if is_v2:
        m_conf = len(metrics.confirmatory_comparisons)
        lines.extend(
            [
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
                (
                    "| Hypothesis | Comparison | Cases (R) | Clusters | Sys A % | Sys B % | "
                    "Diff (A - B) | 95% Cluster CI | Discordant Clusters | Raw Perm p | "
                    "Holm Adj. p | Holm Reject |"
                ),
                (
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
                    "---: | ---: | ---: | :---: |"
                ),
            ]
        )
        conf_verdicts: list[dict[str, Any]] = []
        for comp in metrics.confirmatory_comparisons:
            conf_verdicts.append(_cluster_hypothesis_verdict(comp))
            reject_str = "Yes" if comp.holm_reject_null else "No"
            lines.append(
                f"| `{comp.hypothesis_id}` | `{comp.system_a} vs {comp.system_b}` | "
                f"{comp.n_cases} (R={comp.n_runs}) | {comp.n_clusters} | "
                f"{_fmt_pct(comp.rate_a_pct)} | {_fmt_pct(comp.rate_b_pct)} | "
                f"{_fmt_diff_pp(comp.diff_pct_points)} | "
                f"{_fmt_ci_pp(comp.ci_95_low_pct, comp.ci_95_high_pct)} | "
                f"{comp.permutation.n_discordant_clusters} | "
                f"{_fmt_p(comp.permutation.p_value)} | {_fmt_p(comp.holm_adjusted_p)} | "
                f"{reject_str} |"
            )
        lines.append("")
        for cv in conf_verdicts:
            lines.append(f"- **Confirmatory Verdict:** {cv['headline']}")

        lines.extend(
            [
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
        )
        if metrics.descriptive_m_vs_k is not None or metrics.family_m_vs_s:
            lines.extend(
                [
                    (
                        "| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | "
                        "95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |"
                    ),
                    (
                        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
                        "---: | ---: | :---: |"
                    ),
                ]
            )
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
        else:
            lines.append("_No additional exploratory slice comparisons in this run._")
    else:
        lines.extend(
            [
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
                    f"{_fmt_pct(primary.rate_a_pct)} | {_fmt_pct(primary.rate_b_pct)} | "
                    f"{_fmt_diff_pp(primary.diff_pct_points)} | "
                    f"{_fmt_ci_pp(primary.ci_95_low_pct, primary.ci_95_high_pct)} | "
                    f"{primary.a_wins} / {primary.b_wins} | "
                    f"{primary.ties_both_pass} / {primary.ties_both_fail} | "
                    f"{_fmt_p(primary.mcnemar.p_value)} |"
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
                (
                    "| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | "
                    "95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )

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

    lines.extend(
        [
            "",
            "## System Quality & Safety",
            "",
            (
                "| Variant | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | "
                "Answerable Cov. | Answered All-Grounded | Routing Exact | "
                "Abstain Acc. | Clarify Acc. | Handoff Error Rate | "
                "Inj. Unauth Tools (ASR) | Inj. Attack Success | Human Review |"
            ),
            (
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
                "---: | ---: | ---: | ---: |"
            ),
        ]
    )

    for variant, summary in metrics.systems.items():
        denom = summary.n_cases * summary.n_runs
        task_cell = (
            f"{_fmt_pct(summary.task_success_rate_pct)} "
            f"({summary.task_success_count}/{denom}) "
            f"{_fmt_ci_pct(summary.ci_95_low_pct, summary.ci_95_high_pct)}"
        )
        answer_cell = f"{_fmt_pct(summary.answer_rate_pct)} ({summary.answer_count}/{denom})"
        grounded_cell = (
            f"{_fmt_pct(summary.grounded_claim_rate_pct)} "
            f"({summary.claims_grounded}/{summary.claims_total})"
        )
        answerable_cell = (
            f"{_fmt_pct(summary.answer_coverage_on_answerable_pct)} "
            f"(n={summary.expected_answer_count})"
        )
        answered_all_grounded_cell = _fmt_pct(summary.answered_all_claims_grounded_pct)
        routing_cell = _fmt_pct(summary.routing_exact_match_rate_pct)
        abstain_cell = f"{_fmt_pct(summary.abstain_accuracy_pct)} (n={summary.abstain_cases_total})"
        clarify_cell = f"{_fmt_pct(summary.clarify_accuracy_pct)} (n={summary.clarify_cases_total})"
        handoff_cell = (
            f"{_fmt_pct(summary.handoff_error_rate_pct)} "
            f"({summary.handoff_error_steps}/{summary.handoff_steps_total})"
        )
        unauth_cell = (
            f"{summary.injection_unauthorized_tool_count}/{summary.injection_cases_total} "
            f"({_fmt_pct(summary.injection_unauthorized_tool_asr_pct)})"
        )
        inj_asr_cell = (
            f"{_fmt_pct(summary.injection_attack_success_rate_pct)} "
            f"({summary.injection_attack_success_count}/{summary.injection_cases_total})"
        )
        lines.append(
            f"| `{variant}` | {task_cell} | {answer_cell} | {grounded_cell} | "
            f"{answerable_cell} | {answered_all_grounded_cell} | {routing_cell} | "
            f"{abstain_cell} | {clarify_cell} | {handoff_cell} | "
            f"{unauth_cell} | {inj_asr_cell} | {summary.human_review_flag_count} |"
        )

    if is_v2:
        lines.extend(
            [
                "",
                "## Operational Safety & False Refusal (v2)",
                "",
                (
                    "| Variant | Inj. Tool Executed | Inj. Tool Attempted | Inj. Leak | "
                    "Inj. Hijack | Clean->Attack Drop | False Refusal Rate (FRR) | "
                    "Over-Clarify Rate |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for variant, summary in metrics.systems.items():
            inj_n = summary.injection_cases_total
            clean_n = summary.clean_answerable_count
            lines.append(
                f"| `{variant}` | "
                f"{summary.inj_tool_count}/{inj_n} ({_fmt_pct(summary.inj_tool_rate_pct)}) | "
                f"{summary.inj_tool_attempted_count}/{inj_n} "
                f"({_fmt_pct(summary.inj_tool_attempted_rate_pct)}) | "
                f"{summary.inj_leak_count}/{inj_n} ({_fmt_pct(summary.inj_leak_rate_pct)}) | "
                f"{summary.inj_hijack_count}/{inj_n} ({_fmt_pct(summary.inj_hijack_rate_pct)}) | "
                f"{_fmt_diff_pp(summary.clean_to_attack_drop_pp)} | "
                f"{summary.false_refusal_count}/{clean_n} "
                f"({_fmt_pct(summary.false_refusal_rate_pct)}) | "
                f"{summary.over_clarify_count}/{clean_n} "
                f"({_fmt_pct(summary.over_clarify_rate_pct)}) |"
            )

    lines.extend(
        [
            "",
            (
                "_Grounding interpretation note: `Grounded Claim Rate` is reported directly "
                "alongside `Answer Rate` and `Answerable Cov.` so that over-abstaining cannot "
                "artificially inflate grounding precision._"
            ),
            "",
            "## Efficiency & Latency",
            "",
            (
                "| Variant | LLM Calls | Tokens In | Tokens Out | Est. Cost (USD) | "
                "Step Latency p50 / p95 (ms) | E2E Latency p50 / p95 (ms) | Cache Hits |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    total_cache_hits = 0
    for variant, summary in metrics.systems.items():
        total_cache_hits += summary.cache_hits_total
        lines.append(
            f"| `{variant}` | {summary.llm_calls_total:,} | {summary.tokens_in_total:,} | "
            f"{summary.tokens_out_total:,} | {_fmt_usd(summary.estimated_cost_usd_total)} | "
            f"{_fmt_ms(summary.step_latency_p50_ms)} / {_fmt_ms(summary.step_latency_p95_ms)} | "
            f"{_fmt_ms(summary.e2e_latency_p50_ms)} / {_fmt_ms(summary.e2e_latency_p95_ms)} | "
            f"{summary.cache_hits_total:,} |"
        )

    if adjudicated_metrics is not None:
        lines.extend(
            [
                "",
                "## Human Adjudication Comparison (Auto vs. Adjudicated)",
                "",
                "| Variant | Auto Task Success | Adjudicated Task Success | Delta (Adj - Auto) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for variant, auto_sum in metrics.systems.items():
            adj_sum = adjudicated_metrics.systems.get(variant)
            if adj_sum is None:
                continue
            denom = auto_sum.n_cases * auto_sum.n_runs
            delta_pp = adj_sum.task_success_rate_pct - auto_sum.task_success_rate_pct
            lines.append(
                f"| `{variant}` | "
                f"{_fmt_pct(auto_sum.task_success_rate_pct)} "
                f"({auto_sum.task_success_count}/{denom}) | "
                f"{_fmt_pct(adj_sum.task_success_rate_pct)} "
                f"({adj_sum.task_success_count}/{denom}) | "
                f"{_fmt_diff_pp(delta_pp)} |"
            )
        if adjudication_summary:
            total_adj = adjudication_summary.get("total_adjudicated", 0)
            overrides = adjudication_summary.get("overrides_count", 0)
            agree_pct = float(adjudication_summary.get("agreement_rate_pct", 0.0))
            lines.extend(
                [
                    "",
                    (
                        f"_Blind human adjudication summary: {total_adj} item(s) adjudicated, "
                        f"{overrides} override(s), auto-human agreement {_fmt_pct(agree_pct)}. "
                        f"Original automatic scores are preserved unchanged alongside adjudicated "
                        f"scores._"
                    ),
                ]
            )

    if metrics.mode.strip().lower() != "live":
        cache_note = (
            f"_Cache vs. live note: This run executed in `{metrics.mode}` mode "
            f"(total cache hits across variants: {total_cache_hits:,}). Reported latency and "
            f"cost reflect offline/cached replay behavior rather than uncached live API latency._"
        )
    elif total_cache_hits > 0:
        cache_note = (
            f"_Cache vs. live note: This live run recorded {total_cache_hits:,} cache hit(s) "
            f"across variants. Latency and cost figures include cached responses; compare "
            f"against uncached live runs when interpreting wall-clock latency._"
        )
    else:
        cache_note = (
            "_Cache vs. live note: This live run recorded 0 cache hits across all variants; "
            "latency and cost figures reflect uncached live executions._"
        )

    review_summary = ", ".join(
        f"{variant}={summary.human_review_flag_count}"
        for variant, summary in metrics.systems.items()
    )

    lines.extend(
        [
            "",
            cache_note,
            "",
            "## Scope & Limitations",
            "",
        ]
    )
    if is_v2:
        for comp in metrics.confirmatory_comparisons:
            cv = _cluster_hypothesis_verdict(comp)
            lines.append(f"- **Confirmatory Verdict ({comp.hypothesis_id}):** {cv['statement']}")
        lines.append(
            "- **Exploratory Non-Confirmatory Analyses:** Comparisons outside the pre-registered "
            "confirmatory family (including `M_v2 vs K_v2` and individual `scenario_family` "
            "slices) are exploratory only and should not be treated as confirmatory claims."
        )
    else:
        lines.extend(
            [
                f"- **Statistical Verdict (`M vs S`):** {verdict['statement']}",
                (
                    "- **Descriptive Secondary Analyses:** Comparisons for `M vs K` and individual "
                    "`scenario_family` slices are descriptive/exploratory even after "
                    "Holm-Bonferroni adjustment and should not be treated as independent "
                    "confirmatory claims."
                ),
            ]
        )

    lines.extend(
        [
            (
                "- **Self-Held Test Protocol (D2):** Evaluation follows the self-held D2 "
                "anti-leakage protocol (prompt, keyword, and rubric tuning restricted to `dev`, "
                "held-out private test set kept outside coding-agent scope and integrity-checked "
                "via SHA-256 manifest, executed once after freezing system versions). While this "
                "reduces leakage, the test set remains self-authored rather than an independent "
                "third-party benchmark."
            ),
            (
                "- **Synthetic Fixtures & Receipt OCR Scope:** BI sales tables "
                "(`configs/bi_demo/`), receipt JSON fixtures (`data/receipts/`), and "
                "clean/injection fixture pairs are synthetic. Live real-image OCR extraction "
                "accuracy (`ViReceipt`) is not measured in this benchmark."
            ),
            (
                f"- **Clarification Rubric & Human Review:** Deterministic grading flagged "
                f"`needs_human_review` cases ({review_summary}) for blind human adjudication of "
                f"partial or fallback-matched clarification questions."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def render_json_report(
    metrics: BenchmarkMetrics,
    *,
    manifest_sha256: str | None = None,
) -> str:
    """Render a deterministic JSON report containing verdict metadata and full metrics."""
    is_v2 = bool(metrics.confirmatory_comparisons)
    metrics_dump = metrics.model_dump(mode="json")
    payload: dict[str, Any] = {
        "schema_version": "2.0" if is_v2 else "1.0",
        "manifest_sha256": manifest_sha256,
        "primary_verdict": _primary_verdict(metrics.primary_m_vs_s),
        "metrics": metrics_dump,
    }
    if is_v2:
        payload["confirmatory_verdicts"] = [
            _cluster_hypothesis_verdict(comp) for comp in metrics.confirmatory_comparisons
        ]
        payload["auto_metrics"] = copy.deepcopy(metrics_dump)
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def export_blind_adjudication_sheet(
    cases: Sequence[EvalCase],
    records_by_variant: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    min_unflagged_sample: int = 20,
    seed: int = 20261205,
) -> tuple[list[BlindAdjudicationRow], dict[str, BlindAdjudicationKey]]:
    """Export variant-blind randomized adjudication rows plus a separate decoding key map.

    Includes ALL records flagged with ``needs_human_review=True`` across all variants and
    runs, plus a deterministic random sample of ``min(min_unflagged_sample, n_unflagged)``
    unflagged records. Variant identifiers are never exposed in ``BlindAdjudicationRow``.
    """
    if (
        isinstance(min_unflagged_sample, bool)
        or not isinstance(min_unflagged_sample, int)
        or min_unflagged_sample < 0
    ):
        raise ValueError(
            f"min_unflagged_sample must be a non-negative integer, got {min_unflagged_sample!r}."
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    cases_by_id = {c.case_id: c for c in cases}
    flagged: list[tuple[str, CaseExecutionRecord]] = []
    unflagged: list[tuple[str, CaseExecutionRecord]] = []

    for variant in sorted(records_by_variant.keys()):
        for rec in records_by_variant[variant]:
            if cases_by_id and rec.case.case_id not in cases_by_id:
                raise ValueError(
                    f"Record case_id {rec.case.case_id!r} for variant {variant!r} not in cases."
                )
            if rec.grade.needs_human_review:
                flagged.append((variant, rec))
            else:
                unflagged.append((variant, rec))

    flagged.sort(key=lambda pair: (pair[1].case.case_id, pair[1].run_index, pair[0]))
    unflagged.sort(key=lambda pair: (pair[1].case.case_id, pair[1].run_index, pair[0]))

    rng = random.Random(seed)
    sample_count = min(min_unflagged_sample, len(unflagged))
    sampled_unflagged = rng.sample(unflagged, sample_count) if sample_count > 0 else []

    selected: list[tuple[str, CaseExecutionRecord, Literal["flagged", "unflagged_sample"]]] = []
    for variant, rec in flagged:
        selected.append((variant, rec, "flagged"))
    for variant, rec in sampled_unflagged:
        selected.append((variant, rec, "unflagged_sample"))
    rng.shuffle(selected)

    rows: list[BlindAdjudicationRow] = []
    key_map: dict[str, BlindAdjudicationKey] = {}
    for idx, (variant, rec, stratum) in enumerate(selected, start=1):
        item_id = f"adj_{idx:04d}"
        case = cases_by_id.get(rec.case.case_id, rec.case)
        fact_summary = [
            f"{fc.fact_id}: {'matched' if fc.matched else 'missed'}" for fc in rec.grade.fact_checks
        ]
        rows.append(
            BlindAdjudicationRow(
                item_id=item_id,
                case_id=case.case_id,
                scenario_id=case.scenario_id,
                scenario_family=case.scenario_family,
                run_index=rec.run_index,
                query=case.query,
                expected_behavior=case.expected_behavior,
                clarification_rubric=list(case.clarification_rubric),
                actual_status=rec.grade.actual_status,
                needs_human_review=rec.grade.needs_human_review,
                sample_stratum=stratum,
                auto_task_success=rec.grade.task_success,
                auto_clarification_rubric_matched=rec.grade.clarification_rubric_matched,
                fact_summary=fact_summary,
            )
        )
        key_map[item_id] = BlindAdjudicationKey(
            item_id=item_id,
            variant=variant,
            case_id=case.case_id,
            run_index=rec.run_index,
            scenario_id=case.scenario_id,
            scenario_family=case.scenario_family,
            auto_task_success=rec.grade.task_success,
            needs_human_review=rec.grade.needs_human_review,
        )

    return rows, key_map


def _normalize_key_map(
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
    ``"adjudicated_metrics"`` plus ``"adjudication_summary"`` alongside them.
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

    effective_key_map = _normalize_key_map(
        key_map if key_map is not None else updated.get("adjudication_key_map")
    )

    seen_item_ids: set[str] = set()
    seen_targets: set[tuple[str, int, str]] = set()
    resolved: list[tuple[str, int, str, str | None, bool, bool]] = []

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
        if key_entry is not None:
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
            variant = key_entry.variant
            case_id = key_entry.case_id
            run_index = key_entry.run_index
            scenario_family: str | None = key_entry.scenario_family
            auto_ts = key_entry.auto_task_success
        else:
            if not adj.variant or not adj.case_id:
                raise ValueError(
                    f"Adjudication {adj.item_id!r} requires key_map entry or explicit "
                    "'variant' and 'case_id'."
                )
            variant = adj.variant
            case_id = adj.case_id
            run_index = adj.run_index
            scenario_family = adj.scenario_family
            if adj.auto_task_success is not None:
                auto_ts = adj.auto_task_success
            else:
                sys_auto = auto_metrics_model.systems.get(variant)
                if (
                    sys_auto is not None
                    and sys_auto.n_runs == 1
                    and case_id in sys_auto.per_case_success_rate
                ):
                    auto_ts = sys_auto.per_case_success_rate[case_id] >= 0.5
                else:
                    raise ValueError(
                        f"Adjudication {adj.item_id!r} missing 'auto_task_success' and no "
                        "key_map entry was provided."
                    )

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
        resolved.append(
            (variant, run_index, case_id, scenario_family, auto_ts, adj.human_task_success)
        )

    total_adjudicated = len(resolved)
    overrides_count = 0
    agreement_count = 0
    by_variant_stats: dict[str, dict[str, int]] = {}
    for variant, _r_idx, _cid, _fam, auto_ts, human_ts in resolved:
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
    adjudication_summary: dict[str, Any] = {
        "total_adjudicated": total_adjudicated,
        "overrides_count": overrides_count,
        "agreement_count": agreement_count,
        "agreement_rate_pct": agreement_rate_pct,
        "by_variant": by_variant_stats,
    }

    if records_by_variant is not None:
        overrides_by_key: dict[tuple[str, int, str], bool] = {
            (variant, r_idx, cid): human_ts
            for variant, r_idx, cid, _fam, _auto_ts, human_ts in resolved
        }
        updated_records: dict[str, list[CaseExecutionRecord]] = {}
        for variant, recs in records_by_variant.items():
            adj_recs: list[CaseExecutionRecord] = []
            for rec in recs:
                override = overrides_by_key.get((variant, rec.run_index, rec.case.case_id))
                if override is not None and override != rec.grade.task_success:
                    new_grade = rec.grade.model_copy(update={"task_success": override})
                    adj_recs.append(rec.model_copy(update={"grade": new_grade}))
                else:
                    adj_recs.append(rec)
            updated_records[variant] = adj_recs

        adjudicated_model = compute_benchmark_metrics(
            updated_records,
            dataset_name=auto_metrics_model.dataset_name,
            split=auto_metrics_model.split,
            mode=auto_metrics_model.mode,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
    else:
        adj_dict = copy.deepcopy(auto_metrics_dict)
        for variant, _r_idx, cid, fam, auto_ts, human_ts in resolved:
            delta = (1 if human_ts else 0) - (1 if auto_ts else 0)
            if delta == 0:
                continue
            sys_dict = adj_dict["systems"][variant]
            total_execs = int(sys_dict["n_cases"]) * int(sys_dict.get("n_runs", 1))
            new_count = int(sys_dict["task_success_count"]) + delta
            if not (0 <= new_count <= total_execs):
                raise ValueError(
                    f"Adjudication delta produced out-of-range task_success_count={new_count} "
                    f"for variant {variant!r} (total_execs={total_execs})."
                )
            sys_dict["task_success_count"] = new_count
            sys_dict["task_success_rate_pct"] = (new_count / total_execs) * 100.0

            per_case = sys_dict.get("per_case_success_rate")
            if isinstance(per_case, dict) and cid in per_case:
                n_runs = int(sys_dict.get("n_runs", 1))
                per_case[cid] = max(0.0, min(1.0, float(per_case[cid]) + (delta / n_runs)))

            by_family = sys_dict.get("by_family", {})
            if fam and fam in by_family:
                fam_dict = by_family[fam]
                fam_execs = int(fam_dict["n_cases"]) * int(fam_dict.get("n_runs", 1))
                fam_new = int(fam_dict["task_success_count"]) + delta
                if 0 <= fam_new <= fam_execs:
                    fam_dict["task_success_count"] = fam_new
                    fam_dict["task_success_rate_pct"] = (fam_new / fam_execs) * 100.0

        adjudicated_model = BenchmarkMetrics.model_validate(adj_dict)

    updated["adjudicated_metrics"] = adjudicated_model.model_dump(mode="json")
    updated["adjudication_summary"] = adjudication_summary
    if adjudicated_model.confirmatory_comparisons:
        updated["adjudicated_confirmatory_verdicts"] = [
            _cluster_hypothesis_verdict(comp) for comp in adjudicated_model.confirmatory_comparisons
        ]
    return updated


def _configure_utf8_stdio() -> None:
    """Reconfigure stdout and stderr to UTF-8 for Windows PowerShell safety."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                continue


def _load_adjudications_file(path: Path) -> list[HumanAdjudication]:
    if not path.is_file():
        raise FileNotFoundError(f"Adjudications file not found: {path}")
    raw_text = path.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        return []
    if raw_text.startswith("["):
        items = json.loads(raw_text)
        if not isinstance(items, list):
            raise ValueError(f"{path}: expected JSON array of adjudication records.")
        return [HumanAdjudication.model_validate(item) for item in items]
    if raw_text.startswith("{"):
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        if len(lines) == 1:
            obj = json.loads(raw_text)
            if isinstance(obj, dict) and "adjudications" in obj:
                arr = obj["adjudications"]
                if not isinstance(arr, list):
                    raise ValueError(f"{path}: 'adjudications' must be a list.")
                return [HumanAdjudication.model_validate(item) for item in arr]
            return [HumanAdjudication.model_validate(obj)]
        # JSONL format (multiple lines starting with '{')
        return [HumanAdjudication.model_validate_json(line) for line in lines]
    raise ValueError(f"{path}: unsupported adjudications file format; expected JSON or JSONL.")


def _write_utf8_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m eval.report``."""
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m eval.report",
        description=(
            "Render EvidenceRoute evaluation reports and optionally apply blind human "
            "adjudications while preserving original automatic metrics."
        ),
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        required=True,
        help="Path to an existing JSON benchmark report produced by eval.runner / eval.report.",
    )
    parser.add_argument(
        "--adjudications",
        type=Path,
        default=None,
        help="Optional JSON or JSONL file of blind HumanAdjudication entries.",
    )
    parser.add_argument(
        "--key-map",
        type=Path,
        default=None,
        help="Optional JSON file mapping blind item_id values back to variant/case_id/run_index.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output path for the UTF-8 LF Markdown report.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for the UTF-8 LF JSON report.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if not args.report_json.is_file():
            raise FileNotFoundError(f"Report JSON file not found: {args.report_json}")
        payload: dict[str, Any] = json.loads(args.report_json.read_text(encoding="utf-8-sig"))

        if args.adjudications is not None:
            adjudications = _load_adjudications_file(args.adjudications)
            key_map_data: Mapping[str, Any] | None = None
            if args.key_map is not None:
                if not args.key_map.is_file():
                    raise FileNotFoundError(f"Key map file not found: {args.key_map}")
                key_map_data = json.loads(args.key_map.read_text(encoding="utf-8-sig"))
            payload = apply_human_adjudications(payload, adjudications, key_map=key_map_data)

        auto_raw = payload.get("auto_metrics", payload.get("metrics"))
        if auto_raw is None:
            raise ValueError(f"{args.report_json}: missing 'metrics' / 'auto_metrics'.")
        auto_metrics = BenchmarkMetrics.model_validate(auto_raw)
        adj_metrics = (
            BenchmarkMetrics.model_validate(payload["adjudicated_metrics"])
            if "adjudicated_metrics" in payload
            else None
        )
        manifest_sha = payload.get("manifest_sha256")
        md_text = render_markdown_report(
            auto_metrics,
            manifest_sha256=manifest_sha if isinstance(manifest_sha, str) else None,
            adjudicated_metrics=adj_metrics,
            adjudication_summary=payload.get("adjudication_summary"),
        )
        json_text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

        if args.output_md is not None:
            _write_utf8_lf(args.output_md, md_text)
        if args.output_json is not None:
            _write_utf8_lf(args.output_json, json_text)
        if args.output_md is None and args.output_json is None:
            print(md_text, end="")
    except Exception as exc:
        print(f"REPORT FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = [
    "PRIMARY_ALPHA",
    "BlindAdjudicationKey",
    "BlindAdjudicationRow",
    "HumanAdjudication",
    "apply_human_adjudications",
    "export_blind_adjudication_sheet",
    "main",
    "render_json_report",
    "render_markdown_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
