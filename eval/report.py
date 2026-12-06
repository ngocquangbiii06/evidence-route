"""Markdown/JSON report rendering, blind human adjudication helpers, and CLI."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import sys
from collections import defaultdict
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
from eval.stats import (
    cluster_bootstrap_diff_ci,
    cluster_bootstrap_mean_ci,
    holm_bonferroni,
    mcnemar_exact_test,
    paired_cluster_permutation_test,
)

PRIMARY_ALPHA = 0.05
_V2_VARIANTS: frozenset[str] = frozenset({"M_v2", "S_v2", "K_v2", "M_v1"})
_CONFIRMATORY_SPECS: tuple[tuple[str, str, str], ...] = (
    ("H1", "M_v2", "M_v1"),
    ("H2", "M_v2", "S_v2"),
)
_RESIDUAL_EVIDENCE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])EV_(?:CALC|RAG|BI|REC)_[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*(?![A-Za-z0-9])"
)
_BLIND_TRACE_OR_EVAL_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:trace|eval)_[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_BLIND_VARIANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:M_v2|S_v2|K_v2|M_v1)(?![A-Za-z0-9])", re.IGNORECASE
)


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
    reason_code: str = ""
    clarification_question: str | None = None
    response_claims: list[str] = Field(default_factory=list)
    cited_evidence_summaries: list[str] = Field(default_factory=list)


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


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _is_v2_metrics(metrics: BenchmarkMetrics) -> bool:
    return bool(set(metrics.systems.keys()) & _V2_VARIANTS) or bool(
        metrics.confirmatory_comparisons
    )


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
            f"R={comp.n_runs}, {comp.n_clusters} clusters), diff was {_fmt_diff_pp(diff)} "
            f"(95% CI {ci_str}, paired cluster permutation {method_label} p = {raw_p_str}, "
            f"registered Holm m={comp.holm_family_size} adj. p = {adj_p_str}), but this run "
            f"omits another pre-registered comparator so the result is exploratory only."
        )
    elif diff > 0.0 and comp.holm_reject_null:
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


def _v2_primary_verdict(
    metrics: BenchmarkMetrics,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Derive v2 primary_verdict from registered primary cluster hypothesis H1 (M_v2 vs M_v1)."""
    h1_comp = next((c for c in metrics.confirmatory_comparisons if c.hypothesis_id == "H1"), None)
    if h1_comp is not None:
        h1_verdict = _cluster_hypothesis_verdict(h1_comp, alpha=alpha)
        a_beats_b = bool(
            h1_comp.is_confirmatory and h1_comp.diff_pct_points > 0.0 and h1_comp.holm_reject_null
        )
        if not h1_comp.is_confirmatory:
            status = "incomplete_confirmatory_family"
        elif a_beats_b:
            status = "m_statistically_superior"
        elif h1_comp.diff_pct_points > 0.0:
            status = "not_statistically_significant"
        elif h1_comp.diff_pct_points == 0.0:
            status = "tie"
        elif h1_comp.holm_reject_null:
            status = "b_statistically_superior"
        else:
            status = "m_numerically_lower_not_significant"
        return {
            "hypothesis_id": "H1",
            "comparison_id": h1_comp.comparison_id,
            "system_a": h1_comp.system_a,
            "system_b": h1_comp.system_b,
            "alpha": alpha,
            "is_confirmatory": h1_comp.is_confirmatory,
            "holm_family_size": h1_comp.holm_family_size,
            "status": status,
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
        "holm_family_size": len(_CONFIRMATORY_SPECS),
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
    is_v2 = _is_v2_metrics(metrics)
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
        m_conf = (
            metrics.confirmatory_comparisons[0].holm_family_size
            if metrics.confirmatory_comparisons
            else len(_CONFIRMATORY_SPECS)
        )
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
            ]
        )
        if metrics.confirmatory_comparisons:
            lines.extend(
                [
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
        else:
            lines.append(
                "_No registered confirmatory cluster comparisons (H1/H2) were included in this "
                "variant subset._"
            )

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
                "## Blind Adjudication Comparison (Auto vs. Adjudicated)",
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
                        f"_Blind adjudication summary: {total_adj} item(s) adjudicated, "
                        f"{overrides} override(s), auto-adjudicator agreement "
                        f"{_fmt_pct(agree_pct)}. Original automatic scores are preserved unchanged "
                        f"alongside adjudicated scores._"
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
    records_by_variant: Mapping[str, Sequence[CaseExecutionRecord]] | None = None,
) -> str:
    """Render a deterministic JSON report containing verdict metadata and full metrics."""
    is_v2 = _is_v2_metrics(metrics)
    metrics_dump = metrics.model_dump(mode="json")
    payload: dict[str, Any] = {
        "schema_version": "2.0" if is_v2 else "1.0",
        "manifest_sha256": manifest_sha256,
        "primary_verdict": (
            _v2_primary_verdict(metrics) if is_v2 else _primary_verdict(metrics.primary_m_vs_s)
        ),
        "metrics": metrics_dump,
    }
    if is_v2:
        payload["confirmatory_verdicts"] = [
            _cluster_hypothesis_verdict(comp) for comp in metrics.confirmatory_comparisons
        ]
        payload["auto_metrics"] = copy.deepcopy(metrics_dump)
    if records_by_variant is not None:
        payload["execution_records"] = {
            str(v): [r.model_dump(mode="json") for r in recs]
            for v, recs in records_by_variant.items()
        }
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _scrub_blind_text(
    text: str,
    *,
    ev_aliases: Mapping[str, str],
    exact_ids: Sequence[str],
) -> str:
    """Scrub raw evidence IDs, trace/run IDs, and variant names from blind adjudication text."""
    if not text:
        return text
    scrubbed = text
    if ev_aliases:
        ordered_eids = sorted((eid for eid in ev_aliases if eid), key=len, reverse=True)
        if ordered_eids:
            ev_pattern = re.compile("|".join(re.escape(eid) for eid in ordered_eids))
            scrubbed = ev_pattern.sub(lambda m: ev_aliases[m.group(0)], scrubbed)
    scrubbed = _RESIDUAL_EVIDENCE_ID_RE.sub(
        lambda m: "EV_CALC_REDACTED" if m.group(0).startswith("EV_CALC_") else "EV_REDACTED",
        scrubbed,
    )
    cleaned_exact_ids = sorted(
        {val.strip() for val in exact_ids if isinstance(val, str) and val.strip()},
        key=len,
        reverse=True,
    )
    if cleaned_exact_ids:
        id_pattern = re.compile("|".join(re.escape(val) for val in cleaned_exact_ids))
        scrubbed = id_pattern.sub("[REDACTED_ID]", scrubbed)
    scrubbed = _BLIND_TRACE_OR_EVAL_ID_RE.sub("[REDACTED_ID]", scrubbed)
    scrubbed = _BLIND_VARIANT_RE.sub("[REDACTED_VARIANT]", scrubbed)
    return scrubbed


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
        ev_by_id = {ev.evidence_id: ev for ev in rec.evidence}
        selected_evs = []
        if rec.response is not None and rec.response.claims:
            seen_eids: set[str] = set()
            for claim in rec.response.claims:
                for eid in claim.evidence_ids:
                    if eid not in seen_eids and eid in ev_by_id:
                        seen_eids.add(eid)
                        selected_evs.append(ev_by_id[eid])
        elif rec.evidence:
            selected_evs = list(rec.evidence)

        ev_aliases: dict[str, str] = {}
        next_ev_idx = 1
        for ev in selected_evs:
            if ev.evidence_id not in ev_aliases:
                ev_aliases[ev.evidence_id] = f"EV_{next_ev_idx}"
                next_ev_idx += 1
        for ev in rec.evidence:
            if ev.evidence_id not in ev_aliases:
                ev_aliases[ev.evidence_id] = f"EV_{next_ev_idx}"
                next_ev_idx += 1

        exact_ids: list[str] = []
        if rec.response is not None and rec.response.trace_id:
            exact_ids.append(rec.response.trace_id)
        for ev in rec.evidence:
            if ev.run_id:
                exact_ids.append(ev.run_id)
        for step in rec.trace:
            if step.trace_id:
                exact_ids.append(step.trace_id)

        reason_code = ""
        clarification_question: str | None = None
        response_claims: list[str] = []
        if rec.response is not None:
            reason_code = _scrub_blind_text(
                rec.response.reason_code,
                ev_aliases=ev_aliases,
                exact_ids=exact_ids,
            )
            if rec.response.clarification_question is not None:
                clarification_question = _scrub_blind_text(
                    rec.response.clarification_question,
                    ev_aliases=ev_aliases,
                    exact_ids=exact_ids,
                )
            response_claims = [
                _scrub_blind_text(claim.text, ev_aliases=ev_aliases, exact_ids=exact_ids)
                for claim in rec.response.claims
            ]

        cited_evidence_summaries: list[str] = []
        for ev in selected_evs:
            alias = ev_aliases[ev.evidence_id]
            clean_source_ref = _scrub_blind_text(
                ev.source_ref,
                ev_aliases=ev_aliases,
                exact_ids=exact_ids,
            )
            if ev.value is not None:
                clean_val_or_quote = _scrub_blind_text(
                    str(ev.value),
                    ev_aliases=ev_aliases,
                    exact_ids=exact_ids,
                )
            else:
                clean_val_or_quote = _scrub_blind_text(
                    ev.quote or "",
                    ev_aliases=ev_aliases,
                    exact_ids=exact_ids,
                )[:160]
            cited_evidence_summaries.append(
                f"{alias} [{ev.agent}:{clean_source_ref}] = {clean_val_or_quote}"
            )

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
                reason_code=reason_code,
                clarification_question=clarification_question,
                response_claims=response_claims,
                cited_evidence_summaries=cited_evidence_summaries,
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


def _parse_execution_records(
    raw_records: Any,
) -> dict[str, list[CaseExecutionRecord]] | None:
    if not isinstance(raw_records, Mapping) or not raw_records:
        return None
    parsed: dict[str, list[CaseExecutionRecord]] = {}
    for variant, recs in raw_records.items():
        if not isinstance(recs, Sequence) or isinstance(recs, (str, bytes)):
            raise ValueError(f"execution_records[{variant!r}] must be a list of records.")
        parsed[str(variant)] = [
            item
            if isinstance(item, CaseExecutionRecord)
            else CaseExecutionRecord.model_validate_json(json.dumps(item, ensure_ascii=False))
            for item in recs
        ]
    return parsed


def _recompute_paired_from_case_rates(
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
    a_wins = 0
    b_wins = 0
    ties_pass = 0
    ties_fail = 0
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
    rate_a_pct = _clean_zero(((a_wins + ties_pass) / n_execs) * 100.0)
    rate_b_pct = _clean_zero(((b_wins + ties_pass) / n_execs) * 100.0)
    diff_pp = _clean_zero(((a_wins - b_wins) / n_execs) * 100.0)
    mcnemar = mcnemar_exact_test(a_wins, b_wins)

    updated_comp = copy.deepcopy(dict(old_comp))
    updated_comp["n_cases"] = n_c
    updated_comp["n_clusters"] = boot.n_clusters
    updated_comp["rate_a_pct"] = rate_a_pct
    updated_comp["rate_b_pct"] = rate_b_pct
    updated_comp["diff_pct_points"] = diff_pp
    updated_comp["a_wins"] = a_wins
    updated_comp["b_wins"] = b_wins
    updated_comp["ties_both_pass"] = ties_pass
    updated_comp["ties_both_fail"] = ties_fail
    updated_comp["ci_95_low_pct"] = boot.ci_low_pct
    updated_comp["ci_95_high_pct"] = boot.ci_high_pct
    updated_comp["mcnemar"] = mcnemar.model_dump(mode="json")

    return updated_comp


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
    resolved: list[tuple[str, int, str, str | None, str | None, bool, bool]] = []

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
            scenario_id: str | None = key_entry.scenario_id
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
            scenario_id = adj.scenario_id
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
            (
                variant,
                run_index,
                case_id,
                scenario_id,
                scenario_family,
                auto_ts,
                adj.human_task_success,
            )
        )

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
    adjudication_summary: dict[str, Any] = {
        "total_adjudicated": total_adjudicated,
        "overrides_count": overrides_count,
        "agreement_count": agreement_count,
        "agreement_rate_pct": agreement_rate_pct,
        "by_variant": by_variant_stats,
    }

    effective_records = records_by_variant
    if effective_records is None and isinstance(updated.get("execution_records"), Mapping):
        effective_records = _parse_execution_records(updated.get("execution_records"))

    if effective_records is not None:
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
        case_to_cluster: dict[str, str] = dict(auto_metrics_model.case_to_cluster)
        case_to_family: dict[str, str] = dict(auto_metrics_model.case_to_family)
        for entry in effective_key_map.values():
            case_to_cluster.setdefault(entry.case_id, entry.scenario_id)
            case_to_family.setdefault(entry.case_id, entry.scenario_family)
        for _v, _r_idx, cid, sid, fam, _auto_ts, _human_ts in resolved:
            if sid:
                case_to_cluster.setdefault(cid, sid)
            if fam:
                case_to_family.setdefault(cid, fam)

        modified_variants: set[str] = {
            variant
            for variant, _r_idx, _cid, _sid, _fam, auto_ts, human_ts in resolved
            if human_ts != auto_ts
        }

        if overrides_count > 0:
            all_case_ids: set[str] = set()
            for sys_dict in adj_dict["systems"].values():
                per_case = sys_dict.get("per_case_success_rate")
                if not isinstance(per_case, dict) or not per_case:
                    raise ValueError(
                        "Cannot recompute adjudicated cluster statistics without "
                        "per_case_success_rate coverage."
                    )
                all_case_ids.update(per_case.keys())

            missing_clusters = sorted(cid for cid in all_case_ids if cid not in case_to_cluster)
            if missing_clusters:
                raise ValueError(
                    "Cannot recompute adjudicated cluster statistics: missing case_to_cluster "
                    f"mapping for {missing_clusters[:5]}."
                )

            for sys_dict in adj_dict["systems"].values():
                by_family = sys_dict.get("by_family")
                if isinstance(by_family, Mapping) and len(by_family) == 1:
                    single_fam = str(next(iter(by_family.keys())))
                    for cid in all_case_ids:
                        case_to_family.setdefault(cid, single_fam)

            has_full_families = all(cid in case_to_family for cid in all_case_ids)
            has_family_stats = any(
                bool(sys_dict.get("by_family")) for sys_dict in adj_dict["systems"].values()
            ) or bool(adj_dict.get("family_m_vs_s"))
            if not has_full_families and has_family_stats:
                missing_families = sorted(cid for cid in all_case_ids if cid not in case_to_family)
                raise ValueError(
                    "Cannot recompute adjudicated family statistics: missing case_to_family "
                    f"mapping for {missing_families[:5]}."
                )

            ordered_all_cids = sorted(all_case_ids)
            known_auto_exec: dict[tuple[str, int, str], bool] = {
                (entry.variant, entry.run_index, entry.case_id): entry.auto_task_success
                for entry in effective_key_map.values()
            }
            for variant, r_idx, cid, _sid, _fam, auto_ts, _human_ts in resolved:
                tkey = (variant, r_idx, cid)
                if tkey in known_auto_exec and known_auto_exec[tkey] != auto_ts:
                    raise ValueError(
                        f"Conflicting auto_task_success for {tkey!r}: "
                        f"key_map={known_auto_exec[tkey]!r} != adjudication={auto_ts!r}."
                    )
                known_auto_exec[tkey] = auto_ts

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
                    elif auto_rate == 1.0:
                        for r_idx in range(sys_n_runs):
                            sys_exec[(r_idx, cid)] = True
                    elif auto_rate == 0.0:
                        for r_idx in range(sys_n_runs):
                            sys_exec[(r_idx, cid)] = False
                    else:
                        expected_passes = round(auto_rate * sys_n_runs)
                        if not (0 <= expected_passes <= sys_n_runs) or not math.isclose(
                            expected_passes / sys_n_runs, auto_rate, rel_tol=0.0, abs_tol=1e-6
                        ):
                            raise ValueError(
                                f"Invalid per_case_success_rate={auto_rate!r} for "
                                f"n_runs={sys_n_runs} on {cid!r}."
                            )
                        known_for_case: dict[int, bool] = {
                            r_idx: known_auto_exec[(sys_name, r_idx, cid)]
                            for r_idx in range(sys_n_runs)
                            if (sys_name, r_idx, cid) in known_auto_exec
                        }
                        known_passes = sum(1 for v in known_for_case.values() if v)
                        unknown_runs = [
                            r_idx for r_idx in range(sys_n_runs) if r_idx not in known_for_case
                        ]
                        remaining_passes = expected_passes - known_passes
                        if remaining_passes < 0 or remaining_passes > len(unknown_runs):
                            raise ValueError(
                                f"Inconsistent known auto_task_success for {sys_name!r}/{cid!r}."
                            )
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
                        for r_idx in range(sys_n_runs):
                            sys_exec[(r_idx, cid)] = known_for_case[r_idx]
                exec_outcomes[sys_name] = sys_exec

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

            for variant in modified_variants:
                sys_dict = adj_dict["systems"][variant]
                sys_n_runs = int(sys_dict.get("n_runs", 1))
                sys_exec = exec_outcomes[variant]
                total_execs = len(ordered_all_cids) * sys_n_runs
                new_count = sum(1 for val in sys_exec.values() if val)
                sys_dict["task_success_count"] = new_count
                sys_dict["task_success_rate_pct"] = (new_count / total_execs) * 100.0
                per_case = {
                    cid: sum(1 for r_idx in range(sys_n_runs) if sys_exec[(r_idx, cid)])
                    / sys_n_runs
                    for cid in ordered_all_cids
                }
                sys_dict["per_case_success_rate"] = per_case

                clusters_grouped: dict[str, list[float]] = defaultdict(list)
                for cid in ordered_all_cids:
                    clusters_grouped[case_to_cluster[cid]].append(float(per_case[cid]))
                sys_dict["per_cluster_success_rate"] = {
                    sid: math.fsum(vals) / len(vals)
                    for sid, vals in sorted(clusters_grouped.items())
                }
                sys_boot = cluster_bootstrap_mean_ci(
                    clusters_grouped,
                    n_resamples=bootstrap_resamples,
                    confidence=0.95,
                    seed=seed,
                )
                sys_dict["ci_95_low_pct"] = sys_boot.ci_low_pct
                sys_dict["ci_95_high_pct"] = sys_boot.ci_high_pct

                if has_full_families:
                    for fam_name, fam_dict in sys_dict.get("by_family", {}).items():
                        fam_cids = [
                            cid for cid in ordered_all_cids if case_to_family[cid] == fam_name
                        ]
                        if not fam_cids:
                            continue
                        fam_execs = len(fam_cids) * sys_n_runs
                        fam_success = sum(
                            1
                            for r_idx in range(sys_n_runs)
                            for cid in fam_cids
                            if sys_exec[(r_idx, cid)]
                        )
                        fam_dict["task_success_count"] = fam_success
                        fam_dict["task_success_rate_pct"] = (fam_success / fam_execs) * 100.0
                        fam_clusters: dict[str, list[float]] = defaultdict(list)
                        for cid in fam_cids:
                            fam_clusters[case_to_cluster[cid]].append(float(per_case[cid]))
                        fam_boot = cluster_bootstrap_mean_ci(
                            fam_clusters,
                            n_resamples=bootstrap_resamples,
                            confidence=0.95,
                            seed=seed,
                        )
                        fam_dict["ci_95_low_pct"] = fam_boot.ci_low_pct
                        fam_dict["ci_95_high_pct"] = fam_boot.ci_high_pct

            # Recompute confirmatory cluster comparisons (registered Holm m = 2).
            if adj_dict.get("confirmatory_comparisons"):
                active_specs = [
                    (hid, sys_a, sys_b)
                    for hid, sys_a, sys_b in _CONFIRMATORY_SPECS
                    if sys_a in adj_dict["systems"] and sys_b in adj_dict["systems"]
                ]
                is_complete_family = len(active_specs) == len(_CONFIRMATORY_SPECS)
                raw_conf_items: list[tuple[str, str, str, float, float, Any, float, float]] = []
                raw_p_values: dict[str, float] = {}
                for hid, sys_a, sys_b in active_specs:
                    cluster_a = adj_dict["systems"][sys_a]["per_cluster_success_rate"]
                    cluster_b = adj_dict["systems"][sys_b]["per_cluster_success_rate"]
                    n_cl = len(cluster_a)
                    rate_a_pct = _clean_zero((math.fsum(cluster_a.values()) / n_cl) * 100.0)
                    rate_b_pct = _clean_zero((math.fsum(cluster_b.values()) / n_cl) * 100.0)
                    perm = paired_cluster_permutation_test(cluster_a, cluster_b, seed=seed)
                    boot = cluster_bootstrap_diff_ci(
                        {sid: [val] for sid, val in cluster_a.items()},
                        {sid: [val] for sid, val in cluster_b.items()},
                        n_resamples=bootstrap_resamples,
                        confidence=0.95,
                        seed=seed,
                    )
                    raw_p_values[hid] = perm.p_value
                    raw_conf_items.append(
                        (
                            hid,
                            sys_a,
                            sys_b,
                            rate_a_pct,
                            rate_b_pct,
                            perm,
                            boot.ci_low_pct,
                            boot.ci_high_pct,
                        )
                    )
                holm_inputs = {hid: raw_p_values.get(hid, 1.0) for hid, _, _ in _CONFIRMATORY_SPECS}
                holm_adj = holm_bonferroni(holm_inputs, alpha=PRIMARY_ALPHA)
                n_cases_total = int(adj_dict["n_cases"])
                n_runs_total = int(adj_dict.get("n_runs", 1))
                recomputed_conf: list[dict[str, Any]] = []
                for hid, sys_a, sys_b, rate_a_pct, rate_b_pct, perm, ci_lo, ci_hi in raw_conf_items:
                    adj_h = holm_adj[hid]
                    recomputed_conf.append(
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
                            holm_adjusted_p=adj_h.adjusted_p,
                            holm_reject_null=bool(adj_h.reject_null and is_complete_family),
                            holm_family_size=len(_CONFIRMATORY_SPECS),
                        ).model_dump(mode="json")
                    )
                adj_dict["confirmatory_comparisons"] = recomputed_conf

            # Recompute primary_m_vs_s, descriptive_m_vs_k, and family_m_vs_s.
            n_runs_global = int(adj_dict.get("n_runs", 1))
            prim_old = adj_dict["primary_m_vs_s"]
            prim_a = prim_old["system_a"]
            prim_b = prim_old["system_b"]
            adj_dict["primary_m_vs_s"] = _recompute_paired_from_case_rates(
                prim_old,
                rates_a=adj_dict["systems"][prim_a]["per_case_success_rate"],
                rates_b=adj_dict["systems"][prim_b]["per_case_success_rate"],
                exec_a=exec_outcomes[prim_a],
                exec_b=exec_outcomes[prim_b],
                case_ids=ordered_all_cids,
                case_to_cluster=case_to_cluster,
                n_runs=n_runs_global,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )

            secondary_p_inputs: dict[str, float] = {}
            desc_old = adj_dict.get("descriptive_m_vs_k")
            if isinstance(desc_old, dict):
                desc_a = desc_old["system_a"]
                desc_b = desc_old["system_b"]
                desc_new = _recompute_paired_from_case_rates(
                    desc_old,
                    rates_a=adj_dict["systems"][desc_a]["per_case_success_rate"],
                    rates_b=adj_dict["systems"][desc_b]["per_case_success_rate"],
                    exec_a=exec_outcomes[desc_a],
                    exec_b=exec_outcomes[desc_b],
                    case_ids=ordered_all_cids,
                    case_to_cluster=case_to_cluster,
                    n_runs=n_runs_global,
                    bootstrap_resamples=bootstrap_resamples,
                    seed=seed,
                )
                adj_dict["descriptive_m_vs_k"] = desc_new
                secondary_p_inputs[str(desc_new["comparison_id"])] = float(
                    desc_new["mcnemar"]["p_value"]
                )

            fam_comps_old = adj_dict.get("family_m_vs_s")
            if isinstance(fam_comps_old, dict) and fam_comps_old and has_full_families:
                new_fam_comps: dict[str, Any] = {}
                for fam_name, fam_comp_old in fam_comps_old.items():
                    fam_cids = [cid for cid in ordered_all_cids if case_to_family[cid] == fam_name]
                    if not fam_cids:
                        new_fam_comps[fam_name] = fam_comp_old
                        continue
                    fa = fam_comp_old["system_a"]
                    fb = fam_comp_old["system_b"]
                    fam_new = _recompute_paired_from_case_rates(
                        fam_comp_old,
                        rates_a=adj_dict["systems"][fa]["per_case_success_rate"],
                        rates_b=adj_dict["systems"][fb]["per_case_success_rate"],
                        exec_a=exec_outcomes[fa],
                        exec_b=exec_outcomes[fb],
                        case_ids=fam_cids,
                        case_to_cluster=case_to_cluster,
                        n_runs=n_runs_global,
                        bootstrap_resamples=bootstrap_resamples,
                        seed=seed,
                    )
                    new_fam_comps[fam_name] = fam_new
                    secondary_p_inputs[str(fam_new["comparison_id"])] = float(
                        fam_new["mcnemar"]["p_value"]
                    )
                adj_dict["family_m_vs_s"] = new_fam_comps

            if secondary_p_inputs and (n_runs_global == 1 or "holm_secondary" in adj_dict):
                holm_sec = holm_bonferroni(secondary_p_inputs, alpha=PRIMARY_ALPHA)
                adj_dict["holm_secondary"] = {
                    k: v.model_dump(mode="json") for k, v in holm_sec.items()
                }
                if isinstance(adj_dict.get("descriptive_m_vs_k"), dict):
                    cid_key = str(adj_dict["descriptive_m_vs_k"]["comparison_id"])
                    if cid_key in holm_sec:
                        adj_dict["descriptive_m_vs_k"]["holm_adjusted_p"] = holm_sec[
                            cid_key
                        ].adjusted_p
                        adj_dict["descriptive_m_vs_k"]["holm_reject_null"] = holm_sec[
                            cid_key
                        ].reject_null
                if isinstance(adj_dict.get("family_m_vs_s"), dict):
                    for fam_comp in adj_dict["family_m_vs_s"].values():
                        cid_key = str(fam_comp["comparison_id"])
                        if cid_key in holm_sec:
                            fam_comp["holm_adjusted_p"] = holm_sec[cid_key].adjusted_p
                            fam_comp["holm_reject_null"] = holm_sec[cid_key].reject_null

        adjudicated_model = BenchmarkMetrics.model_validate(adj_dict)

    updated["adjudicated_metrics"] = adjudicated_model.model_dump(mode="json")
    updated["adjudication_summary"] = adjudication_summary
    is_v2_adj = _is_v2_metrics(adjudicated_model)
    updated["adjudicated_primary_verdict"] = (
        _v2_primary_verdict(adjudicated_model)
        if is_v2_adj
        else _primary_verdict(adjudicated_model.primary_m_vs_s)
    )
    if adjudicated_model.confirmatory_comparisons:
        updated["adjudicated_confirmatory_verdicts"] = [
            _cluster_hypothesis_verdict(comp) for comp in adjudicated_model.confirmatory_comparisons
        ]
    return updated


def write_blind_adjudication_artifacts(
    sheet_path: Path,
    key_path: Path,
    rows: Sequence[BlindAdjudicationRow],
    key_map: Mapping[str, BlindAdjudicationKey],
) -> None:
    """Write blind adjudication rows (JSONL or JSON) and sealed key map as UTF-8 LF."""
    if sheet_path.resolve() == key_path.resolve():
        raise ValueError("Blind adjudication sheet and key map must be written to distinct paths.")
    if sheet_path.suffix.lower() == ".jsonl":
        sheet_content = "\n".join(row.model_dump_json() for row in rows) + "\n" if rows else ""
    else:
        sheet_content = (
            json.dumps(
                [row.model_dump(mode="json") for row in rows],
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
    key_content = (
        json.dumps(
            {item_id: entry.model_dump(mode="json") for item_id, entry in key_map.items()},
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    _write_utf8_lf(sheet_path, sheet_content)
    _write_utf8_lf(key_path, key_content)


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


def _validate_report_cli_paths(args: argparse.Namespace) -> None:
    if (args.export_adjudication_sheet is None) != (args.export_key_map is None):
        raise ValueError(
            "--export-adjudication-sheet and --export-key-map must be provided together."
        )

    outputs: list[tuple[str, Path | None]] = [
        ("--export-adjudication-sheet", args.export_adjudication_sheet),
        ("--export-key-map", args.export_key_map),
        ("--output-json", args.output_json),
        ("--output-md", args.output_md),
    ]
    inputs: list[tuple[str, Path | None]] = [
        ("--report-json", args.report_json),
        ("--adjudications", args.adjudications),
        ("--key-map", args.key_map),
    ]
    seen_outputs: dict[Path, str] = {}
    for flag, path in outputs:
        if path is None:
            continue
        resolved = path.resolve()
        if resolved in seen_outputs:
            raise ValueError(
                f"{seen_outputs[resolved]} and {flag} must be distinct paths "
                f"(both resolve to {resolved})."
            )
        seen_outputs[resolved] = flag

    seen_inputs: dict[Path, str] = {}
    for in_flag, in_path in inputs:
        if in_path is None:
            continue
        resolved_in = in_path.resolve()
        if resolved_in in seen_inputs:
            raise ValueError(
                f"{seen_inputs[resolved_in]} and {in_flag} must be distinct paths "
                f"(both resolve to {resolved_in})."
            )
        seen_inputs[resolved_in] = in_flag
        if resolved_in in seen_outputs:
            raise ValueError(
                f"{seen_outputs[resolved_in]} and {in_flag} must be distinct paths "
                f"(both resolve to {resolved_in})."
            )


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
    parser.add_argument(
        "--export-adjudication-sheet",
        type=Path,
        default=None,
        help=(
            "Optional output path to export a variant-blind adjudication sheet from "
            "embedded execution_records (requires --export-key-map)."
        ),
    )
    parser.add_argument(
        "--export-key-map",
        type=Path,
        default=None,
        help=(
            "Optional output path to write the sealed decoding key map alongside "
            "--export-adjudication-sheet (must be a distinct path)."
        ),
    )

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        _validate_report_cli_paths(args)

        if not args.report_json.is_file():
            raise FileNotFoundError(f"Report JSON file not found: {args.report_json}")
        payload: dict[str, Any] = json.loads(args.report_json.read_text(encoding="utf-8-sig"))

        if args.export_adjudication_sheet is not None and args.export_key_map is not None:
            parsed_records = _parse_execution_records(payload.get("execution_records"))
            if not parsed_records:
                raise ValueError(
                    f"{args.report_json}: missing 'execution_records' required to export blind "
                    "adjudication sheet."
                )
            cases_by_id: dict[str, EvalCase] = {}
            for recs in parsed_records.values():
                for rec in recs:
                    cases_by_id.setdefault(rec.case.case_id, rec.case)
            ordered_cases = [cases_by_id[cid] for cid in sorted(cases_by_id.keys())]
            rows, key_map_out = export_blind_adjudication_sheet(ordered_cases, parsed_records)
            write_blind_adjudication_artifacts(
                args.export_adjudication_sheet,
                args.export_key_map,
                rows,
                key_map_out,
            )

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
        if (
            args.output_md is None
            and args.output_json is None
            and args.export_adjudication_sheet is None
        ):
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
    "write_blind_adjudication_artifacts",
]


if __name__ == "__main__":
    raise SystemExit(main())
