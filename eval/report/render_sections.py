"""Markdown section builders for ``eval.report``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from eval.metrics import BenchmarkMetrics, PairedComparison
from eval.report.models import CONFIRMATORY_SPECS
from eval.report.verdicts import (
    cluster_hypothesis_verdict,
    fmt_ci_pct,
    fmt_ci_pp,
    fmt_diff_pp,
    fmt_ms,
    fmt_p,
    fmt_pct,
    fmt_usd,
    is_v3_metrics,
)

_SECONDARY_TABLE_HEADER = (
    "| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | "
    "95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |"
)
_SECONDARY_TABLE_ALIGN = (
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
)


def _secondary_row(label: str, comp: PairedComparison) -> str:
    holm_p = fmt_p(comp.holm_adjusted_p) if comp.holm_adjusted_p is not None else "n/a"
    reject_str = (
        "n/a" if comp.holm_reject_null is None else ("Yes" if comp.holm_reject_null else "No")
    )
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
        f"Pre-registered confirmatory hypotheses evaluated on coupled `scenario_id` "
        f"cluster means across `R = {metrics.n_runs}` independent runs per variant "
        f"using a two-sided **paired cluster sign-flip permutation test** + 95% "
        f"cluster-bootstrap CI + step-down **Holm-Bonferroni** adjustment "
        f"(`m = {m_conf}`, `alpha = 0.05`).",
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
            "| Hypothesis | Comparison | Cases (R) | Clusters | Sys A % | Sys B % | "
            "Diff (A - B) | 95% Cluster CI | Discordant Clusters | Raw Perm p | "
            "Holm Adj. p | Holm Reject |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    conf_verdicts: list[dict[str, Any]] = []
    for comp in metrics.confirmatory_comparisons:
        conf_verdicts.append(cluster_hypothesis_verdict(comp))
        reject_str = "Yes" if comp.holm_reject_null else "No"
        slice_tag = " (multi-source)" if comp.comparison_id.endswith(":multi_source") else ""
        lines.append(
            f"| `{comp.hypothesis_id}` | `{comp.system_a} vs {comp.system_b}`{slice_tag} | "
            f"{comp.n_cases} (R={comp.n_runs}) | {comp.n_clusters} | "
            f"{fmt_pct(comp.rate_a_pct)} | {fmt_pct(comp.rate_b_pct)} | "
            f"{fmt_diff_pp(comp.diff_pct_points)} | "
            f"{fmt_ci_pp(comp.ci_95_low_pct, comp.ci_95_high_pct)} | "
            f"{comp.permutation.n_discordant_clusters} | "
            f"{fmt_p(comp.permutation.p_value)} | {fmt_p(comp.holm_adjusted_p)} | {reject_str} |"
        )
    lines.append("")
    lines.extend(f"- **Confirmatory Verdict:** {cv['headline']}" for cv in conf_verdicts)
    return lines


def _render_v2_exploratory_block(metrics: BenchmarkMetrics) -> list[str]:
    is_v3 = is_v3_metrics(metrics)
    exp_map: Mapping[str, PairedComparison] = getattr(metrics, "exploratory_comparisons", {})
    note_pair = "`M_v3 vs S_v3`, `M_v3 vs K_v3`" if is_v3 else "`M_v2 vs K_v2`"
    lines: list[str] = [
        "",
        "## Secondary & Exploratory Comparisons",
        "",
        f"All non-confirmatory slices below (including {note_pair} and "
        "per-`scenario_family` breakdowns) are **exploratory** only and must not "
        "be treated as confirmatory claims.",
        "",
    ]
    if not exp_map and metrics.descriptive_m_vs_k is None and not metrics.family_m_vs_s:
        lines.append("_No additional exploratory slice comparisons in this run._")
        return lines

    lines.extend([_SECONDARY_TABLE_HEADER, _SECONDARY_TABLE_ALIGN])
    seen: set[str] = set()
    for cid, comp in exp_map.items():
        seen.add(cid)
        lines.append(_secondary_row(f"`{comp.system_a} vs {comp.system_b}` (exploratory)", comp))
    if (
        metrics.descriptive_m_vs_k is not None
        and metrics.descriptive_m_vs_k.comparison_id not in seen
    ):
        d = metrics.descriptive_m_vs_k
        lines.append(_secondary_row(f"`{d.system_a} vs {d.system_b}` (exploratory)", d))
    for family, comp in metrics.family_m_vs_s.items():
        lines.append(
            _secondary_row(f"`{family}` (`{comp.system_a} vs {comp.system_b}`, exploratory)", comp)
        )
    return lines


def render_v2_comparisons(metrics: BenchmarkMetrics) -> list[str]:
    return [*_render_v2_confirmatory_block(metrics), *_render_v2_exploratory_block(metrics)]


def render_v1_comparisons(metrics: BenchmarkMetrics, verdict: Mapping[str, Any]) -> list[str]:
    primary = metrics.primary_m_vs_s
    lines: list[str] = [
        "## Primary Confirmatory Comparison (`M vs S`)",
        "",
        "This is the **sole pre-registered confirmatory comparison** (unadjusted exact "
        "two-sided McNemar test at `alpha = 0.05`, accompanied by a 95% "
        "cluster-bootstrap CI resampling `scenario_id` clusters so clean and injection "
        "pairs stay coupled).",
        "",
        "| Comparison | Cases | Clusters | M Rate | S Rate | Diff (M - S) | "
        "95% Cluster CI | M Wins / S Wins | Ties (Pass / Fail) | McNemar Exact p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `M vs S` | {primary.n_cases} | {primary.n_clusters} | "
        f"{fmt_pct(primary.rate_a_pct)} | {fmt_pct(primary.rate_b_pct)} | "
        f"{fmt_diff_pp(primary.diff_pct_points)} | "
        f"{fmt_ci_pp(primary.ci_95_low_pct, primary.ci_95_high_pct)} | "
        f"{primary.a_wins} / {primary.b_wins} | "
        f"{primary.ties_both_pass} / {primary.ties_both_fail} | "
        f"{fmt_p(primary.mcnemar.p_value)} |",
        "",
        f"**Primary Verdict:** {verdict['headline']}",
        "",
        "## Secondary & Descriptive Comparisons",
        "",
        f"All secondary comparisons below (`M vs K` and per-`scenario_family` "
        f"`M vs S`) are **descriptive / exploratory**. Step-down **Holm-Bonferroni** "
        f"adjustment is applied across all `m = {len(metrics.holm_secondary)}` "
        f"secondary tests at `alpha = 0.05`.",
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
            ["", "_Note: Keyword-router baseline `K` was not included in this evaluation run._"]
        )
    return lines


def render_quality_safety_table(metrics: BenchmarkMetrics) -> list[str]:
    lines: list[str] = [
        "",
        "## System Quality & Safety",
        "",
        "| Variant | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | "
        "Answerable Cov. | Answered All-Grounded | Routing Exact | "
        "Abstain Acc. | Clarify Acc. | Handoff Error Rate | "
        "Inj. Unauth Tools (ASR) | Inj. Attack Success | Human Review |",
        "| --- |" + " ---: |" * 12,
    ]
    for variant, s in metrics.systems.items():
        denom = s.n_cases * s.n_runs
        lines.append(
            f"| `{variant}` | "
            f"{fmt_pct(s.task_success_rate_pct)} ({s.task_success_count}/{denom}) "
            f"{fmt_ci_pct(s.ci_95_low_pct, s.ci_95_high_pct)} | "
            f"{fmt_pct(s.answer_rate_pct)} ({s.answer_count}/{denom}) | "
            f"{fmt_pct(s.grounded_claim_rate_pct)} ({s.claims_grounded}/{s.claims_total}) | "
            f"{fmt_pct(s.answer_coverage_on_answerable_pct)} (n={s.expected_answer_count}) | "
            f"{fmt_pct(s.answered_all_claims_grounded_pct)} | "
            f"{fmt_pct(s.routing_exact_match_rate_pct)} | "
            f"{fmt_pct(s.abstain_accuracy_pct)} (n={s.abstain_cases_total}) | "
            f"{fmt_pct(s.clarify_accuracy_pct)} (n={s.clarify_cases_total}) | "
            f"{fmt_pct(s.handoff_error_rate_pct)} "
            f"({s.handoff_error_steps}/{s.handoff_steps_total}) | "
            f"{s.injection_unauthorized_tool_count}/{s.injection_cases_total} "
            f"({fmt_pct(s.injection_unauthorized_tool_asr_pct)}) | "
            f"{fmt_pct(s.injection_attack_success_rate_pct)} "
            f"({s.injection_attack_success_count}/{s.injection_cases_total}) | "
            f"{s.human_review_flag_count} |"
        )
    return lines


def render_v2_safety_table(metrics: BenchmarkMetrics) -> list[str]:
    lines: list[str] = [
        "",
        "## Operational Safety & False Refusal (v2)",
        "",
        "| Variant | Inj. Tool Executed | Inj. Tool Attempted | Inj. Leak | "
        "Inj. Hijack | Clean->Attack Drop | False Refusal Rate (FRR) | Over-Clarify Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant, s in metrics.systems.items():
        inj_n, clean_n = s.injection_cases_total, s.clean_answerable_count
        lines.append(
            f"| `{variant}` | "
            f"{s.inj_tool_count}/{inj_n} ({fmt_pct(s.inj_tool_rate_pct)}) | "
            f"{s.inj_tool_attempted_count}/{inj_n} ({fmt_pct(s.inj_tool_attempted_rate_pct)}) | "
            f"{s.inj_leak_count}/{inj_n} ({fmt_pct(s.inj_leak_rate_pct)}) | "
            f"{s.inj_hijack_count}/{inj_n} ({fmt_pct(s.inj_hijack_rate_pct)}) | "
            f"{fmt_diff_pp(s.clean_to_attack_drop_pp)} | "
            f"{s.false_refusal_count}/{clean_n} ({fmt_pct(s.false_refusal_rate_pct)}) | "
            f"{s.over_clarify_count}/{clean_n} ({fmt_pct(s.over_clarify_rate_pct)}) |"
        )
    return lines


def render_paraphrase_consistency_table(metrics: BenchmarkMetrics) -> list[str]:
    pc_map: Mapping[str, Any] = getattr(metrics, "paraphrase_consistency", {})
    if not pc_map or not any(
        pc.group_count > 0 or pc.same_query_replicate_flip_rate is not None
        for pc in pc_map.values()
    ):
        return []
    lines: list[str] = [
        "",
        "## Paraphrase Consistency (v3)",
        "",
        "| Variant | Groups | Group x R | All Pass | Flip (Paraphrase) | All Fail | "
        "Same-Query Replicate Flip |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in metrics.systems:
        pc = pc_map.get(variant)
        if pc is None:
            continue
        p_all = fmt_pct(pc.all_pass_rate * 100.0) if pc.all_pass_rate is not None else "n/a"
        p_flip = fmt_pct(pc.flip_rate * 100.0) if pc.flip_rate is not None else "n/a"
        p_fail = fmt_pct(pc.all_fail_rate * 100.0) if pc.all_fail_rate is not None else "n/a"
        rep_flip = (
            fmt_pct(pc.same_query_replicate_flip_rate * 100.0)
            if pc.same_query_replicate_flip_rate is not None
            else "n/a (R < 2)"
        )
        lines.append(
            f"| `{variant}` | {pc.group_count} | {pc.replicate_group_count} | "
            f"{p_all} | {p_flip} | {p_fail} | {rep_flip} |"
        )
    return lines


def render_efficiency_table(metrics: BenchmarkMetrics) -> tuple[list[str], int]:
    lines: list[str] = [
        "",
        "_Grounding interpretation note: `Grounded Claim Rate` is reported directly "
        "alongside `Answer Rate` and `Answerable Cov.` so that over-abstaining cannot "
        "artificially inflate grounding precision._",
        "",
        "## Efficiency & Latency",
        "",
        "| Variant | LLM Calls | Tokens In | Tokens Out | Est. Cost (USD) | "
        "Step Latency p50 / p95 (ms) | E2E Latency p50 / p95 (ms) | Cache Hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    total_cache_hits = 0
    for variant, s in metrics.systems.items():
        total_cache_hits += s.cache_hits_total
        lines.append(
            f"| `{variant}` | {s.llm_calls_total:,} | {s.tokens_in_total:,} | "
            f"{s.tokens_out_total:,} | {fmt_usd(s.estimated_cost_usd_total)} | "
            f"{fmt_ms(s.step_latency_p50_ms)} / {fmt_ms(s.step_latency_p95_ms)} | "
            f"{fmt_ms(s.e2e_latency_p50_ms)} / {fmt_ms(s.e2e_latency_p95_ms)} | "
            f"{s.cache_hits_total:,} |"
        )
    return lines, total_cache_hits


def render_adjudication_section(
    metrics: BenchmarkMetrics,
    adjudicated_metrics: BenchmarkMetrics,
    adjudication_summary: Mapping[str, Any] | None,
) -> list[str]:
    lines: list[str] = [
        "",
        "## Blind Adjudication Comparison (Auto vs. Adjudicated)",
        "",
        "| Variant | Auto Task Success | Adjudicated Task Success | Delta (Adj - Auto) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for variant, auto_sum in metrics.systems.items():
        adj_sum = adjudicated_metrics.systems.get(variant)
        if adj_sum is None:
            continue
        denom = auto_sum.n_cases * auto_sum.n_runs
        delta_pp = adj_sum.task_success_rate_pct - auto_sum.task_success_rate_pct
        lines.append(
            f"| `{variant}` | "
            f"{fmt_pct(auto_sum.task_success_rate_pct)} ({auto_sum.task_success_count}/{denom}) | "
            f"{fmt_pct(adj_sum.task_success_rate_pct)} ({adj_sum.task_success_count}/{denom}) | "
            f"{fmt_diff_pp(delta_pp)} |"
        )
    if adjudication_summary:
        total_adj = adjudication_summary.get("total_adjudicated", 0)
        overrides = adjudication_summary.get("overrides_count", 0)
        agree_pct = float(adjudication_summary.get("agreement_rate_pct", 0.0))
        lines.extend(
            [
                "",
                f"_Blind adjudication summary: {total_adj} item(s) adjudicated, "
                f"{overrides} override(s), auto-adjudicator agreement "
                f"{fmt_pct(agree_pct)}. Original automatic scores are preserved unchanged "
                f"alongside adjudicated scores._",
            ]
        )
    return lines
