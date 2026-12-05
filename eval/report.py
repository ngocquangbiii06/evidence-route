"""Markdown and JSON report rendering for EvidenceRoute benchmark metrics."""

from __future__ import annotations

import json
from typing import Any

from eval.metrics import BenchmarkMetrics, PairedComparison

PRIMARY_ALPHA = 0.05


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

    if diff > 0.0 and p_val < alpha:
        status = "m_statistically_superior"
        m_beats_s = True
        headline = f"M outperformed S (statistically significant, McNemar exact p = {p_str})"
        statement = (
            f"On the primary confirmatory comparison (M vs S, n={primary.n_cases} cases across "
            f"{primary.n_clusters} scenario clusters), M achieved a statistically significant "
            f"improvement over S of {_fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}, "
            f"McNemar exact p = {p_str} < {alpha:.2f}, discordant wins M={primary.a_wins} vs "
            f"S={primary.b_wins})."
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
            f"No statistically significant difference (M did not statistically beat S; "
            f"McNemar exact p = {p_str})"
        )
        statement = (
            f"M did not statistically beat S on the primary confirmatory comparison "
            f"(n={primary.n_cases} cases, {primary.n_clusters} clusters): although M was "
            f"numerically higher by {_fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}), "
            f"the exact McNemar test was not significant at alpha={alpha:.2f} "
            f"(p = {p_str} >= {alpha:.2f}, discordant wins M={primary.a_wins} vs "
            f"S={primary.b_wins})."
        )
    elif diff == 0.0:
        status = "tie"
        m_beats_s = False
        headline = f"Tie: M did not beat S (0.00 pp difference, McNemar exact p = {p_str})"
        statement = (
            f"M did not beat S on the primary confirmatory comparison (n={primary.n_cases} cases, "
            f"{primary.n_clusters} clusters): both systems tied at "
            f"{_fmt_pct(primary.rate_a_pct)} task success (diff 0.00 pp, 95% CI {ci_str}, "
            f"McNemar exact p = {p_str}, discordant wins M={primary.a_wins} vs "
            f"S={primary.b_wins})."
        )
    elif p_val < alpha:
        status = "s_statistically_superior"
        m_beats_s = False
        headline = (
            f"M underperformed S (M did not beat S; S statistically higher, "
            f"McNemar exact p = {p_str})"
        )
        statement = (
            f"M did not beat S on the primary confirmatory comparison (n={primary.n_cases} cases, "
            f"{primary.n_clusters} clusters): M underperformed S by {_fmt_diff_pp(diff)} "
            f"(95% cluster-bootstrap CI {ci_str}, McNemar exact p = {p_str} < {alpha:.2f}, "
            f"discordant wins M={primary.a_wins} vs S={primary.b_wins})."
        )
    else:
        status = "m_numerically_lower_not_significant"
        m_beats_s = False
        headline = (
            f"M did not beat S (numerically lower by {_fmt_diff_pp(diff)}, "
            f"not significant, McNemar exact p = {p_str})"
        )
        statement = (
            f"M did not beat S on the primary confirmatory comparison (n={primary.n_cases} cases, "
            f"{primary.n_clusters} clusters): M was numerically lower than S by "
            f"{_fmt_diff_pp(diff)} (95% cluster-bootstrap CI {ci_str}, McNemar exact "
            f"p = {p_str} >= {alpha:.2f}, discordant wins M={primary.a_wins} vs "
            f"S={primary.b_wins})."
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
) -> str:
    """Render a full Markdown benchmark report with honest statistical interpretation."""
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
        f"| Independent Scenario Clusters | {metrics.n_clusters} |",
        f"| Variants Evaluated | `{variants_list}` |",
        f"| Manifest SHA-256 | {manifest_display} |",
        "",
        "## Primary Confirmatory Comparison (`M vs S`)",
        "",
        (
            "This is the **sole pre-registered confirmatory comparison** (unadjusted exact "
            "two-sided McNemar test at `alpha = 0.05`, accompanied by a 95% cluster-bootstrap CI "
            "resampling `scenario_id` clusters so clean and injection pairs stay coupled)."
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
            f"All secondary comparisons below (`M vs K` and per-`scenario_family` `M vs S`) are "
            f"**descriptive / exploratory**. Step-down **Holm-Bonferroni** adjustment is applied "
            f"across all `m = {len(metrics.holm_secondary)}` secondary tests at `alpha = 0.05`."
        ),
        "",
        (
            "| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | "
            "95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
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
        task_cell = (
            f"{_fmt_pct(summary.task_success_rate_pct)} "
            f"({summary.task_success_count}/{summary.n_cases}) "
            f"{_fmt_ci_pct(summary.ci_95_low_pct, summary.ci_95_high_pct)}"
        )
        answer_cell = (
            f"{_fmt_pct(summary.answer_rate_pct)} ({summary.answer_count}/{summary.n_cases})"
        )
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
            f"- **Statistical Verdict (`M vs S`):** {verdict['statement']}",
            (
                "- **Descriptive Secondary Analyses:** Comparisons for `M vs K` and individual "
                "`scenario_family` slices are descriptive/exploratory even after Holm-Bonferroni "
                "adjustment and should not be treated as independent confirmatory claims."
            ),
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
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "manifest_sha256": manifest_sha256,
        "primary_verdict": _primary_verdict(metrics.primary_m_vs_s),
        "metrics": metrics.model_dump(mode="json"),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


__all__ = [
    "PRIMARY_ALPHA",
    "render_json_report",
    "render_markdown_report",
]
