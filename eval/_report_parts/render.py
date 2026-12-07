"""Markdown and JSON report rendering for ``eval.report``."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any

from eval._report_parts.models import is_v2_metrics
from eval._report_parts.render_sections import (
    render_adjudication_section,
    render_efficiency_table,
    render_quality_safety_table,
    render_v1_comparisons,
    render_v2_comparisons,
    render_v2_safety_table,
)
from eval._report_parts.verdicts import (
    cluster_hypothesis_verdict,
    primary_verdict,
    v2_primary_verdict,
)
from eval.metrics import BenchmarkMetrics, CaseExecutionRecord


def _render_run_metadata(
    metrics: BenchmarkMetrics,
    *,
    is_v2: bool,
    manifest_sha256: str | None,
) -> list[str]:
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
    return lines


def _format_cache_note(mode: str, total_cache_hits: int) -> str:
    if mode.strip().lower() != "live":
        return (
            f"_Cache vs. live note: This run executed in `{mode}` mode "
            f"(total cache hits across variants: {total_cache_hits:,}). Reported latency and "
            f"cost reflect offline/cached replay behavior rather than uncached live API latency._"
        )
    if total_cache_hits > 0:
        return (
            f"_Cache vs. live note: This live run recorded {total_cache_hits:,} cache hit(s) "
            f"across variants. Latency and cost figures include cached responses; compare "
            f"against uncached live runs when interpreting wall-clock latency._"
        )
    return (
        "_Cache vs. live note: This live run recorded 0 cache hits across all variants; "
        "latency and cost figures reflect uncached live executions._"
    )


def _render_scope_and_limitations(
    metrics: BenchmarkMetrics,
    *,
    is_v2: bool,
    verdict: Mapping[str, Any],
    cache_note: str,
) -> list[str]:
    review_summary = ", ".join(
        f"{variant}={summary.human_review_flag_count}"
        for variant, summary in metrics.systems.items()
    )
    lines: list[str] = ["", cache_note, "", "## Scope & Limitations", ""]
    if is_v2:
        for comp in metrics.confirmatory_comparisons:
            cv = cluster_hypothesis_verdict(comp)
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
    return lines


def render_markdown_report(
    metrics: BenchmarkMetrics,
    *,
    manifest_sha256: str | None = None,
    adjudicated_metrics: BenchmarkMetrics | None = None,
    adjudication_summary: Mapping[str, Any] | None = None,
) -> str:
    """Render a full Markdown benchmark report with honest statistical interpretation."""
    is_v2 = is_v2_metrics(metrics)
    verdict = primary_verdict(metrics.primary_m_vs_s)
    lines = _render_run_metadata(metrics, is_v2=is_v2, manifest_sha256=manifest_sha256)
    if is_v2:
        lines.extend(render_v2_comparisons(metrics))
    else:
        lines.extend(render_v1_comparisons(metrics, verdict))

    lines.extend(render_quality_safety_table(metrics))
    if is_v2:
        lines.extend(render_v2_safety_table(metrics))
    eff_lines, total_cache_hits = render_efficiency_table(metrics)
    lines.extend(eff_lines)
    if adjudicated_metrics is not None:
        lines.extend(
            render_adjudication_section(metrics, adjudicated_metrics, adjudication_summary)
        )

    cache_note = _format_cache_note(metrics.mode, total_cache_hits)
    lines.extend(
        _render_scope_and_limitations(metrics, is_v2=is_v2, verdict=verdict, cache_note=cache_note)
    )
    return "\n".join(lines)


def render_json_report(
    metrics: BenchmarkMetrics,
    *,
    manifest_sha256: str | None = None,
    records_by_variant: Mapping[str, Sequence[CaseExecutionRecord]] | None = None,
) -> str:
    """Render a deterministic JSON report containing verdict metadata and full metrics."""
    is_v2 = is_v2_metrics(metrics)
    metrics_dump = metrics.model_dump(mode="json")
    payload: dict[str, Any] = {
        "schema_version": "2.0" if is_v2 else "1.0",
        "manifest_sha256": manifest_sha256,
        "primary_verdict": (
            v2_primary_verdict(metrics) if is_v2 else primary_verdict(metrics.primary_m_vs_s)
        ),
        "metrics": metrics_dump,
    }
    if is_v2:
        payload["confirmatory_verdicts"] = [
            cluster_hypothesis_verdict(comp) for comp in metrics.confirmatory_comparisons
        ]
        payload["auto_metrics"] = copy.deepcopy(metrics_dump)
    if records_by_variant is not None:
        payload["execution_records"] = {
            str(v): [r.model_dump(mode="json") for r in recs]
            for v, recs in records_by_variant.items()
        }
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
