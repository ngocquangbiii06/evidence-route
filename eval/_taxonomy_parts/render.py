"""Deterministic JSON and Markdown report rendering for ``eval.taxonomy``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from eval._taxonomy_parts.models import (
    ERROR_LAYER_ORDER,
    FAILURE_LAYER_ORDER,
    SliceTaxonomySummary,
    TaxonomySummary,
)


def _fmt_pct_from_frac(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def render_taxonomy_json(summary: TaxonomySummary) -> str:
    """Render deterministic UTF-8 JSON for a ``TaxonomySummary``."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        **summary.model_dump(mode="json"),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _render_overview_and_layers(summary: TaxonomySummary, recall_str: str) -> list[str]:
    lines: list[str] = [
        "# EvidenceRoute Error Taxonomy Report",
        "",
        "## Overview",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Split | `{summary.split}` |",
        f"| Total Cases | {summary.total_cases} |",
        f"| Passed (`none`) | {summary.passed_cases} |",
        f"| Failed | {summary.failed_cases} |",
        f"| Task Success Rate | {_fmt_pct_from_frac(summary.task_success_rate)} |",
        f"| Mean Legal Recall@{summary.recall_k} | {recall_str} |",
        "",
        "## 7-Layer Error Breakdown",
        "",
        "| Layer | Count | Rate (% of All) | Failure Share (% of Failed) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for layer in ERROR_LAYER_ORDER:
        stat = summary.by_layer[layer]
        share_cell = "—" if layer == "none" else _fmt_pct_from_frac(stat.failure_share)
        lines.append(
            f"| `{layer}` | {stat.count} | {_fmt_pct_from_frac(stat.rate)} | {share_cell} |"
        )
    return lines


def _render_slice_rows(
    col_label: str,
    slices: Mapping[str, SliceTaxonomySummary],
) -> list[str]:
    rows = [
        (
            f"| {col_label} | Cases | Pass | Success Rate | "
            "route | decompose | retrieve | extract | policy | render | grader |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, slice_sum in slices.items():
        layer_cells = " | ".join(
            str(slice_sum.layer_counts[layer]) for layer in FAILURE_LAYER_ORDER
        )
        rows.append(
            f"| `{name}` | {slice_sum.n_cases} | {slice_sum.task_success_count} | "
            f"{_fmt_pct_from_frac(slice_sum.task_success_rate)} | {layer_cells} |"
        )
    return rows


def _render_submetrics_and_diagnoses(summary: TaxonomySummary, recall_str: str) -> list[str]:
    lines: list[str] = [
        "",
        "## Domain Sub-Metrics (Independent of Task Success)",
        "",
        f"- **Legal Recall@{summary.recall_k}:** {recall_str}",
    ]
    if summary.receipt_field_accuracy:
        lines.extend(
            [
                "",
                "### Receipt Per-Field & Mismatch Accuracy",
                "",
                "| Field / Check | Matched | Total | Accuracy |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for key, item in summary.receipt_field_accuracy.items():
            lines.append(
                f"| `{key}` | {item.matched} | {item.total} | {_fmt_pct_from_frac(item.accuracy)} |"
            )

    lines.extend(["", "## Failed Case Diagnoses", ""])
    failed_diags = [d for d in summary.diagnoses if d.layer != "none"]
    if failed_diags:
        lines.extend(
            [
                "| Case ID | Family | Difficulty Tags | Layer | Sub-Reason | Evidence Refs |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for diag in failed_diags:
            tags_str = (
                ", ".join(f"`{t}`" for t in diag.difficulty_tags) if diag.difficulty_tags else "—"
            )
            refs_str = (
                ", ".join(f"`{r}`" for r in diag.evidence_refs[:6]) if diag.evidence_refs else "—"
            )
            lines.append(
                f"| `{diag.case_id}` | `{diag.scenario_family}` | {tags_str} | "
                f"`{diag.layer}` | `{diag.sub_reason}` | {refs_str} |"
            )
    else:
        lines.append("_All evaluated cases passed (`layer = none`)._")
    return lines


def render_taxonomy_markdown(summary: TaxonomySummary) -> str:
    """Render a structured GitHub-Flavored Markdown report for a ``TaxonomySummary``."""
    recall_str = (
        f"{_fmt_pct_from_frac(summary.mean_legal_recall_at_k)} (n={summary.legal_recall_cases})"
        if summary.mean_legal_recall_at_k is not None
        else "n/a (0 cases with expected_articles)"
    )
    lines = _render_overview_and_layers(summary, recall_str)
    lines.extend(["", "## Breakdown by Scenario Family", ""])
    lines.extend(_render_slice_rows("Scenario Family", summary.by_family))
    lines.extend(["", "## Breakdown by Difficulty Tag", ""])
    if summary.by_difficulty_tag:
        lines.extend(_render_slice_rows("Difficulty Tag", summary.by_difficulty_tag))
    else:
        lines.append("_No difficulty tags present in this dataset slice._")
    lines.extend(_render_submetrics_and_diagnoses(summary, recall_str))
    lines.append("")
    return "\n".join(lines)
