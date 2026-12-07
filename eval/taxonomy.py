"""7-layer error taxonomy classifier and dev domain sub-metrics for EvidenceRoute."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval._taxonomy_parts.classify import classify_case_error
from eval._taxonomy_parts.legal import (
    compute_legal_recall_at_k,
    normalize_article_ref,
)
from eval._taxonomy_parts.models import (
    ALLOWED_TAXONOMY_SPLITS,
    DEFAULT_RECEIPTS_DIR,
    ERROR_LAYER_ORDER,
    FAILURE_LAYER_ORDER,
    SEALED_SPLITS,
    CaseErrorDiagnosis,
    LayerStat,
    ReceiptFieldAccuracy,
    SliceTaxonomySummary,
    TaxonomyCaseRecord,
    TaxonomySummary,
    assert_allowed_taxonomy_case,
    assert_allowed_taxonomy_path,
    is_sealed_taxonomy_path,
)
from eval._taxonomy_parts.receipt_acc import compute_receipt_field_accuracy
from eval._taxonomy_parts.summary import build_taxonomy_summary
from eval.datasets.schema import load_eval_cases
from eval.grade import CaseGrade
from evidence_route.contracts import EvidenceItem, FinalResponse, TraceStep
from evidence_route.shared.stdio import configure_utf8_stdio

# ---------------------------------------------------------------------------
# 4. Markdown/JSON Rendering & CLI
# ---------------------------------------------------------------------------


def _fmt_pct_from_frac(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def render_taxonomy_json(summary: TaxonomySummary) -> str:
    """Render deterministic UTF-8 JSON for a ``TaxonomySummary``."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        **summary.model_dump(mode="json"),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def render_taxonomy_markdown(summary: TaxonomySummary) -> str:
    """Render a structured GitHub-Flavored Markdown report for a ``TaxonomySummary``."""
    recall_str = (
        f"{_fmt_pct_from_frac(summary.mean_legal_recall_at_k)} (n={summary.legal_recall_cases})"
        if summary.mean_legal_recall_at_k is not None
        else "n/a (0 cases with expected_articles)"
    )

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

    lines.extend(
        [
            "",
            "## Breakdown by Scenario Family",
            "",
            (
                "| Scenario Family | Cases | Pass | Success Rate | "
                "route | decompose | retrieve | extract | policy | render | grader |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for fam, s in summary.by_family.items():
        layer_cells = " | ".join(str(s.layer_counts[layer]) for layer in FAILURE_LAYER_ORDER)
        lines.append(
            f"| `{fam}` | {s.n_cases} | {s.task_success_count} | "
            f"{_fmt_pct_from_frac(s.task_success_rate)} | {layer_cells} |"
        )

    lines.extend(["", "## Breakdown by Difficulty Tag", ""])
    if summary.by_difficulty_tag:
        lines.extend(
            [
                (
                    "| Difficulty Tag | Cases | Pass | Success Rate | "
                    "route | decompose | retrieve | extract | policy | render | grader |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for tag, s in summary.by_difficulty_tag.items():
            layer_cells = " | ".join(str(s.layer_counts[layer]) for layer in FAILURE_LAYER_ORDER)
            lines.append(
                f"| `{tag}` | {s.n_cases} | {s.task_success_count} | "
                f"{_fmt_pct_from_frac(s.task_success_rate)} | {layer_cells} |"
            )
    else:
        lines.append("_No difficulty tags present in this dataset slice._")

    lines.extend(
        [
            "",
            "## Domain Sub-Metrics (Independent of Task Success)",
            "",
            f"- **Legal Recall@{summary.recall_k}:** {recall_str}",
        ]
    )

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

    lines.append("")
    return "\n".join(lines)


def _extract_result_entries(
    results_path: Path,
    *,
    variant: str | None = None,
) -> list[dict[str, Any]]:
    raw_bytes = results_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{results_path}: UTF-8 BOM is forbidden; save as UTF-8 without BOM.")
    text = raw_bytes.decode("utf-8").strip()
    if not text:
        return []

    if results_path.suffix.lower() == ".jsonl":
        entries: list[dict[str, Any]] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f"{results_path}:{line_no}: expected JSON object per line.")
            entries.append(parsed)
    else:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            entries = [e for e in parsed if isinstance(e, dict)]
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("records_by_variant"), dict):
                by_var: dict[str, Any] = parsed["records_by_variant"]
                if variant is not None:
                    if variant not in by_var:
                        raise ValueError(
                            f"Variant {variant!r} not found in {results_path}; "
                            f"available: {sorted(by_var.keys())}."
                        )
                    selected = by_var[variant]
                elif "M" in by_var:
                    selected = by_var["M"]
                else:
                    first_key = next(iter(by_var))
                    selected = by_var[first_key]
                if not isinstance(selected, list):
                    raise ValueError(f"{results_path}: records_by_variant entry must be a list.")
                entries = [e for e in selected if isinstance(e, dict)]
            elif isinstance(parsed.get("records"), list):
                entries = [e for e in parsed["records"] if isinstance(e, dict)]
            elif isinstance(parsed.get("results"), list):
                entries = [e for e in parsed["results"] if isinstance(e, dict)]
            elif isinstance(parsed.get("results"), dict):
                entries = [
                    {"case_id": cid, **val}
                    for cid, val in parsed["results"].items()
                    if isinstance(val, dict)
                ]
            else:
                entries = [
                    {"case_id": cid, **val} for cid, val in parsed.items() if isinstance(val, dict)
                ]
        else:
            raise ValueError(f"{results_path}: unsupported top-level JSON structure.")

    if variant is not None:
        filtered = [e for e in entries if e.get("variant") is None or e.get("variant") == variant]
        if any(e.get("variant") is not None for e in entries):
            entries = [e for e in entries if e.get("variant") == variant]
        else:
            entries = filtered

    return entries


def load_taxonomy_records(
    dataset_path: Path,
    results_path: Path,
    *,
    variant: str | None = None,
) -> list[TaxonomyCaseRecord]:
    """Load dev dataset cases and paired execution results while enforcing sealed-split guards."""
    assert_allowed_taxonomy_path(dataset_path)
    assert_allowed_taxonomy_path(results_path)

    cases = load_eval_cases(dataset_path)
    if not cases:
        raise ValueError(f"Dataset {dataset_path} contains no cases.")
    for case in cases:
        assert_allowed_taxonomy_case(case)

    entries = _extract_result_entries(results_path, variant=variant)
    entries_by_id: dict[str, dict[str, Any]] = {}
    for entry in entries:
        raw_cid = entry.get("case_id")
        if raw_cid is None and isinstance(entry.get("case"), dict):
            raw_cid = entry["case"].get("case_id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise ValueError(f"{results_path}: result entry is missing 'case_id'.")
        entries_by_id[raw_cid] = entry

    records: list[TaxonomyCaseRecord] = []
    for case in cases:
        entry = entries_by_id.get(case.case_id)
        if entry is None:
            raise KeyError(
                f"Missing execution result for case_id={case.case_id!r} in {results_path}."
            )
        raw_response = entry.get("response")
        if raw_response is None:
            raise ValueError(f"{case.case_id}: result entry is missing 'response'.")
        response = FinalResponse.model_validate(raw_response)

        raw_trace = entry.get("trace", [])
        trace = [TraceStep.model_validate(s) for s in raw_trace]

        raw_evidence = entry.get("evidence", entry.get("evidence_store", []))
        evidence = [EvidenceItem.model_validate(e) for e in raw_evidence]

        raw_grade = entry.get("grade")
        grade = CaseGrade.model_validate(raw_grade) if raw_grade is not None else None

        raw_warnings = entry.get("tool_warnings", entry.get("warnings", []))
        tool_warnings = [str(w) for w in raw_warnings] if isinstance(raw_warnings, list) else []

        records.append(
            TaxonomyCaseRecord(
                case=case,
                response=response,
                trace=trace,
                evidence=evidence,
                grade=grade,
                tool_warnings=tool_warnings,
            )
        )

    return records


_configure_utf8_stdio = configure_utf8_stdio


def _write_utf8_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m eval.taxonomy``."""
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m eval.taxonomy",
        description=(
            "Run 7-layer error taxonomy and dev domain sub-metrics on dev/dev_tune/dev_check "
            "evaluation results (sealed test splits are strictly refused)."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to dev/dev_tune/dev_check eval dataset JSONL.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Path to execution results JSON or JSONL file.",
    )
    parser.add_argument(
        "--receipts-dir",
        type=Path,
        default=None,
        help=(
            f"Directory of synthetic receipt fixtures (default: {DEFAULT_RECEIPTS_DIR.as_posix()})."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Top-k cutoff for legal Recall@k (default: 5).",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Optional variant filter (e.g. M, S, K) for multi-variant results JSON/JSONL.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for UTF-8 JSON taxonomy report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output path for UTF-8 Markdown taxonomy report.",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        # Enforce sealed-split path guard BEFORE touching disk.
        assert_allowed_taxonomy_path(args.dataset)
        assert_allowed_taxonomy_path(args.results)

        receipts_dir: Path | None
        if args.receipts_dir is not None:
            if not args.receipts_dir.is_dir():
                raise FileNotFoundError(f"Receipts directory not found: {args.receipts_dir}")
            receipts_dir = args.receipts_dir
        else:
            default_dir = _repo_root() / DEFAULT_RECEIPTS_DIR
            receipts_dir = default_dir if default_dir.is_dir() else None

        records = load_taxonomy_records(
            args.dataset,
            args.results,
            variant=args.variant,
        )
        summary = build_taxonomy_summary(records, receipts_dir=receipts_dir, k=args.k)
        json_out = render_taxonomy_json(summary)
        md_out = render_taxonomy_markdown(summary)

        if args.output_json is not None:
            _write_utf8_lf(args.output_json, json_out)
        if args.output_md is not None:
            _write_utf8_lf(args.output_md, md_out)
    except Exception as exc:
        print(f"TAXONOMY FAILED: {exc}", file=sys.stderr)
        return 1

    layer_brief = ", ".join(
        f"{layer}={summary.layer_counts[layer]}"
        for layer in FAILURE_LAYER_ORDER
        if summary.layer_counts[layer] > 0
    )
    recall_brief = (
        f"{summary.mean_legal_recall_at_k * 100.0:.2f}%"
        if summary.mean_legal_recall_at_k is not None
        else "n/a"
    )
    print(
        f"EvidenceRoute Taxonomy ({summary.split}): "
        f"pass={summary.passed_cases}/{summary.total_cases} "
        f"({summary.task_success_rate * 100.0:.2f}%), "
        f"failures=[{layer_brief or 'none'}], "
        f"legal_recall@{summary.recall_k}={recall_brief}"
    )
    return 0


__all__ = [
    "ALLOWED_TAXONOMY_SPLITS",
    "CaseErrorDiagnosis",
    "DEFAULT_RECEIPTS_DIR",
    "ERROR_LAYER_ORDER",
    "FAILURE_LAYER_ORDER",
    "LayerStat",
    "ReceiptFieldAccuracy",
    "SEALED_SPLITS",
    "SliceTaxonomySummary",
    "TaxonomyCaseRecord",
    "TaxonomySummary",
    "assert_allowed_taxonomy_case",
    "assert_allowed_taxonomy_path",
    "build_taxonomy_summary",
    "classify_case_error",
    "compute_legal_recall_at_k",
    "compute_receipt_field_accuracy",
    "is_sealed_taxonomy_path",
    "load_taxonomy_records",
    "main",
    "normalize_article_ref",
    "render_taxonomy_json",
    "render_taxonomy_markdown",
]


if __name__ == "__main__":
    raise SystemExit(main())
