"""7-layer error taxonomy classifier and dev domain sub-metrics for EvidenceRoute."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from eval._taxonomy_parts.classify import classify_case_error
from eval._taxonomy_parts.legal import (
    compute_legal_recall_at_k,
    normalize_article_ref,
)
from eval._taxonomy_parts.loader import load_taxonomy_records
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
from eval._taxonomy_parts.render import render_taxonomy_json, render_taxonomy_markdown
from eval._taxonomy_parts.summary import build_taxonomy_summary
from evidence_route.shared.stdio import configure_utf8_stdio

_configure_utf8_stdio = configure_utf8_stdio


def _write_utf8_lf(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _build_arg_parser() -> argparse.ArgumentParser:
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
    return parser


def _resolve_receipts_dir(requested: Path | None) -> Path | None:
    if requested is not None:
        if not requested.is_dir():
            raise FileNotFoundError(f"Receipts directory not found: {requested}")
        return requested
    default_dir = _repo_root() / DEFAULT_RECEIPTS_DIR
    return default_dir if default_dir.is_dir() else None


def _format_cli_summary(summary: TaxonomySummary) -> str:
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
    return (
        f"EvidenceRoute Taxonomy ({summary.split}): "
        f"pass={summary.passed_cases}/{summary.total_cases} "
        f"({summary.task_success_rate * 100.0:.2f}%), "
        f"failures=[{layer_brief or 'none'}], "
        f"legal_recall@{summary.recall_k}={recall_brief}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m eval.taxonomy``."""
    _configure_utf8_stdio()
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)

    try:
        # Enforce sealed-split path guard BEFORE touching disk.
        assert_allowed_taxonomy_path(args.dataset)
        assert_allowed_taxonomy_path(args.results)

        receipts_dir = _resolve_receipts_dir(args.receipts_dir)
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

    print(_format_cli_summary(summary))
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
