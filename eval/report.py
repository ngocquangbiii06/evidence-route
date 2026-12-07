"""Markdown/JSON report rendering, blind human adjudication helpers, and CLI."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval._report_parts.adjudication_apply import apply_human_adjudications
from eval._report_parts.adjudication_export import (
    export_blind_adjudication_sheet,
    write_blind_adjudication_artifacts,
)
from eval._report_parts.models import (
    PRIMARY_ALPHA,
    BlindAdjudicationKey,
    BlindAdjudicationRow,
    HumanAdjudication,
)
from eval._report_parts.models import (
    parse_execution_records as _parse_execution_records,
)
from eval._report_parts.models import (
    write_utf8_lf as _write_utf8_lf,
)
from eval._report_parts.render import render_json_report, render_markdown_report
from eval.datasets.schema import EvalCase
from eval.metrics import BenchmarkMetrics
from evidence_route.shared.stdio import configure_utf8_stdio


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


def _build_parser() -> argparse.ArgumentParser:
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
    return parser


def _export_from_report_payload(payload: Mapping[str, Any], args: argparse.Namespace) -> None:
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


def _apply_adjudications_from_args(
    payload: Mapping[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    adjudications = _load_adjudications_file(args.adjudications)
    key_map_data: Mapping[str, Any] | None = None
    if args.key_map is not None:
        if not args.key_map.is_file():
            raise FileNotFoundError(f"Key map file not found: {args.key_map}")
        key_map_data = json.loads(args.key_map.read_text(encoding="utf-8-sig"))
    return apply_human_adjudications(payload, adjudications, key_map=key_map_data)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m eval.report``."""
    configure_utf8_stdio(errors="replace")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        _validate_report_cli_paths(args)
        if not args.report_json.is_file():
            raise FileNotFoundError(f"Report JSON file not found: {args.report_json}")
        payload: dict[str, Any] = json.loads(args.report_json.read_text(encoding="utf-8-sig"))

        if args.export_adjudication_sheet is not None and args.export_key_map is not None:
            _export_from_report_payload(payload, args)
        if args.adjudications is not None:
            payload = _apply_adjudications_from_args(payload, args)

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
