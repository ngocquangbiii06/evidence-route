"""Markdown/JSON report rendering, blind human adjudication helpers, and CLI."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval._report_parts.adjudication_apply import (
    normalize_key_map as _normalize_key_map,
)
from eval._report_parts.adjudication_apply import (
    recompute_metrics_from_records as _recompute_metrics_from_records,
)
from eval._report_parts.adjudication_apply import (
    resolve_adjudications as _resolve_adjudications,
)
from eval._report_parts.adjudication_apply import (
    summarize_adjudications as _summarize_adjudications,
)
from eval._report_parts.adjudication_export import (
    export_blind_adjudication_sheet,
    write_blind_adjudication_artifacts,
)
from eval._report_parts.adjudication_recompute import (
    recompute_confirmatory_comparisons as _recompute_confirmatory_comparisons,
)
from eval._report_parts.adjudication_recompute import (
    recompute_paired_and_holm as _recompute_paired_and_holm,
)
from eval._report_parts.adjudication_recompute import (
    recompute_variant_system_stats as _recompute_variant_system_stats,
)
from eval._report_parts.adjudication_recompute import (
    reconstruct_exec_outcomes as _reconstruct_exec_outcomes,
)
from eval._report_parts.models import (
    PRIMARY_ALPHA,
    BlindAdjudicationKey,
    BlindAdjudicationRow,
    HumanAdjudication,
)
from eval._report_parts.models import (
    is_v2_metrics as _is_v2_metrics,
)
from eval._report_parts.models import (
    parse_execution_records as _parse_execution_records,
)
from eval._report_parts.models import (
    write_utf8_lf as _write_utf8_lf,
)
from eval._report_parts.render import render_json_report, render_markdown_report
from eval._report_parts.verdicts import (
    cluster_hypothesis_verdict as _cluster_hypothesis_verdict,
)
from eval._report_parts.verdicts import (
    primary_verdict as _primary_verdict,
)
from eval._report_parts.verdicts import (
    v2_primary_verdict as _v2_primary_verdict,
)
from eval.datasets.schema import EvalCase
from eval.metrics import (
    BenchmarkMetrics,
    CaseExecutionRecord,
)
from evidence_route.shared.stdio import configure_utf8_stdio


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
    resolved = _resolve_adjudications(adjudications, effective_key_map, auto_metrics_model)
    adjudication_summary = _summarize_adjudications(resolved)
    overrides_count = int(adjudication_summary["overrides_count"])

    effective_records = records_by_variant
    if effective_records is None and isinstance(updated.get("execution_records"), Mapping):
        effective_records = _parse_execution_records(updated.get("execution_records"))

    if effective_records is not None:
        adjudicated_model = _recompute_metrics_from_records(
            effective_records,
            resolved,
            auto_metrics_model,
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

            exec_outcomes = _reconstruct_exec_outcomes(
                auto_metrics_model, all_case_ids, ordered_all_cids, known_auto_exec
            )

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
                _recompute_variant_system_stats(
                    adj_dict["systems"][variant],
                    exec_outcomes[variant],
                    ordered_all_cids,
                    case_to_cluster,
                    case_to_family,
                    has_full_families=has_full_families,
                    bootstrap_resamples=bootstrap_resamples,
                    seed=seed,
                )

            _recompute_confirmatory_comparisons(
                adj_dict, bootstrap_resamples=bootstrap_resamples, seed=seed
            )
            _recompute_paired_and_holm(
                adj_dict,
                exec_outcomes,
                ordered_all_cids,
                case_to_cluster,
                case_to_family,
                has_full_families=has_full_families,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )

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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m eval.report``."""
    configure_utf8_stdio(errors="replace")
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
