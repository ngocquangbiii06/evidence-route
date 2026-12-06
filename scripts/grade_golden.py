"""G4 offline golden harness: lock grading, taxonomy, metrics, stats, and report rendering.

Inputs are the recorded G1 outputs (``tests/golden/{dev,dev_tune}.json``) plus the matching eval
datasets; nothing re-runs the engine, so the harness costs 0 API calls. Outputs are
``tests/golden/g4_*`` (canonical JSON and Markdown); ``EvalCase`` text is never serialized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from _golden_common import (
    REPO_ROOT,
    SCHEMA_VERSION,
    VARIANTS,
    canon,
    digest_record,
    dump_bytes,
    ensure_repo_importable,
    find_format_violations,
    first_diff,
)

DATASETS: tuple[str, ...] = ("dev", "dev_tune")
ADJUDICATED_DATASET = "dev"
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
DATA_DIR = REPO_ROOT / "data"
BOOTSTRAP: dict[str, int] = {"bootstrap_resamples": 1000, "seed": 20261205}
RECALL_K = 5

Outputs = dict[str, bytes]
Builder = Callable[[str, Path], Outputs]


def output_names(name: str) -> list[str]:
    names = [f"g4_{name}.json", f"g4_{name}.md"]
    return [*names, f"g4_{name}_adjudicated.md"] if name == ADJUDICATED_DATASET else names


# --- reconstruct eval inputs from G1 records ---------------------------------------------------


def _evidence_item(raw: Mapping[str, Any]) -> Any:
    from evidence_route.contracts import EvidenceItem

    value = raw.get("value")
    if isinstance(value, dict) and "decimal" in value:
        raw = {**raw, "value": Decimal(value["decimal"])}
    return EvidenceItem.model_validate(raw)


def rebuild_run(record: Mapping[str, Any]) -> tuple[Any, list[Any], list[Any]]:
    """Return ``(FinalResponse, trace, evidence)``; stripped timings are restored as 0."""
    from evidence_route.contracts import FinalResponse, TraceStep

    if "response" not in record:
        raise ValueError(f"G1 record {record.get('run_id')!r} has no response ({record['error']}).")
    response = FinalResponse.model_validate(record["response"])
    trace = [
        TraceStep.model_validate({**step, "started_ms": 0, "latency_ms": 0})
        for step in record["trace"]
    ]
    return response, trace, [_evidence_item(item) for item in record["evidence"]]


def load_cases(name: str) -> list[Any]:
    from eval.datasets.schema import load_eval_cases

    return list(load_eval_cases(REPO_ROOT / "eval" / "datasets" / f"{name}.jsonl"))


def build_execution_records(cases: Sequence[Any], g1: Mapping[str, Any]) -> dict[str, list[Any]]:
    from eval.grade import grade_dataset
    from eval.metrics import CaseExecutionRecord

    out: dict[str, list[Any]] = {}
    for variant in VARIANTS:
        runs = {case.case_id: rebuild_run(g1[variant][case.case_id]) for case in cases}
        grades = grade_dataset(cases, runs)
        out[variant] = [
            CaseExecutionRecord(
                case=case,
                grade=grade,
                trace=runs[case.case_id][1],
                response=runs[case.case_id][0],
                evidence=runs[case.case_id][2],
            )
            for case, grade in zip(cases, grades, strict=True)
        ]
    return out


# --- per-variant grading and taxonomy ----------------------------------------------------------


def variant_section(records: Sequence[Any]) -> dict[str, Any]:
    from eval.taxonomy import (
        build_taxonomy_summary,
        compute_legal_recall_at_k,
        render_taxonomy_markdown,
    )

    summary = build_taxonomy_summary(
        [(r.case, r.response, r.trace, r.evidence, r.grade) for r in records],
        receipts_dir=DATA_DIR / "receipts",
        k=RECALL_K,
    )
    markdown = render_taxonomy_markdown(summary)
    return {
        "grades": {r.case.case_id: canon(r.grade) for r in records},
        "legal_recall_at_k": {
            r.case.case_id: compute_legal_recall_at_k(r.case, r.evidence, k=RECALL_K)
            for r in records
        },
        "taxonomy": canon(summary),
        "taxonomy_markdown_sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
    }


# --- adjudication path (dev only) --------------------------------------------------------------


def synthetic_adjudications(rows: Sequence[Any]) -> list[Any]:
    """Flip the first row of every (stratum, auto verdict) group; agree on all other rows."""
    from eval.report import HumanAdjudication

    flipped: set[tuple[str, bool]] = set()
    adjudications: list[HumanAdjudication] = []
    for row in sorted(rows, key=lambda item: item.item_id):
        group = (row.sample_stratum, row.auto_task_success)
        flip = group not in flipped
        flipped.add(group)
        adjudications.append(
            HumanAdjudication(item_id=row.item_id, human_task_success=row.auto_task_success != flip)
        )
    return adjudications


def adjudication_section(
    cases: Sequence[Any], by_variant: Mapping[str, Sequence[Any]], metrics: Any
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Return ``(json_section, adjudicated BenchmarkMetrics, adjudication_summary)``."""
    from eval.metrics import BenchmarkMetrics
    from eval.report import apply_human_adjudications, export_blind_adjudication_sheet

    rows, key_map = export_blind_adjudication_sheet(cases, by_variant)
    adjudications = synthetic_adjudications(rows)
    applied = apply_human_adjudications(
        {"metrics": canon(metrics)},
        adjudications,
        key_map={item_id: key.model_dump(mode="json") for item_id, key in key_map.items()},
        records_by_variant=by_variant,
        **BOOTSTRAP,
    )
    adjudicated = BenchmarkMetrics.model_validate(applied["adjudicated_metrics"])
    section = {
        "row_count": len(rows),
        "rows": [
            {
                "item_id": row.item_id,
                "case_id": row.case_id,
                "stratum": row.sample_stratum,
                "auto_task_success": row.auto_task_success,
                "needs_human_review": row.needs_human_review,
                "digest": digest_record(row.model_dump(mode="json")),
            }
            for row in rows
        ],
        "key_map": canon(key_map),
        "human_task_success": {a.item_id: a.human_task_success for a in adjudications},
        "adjudicated_metrics": canon(adjudicated),
        "adjudicated_primary_verdict": canon(applied.get("adjudicated_primary_verdict")),
        "adjudication_summary": canon(applied["adjudication_summary"]),
    }
    return section, adjudicated, applied["adjudication_summary"]


# --- output assembly ---------------------------------------------------------------------------


def _markdown_bytes(text: str) -> bytes:
    return text.encode("utf-8")


def build_outputs(name: str, golden_dir: Path) -> Outputs:
    """Recompute every ``g4_*`` byte string for one dataset from its recorded G1 golden."""
    ensure_repo_importable()
    from eval.metrics import compute_benchmark_metrics
    from eval.report import render_markdown_report

    g1 = json.loads((golden_dir / f"{name}.json").read_bytes())["records"]
    cases = load_cases(name)
    by_variant = build_execution_records(cases, g1)
    metrics = compute_benchmark_metrics(
        by_variant, dataset_name=f"{name}.jsonl", split=name, mode="offline", **BOOTSTRAP
    )
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset": name,
        "bootstrap": {**BOOTSTRAP, "recall_k": RECALL_K},
        "variants": {variant: variant_section(by_variant[variant]) for variant in VARIANTS},
        "metrics": canon(metrics),
    }
    outputs: Outputs = {f"g4_{name}.md": _markdown_bytes(render_markdown_report(metrics))}
    if name == ADJUDICATED_DATASET:
        section, adjudicated, summary = adjudication_section(cases, by_variant, metrics)
        payload["adjudication"] = section
        outputs[f"g4_{name}_adjudicated.md"] = _markdown_bytes(
            render_markdown_report(
                metrics, adjudicated_metrics=adjudicated, adjudication_summary=summary
            )
        )
    outputs[f"g4_{name}.json"] = dump_bytes(payload)
    return outputs


# --- write / verify ----------------------------------------------------------------------------


def write_outputs(outputs: Outputs, golden_dir: Path) -> list[str]:
    for filename, data in outputs.items():
        violations = find_format_violations(data)
        if violations:
            raise ValueError(f"{filename}: refusing to write golden ({', '.join(violations)})")
    golden_dir.mkdir(parents=True, exist_ok=True)
    for filename, data in outputs.items():
        (golden_dir / filename).write_bytes(data)
    return sorted(outputs)


def _first_line_diff(stored: bytes, fresh: bytes) -> int:
    old, new = stored.split(b"\n"), fresh.split(b"\n")
    for number, (lhs, rhs) in enumerate(zip(old, new, strict=False), start=1):
        if lhs != rhs:
            return number
    return min(len(old), len(new)) + 1


def _diff_problem(filename: str, stored: bytes, fresh: bytes) -> str | None:
    if stored == fresh:
        return None
    if filename.endswith(".json"):
        try:
            where = first_diff(json.loads(stored), json.loads(fresh))
        except ValueError:
            return f"{filename}: golden file is not valid JSON"
        return f"{filename}: differs at {where or 'serialization only'}"
    return f"{filename}: differs at line {_first_line_diff(stored, fresh)}"


def verify_outputs(outputs: Outputs, golden_dir: Path) -> list[str]:
    """Compare fresh outputs with stored goldens; return human-safe problem lines."""
    problems: list[str] = []
    for filename in sorted(outputs):
        path = golden_dir / filename
        if not path.is_file():
            problems.append(f"{filename}: golden file missing")
            continue
        stored = path.read_bytes()
        problems.extend(
            f"{filename}: format violation {kind}" for kind in find_format_violations(stored)
        )
        found = _diff_problem(filename, stored, outputs[filename])
        if found is not None:
            problems.append(found)
    return problems


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="G4 grading/taxonomy/metrics/report golden harness."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Record goldens from current code.")
    mode.add_argument("--verify", action="store_true", help="Compare current output (default).")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--golden-dir", type=Path, default=GOLDEN_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, build: Builder = build_outputs) -> int:
    args = _parse_args(argv)
    fresh = {name: build(name, args.golden_dir) for name in args.datasets}
    if args.write:
        try:
            for outputs in fresh.values():
                print("\n".join(f"wrote {n}" for n in write_outputs(outputs, args.golden_dir)))
        except ValueError as exc:
            print(f"WRITE FAILED: {exc}", file=sys.stderr)
            return 1
        return 0
    failed = False
    for name, outputs in fresh.items():
        problems = verify_outputs(outputs, args.golden_dir)
        failed = failed or bool(problems)
        print("\n".join(problems) if problems else f"golden OK: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
