"""CLI entrypoint for deterministic EvidenceRoute run grading."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from eval.datasets.schema import load_eval_cases
from eval.grade.case import grade_dataset
from evidence_route.contracts import EvidenceItem, FinalResponse, TraceStep
from evidence_route.shared.stdio import configure_utf8_stdio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.grade",
        description="Grade EvidenceRoute evaluation run results deterministically.",
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Path to eval dataset JSONL.")
    parser.add_argument("--results", type=Path, required=True, help="Path to run results JSON.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args(argv)
    cases = load_eval_cases(args.dataset)
    raw_items = json.loads(args.results.read_text(encoding="utf-8"))
    results: dict[str, tuple[FinalResponse, Sequence[TraceStep], Sequence[EvidenceItem]]] = {
        cid: (
            FinalResponse.model_validate(item["response"]),
            [TraceStep.model_validate(s) for s in item.get("trace", [])],
            [EvidenceItem.model_validate(e) for e in item.get("evidence_store", [])],
        )
        for cid, item in raw_items.items()
    }
    payload = [g.model_dump(mode="json") for g in grade_dataset(cases, results)]
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0
