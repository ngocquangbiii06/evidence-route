"""Dataset and execution-result record loader with sealed-split guards for ``eval.taxonomy``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from eval._taxonomy_parts.models import (
    TaxonomyCaseRecord,
    assert_allowed_taxonomy_case,
    assert_allowed_taxonomy_path,
)
from eval.datasets.schema import EvalCase, load_eval_cases
from eval.grade import CaseGrade
from evidence_route.contracts import EvidenceItem, FinalResponse, TraceStep


def _parse_jsonl_entries(results_path: Path, text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        parsed = json.loads(line)
        if not isinstance(parsed, dict):
            raise ValueError(f"{results_path}:{line_no}: expected JSON object per line.")
        entries.append(parsed)
    return entries


def _select_variant_records(
    results_path: Path,
    by_var: Mapping[str, Any],
    variant: str | None,
) -> list[dict[str, Any]]:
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
        selected = by_var[next(iter(by_var))]
    if not isinstance(selected, list):
        raise ValueError(f"{results_path}: records_by_variant entry must be a list.")
    return [e for e in selected if isinstance(e, dict)]


def _parse_json_result_object(
    results_path: Path,
    parsed: Any,
    *,
    variant: str | None,
) -> list[dict[str, Any]]:
    if isinstance(parsed, list):
        return [e for e in parsed if isinstance(e, dict)]
    if not isinstance(parsed, dict):
        raise ValueError(f"{results_path}: unsupported top-level JSON structure.")
    if isinstance(parsed.get("records_by_variant"), dict):
        return _select_variant_records(results_path, parsed["records_by_variant"], variant)
    if isinstance(parsed.get("records"), list):
        return [e for e in parsed["records"] if isinstance(e, dict)]
    if isinstance(parsed.get("results"), list):
        return [e for e in parsed["results"] if isinstance(e, dict)]
    if isinstance(parsed.get("results"), dict):
        return [
            {"case_id": cid, **val}
            for cid, val in parsed["results"].items()
            if isinstance(val, dict)
        ]
    return [{"case_id": cid, **val} for cid, val in parsed.items() if isinstance(val, dict)]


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
        entries = _parse_jsonl_entries(results_path, text)
    else:
        entries = _parse_json_result_object(results_path, json.loads(text), variant=variant)

    if variant is not None:
        if any(e.get("variant") is not None for e in entries):
            entries = [e for e in entries if e.get("variant") == variant]
        else:
            entries = [
                e for e in entries if e.get("variant") is None or e.get("variant") == variant
            ]
    return entries


def _build_case_record(
    case: EvalCase,
    entry: Mapping[str, Any],
) -> TaxonomyCaseRecord:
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

    return TaxonomyCaseRecord(
        case=case,
        response=response,
        trace=trace,
        evidence=evidence,
        grade=grade,
        tool_warnings=tool_warnings,
    )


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
        records.append(_build_case_record(case, entry))

    return records
