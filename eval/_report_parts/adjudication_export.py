"""Blind adjudication sheet scrubbing, export, and artifact writers for ``eval.report``."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from eval._report_parts.models import (
    BlindAdjudicationKey,
    BlindAdjudicationRow,
    write_utf8_lf,
)
from eval.datasets.schema import EvalCase
from eval.metrics import CaseExecutionRecord
from evidence_route.contracts.models import EvidenceItem

_RESIDUAL_EVIDENCE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])EV_(?:CALC|RAG|BI|REC)_[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*(?![A-Za-z0-9])"
)
_BLIND_TRACE_OR_EVAL_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:trace|eval)_[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_BLIND_VARIANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:M_v2|S_v2|K_v2|M_v1)(?![A-Za-z0-9])", re.IGNORECASE
)


def scrub_blind_text(
    text: str,
    *,
    ev_aliases: Mapping[str, str],
    exact_ids: Sequence[str],
) -> str:
    """Scrub raw evidence IDs, trace/run IDs, and variant names from blind adjudication text."""
    if not text:
        return text
    scrubbed = text
    if ev_aliases:
        ordered_eids = sorted((eid for eid in ev_aliases if eid), key=len, reverse=True)
        if ordered_eids:
            ev_pattern = re.compile("|".join(re.escape(eid) for eid in ordered_eids))
            scrubbed = ev_pattern.sub(lambda m: ev_aliases[m.group(0)], scrubbed)
    scrubbed = _RESIDUAL_EVIDENCE_ID_RE.sub(
        lambda m: "EV_CALC_REDACTED" if m.group(0).startswith("EV_CALC_") else "EV_REDACTED",
        scrubbed,
    )
    cleaned_exact_ids = sorted(
        {val.strip() for val in exact_ids if isinstance(val, str) and val.strip()},
        key=len,
        reverse=True,
    )
    if cleaned_exact_ids:
        id_pattern = re.compile("|".join(re.escape(val) for val in cleaned_exact_ids))
        scrubbed = id_pattern.sub("[REDACTED_ID]", scrubbed)
    scrubbed = _BLIND_TRACE_OR_EVAL_ID_RE.sub("[REDACTED_ID]", scrubbed)
    scrubbed = _BLIND_VARIANT_RE.sub("[REDACTED_VARIANT]", scrubbed)
    return scrubbed


def select_blind_evidence_and_ids(
    rec: CaseExecutionRecord,
) -> tuple[list[EvidenceItem], dict[str, str], list[str]]:
    ev_by_id = {ev.evidence_id: ev for ev in rec.evidence}
    selected_evs: list[EvidenceItem] = []
    if rec.response is not None and rec.response.claims:
        seen_eids: set[str] = set()
        for claim in rec.response.claims:
            for eid in claim.evidence_ids:
                if eid not in seen_eids and eid in ev_by_id:
                    seen_eids.add(eid)
                    selected_evs.append(ev_by_id[eid])
    elif rec.evidence:
        selected_evs = list(rec.evidence)

    ev_aliases: dict[str, str] = {}
    for ev in [*selected_evs, *rec.evidence]:
        if ev.evidence_id not in ev_aliases:
            ev_aliases[ev.evidence_id] = f"EV_{len(ev_aliases) + 1}"

    exact_ids: list[str] = []
    if rec.response is not None and rec.response.trace_id:
        exact_ids.append(rec.response.trace_id)
    exact_ids.extend(ev.run_id for ev in rec.evidence if ev.run_id)
    exact_ids.extend(step.trace_id for step in rec.trace if step.trace_id)
    return selected_evs, ev_aliases, exact_ids


def format_cited_evidence_summaries(
    selected_evs: Sequence[EvidenceItem],
    ev_aliases: Mapping[str, str],
    exact_ids: Sequence[str],
) -> list[str]:
    summaries: list[str] = []
    for ev in selected_evs:
        alias = ev_aliases[ev.evidence_id]
        clean_source_ref = scrub_blind_text(
            ev.source_ref,
            ev_aliases=ev_aliases,
            exact_ids=exact_ids,
        )
        if ev.value is not None:
            clean_val_or_quote = scrub_blind_text(
                str(ev.value),
                ev_aliases=ev_aliases,
                exact_ids=exact_ids,
            )
        else:
            clean_val_or_quote = scrub_blind_text(
                ev.quote or "",
                ev_aliases=ev_aliases,
                exact_ids=exact_ids,
            )[:160]
        summaries.append(f"{alias} [{ev.agent}:{clean_source_ref}] = {clean_val_or_quote}")
    return summaries


def _select_adjudication_records(
    cases_by_id: Mapping[str, EvalCase],
    records_by_variant: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    min_unflagged_sample: int,
    seed: int,
) -> list[tuple[str, CaseExecutionRecord, Literal["flagged", "unflagged_sample"]]]:
    flagged: list[tuple[str, CaseExecutionRecord]] = []
    unflagged: list[tuple[str, CaseExecutionRecord]] = []
    for variant in sorted(records_by_variant.keys()):
        for rec in records_by_variant[variant]:
            if cases_by_id and rec.case.case_id not in cases_by_id:
                raise ValueError(
                    f"Record case_id {rec.case.case_id!r} for variant {variant!r} not in cases."
                )
            if rec.grade.needs_human_review:
                flagged.append((variant, rec))
            else:
                unflagged.append((variant, rec))

    flagged.sort(key=lambda pair: (pair[1].case.case_id, pair[1].run_index, pair[0]))
    unflagged.sort(key=lambda pair: (pair[1].case.case_id, pair[1].run_index, pair[0]))

    rng = random.Random(seed)
    sample_count = min(min_unflagged_sample, len(unflagged))
    sampled_unflagged = rng.sample(unflagged, sample_count) if sample_count > 0 else []

    selected: list[tuple[str, CaseExecutionRecord, Literal["flagged", "unflagged_sample"]]] = [
        (variant, rec, "flagged") for variant, rec in flagged
    ]
    selected.extend((variant, rec, "unflagged_sample") for variant, rec in sampled_unflagged)
    rng.shuffle(selected)
    return selected


def _build_blind_row_and_key(
    item_id: str,
    variant: str,
    rec: CaseExecutionRecord,
    stratum: Literal["flagged", "unflagged_sample"],
    case: EvalCase,
) -> tuple[BlindAdjudicationRow, BlindAdjudicationKey]:
    fact_summary = [
        f"{fc.fact_id}: {'matched' if fc.matched else 'missed'}" for fc in rec.grade.fact_checks
    ]
    selected_evs, ev_aliases, exact_ids = select_blind_evidence_and_ids(rec)

    reason_code = ""
    clarification_question: str | None = None
    response_claims: list[str] = []
    if rec.response is not None:
        reason_code = scrub_blind_text(
            rec.response.reason_code,
            ev_aliases=ev_aliases,
            exact_ids=exact_ids,
        )
        if rec.response.clarification_question is not None:
            clarification_question = scrub_blind_text(
                rec.response.clarification_question,
                ev_aliases=ev_aliases,
                exact_ids=exact_ids,
            )
        response_claims = [
            scrub_blind_text(claim.text, ev_aliases=ev_aliases, exact_ids=exact_ids)
            for claim in rec.response.claims
        ]

    cited_evidence_summaries = format_cited_evidence_summaries(selected_evs, ev_aliases, exact_ids)
    row = BlindAdjudicationRow(
        item_id=item_id,
        case_id=case.case_id,
        scenario_id=case.scenario_id,
        scenario_family=case.scenario_family,
        run_index=rec.run_index,
        query=case.query,
        expected_behavior=case.expected_behavior,
        clarification_rubric=list(case.clarification_rubric),
        actual_status=rec.grade.actual_status,
        needs_human_review=rec.grade.needs_human_review,
        sample_stratum=stratum,
        auto_task_success=rec.grade.task_success,
        auto_clarification_rubric_matched=rec.grade.clarification_rubric_matched,
        fact_summary=fact_summary,
        reason_code=reason_code,
        clarification_question=clarification_question,
        response_claims=response_claims,
        cited_evidence_summaries=cited_evidence_summaries,
    )
    key = BlindAdjudicationKey(
        item_id=item_id,
        variant=variant,
        case_id=case.case_id,
        run_index=rec.run_index,
        scenario_id=case.scenario_id,
        scenario_family=case.scenario_family,
        auto_task_success=rec.grade.task_success,
        needs_human_review=rec.grade.needs_human_review,
    )
    return row, key


def export_blind_adjudication_sheet(
    cases: Sequence[EvalCase],
    records_by_variant: Mapping[str, Sequence[CaseExecutionRecord]],
    *,
    min_unflagged_sample: int = 20,
    seed: int = 20261205,
) -> tuple[list[BlindAdjudicationRow], dict[str, BlindAdjudicationKey]]:
    """Export variant-blind randomized adjudication rows plus a separate decoding key map.

    Includes ALL records flagged with ``needs_human_review=True`` across all variants and
    runs, plus a deterministic random sample of ``min(min_unflagged_sample, n_unflagged)``
    unflagged records. Variant identifiers are never exposed in ``BlindAdjudicationRow``.
    """
    if (
        isinstance(min_unflagged_sample, bool)
        or not isinstance(min_unflagged_sample, int)
        or min_unflagged_sample < 0
    ):
        raise ValueError(
            f"min_unflagged_sample must be a non-negative integer, got {min_unflagged_sample!r}."
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    cases_by_id = {c.case_id: c for c in cases}
    selected = _select_adjudication_records(
        cases_by_id,
        records_by_variant,
        min_unflagged_sample=min_unflagged_sample,
        seed=seed,
    )

    rows: list[BlindAdjudicationRow] = []
    key_map: dict[str, BlindAdjudicationKey] = {}
    for idx, (variant, rec, stratum) in enumerate(selected, start=1):
        item_id = f"adj_{idx:04d}"
        case = cases_by_id.get(rec.case.case_id, rec.case)
        row, key = _build_blind_row_and_key(item_id, variant, rec, stratum, case)
        rows.append(row)
        key_map[item_id] = key

    return rows, key_map


def write_blind_adjudication_artifacts(
    sheet_path: Path,
    key_path: Path,
    rows: Sequence[BlindAdjudicationRow],
    key_map: Mapping[str, BlindAdjudicationKey],
) -> None:
    """Write blind adjudication rows (JSONL or JSON) and sealed key map as UTF-8 LF."""
    if sheet_path.resolve() == key_path.resolve():
        raise ValueError("Blind adjudication sheet and key map must be written to distinct paths.")
    if sheet_path.suffix.lower() == ".jsonl":
        sheet_content = "\n".join(row.model_dump_json() for row in rows) + "\n" if rows else ""
    else:
        sheet_content = (
            json.dumps(
                [row.model_dump(mode="json") for row in rows],
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
    key_content = (
        json.dumps(
            {item_id: entry.model_dump(mode="json") for item_id, entry in key_map.items()},
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    write_utf8_lf(sheet_path, sheet_content)
    write_utf8_lf(key_path, key_content)
