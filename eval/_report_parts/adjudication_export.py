"""Blind adjudication sheet scrubbing, export, and artifact writers for ``eval.report``."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from eval._report_parts.models import (
    BlindAdjudicationKey,
    BlindAdjudicationRow,
    write_utf8_lf,
)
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
