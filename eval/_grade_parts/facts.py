"""Required-fact verification and per-claim grounding evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from eval._grade_parts.bi import _resolve_bi_scoped_text
from eval._grade_parts.legal_clauses import (
    _format_legal_ev_text,
    _matching_legal_subclauses_text,
)
from eval._grade_parts.legal_refs import (
    _POINT_MENTION_RE,
    _match_article_ref,
    _parse_article_points,
    _split_article_ref_segments,
    _strip_diem_from_ref,
)
from eval._grade_parts.models import (
    FactCheck,
    _fold_keep_d_bar,
    _normalize_text,
)
from eval._grade_parts.receipt import _resolve_receipt_scoped_text
from eval._grade_parts.values import _match_fact_value
from eval.datasets.schema import RequiredFact
from evidence_route.contracts import Claim, EvidenceItem, FinalResponse


def _match_legal_segment_claim(
    fact: RequiredFact,
    seg_ref: str,
    clause_only_ref: str,
    *,
    has_point_req: bool,
    claim_text: str,
    claim_legal_evs: Sequence[EvidenceItem],
) -> bool:
    ref_target = clause_only_ref or seg_ref
    seg_evs: list[EvidenceItem] = []
    for ev in claim_legal_evs:
        if not _match_article_ref(ref_target, [ev.source_ref]):
            continue
        if has_point_req and _POINT_MENTION_RE.search(
            _fold_keep_d_bar(_normalize_text(ev.source_ref))
        ):
            if not _match_article_ref(seg_ref, [ev.source_ref]):
                continue
        seg_evs.append(ev)
    if not seg_evs:
        return False

    seg_ev_refs = [ev.source_ref for ev in seg_evs]
    if not _match_article_ref(seg_ref, [claim_text, *seg_ev_refs]):
        return False
    if not _match_fact_value(fact, claim_text, seg_evs):
        return False
    if not isinstance(fact.expected_value, bool):
        ev_text = _format_legal_ev_text(seg_evs)
        if ev_text and not _match_fact_value(fact, ev_text, seg_evs):
            return False
    matching_subs_text = _matching_legal_subclauses_text(claim_text, seg_ref, clause_only_ref)
    return matching_subs_text is None or _match_fact_value(fact, matching_subs_text, seg_evs)


def _match_legal_required_fact(
    fact: RequiredFact,
    scoped_claims: Sequence[Claim],
    cited_evidence: Mapping[str, EvidenceItem],
) -> FactCheck:
    assert fact.article_ref is not None
    segments = _split_article_ref_segments(fact.article_ref)
    if not segments:
        return FactCheck(
            fact_id=fact.fact_id,
            matched=False,
            detail=f"Empty article_ref {fact.article_ref!r}.",
        )

    grounded_legal_claims: list[tuple[str, list[EvidenceItem]]] = []
    for claim in scoped_claims:
        if not all(eid in cited_evidence for eid in claim.evidence_ids):
            continue
        claim_legal_evs = [
            cited_evidence[eid]
            for eid in claim.evidence_ids
            if cited_evidence[eid].agent == "legal"
            and cited_evidence[eid].evidence_id.startswith("EV_RAG_")
        ]
        if claim_legal_evs:
            grounded_legal_claims.append((claim.text, claim_legal_evs))

    for seg_ref in segments:
        clause_only_ref = _strip_diem_from_ref(seg_ref)
        has_point_req = bool(_parse_article_points(seg_ref))
        seg_matched = any(
            _match_legal_segment_claim(
                fact,
                seg_ref,
                clause_only_ref,
                has_point_req=has_point_req,
                claim_text=claim_text,
                claim_legal_evs=claim_legal_evs,
            )
            for claim_text, claim_legal_evs in grounded_legal_claims
        )
        if not seg_matched:
            return FactCheck(
                fact_id=fact.fact_id,
                matched=False,
                detail=(
                    f"No single grounded legal claim + cited EV_RAG_* matched both "
                    f"value {fact.expected_value!r} (unit={fact.unit!r}) and "
                    f"article_ref {seg_ref!r}."
                ),
            )

    return FactCheck(
        fact_id=fact.fact_id,
        matched=True,
        detail=f"Matched {fact.fact_id}={fact.expected_value!r} via {fact.source_agent}.",
    )


def _scope_non_legal_text(
    fact: RequiredFact,
    scoped_claims: Sequence[Claim],
    source_items: Sequence[EvidenceItem],
) -> tuple[str, FactCheck | None]:
    if fact.source_agent == "bi":
        scoped_text, failure = _resolve_bi_scoped_text(fact, scoped_claims, source_items)
        return scoped_text or "", failure
    if fact.source_agent == "receipt":
        scoped_text, failure = _resolve_receipt_scoped_text(fact, scoped_claims, source_items)
        return scoped_text or "", failure
    return "\n".join(claim.text for claim in scoped_claims), None


def _match_non_legal_fact(
    fact: RequiredFact,
    response: FinalResponse,
    scoped_claims: Sequence[Claim],
    source_items: Sequence[EvidenceItem],
    cited_evidence: Mapping[str, EvidenceItem],
) -> FactCheck:
    combined_scoped, failure = _scope_non_legal_text(fact, scoped_claims, source_items)
    if failure is not None:
        return failure
    if not _match_fact_value(fact, combined_scoped, source_items):
        return FactCheck(
            fact_id=fact.fact_id,
            matched=False,
            detail=(
                f"Expected value {fact.expected_value!r} (unit={fact.unit!r}) not matched "
                f"in claims backed by {fact.source_agent!r}."
            ),
        )
    if fact.article_ref is not None:
        ref_haystack = [ev.source_ref for ev in cited_evidence.values()] + [
            claim.text for claim in response.claims
        ]
        if not _match_article_ref(fact.article_ref, ref_haystack):
            return FactCheck(
                fact_id=fact.fact_id,
                matched=False,
                detail=f"Missing required article_ref {fact.article_ref!r} in citations/claims.",
            )
    return FactCheck(
        fact_id=fact.fact_id,
        matched=True,
        detail=f"Matched {fact.fact_id}={fact.expected_value!r} via {fact.source_agent}.",
    )


def _match_required_fact(
    fact: RequiredFact,
    response: FinalResponse,
    cited_evidence: Mapping[str, EvidenceItem],
) -> FactCheck:
    """Check one RequiredFact against cited evidence and response claims."""
    source_items = [ev for ev in cited_evidence.values() if ev.agent == fact.source_agent]
    if not source_items:
        return FactCheck(
            fact_id=fact.fact_id,
            matched=False,
            detail=f"No cited evidence from source_agent={fact.source_agent!r}.",
        )

    source_eids = {ev.evidence_id for ev in source_items}
    scoped_claims = [
        claim for claim in response.claims if any(eid in source_eids for eid in claim.evidence_ids)
    ]
    if not scoped_claims:
        return FactCheck(
            fact_id=fact.fact_id,
            matched=False,
            detail=f"No claim cites evidence from source_agent={fact.source_agent!r}.",
        )

    if fact.source_agent == "legal" and fact.article_ref is not None:
        return _match_legal_required_fact(fact, scoped_claims, cited_evidence)
    return _match_non_legal_fact(fact, response, scoped_claims, source_items, cited_evidence)
