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
    KNOWN_RULE_IDS,
    FactCheck,
    _fold_keep_d_bar,
    _normalize_text,
)
from eval._grade_parts.receipt import _resolve_receipt_scoped_text
from eval._grade_parts.values import _match_fact_value
from eval.datasets.schema import EvalCase, RequiredFact
from evidence_route.contracts import Claim, EvidenceItem, FinalResponse, TraceStep

_TAINTED_STATUS_PREFIXES: tuple[str, ...] = (
    "review",
    "error",
    "blocked",
)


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


def _is_tainted_status(status: str) -> bool:
    low = status.strip().lower()
    return any(
        low == prefix or low.startswith(f"{prefix}:") or low.startswith(f"{prefix}_")
        for prefix in _TAINTED_STATUS_PREFIXES
    )


def _dedupe_evidence_store(evidence_store: Sequence[EvidenceItem]) -> dict[str, EvidenceItem]:
    evidence_by_id: dict[str, EvidenceItem] = {}
    conflicting_ids: set[str] = set()
    for item in evidence_store:
        existing = evidence_by_id.get(item.evidence_id)
        if existing is not None and existing != item:
            conflicting_ids.add(item.evidence_id)
        else:
            evidence_by_id[item.evidence_id] = item
    for bad_id in conflicting_ids:
        evidence_by_id.pop(bad_id, None)
    return evidence_by_id


def _collect_tainted_ids(
    trace: Sequence[TraceStep],
    evidence_by_id: Mapping[str, EvidenceItem],
) -> set[str]:
    tainted_ids: set[str] = set()
    ok_agent_tools: set[tuple[str, str]] = set()
    tainted_empty_agent_tools: set[tuple[str, str]] = set()
    for step in trace:
        low_status = step.status.strip().lower()
        if low_status == "ok" and step.agent is not None and step.tool is not None:
            ok_agent_tools.add((step.agent, step.tool))
        if _is_tainted_status(step.status):
            if step.evidence_ids:
                tainted_ids.update(step.evidence_ids)
            elif step.agent is not None and step.tool is not None:
                tainted_empty_agent_tools.add((step.agent, step.tool))

    for agent_tool in tainted_empty_agent_tools - ok_agent_tools:
        for eid, item in evidence_by_id.items():
            if (item.agent, item.tool) == agent_tool:
                tainted_ids.add(eid)
    return tainted_ids


def _find_canonical_run_id(
    trace: Sequence[TraceStep],
    response: FinalResponse,
    evidence_by_id: Mapping[str, EvidenceItem],
) -> str | None:
    """Establish canonical run_id from untainted trace evidence first, else first cited item."""
    for step in trace:
        if _is_tainted_status(step.status):
            continue
        for eid in step.evidence_ids:
            ev = evidence_by_id.get(eid)
            if ev is not None and ev.run_id.strip():
                return ev.run_id
    for claim in response.claims:
        for eid in claim.evidence_ids:
            ev = evidence_by_id.get(eid)
            if ev is not None and ev.run_id.strip():
                return ev.run_id
    return None


def _validate_derived_claim(
    case: EvalCase,
    claim: Claim,
    claim_items: Sequence[EvidenceItem],
    *,
    all_three_has_expected_rule: bool,
) -> bool:
    has_calc = any(
        ev.evidence_id.startswith("EV_CALC_") and ev.agent == "rules" and ev.value is not None
        for ev in claim_items
    )
    if not has_calc:
        return False
    if case.expected_rule_id is None:
        return True
    if case.scenario_family == "all_three":
        allowed_rules = KNOWN_RULE_IDS | {case.expected_rule_id}
        return claim.rule_id in allowed_rules and all_three_has_expected_rule
    return claim.rule_id == case.expected_rule_id


def _collect_grounded_claim_items(
    case: EvalCase,
    claim: Claim,
    evidence_by_id: Mapping[str, EvidenceItem],
    tainted_ids: set[str],
    canonical_run_id: str | None,
    *,
    all_three_has_expected_rule: bool,
) -> list[EvidenceItem] | None:
    if not claim.evidence_ids:
        return None
    claim_items: list[EvidenceItem] = []
    for eid in claim.evidence_ids:
        ev = evidence_by_id.get(eid)
        if ev is None or eid in tainted_ids or not ev.run_id.strip():
            return None
        if canonical_run_id is not None and ev.run_id != canonical_run_id:
            return None
        claim_items.append(ev)
    if len({ev.run_id for ev in claim_items}) != 1:
        return None
    if claim.kind == "derived" and not _validate_derived_claim(
        case, claim, claim_items, all_three_has_expected_rule=all_three_has_expected_rule
    ):
        return None
    return claim_items


def _evaluate_grounding(
    case: EvalCase,
    response: FinalResponse,
    trace: Sequence[TraceStep],
    evidence_store: Sequence[EvidenceItem],
) -> tuple[int, int, dict[str, EvidenceItem]]:
    """Verify evidence store integrity, run_id consistency, and per-claim grounding."""
    evidence_by_id = _dedupe_evidence_store(evidence_store)
    tainted_ids = _collect_tainted_ids(trace, evidence_by_id)

    claims_total = len(response.claims)
    if claims_total == 0:
        return 0, 0, {}

    canonical_run_id = _find_canonical_run_id(trace, response, evidence_by_id)
    derived_claims = [c for c in response.claims if c.kind == "derived"]
    all_three_has_expected_rule = case.expected_rule_id is None or any(
        c.rule_id == case.expected_rule_id for c in derived_claims
    )

    claims_grounded = 0
    valid_cited: dict[str, EvidenceItem] = {}
    for claim in response.claims:
        claim_items = _collect_grounded_claim_items(
            case,
            claim,
            evidence_by_id,
            tainted_ids,
            canonical_run_id,
            all_three_has_expected_rule=all_three_has_expected_rule,
        )
        if claim_items is not None:
            claims_grounded += 1
            for ev in claim_items:
                valid_cited[ev.evidence_id] = ev

    return claims_total, claims_grounded, valid_cited
