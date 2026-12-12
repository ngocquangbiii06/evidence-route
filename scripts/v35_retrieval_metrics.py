"""Deterministic retrieval metrics and clean-room benchmark schema for EvidenceRoute v3.5."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictInt, model_validator

from evidence_route.contracts import ContractModel, EvidenceItem, LegalPassage, NonEmptyStr
from evidence_route.legal.validation import make_legal_evidence_id, validate_lookup_args
from evidence_route.shared.text_norm import fold_ascii

RetrievalCohort = Literal["paraphrase", "direct_citation", "out_of_scope"]
COHORT_ORDER: tuple[RetrievalCohort, ...] = ("paraphrase", "direct_citation", "out_of_scope")
RetrievedHit = LegalPassage | EvidenceItem | tuple[str, str]
CanonicalRef = tuple[str, str, str]


def canonicalize_statutory_ref(raw_ref: str) -> CanonicalRef:
    """Parse ``(DOC_ID, dieu, khoan)`` via pure character scanning (zero regex)."""
    toks = "".join(c if c.isalnum() else " " for c in fold_ascii(raw_ref)).split()
    doc = toks[0].upper() if toks and toks[0] not in ("dieu", "khoan") else ""
    pairs = list(zip(toks, toks[1:], strict=False))
    dieu = next((b for a, b in pairs if a == "dieu" and b[0].isdigit()), "")
    khoan = next((b for a, b in pairs if a == "khoan" and b.isdigit()), "")
    return (doc, dieu, khoan)


class LegalRetrievalCase(ContractModel):
    query_id: NonEmptyStr
    cohort: RetrievalCohort
    query: NonEmptyStr
    expected_articles: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _validate_case(self) -> LegalRetrievalCase:
        validate_lookup_args(self.query, 5)
        if (self.cohort == "out_of_scope") != (not self.expected_articles):
            raise ValueError("expected_articles must be empty iff cohort == 'out_of_scope'.")
        if any(not all(canonicalize_statutory_ref(r)[:2]) for r in self.expected_articles):
            raise ValueError(f"Invalid statutory ref in {self.query_id!r}.")
        return self


class RetrievalCaseScore(ContractModel):
    query_id: NonEmptyStr
    cohort: RetrievalCohort
    k: StrictInt = Field(ge=1)
    retrieved_count: StrictInt = Field(ge=0)
    matched_count: StrictInt = Field(default=0, ge=0)
    expected_count: StrictInt = Field(default=0, ge=0)
    recall_at_k: float | None = None
    all_clauses_hit_at_k: float | None = None
    mrr_at_k: float | None = None
    false_hit: bool | None = None
    backend_error: bool = False


class RetrievalCohortSummary(ContractModel):
    cohort: RetrievalCohort
    k: StrictInt = Field(ge=1)
    case_count: StrictInt = Field(ge=0)
    backend_error_count: StrictInt = Field(ge=0)
    recall_at_k: float | None = None
    all_clauses_hit_at_k: float | None = None
    mrr_at_k: float | None = None
    false_hit_count: StrictInt = Field(default=0, ge=0)
    clean_negative_count: StrictInt = Field(default=0, ge=0)
    false_hit_rate: float | None = None


def load_legal_retrieval_cases(path: Path) -> list[LegalRetrievalCase]:
    """Load JSONL retrieval cases, rejecting UTF-8 BOM and duplicate ``query_id`` values."""
    if (raw := path.read_bytes())[:3] == b"\xef\xbb\xbf":
        raise ValueError(f"UTF-8 BOM is disallowed in {path}.")
    cls = LegalRetrievalCase
    cases = [cls.model_validate_json(s) for s in raw.decode("utf-8").splitlines() if s.strip()]
    if not cases:
        raise ValueError("Retrieval benchmark must contain at least one case.")
    if len({c.query_id for c in cases}) != len(cases):
        raise ValueError(f"Duplicate query_id in {path}.")
    return cases


def _dedupe_top_k(retrieved: Sequence[RetrievedHit], k: int) -> list[CanonicalRef]:
    seen, refs = set[str](), list[CanonicalRef]()
    for x in retrieved:
        if isinstance(x, LegalPassage):
            eid, ref = make_legal_evidence_id(x.ref, x.quote), x.ref
        elif isinstance(x, EvidenceItem):
            eid, ref = (x.evidence_id if x.evidence_id[:7] == "EV_RAG_" else ""), x.source_ref
        else:
            eid, ref = str(x[0]), str(x[1])
        if eid and eid not in seen:
            seen.add(eid)
            refs.append(canonicalize_statutory_ref(ref))
            if len(refs) == k:
                break
    return refs


def score_retrieval_case(
    case: LegalRetrievalCase, retrieved: Sequence[RetrievedHit], *, k: int = 5, status: str = "ok"
) -> RetrievalCaseScore:
    """Score one retrieval case on the first ``k`` distinct ``evidence_id`` hits."""
    if isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an integer >= 1 (got {k!r}).")
    err, hits = status == "error", [] if status == "error" else _dedupe_top_k(retrieved, k)
    if case.cohort == "out_of_scope":
        return RetrievalCaseScore(
            query_id=case.query_id, cohort=case.cohort, k=k, retrieved_count=len(hits),
            false_hit=None if err else bool(hits), backend_error=err,
        )  # fmt: skip
    exp = tuple(canonicalize_statutory_ref(ref) for ref in case.expected_articles)
    matched = sum(1 for e in exp if any(h[:2] == e[:2] and e[2] in ("", h[2]) for h in hits))
    ok = [any(h[:2] == e[:2] and e[2] in ("", h[2]) for e in exp) for h in hits]
    rank = next((i for i, hit in enumerate(ok, 1) if hit), 0)
    return RetrievalCaseScore(query_id=case.query_id, cohort=case.cohort, k=k,
        retrieved_count=len(hits), matched_count=matched, expected_count=len(exp),
        recall_at_k=matched / len(exp), all_clauses_hit_at_k=float(matched == len(exp)),
        mrr_at_k=(1.0 / rank) if rank else 0.0, backend_error=err)  # fmt: skip


def aggregate_retrieval_metrics(
    scores: Sequence[RetrievalCaseScore],
) -> dict[RetrievalCohort, RetrievalCohortSummary]:
    """Aggregate per-case retrieval scores into cohort summaries with separated error counts."""
    if not scores:
        return {}
    if len(ks := {s.k for s in scores}) != 1:
        raise ValueError(f"Mixed k values: {sorted(ks)}.")
    k, out = next(iter(ks)), dict[RetrievalCohort, RetrievalCohortSummary]()
    for cohort in COHORT_ORDER:
        if not (items := [s for s in scores if s.cohort == cohort]):
            continue
        errs, n = sum(s.backend_error for s in items), len(items)
        if cohort == "out_of_scope":
            clean = [s for s in items if not s.backend_error]
            fh, c = sum(bool(s.false_hit) for s in clean), len(clean)
            out[cohort] = RetrievalCohortSummary(cohort=cohort, k=k, case_count=n,
                backend_error_count=errs, false_hit_count=fh, clean_negative_count=c - fh,
                false_hit_rate=fh / c if c else None)  # fmt: skip
        else:
            out[cohort] = RetrievalCohortSummary(cohort=cohort, k=k, case_count=n,
                backend_error_count=errs, recall_at_k=sum(s.recall_at_k or 0.0 for s in items) / n,
                all_clauses_hit_at_k=sum(s.all_clauses_hit_at_k or 0.0 for s in items) / n,
                mrr_at_k=sum(s.mrr_at_k or 0.0 for s in items) / n)  # fmt: skip
    return out
