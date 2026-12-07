"""Legal article reference normalization and Recall@k sub-metric for ``eval.taxonomy``."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from eval._taxonomy_parts.models import assert_allowed_taxonomy_case
from eval.datasets.schema import EvalCase
from evidence_route.contracts import EvidenceItem
from evidence_route.shared.text_norm import fold_ascii, fold_keep_d_bar

_DOC_ALIASES: dict[str, tuple[str, ...]] = {
    "v76": ("v76", "76/vbhn-nhnn", "76/vbhn", "trung-gian-thanh-toan"),
    "l91": ("l91", "91/2025/qh15", "91/2025", "bao-ve-du-lieu-ca-nhan"),
}


@dataclass(frozen=True)
class _ArticleAtom:
    doc: str | None
    dieu: str
    khoan: str | None = None
    diem: str | None = None

    def canonical(self) -> str:
        prefix = f"{self.doc}:" if self.doc else ""
        parts = [f"{prefix}dieu {self.dieu}"]
        if self.khoan is not None:
            parts.append(f"khoan {self.khoan}")
        if self.diem is not None:
            parts.append(f"diem {self.diem}")
        return " ".join(parts)


def _detect_doc_id(text: str) -> str | None:
    folded = fold_ascii(text)
    for doc_id, aliases in _DOC_ALIASES.items():
        for alias in aliases:
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", folded):
                return doc_id
    return None


def _parse_clause_nums(kept: str) -> list[str]:
    clause_match = re.search(
        r"(?<![a-z0-9đ])khoan\s+(\d+(?:\s*(?:[-–,&]|va)\s*\d+)*)",
        kept,
    )
    if clause_match is None:
        clause_match = re.search(r"(?<![a-z0-9đ])k[_-]?(\d+)(?![a-z0-9đ])", kept)
    if clause_match is None:
        return []
    spec = clause_match.group(1)
    range_match = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", spec.strip())
    if range_match is not None:
        start_cl = int(range_match.group(1))
        end_cl = int(range_match.group(2))
        if start_cl <= end_cl and (end_cl - start_cl) <= 50:
            return [str(c) for c in range(start_cl, end_cl + 1)]
        return [range_match.group(1), range_match.group(2)]
    return re.findall(r"\d+", spec)


def _parse_point_letters(kept: str) -> list[str]:
    diem_match = re.search(
        r"(?<![a-z0-9đ])(?:đ|d)iem\s+([a-zđ](?:\s*(?:[,&]|va)\s*[a-zđ])*)(?![a-z0-9đ])",
        kept,
    )
    if diem_match is None:
        diem_match = re.search(r"(?<![a-z0-9đ])(?:đ|d)iem[_-]([a-zđ])(?![a-z0-9đ])", kept)
    if diem_match is None:
        return []
    raw_points = re.split(r"\s*(?:[,&]|va)\s*", diem_match.group(1).strip())
    return [pt for pt in raw_points if len(pt) == 1]


def _parse_single_article_segment(
    segment: str,
    *,
    default_doc: str | None,
) -> list[_ArticleAtom]:
    kept = re.sub(r"\s+", " ", fold_keep_d_bar(segment)).strip()
    if not kept:
        return []

    doc = _detect_doc_id(segment) or default_doc

    art_match = re.search(r"(?<![a-z0-9đ])(?:đ|d)ieu\s*(\d+[a-z]?)(?![a-z0-9đ])", kept)
    if art_match is None:
        art_match = re.search(r"(?<![a-z0-9đ])d[_-]?(\d+[a-z]?)(?=[_-](?:khoan|k)\b|$)", kept)
    if art_match is None:
        return []
    dieu = art_match.group(1)

    clause_nums = _parse_clause_nums(kept)
    point_letters = _parse_point_letters(kept)
    clauses_iter: list[str | None] = list(clause_nums) if clause_nums else [None]
    points_iter: list[str | None] = list(point_letters) if point_letters else [None]
    return [
        _ArticleAtom(doc=doc, dieu=dieu, khoan=cl, diem=pt)
        for cl in clauses_iter
        for pt in points_iter
    ]


def _parse_article_ref_atoms(ref: str) -> list[_ArticleAtom]:
    default_doc = _detect_doc_id(ref)
    segments = [seg.strip() for seg in ref.split(";") if seg.strip()]
    atoms: list[_ArticleAtom] = []
    for seg in segments:
        atoms.extend(_parse_single_article_segment(seg, default_doc=default_doc))
    return atoms


def normalize_article_ref(ref: str) -> str:
    """Normalize a Vietnamese legal article/clause/point reference into a canonical string.

    Preserves Vietnamese ``đ`` as distinct from ``d`` in point identifiers
    (``điểm đ`` != ``điểm d``), normalizes document aliases (``76/VBHN-NHNN`` -> ``v76``,
    ``91/2025/QH15`` -> ``l91``), and canonicalizes forward/reverse ordering.
    """
    atoms = _parse_article_ref_atoms(ref)
    if atoms:
        return "; ".join(atom.canonical() for atom in atoms)
    return re.sub(r"\s+", " ", fold_keep_d_bar(ref)).strip()


def _atom_matches_actual(expected: _ArticleAtom, actual: _ArticleAtom) -> bool:
    if expected.doc is not None and actual.doc != expected.doc:
        return False
    if expected.dieu != actual.dieu:
        return False
    if expected.khoan is not None and actual.khoan != expected.khoan:
        return False
    if expected.diem is not None and actual.diem != expected.diem:
        return False
    return True


def _article_ref_present_in_source_refs(
    expected_ref: str,
    source_refs: Sequence[str],
) -> bool:
    if not source_refs:
        return False
    expected_atoms = _parse_article_ref_atoms(expected_ref)
    if expected_atoms:
        actual_atoms = [atom for src in source_refs for atom in _parse_article_ref_atoms(src)]
        if not actual_atoms:
            return False
        return all(
            any(_atom_matches_actual(exp, act) for act in actual_atoms) for exp in expected_atoms
        )
    norm_exp = normalize_article_ref(expected_ref)
    norm_sources = [normalize_article_ref(src) for src in source_refs]
    return any(norm_exp == src or norm_exp in src for src in norm_sources)


def compute_legal_recall_at_k(
    case: EvalCase,
    evidence_store: Sequence[EvidenceItem],
    *,
    k: int = 5,
) -> float | None:
    """Compute fraction of normalized ``case.expected_articles`` in top-``k`` EV_RAG_* refs."""
    assert_allowed_taxonomy_case(case)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if not case.expected_articles:
        return None

    top_k_refs: list[str] = []
    seen_eids: set[str] = set()
    for ev in evidence_store:
        if not (ev.evidence_id.startswith("EV_RAG_") or ev.agent == "legal"):
            continue
        if ev.evidence_id in seen_eids:
            continue
        seen_eids.add(ev.evidence_id)
        top_k_refs.append(ev.source_ref)
        if len(top_k_refs) >= k:
            break

    matched = sum(
        1
        for article in case.expected_articles
        if _article_ref_present_in_source_refs(article, top_k_refs)
    )
    return matched / len(case.expected_articles)
