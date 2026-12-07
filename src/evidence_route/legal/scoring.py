"""Tokenization, Vietnamese normalization, and BM25/ref scoring for legal retrieval."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from evidence_route.contracts import LegalPassage
from evidence_route.legal.titles import _STATUTORY_ARTICLE_TITLES
from evidence_route.legal.vocab import (
    _ACCENTED_STOPWORDS,
    _ASCII_STOPWORDS,
    _DOC_ALIAS_PATTERNS,
    _EN_QUERY_EXPANSIONS,
    _FILLER_BIGRAMS,
    _FILLER_TRIGRAMS,
    _OLD_TONE_SUFFIX_MAP,
    _VN_SYNONYM_EXPANSIONS,
)
from evidence_route.shared.text_norm import fold_ascii, fold_keep_d_bar, normalize_whitespace

_DEFAULT_MIN_SCORE = 0.35
_BM25_K1 = 1.2
_BM25_B = 0.75

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+")
_COMPOUND_ID_RE = re.compile(r"[a-z0-9]+(?:[/-][a-z0-9]+)+")
_ARTICLE_NUM_RE = re.compile(r"(?:dieu\s+)?(\d+[a-z]?)\b")
_QUERY_ARTICLE_RE = re.compile(r"\bdieu\s+(\d+[a-z]?)\b")
_CLAUSE_NUM_RE = re.compile(r"(?:khoan\s+)?(\d+)\b")
_DIEM_CHAR_RE = re.compile(r"(?:(?:đ|d)iem\s+)?([a-zđ])\b")
_QUERY_DIEM_RE = re.compile(r"(?<![a-z0-9đ])(?:đ|d)iem\s+([a-zđ])(?![a-z0-9đ])")
_REF_ARTICLE_RE = re.compile(r"(điều\s+\d+[a-z]?)", flags=re.IGNORECASE)
_INTRA_ARTICLE_CLAUSE_RE = re.compile(
    r"\b(?:cac\s+)?khoan\s+(\d+(?:\s*(?:,|va)\s*(?:khoan\s+)?\d+)*)\s+dieu\s+nay\b"
)
_STRUCTURAL_REF_TOKENS: frozenset[str] = frozenset({"dieu", "khoan", "diem", "muc", "chuong"})


def _normalize_vn_accented(word: str) -> str:
    """Canonicalize old vs new Vietnamese tone placement on open syllables (hoá -> hóa)."""
    if len(word) >= 2 and not word.startswith("qu"):
        for old_suffix, new_suffix in _OLD_TONE_SUFFIX_MAP:
            if word.endswith(old_suffix):
                return word[: -len(old_suffix)] + new_suffix
    return word


def _normalize_legal_query(query: str) -> tuple[str, set[str]]:
    """Expand Circular aliases, English terms, and Vietnamese statutory synonyms."""
    text = unicodedata.normalize("NFC", query)
    alias_docs: set[str] = set()
    for pattern, canonical_doc, replacement in _DOC_ALIAS_PATTERNS:
        if pattern.search(text):
            alias_docs.add(canonical_doc)
            text = pattern.sub(replacement, text)

    for pattern, replacement in _EN_QUERY_EXPANSIONS:
        text = pattern.sub(replacement, text)

    folded = normalize_whitespace(fold_ascii(text))
    additions: list[str] = []
    for trigger_re, missing_guard, extra_terms in _VN_SYNONYM_EXPANSIONS:
        if trigger_re.search(text) and missing_guard not in folded:
            additions.append(extra_terms)
            folded = f"{folded} {fold_ascii(extra_terms)}"
    if additions:
        text = f"{text} {' '.join(additions)}"

    return normalize_whitespace(text), alias_docs


def _tokenize_with_accents(text: str) -> tuple[list[str], dict[str, set[str]]]:
    """Tokenize text into folded content tokens plus accented forms keyed by folded token."""
    lowered = unicodedata.normalize("NFC", text).lower()
    raw_words = _WORD_RE.findall(lowered)
    pairs = [(word, fold_ascii(word)) for word in raw_words]

    filtered: list[str] = []
    accented_by_folded: dict[str, set[str]] = {}
    idx = 0
    total = len(pairs)
    while idx < total:
        if (
            idx + 2 < total
            and (pairs[idx][1], pairs[idx + 1][1], pairs[idx + 2][1]) in _FILLER_TRIGRAMS
        ):
            idx += 3
            continue
        if idx + 1 < total and (pairs[idx][1], pairs[idx + 1][1]) in _FILLER_BIGRAMS:
            idx += 2
            continue
        raw_word, folded_word = pairs[idx]
        # Strip unaccented "co" only in unambiguous verbal frames (never "co quan").
        if raw_word == "co" and (
            (idx + 2 < total and pairs[idx + 1][1] == "hieu" and pairs[idx + 2][1] == "luc")
            or (idx + 1 < total and pairs[idx + 1][1] in {"vuot", "thuoc", "duoc", "bi"})
        ):
            idx += 1
            continue

        idx += 1
        if raw_word in _ACCENTED_STOPWORDS:
            continue
        norm_accented = _normalize_vn_accented(raw_word)
        for token in _ASCII_TOKEN_RE.findall(folded_word):
            if token in _ASCII_STOPWORDS:
                continue
            filtered.append(token)
            if norm_accented != token and folded_word == token:
                accented_by_folded.setdefault(token, set()).add(norm_accented)

    if filtered:
        return filtered, accented_by_folded
    return _ASCII_TOKEN_RE.findall(fold_ascii(lowered)), {}


def _tokenize_content(text: str) -> list[str]:
    """Tokenize Vietnamese/ASCII text into normalized content tokens."""
    tokens, _ = _tokenize_with_accents(text)
    return tokens


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _extract_article_num(dieu: str) -> str | None:
    norm = normalize_whitespace(fold_ascii(dieu))
    match = _ARTICLE_NUM_RE.search(norm)
    return match.group(1) if match else None


def _extract_clause_num(khoan: str) -> str | None:
    norm = normalize_whitespace(fold_ascii(khoan))
    match = _CLAUSE_NUM_RE.search(norm)
    return match.group(1) if match else None


def _extract_diem_char(diem: str) -> str | None:
    norm = normalize_whitespace(fold_keep_d_bar(diem))
    match = _DIEM_CHAR_RE.search(norm)
    return match.group(1) if match else None


def _extract_intra_article_clauses(quote: str, *, own_clause: str | None) -> tuple[str, ...]:
    folded = normalize_whitespace(fold_ascii(quote))
    seen: list[str] = []
    for match in _INTRA_ARTICLE_CLAUSE_RE.finditer(folded):
        for num in re.findall(r"\d+", match.group(1)):
            if num == own_clause or num in seen:
                continue
            seen.append(num)
    return tuple(seen)


@dataclass(frozen=True)
class _IndexedPassage:
    passage: LegalPassage
    token_counts: Counter[str]
    unique_tokens: frozenset[str]
    accented_tokens: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    length: int
    doc_id_norm: str
    so_hieu_norm: str
    article_num: str | None
    clause_num: str | None
    diem_char: str | None
    quote_referenced_articles: frozenset[str]
    intra_article_clauses: tuple[str, ...]


@dataclass(frozen=True)
class _QueryFeatures:
    q_norm: str
    q_compound_ids: set[str]
    q_tokens_unique: list[str]
    q_accented_by_folded: dict[str, set[str]]
    q_bigrams: set[tuple[str, str]]
    q_mentioned_docs: set[str]
    q_mentioned_articles: set[str]
    q_mentioned_diems: set[str]
    ideal_bm25: float


def _resolve_index_article_title(
    passage: LegalPassage,
    doc_id_norm: str,
    article_num: str | None,
) -> str:
    if passage.parent_context or not doc_id_norm or not article_num:
        return ""
    candidate = _STATUTORY_ARTICLE_TITLES.get((doc_id_norm, article_num), "")
    if not candidate:
        return ""
    title_norm = normalize_whitespace(fold_ascii(candidate))
    quote_head_norm = normalize_whitespace(fold_ascii(passage.quote[:160]))
    return candidate if title_norm not in quote_head_norm else ""


def build_indexed_passage(passage: LegalPassage) -> _IndexedPassage:
    """Index a single LegalPassage with normalized tokens, accents, bigrams, and refs."""
    doc_id_norm = normalize_whitespace(fold_ascii(passage.doc_id))
    so_hieu_norm = normalize_whitespace(fold_ascii(passage.so_hieu))
    article_num = _extract_article_num(passage.dieu)
    clause_num = _extract_clause_num(passage.khoan)
    diem_char = _extract_diem_char(passage.diem)
    article_title = _resolve_index_article_title(passage, doc_id_norm, article_num)
    combined_text = " ".join(
        part
        for part in (
            passage.doc_id,
            passage.so_hieu,
            passage.ref,
            passage.dieu,
            passage.khoan,
            passage.diem,
            article_title,
            passage.parent_context,
            passage.quote,
        )
        if part
    )
    tokens, accented_map = _tokenize_with_accents(combined_text)
    counts = Counter(tokens)
    unique = frozenset(counts.keys())
    accented_set = frozenset(w for forms in accented_map.values() for w in forms)
    quote_with_parent = f"{passage.parent_context} {passage.quote}"
    quote_norm = normalize_whitespace(fold_ascii(quote_with_parent))
    quote_ref_articles = frozenset(_QUERY_ARTICLE_RE.findall(quote_norm))
    intra_clauses = _extract_intra_article_clauses(quote_with_parent, own_clause=clause_num)
    return _IndexedPassage(
        passage=passage,
        token_counts=counts,
        unique_tokens=unique,
        accented_tokens=accented_set,
        bigrams=frozenset(_bigrams(tokens)),
        length=max(len(tokens), 1),
        doc_id_norm=doc_id_norm,
        so_hieu_norm=so_hieu_norm,
        article_num=article_num,
        clause_num=clause_num,
        diem_char=diem_char,
        quote_referenced_articles=quote_ref_articles,
        intra_article_clauses=intra_clauses,
    )


def token_match_weight(
    tok: str,
    entry: _IndexedPassage,
    q_accented_by_folded: dict[str, set[str]],
) -> float:
    """Return 1.0 unless an accented query word only matched a different diacritic homograph."""
    q_forms = q_accented_by_folded.get(tok)
    if not q_forms or not entry.accented_tokens or (q_forms & entry.accented_tokens):
        return 1.0
    return 0.2


def _compute_ref_bonus(
    *,
    doc_match: bool,
    article_match: bool,
    conflicting_article: bool,
    clause_match: bool,
    diem_match: bool,
    quote_cites_queried_article: bool,
    overlap_len: int,
    non_ref_len: int,
    q_tokens_len: int,
    query_coverage: float,
    bigram_hits: int,
) -> float:
    clause_add = 0.25 if clause_match else 0.0
    diem_add = 0.10 if diem_match else 0.0
    if doc_match and article_match:
        base = 0.50 if (q_tokens_len >= 10 and query_coverage < 0.25 and not clause_match) else 1.0
        return base + clause_add + diem_add
    if article_match and (overlap_len >= 2 or q_tokens_len <= 4):
        if non_ref_len == 0 and q_tokens_len >= 5:
            base = 0.20
        elif q_tokens_len >= 10 and query_coverage < 0.35 and not clause_match:
            base = 0.35
        else:
            base = 0.65
        return base + (0.20 if clause_match else 0.0) + diem_add
    if quote_cites_queried_article and bigram_hits >= 2:
        return 0.45
    if doc_match and not conflicting_article and (non_ref_len >= 1 or q_tokens_len <= 2):
        return 0.25 + diem_add
    if diem_match and non_ref_len >= 2:
        return 0.15
    return 0.0


def _compute_bm25_raw(
    entry: _IndexedPassage,
    overlap: list[str],
    token_weights: dict[str, float],
    avg_len: float,
    idf_fn: Callable[[str], float],
) -> float:
    dl_norm = 1.0 - _BM25_B + _BM25_B * (entry.length / avg_len)
    total = 0.0
    for tok in overlap:
        tf = entry.token_counts[tok]
        total += (
            token_weights[tok] * idf_fn(tok) * (tf * (_BM25_K1 + 1.0)) / (tf + _BM25_K1 * dl_norm)
        )
    return total


def _match_entry_refs(
    entry: _IndexedPassage,
    qf: _QueryFeatures,
) -> tuple[bool, bool, bool, bool]:
    doc_match = bool(
        (entry.doc_id_norm and entry.doc_id_norm in qf.q_mentioned_docs)
        or (entry.doc_id_norm and re.search(rf"\b{re.escape(entry.doc_id_norm)}\b", qf.q_norm))
        or (entry.so_hieu_norm and entry.so_hieu_norm in qf.q_compound_ids)
        or (entry.so_hieu_norm and entry.so_hieu_norm in qf.q_norm)
    )
    article_match = bool(entry.article_num and entry.article_num in qf.q_mentioned_articles)
    clause_match = bool(
        entry.clause_num and re.search(rf"\bkhoan\s+{re.escape(entry.clause_num)}\b", qf.q_norm)
    )
    diem_match = bool(entry.diem_char and entry.diem_char in qf.q_mentioned_diems)
    return doc_match, article_match, clause_match, diem_match


def score_indexed_passage(
    entry: _IndexedPassage,
    qf: _QueryFeatures,
    *,
    avg_len: float,
    idf_fn: Callable[[str], float],
) -> float:
    """Score an indexed passage against extracted query features using BM25 + ref boosts."""
    doc_match, article_match, clause_match, diem_match = _match_entry_refs(entry, qf)
    conflicting_doc = bool(qf.q_mentioned_docs) and not doc_match
    conflicting_article = bool(qf.q_mentioned_articles) and not article_match
    overlap = [tok for tok in qf.q_tokens_unique if tok in entry.unique_tokens]
    if not overlap and not doc_match and not article_match:
        return 0.0

    token_weights = {
        tok: token_match_weight(tok, entry, qf.q_accented_by_folded) for tok in overlap
    }
    non_ref_overlap = [
        tok
        for tok in overlap
        if tok not in _STRUCTURAL_REF_TOKENS
        and tok != entry.doc_id_norm
        and not tok.isdigit()
        and token_weights[tok] >= 1.0
    ]
    quote_cites_queried_article = bool(
        conflicting_article
        and (qf.q_mentioned_articles & entry.quote_referenced_articles)
        and len(non_ref_overlap) >= 4
    )
    if conflicting_article and not quote_cites_queried_article and len(non_ref_overlap) < 2:
        return 0.0

    bm25_raw = _compute_bm25_raw(entry, overlap, token_weights, avg_len, idf_fn)
    effective_overlap = sum(token_weights.values())
    q_len = len(qf.q_tokens_unique)
    bm25_norm = min(bm25_raw / qf.ideal_bm25, 1.5) if qf.ideal_bm25 > 0 else 0.0
    query_coverage = effective_overlap / q_len if q_len else 0.0
    doc_coverage = effective_overlap / len(entry.unique_tokens) if entry.unique_tokens else 0.0
    bigram_hits = sum(
        1
        for bg in (qf.q_bigrams & entry.bigrams)
        if token_weights.get(bg[0], 0.0) >= 1.0 and token_weights.get(bg[1], 0.0) >= 1.0
    )
    bigram_ratio = (bigram_hits / len(qf.q_bigrams)) if qf.q_bigrams else query_coverage
    ref_bonus = (
        0.0
        if conflicting_doc
        else _compute_ref_bonus(
            doc_match=doc_match,
            article_match=article_match,
            conflicting_article=conflicting_article,
            clause_match=clause_match,
            diem_match=diem_match,
            quote_cites_queried_article=quote_cites_queried_article,
            overlap_len=len(overlap),
            non_ref_len=len(non_ref_overlap),
            q_tokens_len=q_len,
            query_coverage=query_coverage,
            bigram_hits=bigram_hits,
        )
    )
    if ref_bonus == 0.0 and (
        (q_len >= 2 and effective_overlap < 2.0)
        or (q_len >= 6 and bigram_hits == 0 and query_coverage < 0.45)
    ):
        return 0.0

    score = (
        0.45 * bm25_norm
        + 0.25 * query_coverage
        + 0.20 * bigram_ratio
        + 0.10 * doc_coverage
        + ref_bonus
    )
    return score * 0.4 if conflicting_doc else score
