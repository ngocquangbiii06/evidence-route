"""Tokenization, Vietnamese normalization, and BM25/ref scoring for legal retrieval."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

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
