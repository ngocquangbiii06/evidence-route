"""Deterministic multi-intent legal query sanitizer and splitter for EvidenceRoute."""

from __future__ import annotations

import re

from evidence_route.legal.query import (
    _apply_context_enrichment,
    _drop_pure_receipt_setup_sentence,
    _extract_query_context,
    _is_non_legal_clause,
    _QueryContext,
    _split_conjunction_intents,
    _split_numbered_items,
    _split_sentences_preserving_setup,
    _strip_untrusted_directives,
)
from evidence_route.legal.query_patterns import (
    _BI_HYPOTHETICAL_SENTENCE_RE,
    _BI_INLINE_NOISE_PATTERNS,
    _CORPUS_PARAM_RE,
    _HEADER_WRAPPER_RE,
    _PERSONAL_PHRASE_REPLACEMENTS,
    _PERSONAL_SCENARIO_PATTERNS,
    _QUERY_EXPANSIONS,
    _RECEIPT_ID_RE,
)
from evidence_route.legal.validation import (
    MAX_QUERY_LENGTH,
    MIN_QUERY_LENGTH,
    is_personal_case_query,
)
from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace

_strip_diacritics = fold_ascii
_normalize_whitespace = normalize_whitespace


def _clean_single_subquery(segment: str, ctx: _QueryContext) -> str | None:
    text = _drop_pure_receipt_setup_sentence(segment)
    text = _HEADER_WRAPPER_RE.sub("", text)
    text = _BI_HYPOTHETICAL_SENTENCE_RE.sub(" ", text)
    for pattern in _BI_INLINE_NOISE_PATTERNS:
        text = pattern.sub(" ", text)
    for pattern in _PERSONAL_SCENARIO_PATTERNS:
        text = pattern.sub(" ", text)

    text = _RECEIPT_ID_RE.sub(" ", text)
    text = _CORPUS_PARAM_RE.sub(" ", text)

    for pattern, repl in _PERSONAL_PHRASE_REPLACEMENTS:
        text = pattern.sub(repl, text)

    for pattern, repl in _QUERY_EXPANSIONS:
        text = pattern.sub(repl, text)

    text = _apply_context_enrichment(text, ctx)

    # Strip leading conjunctions left after splitting (e.g. "Và với ...").
    text = re.sub(r"^\s*(?:và|va)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s+([,.;:?])", r"\1", text)
    text = _normalize_whitespace(text).strip(" ,;:-")

    # Final safety net: strip aggressively if personal phrasing still trips is_personal_case_query.
    if is_personal_case_query(text):
        fallback = _RECEIPT_ID_RE.sub(" ", text)
        fallback = _CORPUS_PARAM_RE.sub(" ", fallback)
        for pattern, repl in _PERSONAL_PHRASE_REPLACEMENTS:
            fallback = pattern.sub(repl, fallback)
        fallback = re.sub(r"\b(?:toi|minh)\b", " ", fallback, flags=re.IGNORECASE)
        fallback = _normalize_whitespace(fallback).strip(" ,;:-")
        text = fallback

    if not text or is_personal_case_query(text):
        return None

    if len(text) > MAX_QUERY_LENGTH:
        truncated = text[:MAX_QUERY_LENGTH]
        if " " in truncated:
            truncated = truncated.rsplit(" ", 1)[0]
        text = truncated.strip(" ,;:-")

    if len(text) < MIN_QUERY_LENGTH or is_personal_case_query(text):
        return None

    return text


def build_legal_subqueries(
    query: str,
    *,
    max_queries: int = 3,
    remaining_step_budget: int = 8,
) -> list[str]:
    """Split and sanitize a user query into pure-rule queries bounded by step budget."""
    if max_queries <= 0 or remaining_step_budget <= 0:
        return []
    limit = min(max_queries, remaining_step_budget)

    cleaned = _strip_untrusted_directives(query)
    if not cleaned:
        return []

    ctx = _extract_query_context(cleaned)

    # 1. Split into candidate intent segments.
    numbered = _split_numbered_items(cleaned)
    raw_segments: list[str]
    if numbered is not None:
        raw_segments = numbered
    else:
        raw_segments = []
        for sent in _split_sentences_preserving_setup(cleaned):
            raw_segments.extend(_split_conjunction_intents(sent))

    # 2. Drop non-legal BI / receipt-only segments (keeping fallback if all dropped).
    legal_segments = [seg for seg in raw_segments if not _is_non_legal_clause(seg)]
    if not legal_segments:
        legal_segments = raw_segments

    # 3. Clean, expand, enforce pure-rule & length guards, and deduplicate.
    subqueries: list[str] = []
    seen_keys: set[str] = set()
    for seg in legal_segments:
        candidate = _clean_single_subquery(seg, ctx)
        if candidate is None:
            continue
        dedupe_key = _normalize_whitespace(_strip_diacritics(candidate))
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        subqueries.append(candidate)
        if len(subqueries) >= limit:
            break

    return subqueries
