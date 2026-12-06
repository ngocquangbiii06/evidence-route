"""Deterministic multi-intent legal query sanitizer and splitter for EvidenceRoute."""

from __future__ import annotations

import re
import unicodedata

from evidence_route.legal.query_enrich import _apply_context_enrichment, _QueryContext
from evidence_route.legal.query_patterns import (
    _ABBREV_BEFORE_DOT,
    _BI_HYPOTHETICAL_SENTENCE_RE,
    _BI_INLINE_NOISE_PATTERNS,
    _BI_RATIO_CLAUSE_RE,
    _CONJUNCTION_SPLIT_RE,
    _CORPUS_PARAM_RE,
    _EMBEDDED_BI_CLAUSE_RE,
    _ESSENTIAL_CUE_FOLDED_RE,
    _EWALLET_LIMIT_FOLDED_RE,
    _HEADER_WRAPPER_RE,
    _INJECTION_PATTERNS,
    _LEGAL_CUE_FOLDED_RE,
    _NUMBERED_ITEM_RE,
    _NUMERIC_SENTENCE_END_PREFIX,
    _PERSONAL_PHRASE_REPLACEMENTS,
    _PERSONAL_SCENARIO_PATTERNS,
    _PURE_BI_REVENUE_RE,
    _QUERY_EXPANSIONS,
    _QUESTION_COMMA_BOUNDARY_RE,
    _QUESTION_CUE_FOLDED_RE,
    _RECEIPT_ID_RE,
)
from evidence_route.legal.validation import (
    MAX_QUERY_LENGTH,
    MIN_QUERY_LENGTH,
    is_personal_case_query,
)
from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace


def _strip_untrusted_directives(query: str) -> str:
    cleaned = unicodedata.normalize("NFC", query)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return normalize_whitespace(cleaned)


def _extract_query_context(cleaned: str) -> _QueryContext:
    folded = normalize_whitespace(fold_ascii(cleaned))
    has_l91 = bool(
        re.search(
            r"(?:\bl91\b|91/2025|13/2023|du\s+lieu\s+ca\s+nhan|personal\s+data|dpia|"
            r"xuyen\s+bien\s+gioi|cross[\s-]?border|mang\s+xa\s+hoi|social\s+media|"
            r"vi\s+tri\s+ca\s+nhan|location\s+(?:data|tracking)|chu\s+the\s+du\s+lieu|"
            r"ben\s+kiem\s+soat|su\s+dong\s+y|consent)",
            folded,
        )
    )
    has_v76 = bool(
        re.search(
            r"(?:\bv76\b|76/vbhn|40/2024|41/2025|22/2026|trung\s+gian\s+thanh\s+toan|"
            r"vi\s+dien\s+tu|e[\s-]?wallet|giay\s+phep|bu\s+tru\s+dien\s+tu|"
            r"chuyen\s+mach\s+tai\s+chinh|ho\s+tro\s+thu\s+ho|cong\s+thanh\s+toan\s+dien\s+tu|"
            r"tai\s+khoan\s+dam\s+bao\s+thanh\s+toan|electronic\s+clearing|financial\s+switching|"
            r"escrow|payment\s+guarantee\s+account|collection\s+and\s+payment\s+support|"
            r"payment\s+gateway)",
            folded,
        )
    )
    has_essential = bool(_ESSENTIAL_CUE_FOLDED_RE.search(folded))
    has_dpia = bool(re.search(r"(?:danh\s+gia\s+tac\s+dong|\bdpia\b|dgt[đd])", folded))
    has_xb_dpia = bool(
        re.search(
            r"danh\s+gia\s+tac\s+dong\s+chuyen\s+du\s+lieu\s+ca\s+nhan\s+xuyen\s+bien\s+gioi",
            folded,
        )
    )
    has_dpl_fine = bool(
        has_l91 and re.search(r"(?:muc\s+phat|max\s+fine|penalty|xu\s+phat)", folded)
    )
    has_onsite_check = bool(
        re.search(r"kiem\s+tra\s+thuc\s+te", folded) and re.search(r"giay\s+phep", folded)
    )
    has_essential_list_intro = bool(
        has_essential
        and re.search(r"(?:hoc\s+phi|vien\s+phi|tien\s+dien|dien\s*,?\s*nuoc)", folded)
    )
    explicit_doc_prefix = ""
    if has_v76 and not has_l91 and re.search(r"\bv76\b|76/vbhn|40/2024|41/2025|22/2026", folded):
        explicit_doc_prefix = "V76"
    elif (
        has_l91
        and not has_v76
        and re.search(r"\bl91\b|91/2025|bao\s+ve\s+du\s+lieu\s+ca\s+nhan", folded)
    ):
        explicit_doc_prefix = "L91"
    return _QueryContext(
        has_l91=has_l91,
        has_v76=has_v76,
        has_essential_service=has_essential,
        has_dpia=has_dpia,
        has_xb_dpia=has_xb_dpia,
        has_dpl_fine=has_dpl_fine,
        has_onsite_check=has_onsite_check,
        has_essential_list_intro=has_essential_list_intro,
        explicit_doc_prefix=explicit_doc_prefix,
    )


def _split_numbered_items(text: str) -> list[str] | None:
    matches = list(_NUMBERED_ITEM_RE.finditer(text))
    if len(matches) < 2:
        return None
    segments: list[str] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        chunk = text[start:end].strip(" ;.,")
        if chunk:
            segments.append(chunk)
    return segments if segments else None


def _is_sentence_boundary_dot(text: str, dot_pos: int) -> bool:
    """Return False for abbreviations, ordinals, and leading 'Điều N.' headings."""
    prefix = text[:dot_pos]
    tok_match = re.search(r"(\S+)$", prefix)
    if tok_match is None or "." in tok_match.group(1):
        return False
    tok_folded = fold_ascii(tok_match.group(1)).strip("()[]\"'")
    if (len(tok_folded) == 1 and tok_folded.isalpha()) or tok_folded in _ABBREV_BEFORE_DOT:
        return False
    if not (tok_folded.isdigit() and len(tok_folded) <= 2):
        return True

    before_tok = prefix[: tok_match.start()].rstrip()
    prev_word_match = re.search(r"(\S+)$", before_tok)
    prev_word = (
        fold_ascii(prev_word_match.group(1)).strip("()[]\"'") if prev_word_match is not None else ""
    )
    if prev_word not in _NUMERIC_SENTENCE_END_PREFIX:
        return False
    return not (
        prev_word == "dieu"
        and prev_word_match is not None
        and not before_tok[: prev_word_match.start()].strip()
    )


def _split_safe_sentences(text: str) -> list[str]:
    """Split text on sentence-ending '.', '?', '!' without splitting decimals/abbrevs/ordinals."""
    boundaries: list[tuple[int, int]] = []
    for match in re.finditer(r"([.?!])\s+", text):
        dot_pos = match.start(1)
        if match.group(1) in {"?", "!"} or _is_sentence_boundary_dot(text, dot_pos):
            boundaries.append((dot_pos + 1, match.end()))

    if not boundaries:
        return [text.strip()] if text.strip() else []

    parts: list[str] = []
    cursor = 0
    for seg_end, next_start in boundaries:
        chunk = text[cursor:seg_end].strip()
        if chunk:
            parts.append(chunk)
        cursor = next_start
    tail = text[cursor:].strip()
    if tail:
        parts.append(tail)
    return parts


def _group_sentences_by_intent(sentences: list[str]) -> list[str] | None:
    intent_flags = [
        ("?" in sent) or bool(_QUESTION_CUE_FOLDED_RE.search(fold_ascii(sent)))
        for sent in sentences
    ]
    if sum(1 for flag in intent_flags if flag) < 2:
        return None
    groups: list[str] = []
    pending_setup: list[str] = []
    for sent, is_intent in zip(sentences, intent_flags, strict=True):
        if is_intent:
            groups.append(" ".join([*pending_setup, sent]) if pending_setup else sent)
            pending_setup = []
        else:
            pending_setup.append(sent)
    if pending_setup:
        if groups:
            groups[-1] = " ".join([groups[-1], *pending_setup])
        else:
            groups.append(" ".join(pending_setup))
    return groups if len(groups) >= 2 else None


def _split_sentences_preserving_setup(text: str) -> list[str]:
    """Split on '?', '!', and safe '. ' imperatives while keeping declarative setup attached."""
    sentences = _split_safe_sentences(text)
    if len(sentences) >= 2:
        grouped = _group_sentences_by_intent(sentences)
        if grouped is not None:
            return grouped

    # Preserve '?' split even if a trailing clause lacks a standard question cue.
    q_parts = [p.strip() for p in re.split(r"(?<=\?)\s+", text) if p.strip()]
    if len(q_parts) > 1:
        return q_parts

    # Single or zero '?' — check semicolon-separated distinct intents.
    semi_parts = [p.strip() for p in text.split(";") if p.strip()]
    if len(semi_parts) >= 2:
        q_count = sum(1 for p in semi_parts if _QUESTION_CUE_FOLDED_RE.search(fold_ascii(p)))
        if q_count >= 2 or (
            q_count >= 1 and any(_BI_RATIO_CLAUSE_RE.search(fold_ascii(p)) for p in semi_parts)
        ):
            return semi_parts

    return [text]


def _split_by_question_commas(text: str) -> list[str]:
    boundaries = list(_QUESTION_COMMA_BOUNDARY_RE.finditer(text))
    if not boundaries:
        return [text]
    parts: list[str] = []
    cursor = 0
    for match in boundaries:
        sep_start, sep_end = match.span(1)
        left = text[cursor:sep_start].strip(" ,;")
        if left:
            parts.append(left)
        cursor = sep_end
    tail = text[cursor:].strip(" ,;")
    if tail:
        parts.append(tail)
    return parts


def _split_conjunction_intents(segment: str) -> list[str]:
    """Split a sentence on question-comma or ', và ' when both sides carry distinct intents."""
    cleaned = normalize_whitespace(_EMBEDDED_BI_CLAUSE_RE.sub("", segment))
    q_parts = _split_by_question_commas(cleaned)
    if len(q_parts) >= 2 and all(
        len(p.split()) >= 4 and _QUESTION_CUE_FOLDED_RE.search(fold_ascii(p)) for p in q_parts
    ):
        return q_parts

    parts = [p.strip(" ,;") for p in _CONJUNCTION_SPLIT_RE.split(cleaned) if p.strip(" ,;")]
    if len(parts) < 2:
        return [cleaned]
    if all(len(p.split()) >= 4 and _QUESTION_CUE_FOLDED_RE.search(fold_ascii(p)) for p in parts):
        return parts

    left_folded = fold_ascii(parts[0])
    right_folded = fold_ascii(parts[1])
    if (
        _LEGAL_CUE_FOLDED_RE.search(left_folded)
        and _LEGAL_CUE_FOLDED_RE.search(right_folded)
        and _EWALLET_LIMIT_FOLDED_RE.search(left_folded)
        and re.search(r"(?:du\s+lieu\s+ca\s+nhan|xuyen\s+bien\s+gioi|muc\s+phat)", right_folded)
    ):
        return parts
    return [cleaned]


def _is_non_legal_clause(segment: str) -> bool:
    folded = normalize_whitespace(fold_ascii(segment))
    if not folded:
        return True
    if _BI_RATIO_CLAUSE_RE.search(folded) and not re.search(
        r"(?:han\s+muc|muc\s+phat|xuyen\s+bien\s+gioi|du\s+lieu\s+ca\s+nhan|vi\s+pham|luat|thong\s+tu)",
        folded,
    ):
        return True
    return bool(_PURE_BI_REVENUE_RE.match(folded) and not _LEGAL_CUE_FOLDED_RE.search(folded))


def _drop_pure_receipt_setup_sentence(text: str) -> str:
    """Drop leading receipt-only declarative sentence (e.g. 'Hóa đơn r0005 tôi trả tiền mặt.')."""
    sentences = [s.strip() for s in re.split(r"(?<=[.])\s+", text) if s.strip()]
    if len(sentences) < 2:
        return text
    kept: list[str] = []
    for sent in sentences:
        folded = fold_ascii(sent)
        is_receipt_intro = bool(
            re.search(r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu)\b", folded)
            and re.search(r"\br\d{4}\b|\btien\s+mat\b", folded)
            and not _QUESTION_CUE_FOLDED_RE.search(folded)
            and not re.search(
                r"(?:han\s+muc|luat|thong\s+tu|muc\s+phat|thiet\s+yeu|hoc\s+phi|vien\s+phi|tien\s+dien)",
                folded,
            )
        )
        if not is_receipt_intro:
            kept.append(sent)
    return " ".join(kept) if kept else text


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
    text = normalize_whitespace(text).strip(" ,;:-")

    # Final safety net: strip aggressively if personal phrasing still trips is_personal_case_query.
    if is_personal_case_query(text):
        fallback = _RECEIPT_ID_RE.sub(" ", text)
        fallback = _CORPUS_PARAM_RE.sub(" ", fallback)
        for pattern, repl in _PERSONAL_PHRASE_REPLACEMENTS:
            fallback = pattern.sub(repl, fallback)
        fallback = re.sub(r"\b(?:toi|minh)\b", " ", fallback, flags=re.IGNORECASE)
        text = normalize_whitespace(fallback).strip(" ,;:-")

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

    numbered = _split_numbered_items(cleaned)
    raw_segments: list[str]
    if numbered is not None:
        raw_segments = numbered
    else:
        raw_segments = []
        for sent in _split_sentences_preserving_setup(cleaned):
            raw_segments.extend(_split_conjunction_intents(sent))

    legal_segments = [seg for seg in raw_segments if not _is_non_legal_clause(seg)]
    if not legal_segments:
        legal_segments = raw_segments

    subqueries: list[str] = []
    seen_keys: set[str] = set()
    for seg in legal_segments:
        candidate = _clean_single_subquery(seg, ctx)
        if candidate is None:
            continue
        dedupe_key = normalize_whitespace(fold_ascii(candidate))
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        subqueries.append(candidate)
        if len(subqueries) >= limit:
            break

    return subqueries


__all__ = ["build_legal_subqueries"]
