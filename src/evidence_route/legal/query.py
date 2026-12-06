"""Deterministic multi-intent legal query sanitizer and splitter for EvidenceRoute."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from evidence_route.legal.query_patterns import (
    _ABBREV_BEFORE_DOT,
    _BI_RATIO_CLAUSE_RE,
    _ESSENTIAL_CUE_FOLDED_RE,
    _INJECTION_PATTERNS,
    _NUMBERED_ITEM_RE,
    _NUMERIC_SENTENCE_END_PREFIX,
    _QUESTION_CUE_FOLDED_RE,
)
from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace


@dataclass(frozen=True)
class _QueryContext:
    has_l91: bool
    has_v76: bool
    has_essential_service: bool
    has_dpia: bool
    has_xb_dpia: bool
    has_dpl_fine: bool
    has_onsite_check: bool
    has_essential_list_intro: bool
    explicit_doc_prefix: str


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
