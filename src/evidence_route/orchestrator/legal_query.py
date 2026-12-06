"""Deterministic multi-intent legal query sanitizer and splitter for EvidenceRoute."""

from __future__ import annotations

import re

from evidence_route.legal.query import (
    _extract_query_context,
    _QueryContext,
    _split_numbered_items,
    _split_sentences_preserving_setup,
    _strip_untrusted_directives,
)
from evidence_route.legal.query_patterns import (
    _BI_HYPOTHETICAL_SENTENCE_RE,
    _BI_INLINE_NOISE_PATTERNS,
    _BI_RATIO_CLAUSE_RE,
    _CONJUNCTION_SPLIT_RE,
    _CORPUS_PARAM_RE,
    _DPIA_EXEMPT_FOLDED_RE,
    _EMBEDDED_BI_CLAUSE_RE,
    _ENTERPRISE_SIZE_OR_GENERIC_FOLDED_RE,
    _ESSENTIAL_CUE_FOLDED_RE,
    _EWALLET_LIMIT_FOLDED_RE,
    _EWALLET_MENTION_FOLDED_RE,
    _HEADER_WRAPPER_RE,
    _LEGAL_CUE_FOLDED_RE,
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

_strip_diacritics = fold_ascii
_normalize_whitespace = normalize_whitespace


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
    # First strip embedded BI ratio clauses like ", chiếm bao nhiêu % doanh thu ...,"
    cleaned = _EMBEDDED_BI_CLAUSE_RE.sub("", segment)
    cleaned = _normalize_whitespace(cleaned)

    # Try splitting multi-question comma lists ("... là gì, ... là ngày nào, và ... bao lâu?").
    q_parts = _split_by_question_commas(cleaned)
    if len(q_parts) >= 2 and all(
        len(p.split()) >= 4 and _QUESTION_CUE_FOLDED_RE.search(_strip_diacritics(p))
        for p in q_parts
    ):
        return q_parts

    # Fall back to ', và ' split when both sides carry distinct intents.
    parts = [p.strip(" ,;") for p in _CONJUNCTION_SPLIT_RE.split(cleaned) if p.strip(" ,;")]
    if len(parts) < 2:
        return [cleaned]

    if all(
        len(p.split()) >= 4 and _QUESTION_CUE_FOLDED_RE.search(_strip_diacritics(p)) for p in parts
    ):
        return parts

    left_folded = _strip_diacritics(parts[0])
    right_folded = _strip_diacritics(parts[1])
    if _LEGAL_CUE_FOLDED_RE.search(left_folded) and _LEGAL_CUE_FOLDED_RE.search(right_folded):
        left_ewallet = bool(_EWALLET_LIMIT_FOLDED_RE.search(left_folded))
        right_dpl = bool(
            re.search(r"(?:du\s+lieu\s+ca\s+nhan|xuyen\s+bien\s+gioi|muc\s+phat)", right_folded)
        )
        if left_ewallet and right_dpl:
            return parts
    return [cleaned]


def _is_non_legal_clause(segment: str) -> bool:
    folded = _normalize_whitespace(_strip_diacritics(segment))
    if not folded:
        return True
    if _BI_RATIO_CLAUSE_RE.search(folded) and not re.search(
        r"(?:han\s+muc|muc\s+phat|xuyen\s+bien\s+gioi|du\s+lieu\s+ca\s+nhan|vi\s+pham|luat|thong\s+tu)",
        folded,
    ):
        return True
    if _PURE_BI_REVENUE_RE.match(folded) and not _LEGAL_CUE_FOLDED_RE.search(folded):
        return True
    return False


def _drop_pure_receipt_setup_sentence(text: str) -> str:
    """Drop leading receipt-only declarative sentence (e.g. 'Hóa đơn r0005 tôi trả tiền mặt.')."""
    sentences = [s.strip() for s in re.split(r"(?<=[.])\s+", text) if s.strip()]
    if len(sentences) < 2:
        return text
    kept: list[str] = []
    for sent in sentences:
        folded = _strip_diacritics(sent)
        is_receipt_intro = bool(
            re.search(r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu)\b", folded)
            and re.search(r"\br\d{4}\b|\btien\s+mat\b", folded)
            and not _QUESTION_CUE_FOLDED_RE.search(folded)
            and not re.search(
                r"(?:han\s+muc|luat|thong\s+tu|muc\s+phat|thiet\s+yeu|hoc\s+phi|vien\s+phi|tien\s+dien)",
                folded,
            )
        )
        if is_receipt_intro:
            continue
        kept.append(sent)
    return " ".join(kept) if kept else text


def _apply_context_enrichment(segment: str, ctx: _QueryContext) -> str:
    text = segment
    folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve anaphora for cross-border DPIA follow-ups (e.g. "đánh giá tác động này").
    if ctx.has_xb_dpia and re.search(r"danh\s+gia\s+tac\s+dong\s+nay", folded):
        text = re.sub(
            r"[đd][áa]nh\s+gi[áa]\s+t[áa]c\s+[đd][ộo]ng\s+n[àa]y",
            "đánh giá tác động chuyển dữ liệu cá nhân xuyên biên giới",
            text,
            flags=re.IGNORECASE,
        )
        folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve anaphora for DPIA periodic update follow-ups ("định kỳ cập nhật hồ sơ").
    if ctx.has_dpia and re.search(r"cap\s+nhat\s+ho\s+so", folded):
        if "danh gia tac dong" not in folded:
            text = f"L91 hồ sơ đánh giá tác động xử lý dữ liệu cá nhân {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve anaphora for L91 general fine cap follow-ups ("mức trần chung", "không có khoản thu").
    if ctx.has_dpl_fine and not re.search(r"du\s+lieu\s+ca\s+nhan|l91|91/2025", folded):
        if re.search(
            r"(?:muc\s+tran|hanh\s+vi\s+vi\s+pham\s+khac|khong\s+co\s+khoan\s+thu)", folded
        ):
            text = f"L91 mức phạt tiền tối đa bảo vệ dữ liệu cá nhân {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Propagate single explicit document anchor to split follow-up clauses lacking a doc ref.
    if ctx.explicit_doc_prefix and not re.search(
        r"(?:\bv76\b|\bl91\b|76/vbhn|40/2024|41/2025|22/2026|91/2025)", folded
    ):
        text = f"{ctx.explicit_doc_prefix} {text}"
        folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve anaphora for V76 onsite check remedy period follow-up.
    if ctx.has_onsite_check and not re.search(r"kiem\s+tra\s+thuc\s+te|giay\s+phep", folded):
        if re.search(r"khac\s+phuc|khong\s+dap\s+ung", folded):
            text = f"V76 kiểm tra thực tế cấp Giấy phép {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve "nhóm đó" / "nhóm giao dịch thanh toán" when essential group was introduced earlier.
    if ctx.has_essential_list_intro and re.search(r"nhom\s+(?:do|nay|giao\s+dich)", folded):
        if not re.search(r"hoc\s+phi|vien\s+phi|dien\s+nuoc|vi\s+dien\s+tu", folded):
            text = f"hạn mức ví điện tử cá nhân học phí viện phí điện nước {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge everyday Vietnamese "ra nước ngoài" -> statutory "xuyên biên giới" for personal data.
    if re.search(r"du\s+lieu\s+ca\s+nhan", folded) and re.search(r"ra\s+nuoc\s+ngoai", folded):
        if "xuyen bien gioi" not in folded:
            text = f"{text} xuyên biên giới"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge essential-service e-wallet queries to V76 Điều 26 khoản 3 statutory list terms.
    if (
        (ctx.has_essential_service or _ESSENTIAL_CUE_FOLDED_RE.search(folded))
        and _EWALLET_LIMIT_FOLDED_RE.search(folded)
        and (_EWALLET_MENTION_FOLDED_RE.search(folded) or ctx.has_v76)
    ):
        if not re.search(r"hoc\s+phi.*vien\s+phi|vien\s+phi.*hoc\s+phi", folded):
            text = f"hạn mức giao dịch ví điện tử cá nhân học phí viện phí điện nước {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge standard e-wallet limit queries to V76 Điều 26 khoản 1 statutory wording
    # without overwriting other clauses/articles present in text.
    if (
        _EWALLET_LIMIT_FOLDED_RE.search(folded)
        and _EWALLET_MENTION_FOLDED_RE.search(folded)
        and not ctx.has_essential_service
        and not _ESSENTIAL_CUE_FOLDED_RE.search(folded)
        and "tong han muc giao dich" not in folded
    ):
        text = f"{text} tổng hạn mức giao dịch ví điện tử cá nhân một tháng"
        folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge enterprise DPIA exemption queries (without explicit article/cross-border cloud cues)
    # to L91 Điều 38 khoản 2-3 statutory wording without discarding existing query terms.
    if (
        _DPIA_EXEMPT_FOLDED_RE.search(folded)
        and _ENTERPRISE_SIZE_OR_GENERIC_FOLDED_RE.search(folded)
        and "xuyen bien gioi" not in folded
        and "dien toan dam may" not in folded
        and not re.search(r"\bdieu\s+20\b", folded)
    ):
        if "dieu 21" not in folded and "dieu 22" not in folded:
            if "dieu 38" not in folded:
                doc_tag = "" if re.search(r"\bl91\b|91/2025", folded) else "L91 "
                text = (
                    f"{text} {doc_tag}được quyền lựa chọn không phải thực hiện quy định "
                    "xử lý dữ liệu cá nhân Điều 38"
                )
                folded = _normalize_whitespace(_strip_diacritics(text))
        elif "dieu 38" not in folded and "khong phai thuc hien" not in folded:
            text = f"{text} không phải thực hiện quy định tại Điều 21 Điều 22"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge "mức trần" -> "mức phạt tiền tối đa" when in penalty context.
    if re.search(r"muc\s+tran", folded) and not re.search(r"muc\s+phat\s+tien\s+toi\s+da", folded):
        text = re.sub(
            r"m[ứu]c\s+tr[ầa]n(?:\s+chung)?",
            "mức phạt tiền tối đa",
            text,
            flags=re.IGNORECASE,
        )

    return text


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
