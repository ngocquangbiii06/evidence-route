"""Deterministic multi-intent legal query sanitizer and splitter for EvidenceRoute."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from evidence_route.legal.query_patterns import (
    _ABBREV_BEFORE_DOT,
    _BI_RATIO_CLAUSE_RE,
    _CONJUNCTION_SPLIT_RE,
    _DPIA_EXEMPT_FOLDED_RE,
    _EMBEDDED_BI_CLAUSE_RE,
    _ENTERPRISE_SIZE_OR_GENERIC_FOLDED_RE,
    _ESSENTIAL_CUE_FOLDED_RE,
    _EWALLET_LIMIT_FOLDED_RE,
    _EWALLET_MENTION_FOLDED_RE,
    _INJECTION_PATTERNS,
    _LEGAL_CUE_FOLDED_RE,
    _NUMBERED_ITEM_RE,
    _NUMERIC_SENTENCE_END_PREFIX,
    _PURE_BI_REVENUE_RE,
    _QUESTION_COMMA_BOUNDARY_RE,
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


def _resolve_dpia_and_fine_anaphora(text: str, folded: str, ctx: _QueryContext) -> tuple[str, str]:
    if ctx.has_xb_dpia and re.search(r"danh\s+gia\s+tac\s+dong\s+nay", folded):
        text = re.sub(
            r"[đd][áa]nh\s+gi[áa]\s+t[áa]c\s+[đd][ộo]ng\s+n[àa]y",
            "đánh giá tác động chuyển dữ liệu cá nhân xuyên biên giới",
            text,
            flags=re.IGNORECASE,
        )
        folded = normalize_whitespace(fold_ascii(text))

    if (
        ctx.has_dpia
        and re.search(r"cap\s+nhat\s+ho\s+so", folded)
        and "danh gia tac dong" not in folded
    ):
        text = f"L91 hồ sơ đánh giá tác động xử lý dữ liệu cá nhân {text}"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        ctx.has_dpl_fine
        and not re.search(r"du\s+lieu\s+ca\s+nhan|l91|91/2025", folded)
        and re.search(
            r"(?:muc\s+tran|hanh\s+vi\s+vi\s+pham\s+khac|khong\s+co\s+khoan\s+thu)", folded
        )
    ):
        text = f"L91 mức phạt tiền tối đa bảo vệ dữ liệu cá nhân {text}"
        folded = normalize_whitespace(fold_ascii(text))
    return text, folded


def _resolve_doc_and_topic_anaphora(text: str, folded: str, ctx: _QueryContext) -> tuple[str, str]:
    if ctx.explicit_doc_prefix and not re.search(
        r"(?:\bv76\b|\bl91\b|76/vbhn|40/2024|41/2025|22/2026|91/2025)", folded
    ):
        text = f"{ctx.explicit_doc_prefix} {text}"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        ctx.has_onsite_check
        and not re.search(r"kiem\s+tra\s+thuc\s+te|giay\s+phep", folded)
        and re.search(r"khac\s+phuc|khong\s+dap\s+ung", folded)
    ):
        text = f"V76 kiểm tra thực tế cấp Giấy phép {text}"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        ctx.has_essential_list_intro
        and re.search(r"nhom\s+(?:do|nay|giao\s+dich)", folded)
        and not re.search(r"hoc\s+phi|vien\s+phi|dien\s+nuoc|vi\s+dien\s+tu", folded)
    ):
        text = f"hạn mức ví điện tử cá nhân học phí viện phí điện nước {text}"
        folded = normalize_whitespace(fold_ascii(text))
    return text, folded


def _apply_ewallet_and_transfer_bridges(
    text: str,
    folded: str,
    ctx: _QueryContext,
) -> tuple[str, str]:
    if (
        re.search(r"du\s+lieu\s+ca\s+nhan", folded)
        and re.search(r"ra\s+nuoc\s+ngoai", folded)
        and "xuyen bien gioi" not in folded
    ):
        text = f"{text} xuyên biên giới"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        (ctx.has_essential_service or _ESSENTIAL_CUE_FOLDED_RE.search(folded))
        and _EWALLET_LIMIT_FOLDED_RE.search(folded)
        and (_EWALLET_MENTION_FOLDED_RE.search(folded) or ctx.has_v76)
        and not re.search(r"hoc\s+phi.*vien\s+phi|vien\s+phi.*hoc\s+phi", folded)
    ):
        text = f"hạn mức giao dịch ví điện tử cá nhân học phí viện phí điện nước {text}"
        folded = normalize_whitespace(fold_ascii(text))

    if (
        _EWALLET_LIMIT_FOLDED_RE.search(folded)
        and _EWALLET_MENTION_FOLDED_RE.search(folded)
        and not ctx.has_essential_service
        and not _ESSENTIAL_CUE_FOLDED_RE.search(folded)
        and "tong han muc giao dich" not in folded
    ):
        text = f"{text} tổng hạn mức giao dịch ví điện tử cá nhân một tháng"
        folded = normalize_whitespace(fold_ascii(text))
    return text, folded


def _apply_dpia_and_penalty_bridges(text: str, folded: str) -> str:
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
                folded = normalize_whitespace(fold_ascii(text))
        elif "dieu 38" not in folded and "khong phai thuc hien" not in folded:
            text = f"{text} không phải thực hiện quy định tại Điều 21 Điều 22"
            folded = normalize_whitespace(fold_ascii(text))

    if re.search(r"muc\s+tran", folded) and not re.search(r"muc\s+phat\s+tien\s+toi\s+da", folded):
        text = re.sub(
            r"m[ứu]c\s+tr[ầa]n(?:\s+chung)?",
            "mức phạt tiền tối đa",
            text,
            flags=re.IGNORECASE,
        )
    return text


def _apply_context_enrichment(segment: str, ctx: _QueryContext) -> str:
    folded = normalize_whitespace(fold_ascii(segment))
    text, folded = _resolve_dpia_and_fine_anaphora(segment, folded, ctx)
    text, folded = _resolve_doc_and_topic_anaphora(text, folded, ctx)
    text, folded = _apply_ewallet_and_transfer_bridges(text, folded, ctx)
    return _apply_dpia_and_penalty_bridges(text, folded)
