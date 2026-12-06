"""Prohibition, article-level, and permitted-use polarity evaluators for legal quotes."""

from __future__ import annotations

import re

from evidence_route.legal.extract_patterns import (
    _GENERIC_LEGAL_BIGRAMS,
    _POLARITY_STOPWORDS,
    _PROHIBITION_ASK_POSITIVE_RE,
    _PROHIBITION_BOILERPLATE_PHRASES,
    _PROHIBITION_STOPWORDS,
)
from evidence_route.shared.text_norm import normalize_whitespace


def _polarity_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text)
        if tok not in _POLARITY_STOPWORDS and not tok.isdigit()
    }


def _strip_boilerplate_phrases(text: str) -> str:
    cleaned = text
    for pat in _PROHIBITION_BOILERPLATE_PHRASES:
        cleaned = pat.sub(" ", cleaned)
    return normalize_whitespace(cleaned)


def _distinctive_tokens(text: str) -> set[str]:
    stripped = _strip_boilerplate_phrases(text)
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", stripped)
        if tok not in _PROHIBITION_STOPWORDS and not tok.isdigit()
    }


def _distinctive_bigrams(text: str) -> set[tuple[str, str]]:
    stripped = _strip_boilerplate_phrases(text)
    words = [
        tok
        for tok in re.findall(r"[a-z0-9]+", stripped)
        if tok not in _PROHIBITION_STOPWORDS and not tok.isdigit()
    ]
    if len(words) < 2:
        return set()
    return {
        (words[i], words[i + 1])
        for i in range(len(words) - 1)
        if (words[i], words[i + 1]) not in _GENERIC_LEGAL_BIGRAMS
    }


def _has_strong_topical_overlap(q_folded: str, clause_text: str) -> bool:
    """Require meaningful distinctive-token + bigram/coverage overlap to prevent false hits."""
    q_dist = _distinctive_tokens(q_folded)
    c_dist = _distinctive_tokens(clause_text)
    if not q_dist or not c_dist:
        return False
    overlap = q_dist & c_dist
    if len(overlap) < 2:
        return False
    coverage = len(overlap) / len(c_dist)
    bg_overlap = _distinctive_bigrams(q_folded) & _distinctive_bigrams(clause_text)
    if len(bg_overlap) >= 2 and len(overlap) >= 4 and coverage >= 0.15:
        return True
    if bg_overlap and coverage >= 0.25:
        return True
    if len(overlap) >= 3 and coverage >= 0.35:
        return True
    return coverage >= 0.50


def _is_prohibition_positive_ask(q_folded: str) -> bool:
    return bool(_PROHIBITION_ASK_POSITIVE_RE.search(q_folded))


def _query_states_consent_or_request_granted(q_folded: str) -> bool:
    """Return True if query affirmatively states consent or written request WAS obtained."""
    for match in re.finditer(
        r"\b(?:su\s+dong\s+y|dong\s+y|yeu\s+cau\s+bang\s+van\s+ban)\b", q_folded
    ):
        prefix = q_folded[max(0, match.start() - 35) : match.start()]
        if re.search(r"\b(?:khong|chua)\b(?![^.;?]{0,20}\b(?:nhung|song|da\s+co|duoc)\b)", prefix):
            continue
        if re.search(r"\b(?:da\s+co|duoc|khi\s+co|co\s+duoc|da\s+duoc)\s*$", prefix):
            return True
    return False


def _split_clause_segments(quote_folded: str) -> list[str]:
    """Split a statutory quote into sub-clause / lettered-point segments."""
    raw_parts = re.split(r"[.;]+", quote_folded)
    segments: list[str] = []
    for part in raw_parts:
        subparts = re.split(r"(?=(?:^|\s)[a-z]\)\s)", part)
        for sub in subparts:
            cleaned = re.sub(r"^(?:\d+\s*|[a-z]\))\s*", "", sub.strip()).strip()
            if cleaned:
                segments.append(cleaned)
    return segments


def _evaluate_article_prohibited_acts(
    q_folded: str,
    ref_folded: str,
    quote_folded: str,
) -> bool | None:
    """Evaluate article-level prohibited acts (e.g. L91:Điều 7 'Các hành vi bị nghiêm cấm')."""
    if not re.search(r"\bl91\b.*\bdieu\s+7\b", ref_folded):
        return None
    # Do not confuse L91 Điều 7 khoản 6 (mua bán) with L91 Điều 17 khoản 2 (chuyển giao có thu phí).
    if ("mua, ban" in quote_folded or "mua ban" in quote_folded) and (
        "chuyen giao" in q_folded and ("thu phi" in q_folded or "dieu 17" in q_folded)
    ):
        return None
    # L91 Điều 7 khoản 4 ("Xử lý dữ liệu cá nhân trái quy định...") requires explicit cue.
    if re.fullmatch(
        r"(?:\d+\.\s*)?xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+trai\s+quy\s+dinh\s+cua\s+phap\s+luat\.?",
        quote_folded,
    ):
        if not re.search(r"\btrai\s+(?:quy\s+dinh|phap\s+luat)\b", q_folded):
            return None
        return True if _is_prohibition_positive_ask(q_folded) else False

    body = re.sub(r"^\d+\.\s*", "", quote_folded)
    body = re.split(r",\s*tru\s+truong\s+hop\b", body, maxsplit=1)[0]
    if not _has_strong_topical_overlap(q_folded, body):
        return None
    return True if _is_prohibition_positive_ask(q_folded) else False


def _permitted_subject_matches(head: str, verb: str, q_folded: str) -> bool:
    if "tai khoan dam bao thanh toan" in head:
        return "dam bao thanh toan" in q_folded or "tai khoan dam bao" in q_folded
    if "cong khai" in verb:
        return "cong khai" in q_folded
    if "vi dien tu" in head:
        return "vi dien tu" in q_folded and "tien mat" not in q_folded
    return False


def _evaluate_permitted_use_list(q_folded: str, quote_folded: str) -> bool | None:
    header_match = re.search(
        r"^(?P<head>.+?)(?P<verb>(?:chi\s+)?duoc\s+"
        r"(?:su\s+dung[^:]{0,50}?(?:de|vao\s+viec)|cong\s+khai\s+trong\s+cac\s+truong\s+hop\s+sau\s+day))\s*:",
        quote_folded,
    )
    if header_match is None:
        return None
    head, verb = header_match.group("head"), header_match.group("verb")
    if not _permitted_subject_matches(head, verb, q_folded):
        return None

    body = quote_folded[header_match.end() :]
    point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
    for idx, pm in enumerate(point_matches):
        end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
        point_text = body[pm.end() : end].strip(" ;.")
        if "khi co su dong y" in point_text and re.search(
            r"(?:chua|khong)\s+co\s+(?:su\s+)?dong\s+y", q_folded
        ):
            continue
        compare_text = (
            re.sub(r"\bdam\s+bao\b", " ", point_text)
            if "tai khoan dam bao thanh toan" in head
            else point_text
        )
        if _has_strong_topical_overlap(q_folded, compare_text):
            return False if _is_prohibition_positive_ask(q_folded) else True
    return None


def _evaluate_social_media_choice(q_folded: str, quote_folded: str) -> bool | None:
    if "cung cap lua chon" not in quote_folded:
        return None
    if "cookies" in quote_folded and ("cookies" in q_folded or "tep du lieu" in q_folded):
        return False if _is_prohibition_positive_ask(q_folded) else True
    if "khong theo doi" not in quote_folded:
        return None
    if "khong theo doi" in q_folded or "tu choi theo doi" in q_folded:
        return False if _is_prohibition_positive_ask(q_folded) else True
    if (
        "theo doi" in q_folded
        and re.search(r"(?:mang\s+xa\s+hoi|truyen\s+thong\s+truc\s+tuyen|dieu\s+29)", q_folded)
        and re.search(r"(?:chua|khong)\s+co\s+(?:su\s+)?dong\s+y", q_folded)
    ):
        return True if _is_prohibition_positive_ask(q_folded) else False
    return None


def _evaluate_affirmative_status_rules(q_folded: str, quote_folded: str) -> bool | None:
    if (
        "duoc lien ket vi dien tu voi mot hoac nhieu tai khoan" in quote_folded
        and "lien ket" in q_folded
        and "nhieu" in q_folded
        and ("tai khoan" in q_folded or "the ghi no" in q_folded)
    ):
        return False if _is_prohibition_positive_ask(q_folded) else True
    if (
        "du lieu ca nhan sau khi duoc ma hoa van la du lieu ca nhan" in quote_folded
        and "ma hoa" in q_folded
        and re.search(r"(?:co\s+con\s+la|van\s+la|co\s+la)\s+du\s+lieu", q_folded)
    ):
        return True
    return None


def _evaluate_permitted_list_or_option(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate permitted-use lists (V76:25 k2, 27 k3, L91:16 k2) and user-choice clauses."""
    for evaluator in (
        _evaluate_permitted_use_list,
        _evaluate_social_media_choice,
        _evaluate_affirmative_status_rules,
    ):
        verdict = evaluator(q_folded, quote_folded)
        if verdict is not None:
            return verdict
    return None


_EWALLET_PROHIBITION_ACTION_PAIRS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"(?:nhan\s+tien\s+mat|nap\s+tien\s+mat|nap\s+tien\s+vao\s+vi)"),
        re.compile(r"(?:nhan\s+tien\s+mat[^;]{0,60}nap\s+tien|nap\s+tien\s+mat)"),
    ),
    (re.compile(r"rut\s+tien\s+mat"), re.compile(r"rut\s+tien\s+mat")),
    (re.compile(r"cap\s+tin\s+dung"), re.compile(r"cap\s+tin\s+dung")),
    (re.compile(r"tra\s+lai"), re.compile(r"tra\s+lai")),
)


def _evaluate_ewallet_prohibition_fastpath(q_folded: str, quote_folded: str) -> bool | None:
    if not re.search(r"khong\s+(?:duoc(?:\s+phep)?|cho\s+phep)", quote_folded):
        return None
    prohibited_segments = [
        seg.strip()
        for seg in re.split(r"[.;]", quote_folded)
        if re.search(r"khong\s+(?:duoc(?:\s+phep)?|cho\s+phep)", seg.strip())
    ]
    if not prohibited_segments:
        return None
    prohibited_text = " ; ".join(prohibited_segments)
    if any(
        q_pat.search(q_folded) and quote_pat.search(prohibited_text)
        for q_pat, quote_pat in _EWALLET_PROHIBITION_ACTION_PAIRS
    ):
        return True if _is_prohibition_positive_ask(q_folded) else False
    return None


def _evaluate_non_equivalence_match(q_folded: str, lhs: str, rhs: str) -> bool | None:
    asks_equiv = bool(
        re.search(
            r"(?:co\s+(?:duoc\s+|bi\s+)?(?:coi|xac\s+dinh)\s+la|"
            r"co\s+con\s+la|la\s+su\s+dong\s+y\s+khong|"
            r"la\s+mua\s*,?\s*ban[^?]{0,30}khong|"
            r"la\s+du\s+lieu\s+ca\s+nhan\s+khong)",
            q_folded,
        )
    )
    if not asks_equiv:
        return None
    rhs_tokens = {
        t
        for t in re.findall(r"[a-z0-9]+", rhs)
        if t not in _PROHIBITION_STOPWORDS and not t.isdigit()
    }
    q_all_tokens = set(re.findall(r"[a-z0-9]+", q_folded))
    if _has_strong_topical_overlap(q_folded, lhs) and (rhs_tokens & q_all_tokens):
        return False
    return None


def _evaluate_non_application_match(q_folded: str, target: str) -> bool | None:
    asks_apply = bool(re.search(r"(?:co\s+ap\s+dung|ap\s+dung[^?]{0,60}?\bkhong)", q_folded))
    asks_exempt_apply = bool(re.search(r"co\s+duoc\s+mien\s+ap\s+dung", q_folded))
    if (asks_apply or asks_exempt_apply) and _has_strong_topical_overlap(q_folded, target):
        return True if asks_exempt_apply else False
    return None


def _prohibition_precondition_blocks(
    q_folded: str,
    prohibited_body: str,
    exception_tail: str,
) -> bool:
    consent_conditioned = bool(
        re.search(r"khi\s+(?:khong|chua)\s+co\s+su\s+dong\s+y", prohibited_body)
        or re.search(r"(?:co\s+su\s+dong\s+y|co\s+yeu\s+cau\s+bang\s+van\s+ban)", exception_tail)
    )
    if consent_conditioned and _query_states_consent_or_request_granted(q_folded):
        return True
    if "khong lien ket" in prohibited_body and not re.search(
        r"(?:chua|khong(?:\s+con)?)\s+lien\s+ket", q_folded
    ):
        return True
    return (
        "tai nhan dang" in prohibited_body
        and "tai nhan dang" not in q_folded
        and "khu nhan dang" not in q_folded
    )


def _evaluate_general_prohibition_segment(q_folded: str, seg: str) -> bool | None:
    if re.search(
        r"khong\s+(?:duoc\s+(?:vuot\s+qua|lon\s+hon|thap\s+hon|nho\s+hon)|"
        r"phai\s+thuc\s+hien|can\s+(?:co\s+)?su\s+dong\s+y)",
        seg,
    ):
        return None
    prohib_match = re.search(
        r"(?:\b(?:khong\s+duoc(?:\s+phep)?|khong\s+cho\s+phep)\b"
        r"|^khong\s+(?:nghe\s+len|su\s+dung|cung\s+cap|ap\s+dung\s+viec\s+theo\s+doi)\b"
        r"|^(?:co\s+quan|to\s+chuc|ca\s+nhan)[^.;]{0,85}\bkhong\s+cung\s+cap\b)",
        seg,
    )
    if prohib_match is None:
        return None

    matched_verb = prohib_match.group(0)
    khong_idx = max(matched_verb.rfind("khong "), 0)
    tail = seg[prohib_match.start() + khong_idx :]
    body_and_exc = re.split(r",\s*tru\s+(?:truong\s+hop\s+)?", tail, maxsplit=1)
    prohibited_body = body_and_exc[0]
    exception_tail = body_and_exc[1] if len(body_and_exc) > 1 else ""
    if _prohibition_precondition_blocks(q_folded, prohibited_body, exception_tail):
        return None

    verb_only = matched_verb[khong_idx:]
    action_for_overlap = (
        seg.split(", tru ", 1)[0]
        if verb_only.startswith(("khong cung cap", "khong su dung"))
        else prohibited_body[len(verb_only) :].strip()
    )
    if action_for_overlap and _has_strong_topical_overlap(q_folded, action_for_overlap):
        return True if _is_prohibition_positive_ask(q_folded) else False
    return None


def _evaluate_prohibition_clause(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate statutory prohibition, non-equivalence, and non-application clauses."""
    fastpath = _evaluate_ewallet_prohibition_fastpath(q_folded, quote_folded)
    if fastpath is not None:
        return fastpath

    for seg in _split_clause_segments(quote_folded):
        non_equiv = re.search(
            r"^(?P<lhs>.+?)\s+khong\s+(?:duoc\s+(?:coi|xac\s+dinh)|con)\s+la\s+(?P<rhs>.+)$",
            seg,
        )
        if non_equiv is not None:
            verdict = _evaluate_non_equivalence_match(
                q_folded, non_equiv.group("lhs"), non_equiv.group("rhs")
            )
            if verdict is not None:
                return verdict
            continue

        non_app = re.search(r"khong\s+ap\s+dung\s+doi\s+voi\s+(?P<target>.+)$", seg)
        if non_app is not None:
            verdict = _evaluate_non_application_match(q_folded, non_app.group("target"))
            if verdict is not None:
                return verdict
            continue

        verdict = _evaluate_general_prohibition_segment(q_folded, seg)
        if verdict is not None:
            return verdict
    return None
