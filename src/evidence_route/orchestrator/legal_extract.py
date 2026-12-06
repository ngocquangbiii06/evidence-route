"""Deterministic numeric/date span extractor and condition-polarity evaluator for legal quotes."""

from __future__ import annotations

import re
import unicodedata

from evidence_route.legal.extract import extract_legal_spans
from evidence_route.legal.extract_patterns import (
    _BOOLEAN_QUERY_CUE_RE,
    _EXEMPT_QUERY_POLARITY_RE,
    _GENERIC_LEGAL_BIGRAMS,
    _NEGATED_COMPETENCE_RE,
    _NEGATED_PRIOR_CONSENT_RE,
    _NEGATED_PRIOR_DPIA_RE,
    _OBLIGATION_QUERY_POLARITY_RE,
    _ORDINARY_NON_CARVEOUT_RE,
    _POLARITY_EN_EXPANSIONS,
    _POLARITY_STOPWORDS,
    _POLARITY_VN_SYNONYMS,
    _PROHIBITION_ASK_POSITIVE_RE,
    _PROHIBITION_BOILERPLATE_PHRASES,
    _PROHIBITION_STOPWORDS,
)
from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace

_strip_diacritics = fold_ascii
_normalize_whitespace = normalize_whitespace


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
    return _normalize_whitespace(cleaned)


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
    q_bg = _distinctive_bigrams(q_folded)
    c_bg = _distinctive_bigrams(clause_text)
    bg_overlap = q_bg & c_bg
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
    if "mua, ban" in quote_folded or "mua ban" in quote_folded:
        if "chuyen giao" in q_folded and ("thu phi" in q_folded or "dieu 17" in q_folded):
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


def _evaluate_prohibition_clause(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate statutory prohibition, non-equivalence, and non-application clauses."""
    # Fast-path explicit action pairs for V76:Điều 25 khoản 5 (exact backward compatibility).
    if re.search(r"khong\s+(?:duoc(?:\s+phep)?|cho\s+phep)", quote_folded):
        prohibited_segments: list[str] = []
        for seg in re.split(r"[.;]", quote_folded):
            seg_clean = seg.strip()
            if re.search(r"khong\s+(?:duoc(?:\s+phep)?|cho\s+phep)", seg_clean):
                prohibited_segments.append(seg_clean)
        if prohibited_segments:
            prohibited_text = " ; ".join(prohibited_segments)
            action_pairs: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
                (
                    re.compile(r"(?:nhan\s+tien\s+mat|nap\s+tien\s+mat|nap\s+tien\s+vao\s+vi)"),
                    re.compile(r"(?:nhan\s+tien\s+mat[^;]{0,60}nap\s+tien|nap\s+tien\s+mat)"),
                ),
                (re.compile(r"rut\s+tien\s+mat"), re.compile(r"rut\s+tien\s+mat")),
                (re.compile(r"cap\s+tin\s+dung"), re.compile(r"cap\s+tin\s+dung")),
                (re.compile(r"tra\s+lai"), re.compile(r"tra\s+lai")),
            )
            if any(
                q_pat.search(q_folded) and quote_pat.search(prohibited_text)
                for q_pat, quote_pat in action_pairs
            ):
                return True if _is_prohibition_positive_ask(q_folded) else False

    segments = _split_clause_segments(quote_folded)
    for seg in segments:
        # A. Non-equivalence ("không được coi là", "không được xác định là", "không còn là").
        non_equiv = re.search(
            r"^(?P<lhs>.+?)\s+khong\s+(?:duoc\s+(?:coi|xac\s+dinh)|con)\s+la\s+(?P<rhs>.+)$",
            seg,
        )
        if non_equiv is not None:
            asks_equiv = bool(
                re.search(
                    r"(?:co\s+(?:duoc\s+|bi\s+)?(?:coi|xac\s+dinh)\s+la|"
                    r"co\s+con\s+la|la\s+su\s+dong\s+y\s+khong|"
                    r"la\s+mua\s*,?\s*ban[^?]{0,30}khong|"
                    r"la\s+du\s+lieu\s+ca\s+nhan\s+khong)",
                    q_folded,
                )
            )
            if asks_equiv:
                lhs = non_equiv.group("lhs")
                rhs = non_equiv.group("rhs")
                rhs_tokens = {
                    t
                    for t in re.findall(r"[a-z0-9]+", rhs)
                    if t not in _PROHIBITION_STOPWORDS and not t.isdigit()
                }
                q_all_tokens = set(re.findall(r"[a-z0-9]+", q_folded))
                if _has_strong_topical_overlap(q_folded, lhs) and (rhs_tokens & q_all_tokens):
                    return False
            continue

        # B. Non-application ("không áp dụng đối với ...").
        non_app = re.search(r"khong\s+ap\s+dung\s+doi\s+voi\s+(?P<target>.+)$", seg)
        if non_app is not None:
            asks_apply = bool(
                re.search(r"(?:co\s+ap\s+dung|ap\s+dung[^?]{0,60}?\bkhong)", q_folded)
            )
            asks_exempt_apply = bool(re.search(r"co\s+duoc\s+mien\s+ap\s+dung", q_folded))
            if (asks_apply or asks_exempt_apply) and _has_strong_topical_overlap(
                q_folded, non_app.group("target")
            ):
                return True if asks_exempt_apply else False
            continue

        # C. General statutory prohibition clauses (excluding numeric caps and exemptions).
        if re.search(
            r"khong\s+(?:duoc\s+(?:vuot\s+qua|lon\s+hon|thap\s+hon|nho\s+hon)|"
            r"phai\s+thuc\s+hien|can\s+(?:co\s+)?su\s+dong\s+y)",
            seg,
        ):
            continue

        prohib_match = re.search(
            r"(?:\b(?:khong\s+duoc(?:\s+phep)?|khong\s+cho\s+phep)\b"
            r"|^khong\s+(?:nghe\s+len|su\s+dung|cung\s+cap|ap\s+dung\s+viec\s+theo\s+doi)\b"
            r"|^(?:co\s+quan|to\s+chuc|ca\s+nhan)[^.;]{0,85}\bkhong\s+cung\s+cap\b)",
            seg,
        )
        if prohib_match is None:
            continue

        matched_verb = prohib_match.group(0)
        # Ensure we anchor `tail` at the "khong ..." verb rather than a leading subject prefix.
        khong_idx = matched_verb.rfind("khong ")
        verb_start = prohib_match.start() + max(khong_idx, 0)
        tail = seg[verb_start:]
        body_and_exc = re.split(r",\s*tru\s+(?:truong\s+hop\s+)?", tail, maxsplit=1)
        prohibited_body = body_and_exc[0]
        exception_tail = body_and_exc[1] if len(body_and_exc) > 1 else ""

        # Respect consent / written-request preconditions.
        consent_conditioned = bool(
            re.search(r"khi\s+(?:khong|chua)\s+co\s+su\s+dong\s+y", prohibited_body)
            or re.search(
                r"(?:co\s+su\s+dong\s+y|co\s+yeu\s+cau\s+bang\s+van\s+ban)", exception_tail
            )
        )
        if consent_conditioned and _query_states_consent_or_request_granted(q_folded):
            continue

        # Respect unlinked-wallet precondition (V76:Điều 24 khoản 3).
        if "khong lien ket" in prohibited_body:
            if not re.search(r"(?:chua|khong(?:\s+con)?)\s+lien\s+ket", q_folded):
                continue

        # Prevent RFID ("thẻ nhận dạng...") from colliding with L91:14 k6b ("tái nhận dạng").
        if (
            "tai nhan dang" in prohibited_body
            and "tai nhan dang" not in q_folded
            and "khu nhan dang" not in q_folded
        ):
            continue

        # Include subject context when the verb starts with "không cung cấp" / "không sử dụng".
        verb_only = matched_verb[max(khong_idx, 0) :]
        action_for_overlap = (
            seg.split(", tru ", 1)[0]
            if verb_only.startswith(("khong cung cap", "khong su dung"))
            else prohibited_body[len(verb_only) :].strip()
        )
        if not action_for_overlap:
            continue
        if _has_strong_topical_overlap(q_folded, action_for_overlap):
            return True if _is_prohibition_positive_ask(q_folded) else False

    return None


def _evaluate_direct_exemption(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate direct non-list exemptions (L91:Điều 21 k6, Điều 39 k1-k2, Điều 5 k4)."""
    if ", tru " in quote_folded or "bao gom:" in quote_folded:
        return None

    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt

    # L91:Điều 21 khoản 6 — competent state agencies exempt from processing DPIA.
    if (
        "co quan nha nuoc" in quote_folded
        and "khong phai thuc hien" in quote_folded
        and "danh gia tac dong" in quote_folded
    ):
        if "co quan nha nuoc" in q_folded and (
            "danh gia tac dong" in q_folded or "dieu 21" in q_folded
        ):
            if _NEGATED_COMPETENCE_RE.search(q_folded):
                return True if asks_obligation else False
            if asks_exempt:
                return True
            if asks_obligation:
                return False

    # L91:Điều 39 khoản 1 — Decree 13/2023 transition: no need to re-obtain consent/agreement.
    if "13/2023" in quote_folded and "khong phai xin dong y lai" in quote_folded:
        if ("13/2023" in q_folded or "nghi dinh 13" in q_folded) and re.search(
            r"(?:dong\s+y\s+lai|thoa\s+thuan\s+lai|tiep\s+tuc\s+thuc\s+hien)", q_folded
        ):
            negated_prior_consent = bool(_NEGATED_PRIOR_CONSENT_RE.search(q_folded))
            asks_continue = bool(re.search(r"tiep\s+tuc\s+thuc\s+hien", q_folded))
            if asks_exempt or (asks_continue and not asks_obligation):
                return False if negated_prior_consent else True
            if asks_obligation or re.search(r"co\s+can\s+xin", q_folded):
                return True if negated_prior_consent else False

    # L91:Điều 39 khoản 2 — Decree 13/2023 DPIA filings continue to be used without re-filing.
    if (
        "13/2023" in quote_folded
        and "tiep tuc duoc su dung va khong phai lap ho so" in quote_folded
    ):
        if (
            ("13/2023" in q_folded or "nghi dinh 13" in q_folded)
            and ("danh gia tac dong" in q_folded or "ho so" in q_folded)
            and "cap nhat" not in q_folded
        ):
            negated_prior_dpia = bool(_NEGATED_PRIOR_DPIA_RE.search(q_folded))
            asks_continue = bool(re.search(r"tiep\s+tuc(?:\s+duoc)?\s+su\s+dung", q_folded))
            if asks_exempt or (asks_continue and not asks_obligation):
                return False if negated_prior_dpia else True
            if asks_obligation or re.search(r"co\s+can\s+lap", q_folded):
                return True if negated_prior_dpia else False

    # L91:Điều 5 khoản 4 — no duplicate risk assessment under Data Law.
    if "khong phai thuc hien danh gia rui ro" in quote_folded:
        if "danh gia rui ro" in q_folded or "phap luat ve du lieu" in q_folded:
            if asks_exempt:
                return True
            if asks_obligation:
                return False

    return None


def _evaluate_without_consent_list(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate without-consent enumerated lists (L91:Điều 19 khoản 1, L91:Điều 32 khoản 1)."""
    if not re.search(r"(?:su\s+)?dong\s+y", q_folded):
        return None

    header_match = re.search(
        r"^(?P<head>.+?khong\s+can\s+(?:co\s+)?su\s+dong\s+y[^:]{0,120}?)"
        r"(?:bao\s+gom|trong\s+cac\s+truong\s+hop\s+sau\s+day)\s*:",
        quote_folded,
    )
    if header_match is None:
        return None

    asks_without_consent_allowed = bool(
        re.search(
            r"(?:khong\s+can\s+(?:co\s+)?(?:su\s+)?dong\s+y|"
            r"ma\s+khong\s+(?:can|co)\s+(?:su\s+)?dong\s+y|"
            r"duoc\s+mien\s+(?:xin\s+)?(?:su\s+)?dong\s+y)",
            q_folded,
        )
    )
    asks_consent_required = (not asks_without_consent_allowed) and bool(
        re.search(
            r"(?:co\s+can|can\s+phai|co\s+phai\s+(?:co|xin|duoc)|"
            r"co\s+bat\s+buoc\s+(?:phai\s+)?(?:co|xin))\s+(?:co\s+)?(?:su\s+)?dong\s+y",
            q_folded,
        )
    )
    if not asks_without_consent_allowed and not asks_consent_required:
        return None

    head = header_match.group("head")
    is_public_recording = "ghi am" in head or "ghi hinh" in head
    if is_public_recording:
        if not re.search(
            r"(?:ghi\s+am|ghi\s+hinh|noi\s+cong\s+cong|hoat\s+dong\s+cong\s+cong)", q_folded
        ):
            return None
        # Guard against harming honor/dignity/reputation (violates point b condition).
        harm_match = re.search(r"(?:lam\s+)?ton\s+hai\s+(?:den\s+)?danh\s+du", q_folded)
        if harm_match is not None:
            harm_prefix = q_folded[max(0, harm_match.start() - 20) : harm_match.start()]
            if not re.search(r"\bkhong\b", harm_prefix):
                return None

    body = quote_folded[header_match.end() :]
    point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
    if not point_matches:
        return None

    for idx, pm in enumerate(point_matches):
        start = pm.end()
        end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
        point_text = body[start:end].strip(" ;.")
        if re.fullmatch(
            r"(?:cac\s+)?truong\s+hop\s+khac\s+theo\s+quy\s+dinh\s+cua\s+phap\s+luat", point_text
        ):
            continue
        if _has_strong_topical_overlap(q_folded, point_text):
            return True if asks_without_consent_allowed else False

    return None


def _evaluate_permitted_list_or_option(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate permitted-use lists (V76:25 k2, 27 k3, L91:16 k2) and user-choice clauses."""
    # A. Enumerated permitted-use lists ("được sử dụng ... để:", "chỉ được sử dụng vào việc:",
    #    "chỉ được công khai trong các trường hợp sau đây:").
    header_match = re.search(
        r"^(?P<head>.+?)(?P<verb>(?:chi\s+)?duoc\s+"
        r"(?:su\s+dung[^:]{0,50}?(?:de|vao\s+viec)|cong\s+khai\s+trong\s+cac\s+truong\s+hop\s+sau\s+day))\s*:",
        quote_folded,
    )
    if header_match is not None:
        head = header_match.group("head")
        verb = header_match.group("verb")
        subject_ok = False
        if "tai khoan dam bao thanh toan" in head:
            subject_ok = "dam bao thanh toan" in q_folded or "tai khoan dam bao" in q_folded
        elif "cong khai" in verb:
            subject_ok = "cong khai" in q_folded
        elif "vi dien tu" in head:
            subject_ok = "vi dien tu" in q_folded and "tien mat" not in q_folded
        if subject_ok:
            body = quote_folded[header_match.end() :]
            point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
            for idx, pm in enumerate(point_matches):
                start = pm.end()
                end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
                point_text = body[start:end].strip(" ;.")
                if "khi co su dong y" in point_text and re.search(
                    r"(?:chua|khong)\s+co\s+(?:su\s+)?dong\s+y", q_folded
                ):
                    continue
                compare_text = point_text
                if "tai khoan dam bao thanh toan" in head:
                    compare_text = re.sub(r"\bdam\s+bao\b", " ", compare_text)
                if _has_strong_topical_overlap(q_folded, compare_text):
                    return False if _is_prohibition_positive_ask(q_folded) else True

    # B. Social media user-choice clauses (L91:Điều 29 khoản 3-4).
    if "cung cap lua chon" in quote_folded:
        if "cookies" in quote_folded and ("cookies" in q_folded or "tep du lieu" in q_folded):
            return False if _is_prohibition_positive_ask(q_folded) else True
        if "khong theo doi" in quote_folded:
            if "khong theo doi" in q_folded or "tu choi theo doi" in q_folded:
                return False if _is_prohibition_positive_ask(q_folded) else True
            if (
                "theo doi" in q_folded
                and re.search(
                    r"(?:mang\s+xa\s+hoi|truyen\s+thong\s+truc\s+tuyen|dieu\s+29)", q_folded
                )
                and re.search(r"(?:chua|khong)\s+co\s+(?:su\s+)?dong\s+y", q_folded)
            ):
                return True if _is_prohibition_positive_ask(q_folded) else False

    # C. Explicit affirmative linking / encrypted-data status rules (V76:24 k6, L91:12 k1).
    if "duoc lien ket vi dien tu voi mot hoac nhieu tai khoan" in quote_folded:
        if (
            "lien ket" in q_folded
            and "nhieu" in q_folded
            and ("tai khoan" in q_folded or "the ghi no" in q_folded)
        ):
            return False if _is_prohibition_positive_ask(q_folded) else True

    if "du lieu ca nhan sau khi duoc ma hoa van la du lieu ca nhan" in quote_folded:
        if "ma hoa" in q_folded and re.search(
            r"(?:co\s+con\s+la|van\s+la|co\s+la)\s+du\s+lieu", q_folded
        ):
            return True

    return None


def _evaluate_enumerated_inclusion(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate whether a queried item appears in a statutory 'gồm: ...' inclusion list."""
    if re.search(r"khong\s+phai\s+thuc\s+hien", quote_folded):
        return None
    list_match = re.search(
        r"(?:giao\s+dich\s+thanh\s+toan|bao)\s*gom\s*:\s*([^.]+?)(?:;\s*nhung\b|$)",
        quote_folded,
    )
    if list_match is None:
        return None

    query_item_match = re.search(
        r"(?:bao\s+gom|thuoc\s+nhom(?:\s+(?:giao\s+dich|thanh\s+toan))?)\s+([^?.,;]+)",
        q_folded,
    )
    if query_item_match is None:
        return None

    item_phrase = re.sub(r"\b(?:hay\s+khong|khong)\s*$", "", query_item_match.group(1)).strip()
    q_item_tokens = _polarity_tokens(item_phrase)
    if not q_item_tokens:
        return None

    entries = [part.strip() for part in list_match.group(1).split(";") if part.strip()]
    for entry in entries:
        entry_tokens = _polarity_tokens(entry)
        overlap = q_item_tokens & entry_tokens
        if not overlap:
            continue
        if len(q_item_tokens) == 1 and overlap == q_item_tokens:
            return True
        if len(overlap) >= 2 and (len(overlap) / len(q_item_tokens)) >= 0.6:
            return True

    if len(q_item_tokens) >= 2:
        return False
    return None


def _evaluate_exemption_list(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate enumerated exemption lists ('Các trường hợp không phải thực hiện ... bao gồm:')."""
    header_match = re.search(
        r"(?:cac\s+truong\s+hop\s+)?khong\s+phai\s+thuc\s+hien\s+([^:]{1,120}?)\s+bao\s+gom\s*:",
        quote_folded,
    )
    if header_match is None:
        return None

    header_text = header_match.group(1)
    if "xuyen bien gioi" in header_text and not re.search(
        r"(?:xuyen\s+bien\s+gioi|ra\s+nuoc\s+ngoai|dien\s+toan\s+dam\s+may|tu\s+chuyen|dieu\s+20)",
        q_folded,
    ):
        return None

    header_tokens = _polarity_tokens(header_text)
    body = quote_folded[header_match.end() :]
    point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
    if not point_matches:
        return None

    q_tokens = _polarity_tokens(q_folded)
    matched_point_text: str | None = None
    for idx, pm in enumerate(point_matches):
        start = pm.end()
        end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
        point_text = body[start:end].strip(" ;.")
        if "cac truong hop khac theo quy dinh cua chinh phu" in point_text:
            continue
        point_tokens = _polarity_tokens(point_text)
        distinctive = point_tokens - header_tokens
        if not distinctive:
            distinctive = point_tokens
        overlap = distinctive & q_tokens
        if len(overlap) >= 3 and (len(overlap) / len(distinctive)) >= 0.55:
            matched_point_text = point_text
            break

    if matched_point_text is None:
        return None

    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt

    if "co tham quyen" in matched_point_text and _NEGATED_COMPETENCE_RE.search(q_folded):
        return True if asks_obligation else False

    if asks_exempt:
        return True
    if asks_obligation:
        return False
    return True


def _evaluate_exemption_with_carveout(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate exemption rules with ', trừ ...' carve-outs (e.g. L91 Điều 38 khoản 2-3)."""
    carve_match = re.search(
        r"^(?P<base>.+?),\s*tru\s+(?P<carveout>.+)$",
        quote_folded,
    )
    if carve_match is None:
        return None

    base = carve_match.group("base")
    carveout = carve_match.group("carveout")
    if not re.search(r"(?:khong\s+phai\s+thuc\s+hien|duoc\s+quyen\s+lua\s+chon)", base):
        return None

    # Require a specific entity class covered by the base rule (not generic "doanh nghiệp").
    entity_classes = (
        "doanh nghiep sieu nho",
        "ho kinh doanh",
        "doanh nghiep nho",
        "doanh nghiep khoi nghiep",
    )
    covered_entities = [ent for ent in entity_classes if ent in base]
    if not covered_entities or not any(ent in q_folded for ent in covered_entities):
        return None

    carveout_checks: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
        (
            re.compile(r"kinh\s+doanh\s+dich\s+vu\s+xu\s+ly\s+du\s+lieu"),
            re.compile(r"kinh\s+doanh\s+dich\s+vu\s+xu\s+ly\s+du\s+lieu"),
        ),
        (
            re.compile(r"truc\s+tiep\s+xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+nhay\s+cam"),
            re.compile(
                r"(?:(?:truc\s+tiep\s+)?xu\s+ly\s+)?du\s+lieu\s+(?:ca\s+nhan\s+)?nhay\s+cam"
            ),
        ),
        (
            re.compile(r"xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+cua\s+so\s+luong\s+lon"),
            re.compile(r"(?:xu\s+ly\s+du\s+lieu[^?.,;]{0,35})?so\s+luong\s+lon"),
        ),
    )

    active_carveouts = [
        (c_pat, q_pat) for c_pat, q_pat in carveout_checks if c_pat.search(carveout)
    ]
    if not active_carveouts:
        return None

    carveout_triggered = False
    negated_count = 0
    for _c_pat, q_pat in active_carveouts:
        match = q_pat.search(q_folded)
        if match is not None:
            # Inspect the same clause immediately before the match to detect local or shared
            # negation (e.g. "không thuộc diện ...", "không xử lý ... hay số lượng lớn"),
            # while resetting negation after contrastive pivots ("nhưng", "song", "vẫn").
            clause_start = max(
                q_folded.rfind(".", 0, match.start()),
                q_folded.rfind(";", 0, match.start()),
                q_folded.rfind("?", 0, match.start()),
            )
            window_start = max(clause_start + 1, match.start() - 75)
            prefix = q_folded[window_start : match.start()]
            pivot = None
            for piv_match in re.finditer(r"\b(?:nhung|song|tuy\s+nhien|van|ma\s+lai)\b", prefix):
                pivot = piv_match
            effective_prefix = prefix[pivot.end() :] if pivot is not None else prefix
            if re.search(r"\b(?:khong|chua)\b", effective_prefix):
                negated_count += 1
            else:
                carveout_triggered = True
                break

    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt

    if carveout_triggered:
        return True if asks_obligation else False
    if negated_count == len(active_carveouts):
        return False if asks_obligation else True
    if _ORDINARY_NON_CARVEOUT_RE.search(q_folded):
        return False if asks_obligation else True
    return None


def normalize_polarity_query(query: str) -> str:
    """Normalize Vietnamese and mixed-language polarity queries onto ASCII-folded text."""
    expanded_q = unicodedata.normalize("NFC", query)
    for pattern, repl in _POLARITY_EN_EXPANSIONS:
        expanded_q = pattern.sub(repl, expanded_q)
    q_folded = _normalize_whitespace(_strip_diacritics(expanded_q))
    syn_additions: list[str] = []
    for trig_re, guard, extra in _POLARITY_VN_SYNONYMS:
        if trig_re.search(q_folded) and guard not in q_folded:
            syn_additions.append(extra)
    if syn_additions:
        q_folded = f"{q_folded} {' '.join(syn_additions)}"
    return q_folded


def evaluate_legal_condition_polarity(
    query: str,
    passage_ref: str,
    quote: str,
) -> bool | None:
    """Deterministically evaluate boolean inclusion vs carve-out polarity from a legal quote.

    Returns ``True``/``False`` only when the quote explicitly grounds a boolean statutory rule
    for the queried condition, and ``None`` when non-boolean or premises are missing.
    """
    if not query.strip() or not quote.strip():
        return None

    q_folded = normalize_polarity_query(query)
    ref_folded = _normalize_whitespace(_strip_diacritics(passage_ref))
    quote_folded = _normalize_whitespace(_strip_diacritics(quote))

    if not _BOOLEAN_QUERY_CUE_RE.search(q_folded):
        return None

    # 1. Article-level prohibited acts (e.g. L91:Điều 7).
    art_prohibited = _evaluate_article_prohibited_acts(q_folded, ref_folded, quote_folded)
    if art_prohibited is not None:
        return art_prohibited

    # 2. Explicit statutory prohibition / non-equivalence / non-application clauses.
    prohibition = _evaluate_prohibition_clause(q_folded, quote_folded)
    if prohibition is not None:
        return prohibition

    # 3. Direct non-list exemptions (e.g. L91:Điều 21 khoản 6, Điều 39, Điều 5 khoản 4).
    direct_exemption = _evaluate_direct_exemption(q_folded, quote_folded)
    if direct_exemption is not None:
        return direct_exemption

    # 4. Without-consent enumerated lists (L91:Điều 19 khoản 1, L91:Điều 32 khoản 1).
    without_consent = _evaluate_without_consent_list(q_folded, quote_folded)
    if without_consent is not None:
        return without_consent

    # 5. Enumerated exemption list (e.g. L91:Điều 20 khoản 6).
    exemption_list = _evaluate_exemption_list(q_folded, quote_folded)
    if exemption_list is not None:
        return exemption_list

    # 6. Base exemption with explicit ', trừ ...' carve-out (e.g. L91:Điều 38 khoản 2-3).
    carveout = _evaluate_exemption_with_carveout(q_folded, quote_folded)
    if carveout is not None:
        return carveout

    # 7. Enumerated inclusion list (e.g. V76:Điều 26 khoản 3).
    inclusion = _evaluate_enumerated_inclusion(q_folded, quote_folded)
    if inclusion is not None:
        return inclusion

    # 8. Permitted-use lists and user-choice / affirmative status rules.
    permitted = _evaluate_permitted_list_or_option(q_folded, quote_folded)
    if permitted is not None:
        return permitted

    return None


__all__ = [
    "evaluate_legal_condition_polarity",
    "extract_legal_spans",
    "normalize_polarity_query",
]
