"""Condition-polarity evaluation for Vietnamese legal exemption and inclusion clauses."""

from __future__ import annotations

import re

from evidence_route.legal.extract_patterns import (
    _EXEMPT_QUERY_POLARITY_RE,
    _NEGATED_COMPETENCE_RE,
    _NEGATED_PRIOR_CONSENT_RE,
    _NEGATED_PRIOR_DPIA_RE,
    _OBLIGATION_QUERY_POLARITY_RE,
)
from evidence_route.legal.polarity_rules import (
    _has_strong_topical_overlap,
    _polarity_tokens,
)


def _evaluate_state_agency_dpia_exemption(
    q_folded: str,
    quote_folded: str,
    *,
    asks_exempt: bool,
    asks_obligation: bool,
) -> bool | None:
    if not (
        "co quan nha nuoc" in quote_folded
        and "khong phai thuc hien" in quote_folded
        and "danh gia tac dong" in quote_folded
        and "co quan nha nuoc" in q_folded
        and ("danh gia tac dong" in q_folded or "dieu 21" in q_folded)
    ):
        return None
    if _NEGATED_COMPETENCE_RE.search(q_folded):
        return True if asks_obligation else False
    if asks_exempt:
        return True
    return False if asks_obligation else None


def _evaluate_decree13_consent_transition(
    q_folded: str,
    quote_folded: str,
    *,
    asks_exempt: bool,
    asks_obligation: bool,
) -> bool | None:
    if not (
        "13/2023" in quote_folded
        and "khong phai xin dong y lai" in quote_folded
        and ("13/2023" in q_folded or "nghi dinh 13" in q_folded)
        and re.search(r"(?:dong\s+y\s+lai|thoa\s+thuan\s+lai|tiep\s+tuc\s+thuc\s+hien)", q_folded)
    ):
        return None
    negated_prior_consent = bool(_NEGATED_PRIOR_CONSENT_RE.search(q_folded))
    asks_continue = bool(re.search(r"tiep\s+tuc\s+thuc\s+hien", q_folded))
    if asks_exempt or (asks_continue and not asks_obligation):
        return False if negated_prior_consent else True
    if asks_obligation or re.search(r"co\s+can\s+xin", q_folded):
        return True if negated_prior_consent else False
    return None


def _evaluate_decree13_dpia_transition(
    q_folded: str,
    quote_folded: str,
    *,
    asks_exempt: bool,
    asks_obligation: bool,
) -> bool | None:
    if not (
        "13/2023" in quote_folded
        and "tiep tuc duoc su dung va khong phai lap ho so" in quote_folded
        and ("13/2023" in q_folded or "nghi dinh 13" in q_folded)
        and ("danh gia tac dong" in q_folded or "ho so" in q_folded)
        and "cap nhat" not in q_folded
    ):
        return None
    negated_prior_dpia = bool(_NEGATED_PRIOR_DPIA_RE.search(q_folded))
    asks_continue = bool(re.search(r"tiep\s+tuc(?:\s+duoc)?\s+su\s+dung", q_folded))
    if asks_exempt or (asks_continue and not asks_obligation):
        return False if negated_prior_dpia else True
    if asks_obligation or re.search(r"co\s+can\s+lap", q_folded):
        return True if negated_prior_dpia else False
    return None


def _evaluate_data_law_risk_exemption(
    q_folded: str,
    quote_folded: str,
    *,
    asks_exempt: bool,
    asks_obligation: bool,
) -> bool | None:
    if "khong phai thuc hien danh gia rui ro" not in quote_folded:
        return None
    if "danh gia rui ro" not in q_folded and "phap luat ve du lieu" not in q_folded:
        return None
    if asks_exempt:
        return True
    return False if asks_obligation else None


def _evaluate_direct_exemption(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate direct non-list exemptions (L91:Điều 21 k6, Điều 39 k1-k2, Điều 5 k4)."""
    if ", tru " in quote_folded or "bao gom:" in quote_folded:
        return None
    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt
    for evaluator in (
        _evaluate_state_agency_dpia_exemption,
        _evaluate_decree13_consent_transition,
        _evaluate_decree13_dpia_transition,
        _evaluate_data_law_risk_exemption,
    ):
        verdict = evaluator(
            q_folded, quote_folded, asks_exempt=asks_exempt, asks_obligation=asks_obligation
        )
        if verdict is not None:
            return verdict
    return None


def _without_consent_query_mode(q_folded: str) -> bool | None:
    """Return True if asking whether without-consent is allowed, False if asking if required."""
    if re.search(
        r"(?:khong\s+can\s+(?:co\s+)?(?:su\s+)?dong\s+y|"
        r"ma\s+khong\s+(?:can|co)\s+(?:su\s+)?dong\s+y|"
        r"duoc\s+mien\s+(?:xin\s+)?(?:su\s+)?dong\s+y)",
        q_folded,
    ):
        return True
    if re.search(
        r"(?:co\s+can|can\s+phai|co\s+phai\s+(?:co|xin|duoc)|"
        r"co\s+bat\s+buoc\s+(?:phai\s+)?(?:co|xin))\s+(?:co\s+)?(?:su\s+)?dong\s+y",
        q_folded,
    ):
        return False
    return None


def _public_recording_guard_blocks(head: str, q_folded: str) -> bool:
    if "ghi am" not in head and "ghi hinh" not in head:
        return False
    if not re.search(
        r"(?:ghi\s+am|ghi\s+hinh|noi\s+cong\s+cong|hoat\s+dong\s+cong\s+cong)", q_folded
    ):
        return True
    harm_match = re.search(r"(?:lam\s+)?ton\s+hai\s+(?:den\s+)?danh\s+du", q_folded)
    if harm_match is None:
        return False
    harm_prefix = q_folded[max(0, harm_match.start() - 20) : harm_match.start()]
    return not bool(re.search(r"\bkhong\b", harm_prefix))


def _evaluate_without_consent_list(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate without-consent enumerated lists (L91:Điều 19 khoản 1, L91:Điều 32 khoản 1)."""
    if not re.search(r"(?:su\s+)?dong\s+y", q_folded):
        return None
    header_match = re.search(
        r"^(?P<head>.+?khong\s+can\s+(?:co\s+)?su\s+dong\s+y[^:]{0,120}?)"
        r"(?:bao\s+gom|trong\s+cac\s+truong\s+hop\s+sau\s+day)\s*:",
        quote_folded,
    )
    asks_without_consent = _without_consent_query_mode(q_folded)
    if header_match is None or asks_without_consent is None:
        return None
    if _public_recording_guard_blocks(header_match.group("head"), q_folded):
        return None

    body = quote_folded[header_match.end() :]
    point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
    for idx, pm in enumerate(point_matches):
        end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
        point_text = body[pm.end() : end].strip(" ;.")
        if re.fullmatch(
            r"(?:cac\s+)?truong\s+hop\s+khac\s+theo\s+quy\s+dinh\s+cua\s+phap\s+luat", point_text
        ):
            continue
        if _has_strong_topical_overlap(q_folded, point_text):
            return asks_without_consent
    return None


def _matches_inclusion_entry(q_item_tokens: set[str], entries: list[str]) -> bool:
    for entry in entries:
        overlap = q_item_tokens & _polarity_tokens(entry)
        if not overlap:
            continue
        if len(q_item_tokens) == 1 and overlap == q_item_tokens:
            return True
        if len(overlap) >= 2 and (len(overlap) / len(q_item_tokens)) >= 0.6:
            return True
    return False


def _evaluate_enumerated_inclusion(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate whether a queried item appears in a statutory 'gồm: ...' inclusion list."""
    if re.search(r"khong\s+phai\s+thuc\s+hien", quote_folded):
        return None
    list_match = re.search(
        r"(?:giao\s+dich\s+thanh\s+toan|bao)\s*gom\s*:\s*([^.]+?)(?:;\s*nhung\b|$)",
        quote_folded,
    )
    query_item_match = re.search(
        r"(?:bao\s+gom|thuoc\s+nhom(?:\s+(?:giao\s+dich|thanh\s+toan))?)\s+([^?.,;]+)",
        q_folded,
    )
    if list_match is None or query_item_match is None:
        return None

    item_phrase = re.sub(r"\b(?:hay\s+khong|khong)\s*$", "", query_item_match.group(1)).strip()
    q_item_tokens = _polarity_tokens(item_phrase)
    if not q_item_tokens:
        return None

    entries = [part.strip() for part in list_match.group(1).split(";") if part.strip()]
    if _matches_inclusion_entry(q_item_tokens, entries):
        return True
    return False if len(q_item_tokens) >= 2 else None
