"""Condition-polarity evaluation for Vietnamese legal exemption and inclusion clauses."""

from __future__ import annotations

import re
import unicodedata

from evidence_route.legal.extract_patterns import (
    _BOOLEAN_QUERY_CUE_RE,
    _EXEMPT_QUERY_POLARITY_RE,
    _NEGATED_COMPETENCE_RE,
    _NEGATED_PRIOR_CONSENT_RE,
    _NEGATED_PRIOR_DPIA_RE,
    _OBLIGATION_QUERY_POLARITY_RE,
    _ORDINARY_NON_CARVEOUT_RE,
    _POLARITY_EN_EXPANSIONS,
    _POLARITY_VN_SYNONYMS,
)
from evidence_route.legal.polarity_rules import (
    _evaluate_article_prohibited_acts,
    _evaluate_permitted_list_or_option,
    _evaluate_prohibition_clause,
    _has_strong_topical_overlap,
    _polarity_tokens,
)
from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace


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


def _find_matching_exemption_point(
    q_tokens: set[str],
    header_tokens: set[str],
    body: str,
) -> str | None:
    point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
    for idx, pm in enumerate(point_matches):
        end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
        point_text = body[pm.end() : end].strip(" ;.")
        if "cac truong hop khac theo quy dinh cua chinh phu" in point_text:
            continue
        point_tokens = _polarity_tokens(point_text)
        distinctive = (point_tokens - header_tokens) or point_tokens
        overlap = distinctive & q_tokens
        if len(overlap) >= 3 and (len(overlap) / len(distinctive)) >= 0.55:
            return point_text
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

    matched_point = _find_matching_exemption_point(
        _polarity_tokens(q_folded),
        _polarity_tokens(header_text),
        quote_folded[header_match.end() :],
    )
    if matched_point is None:
        return None

    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt
    if "co tham quyen" in matched_point and _NEGATED_COMPETENCE_RE.search(q_folded):
        return True if asks_obligation else False
    return False if asks_obligation else True


_CARVEOUT_ENTITY_CLASSES: tuple[str, ...] = (
    "doanh nghiep sieu nho",
    "ho kinh doanh",
    "doanh nghiep nho",
    "doanh nghiep khoi nghiep",
)

_CARVEOUT_CHECKS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"kinh\s+doanh\s+dich\s+vu\s+xu\s+ly\s+du\s+lieu"),
        re.compile(r"kinh\s+doanh\s+dich\s+vu\s+xu\s+ly\s+du\s+lieu"),
    ),
    (
        re.compile(r"truc\s+tiep\s+xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+nhay\s+cam"),
        re.compile(r"(?:(?:truc\s+tiep\s+)?xu\s+ly\s+)?du\s+lieu\s+(?:ca\s+nhan\s+)?nhay\s+cam"),
    ),
    (
        re.compile(r"xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+cua\s+so\s+luong\s+lon"),
        re.compile(r"(?:xu\s+ly\s+du\s+lieu[^?.,;]{0,35})?so\s+luong\s+lon"),
    ),
)


def _inspect_carveout_triggers(
    q_folded: str,
    active_carveouts: list[tuple[re.Pattern[str], re.Pattern[str]]],
) -> tuple[bool, int]:
    negated_count = 0
    for _c_pat, q_pat in active_carveouts:
        match = q_pat.search(q_folded)
        if match is None:
            continue
        clause_start = max(
            q_folded.rfind(".", 0, match.start()),
            q_folded.rfind(";", 0, match.start()),
            q_folded.rfind("?", 0, match.start()),
        )
        prefix = q_folded[max(clause_start + 1, match.start() - 75) : match.start()]
        pivot = None
        for piv_match in re.finditer(r"\b(?:nhung|song|tuy\s+nhien|van|ma\s+lai)\b", prefix):
            pivot = piv_match
        effective_prefix = prefix[pivot.end() :] if pivot is not None else prefix
        if re.search(r"\b(?:khong|chua)\b", effective_prefix):
            negated_count += 1
        else:
            return True, negated_count
    return False, negated_count


def _evaluate_exemption_with_carveout(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate exemption rules with ', trừ ...' carve-outs (e.g. L91 Điều 38 khoản 2-3)."""
    carve_match = re.search(r"^(?P<base>.+?),\s*tru\s+(?P<carveout>.+)$", quote_folded)
    if carve_match is None:
        return None
    base, carveout = carve_match.group("base"), carve_match.group("carveout")
    if not re.search(r"(?:khong\s+phai\s+thuc\s+hien|duoc\s+quyen\s+lua\s+chon)", base):
        return None
    covered = [ent for ent in _CARVEOUT_ENTITY_CLASSES if ent in base]
    active = [(c_pat, q_pat) for c_pat, q_pat in _CARVEOUT_CHECKS if c_pat.search(carveout)]
    if not covered or not any(ent in q_folded for ent in covered) or not active:
        return None

    carveout_triggered, negated_count = _inspect_carveout_triggers(q_folded, active)
    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt
    if carveout_triggered:
        return True if asks_obligation else False
    if negated_count == len(active) or _ORDINARY_NON_CARVEOUT_RE.search(q_folded):
        return False if asks_obligation else True
    return None


def normalize_polarity_query(query: str) -> str:
    """Normalize Vietnamese and mixed-language polarity queries onto ASCII-folded text."""
    expanded_q = unicodedata.normalize("NFC", query)
    for pattern, repl in _POLARITY_EN_EXPANSIONS:
        expanded_q = pattern.sub(repl, expanded_q)
    q_folded = normalize_whitespace(fold_ascii(expanded_q))
    syn_additions = [
        extra
        for trig_re, guard, extra in _POLARITY_VN_SYNONYMS
        if trig_re.search(q_folded) and guard not in q_folded
    ]
    if syn_additions:
        q_folded = f"{q_folded} {' '.join(syn_additions)}"
    return q_folded


_POLARITY_EVALUATORS = (
    _evaluate_prohibition_clause,
    _evaluate_direct_exemption,
    _evaluate_without_consent_list,
    _evaluate_exemption_list,
    _evaluate_exemption_with_carveout,
    _evaluate_enumerated_inclusion,
    _evaluate_permitted_list_or_option,
)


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
    if not _BOOLEAN_QUERY_CUE_RE.search(q_folded):
        return None

    ref_folded = normalize_whitespace(fold_ascii(passage_ref))
    quote_folded = normalize_whitespace(fold_ascii(quote))
    art_prohibited = _evaluate_article_prohibited_acts(q_folded, ref_folded, quote_folded)
    if art_prohibited is not None:
        return art_prohibited

    for evaluator in _POLARITY_EVALUATORS:
        verdict = evaluator(q_folded, quote_folded)
        if verdict is not None:
            return verdict
    return None


__all__ = [
    "evaluate_legal_condition_polarity",
    "normalize_polarity_query",
]
