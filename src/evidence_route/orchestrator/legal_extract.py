"""Deterministic numeric/date span extractor and condition-polarity evaluator for legal quotes."""

from __future__ import annotations

import re
import unicodedata

from evidence_route.legal.extract import extract_legal_spans
from evidence_route.legal.extract_patterns import (
    _BOOLEAN_QUERY_CUE_RE,
    _EXEMPT_QUERY_POLARITY_RE,
    _NEGATED_COMPETENCE_RE,
    _OBLIGATION_QUERY_POLARITY_RE,
    _ORDINARY_NON_CARVEOUT_RE,
    _POLARITY_EN_EXPANSIONS,
    _POLARITY_VN_SYNONYMS,
)
from evidence_route.legal.polarity import (
    _evaluate_direct_exemption,
    _evaluate_enumerated_inclusion,
    _evaluate_without_consent_list,
)
from evidence_route.legal.polarity_rules import (
    _evaluate_article_prohibited_acts,
    _evaluate_permitted_list_or_option,
    _evaluate_prohibition_clause,
    _polarity_tokens,
)
from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace

_strip_diacritics = fold_ascii
_normalize_whitespace = normalize_whitespace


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
