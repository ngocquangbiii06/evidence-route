"""Legal subclause segmentation, cross-reference masking, and evidence formatting."""

from __future__ import annotations

import re
from collections.abc import Sequence

from eval._grade_parts.legal_refs import (
    _POINT_MENTION_RE,
    _match_article_ref,
    _parse_article_points,
)
from eval._grade_parts.models import (
    _DOC_ALIASES,
    _fold_keep_d_bar,
    _normalize_text,
    _strip_diacritics,
)
from eval._grade_parts.values import (
    _BOOL_EXPLICIT_FALSE_RE,
    _BOOL_EXPLICIT_TRUE_RE,
    _BOOL_FALSE_PATTERNS,
    _BOOL_TRUE_PATTERNS,
    _extract_numbers,
)
from evidence_route.contracts import EvidenceItem

_DIEU_NUM_RE = re.compile(r"\bdieu\s+(\d+)\b")
_KHOAN_NUM_RE = re.compile(r"\bkhoan\s+(\d+(?:\s*(?:[-–,&]|va)\s*\d+)*)\b")
_CLAUSE_PREFIX_NUM_RE = re.compile(r"(?:^|:\s*)\d+\Z")
_SEMICOLON_NON_POINT_RE = re.compile(r";(?!\s*[a-zđ]\)\s)", re.IGNORECASE)
_LEGAL_CONJ_RE = re.compile(r"\s+(?:và|còn|nhưng|trong\s+khi)\s+", re.IGNORECASE)
_INTERNAL_LEGAL_XREF_FOLDED_RE = re.compile(
    r"(?:"
    r"(?:(?:dap\s+ung|thuc\s+hien|neu|theo)\s+)?(?:quy\s+dinh\s+)?(?:tai\s+)?"
    r"(?:dieu\s+\d+\s*(?:,\s*|va\s+))*"
    r"(?:diem\s+[a-z0-9]+(?:\s*(?:,|va)\s*[a-z0-9]+)*\s+)?"
    r"(?:khoan\s+\d+(?:\s*(?:,|va)\s*\d+)*\s+)?"
    r"dieu\s+\d+\s+(?:cua\s+)?(?:thong\s+tu\s+nay|luat\s+nay|nghi\s+dinh\s+nay|"
    r"nghi\s+dinh\s+(?:so\s+)?\d+/\d+(?:/[a-z0-9-]+)?)"
    r"|(?:(?:dap\s+ung|thuc\s+hien|neu|theo)\s+)?(?:quy\s+dinh\s+)?tai\s+"
    r"(?:diem\s+[a-z0-9]+(?:\s*(?:,|va)\s*[a-z0-9]+)*\s+)?"
    r"(?:khoan\s+\d+(?:\s*(?:,|va)\s*\d+)*\s+)?dieu\s+nay"
    r")"
)


def _format_legal_ev_text(seg_evs: Sequence[EvidenceItem]) -> str:
    parts: list[str] = []
    for ev in seg_evs:
        if isinstance(ev.quote, str) and ev.quote.strip():
            parts.append(ev.quote.strip())
        if ev.value is not None:
            if ev.unit and ev.unit.strip():
                unit_clean = ev.unit.strip()
                if unit_clean.lower() == "day_of_month":
                    parts.append(f"ngày {ev.value}")
                else:
                    parts.append(f"{ev.value} {unit_clean.replace('_', ' ')}")
            else:
                parts.append(str(ev.value))
    return "\n".join(parts)


def _mask_internal_legal_xrefs(sub: str) -> tuple[str, str, bool]:
    norm = _normalize_text(sub)
    dbar = _fold_keep_d_bar(norm)
    folded = _strip_diacritics(norm)
    spans = [m.span() for m in _INTERNAL_LEGAL_XREF_FOLDED_RE.finditer(folded)]
    if not spans:
        return dbar, folded, False
    dbar_chars = list(dbar)
    folded_chars = list(folded)
    for start, end in spans:
        for pos in range(start, end):
            dbar_chars[pos] = " "
            folded_chars[pos] = " "
    return "".join(dbar_chars), "".join(folded_chars), True


def _extract_sub_doc_alias(norm_sub: str, folded_sub: str) -> str | None:
    for doc_key, aliases in _DOC_ALIASES.items():
        if any(alias in norm_sub or alias in folded_sub for alias in aliases):
            return doc_key
    return None


def _has_legal_fact_payload(text: str) -> bool:
    if _extract_numbers(text):
        return True
    norm = _normalize_text(text)
    if _BOOL_EXPLICIT_TRUE_RE.search(norm) or _BOOL_EXPLICIT_FALSE_RE.search(norm):
        return True
    return any(pat.search(norm) for pat in (*_BOOL_FALSE_PATTERNS, *_BOOL_TRUE_PATTERNS))


def _has_unmasked_legal_ref(text: str) -> bool:
    masked_dbar, masked_folded, _ = _mask_internal_legal_xrefs(text)
    return bool(
        _DIEU_NUM_RE.search(masked_folded)
        or _KHOAN_NUM_RE.search(masked_folded)
        or _POINT_MENTION_RE.search(masked_dbar)
    )


def _step_delim_stack(ch: str, delims: list[str]) -> bool:
    if ch in "([":
        delims.append(ch)
        return True
    if ch == ")":
        if delims:
            delims.pop()
        return True
    if ch == "]":
        if delims and delims[-1] == "[":
            delims.pop()
        return True
    return False


def _match_conjunction_sep(chunk: str, idx: int) -> tuple[str, int] | None:
    length = len(chunk)
    if chunk[idx] == ",":
        prev_ch = chunk[idx - 1] if idx > 0 else ""
        next_ch = chunk[idx + 1] if idx + 1 < length else ""
        if not (prev_ch.isdigit() and next_ch.isdigit()):
            nxt = idx + 1
            while nxt < length and chunk[nxt].isspace():
                nxt += 1
            return ", ", nxt
    conj_match = _LEGAL_CONJ_RE.match(chunk, idx)
    if conj_match is not None:
        return conj_match.group(0), conj_match.end()
    return None


def _tokenize_legal_conjunctions(chunk: str) -> list[tuple[str, str]]:
    pieces_and_seps: list[tuple[str, str]] = []
    delims: list[str] = []
    buf: list[str] = []
    pending_sep = ""
    idx = 0
    length = len(chunk)

    while idx < length:
        ch = chunk[idx]
        if _step_delim_stack(ch, delims):
            buf.append(ch)
            idx += 1
            continue
        if not delims:
            sep_hit = _match_conjunction_sep(chunk, idx)
            if sep_hit is not None:
                pieces_and_seps.append((pending_sep, "".join(buf).strip()))
                pending_sep, idx = sep_hit
                buf = []
                continue
        buf.append(ch)
        idx += 1

    tail = "".join(buf).strip()
    if tail:
        pieces_and_seps.append((pending_sep, tail))
    return [(sep, part) for sep, part in pieces_and_seps if part]


def _split_legal_clause_conjunctions(chunk: str) -> list[str]:
    """Split on ',' or 'và'/'còn'/'trong khi' when both sides carry ref and payload."""
    non_empty = _tokenize_legal_conjunctions(chunk)
    if len(non_empty) <= 1:
        return [chunk]

    merged: list[str] = [non_empty[0][1]]
    for idx_piece, (sep, piece) in enumerate(non_empty[1:], start=1):
        left = merged[-1]
        tail_from_piece = " ".join(part for _, part in non_empty[idx_piece:])
        if (
            _has_unmasked_legal_ref(left)
            and _has_legal_fact_payload(left)
            and _has_unmasked_legal_ref(piece)
            and (_has_legal_fact_payload(piece) or _has_legal_fact_payload(tail_from_piece))
        ):
            merged.append(piece)
        else:
            merged[-1] = f"{left}{sep}{piece}"
    return merged


def _split_legal_subclauses(text: str) -> list[str]:
    """Split legal text on ';', '. ' (outside ': 2. '), and bound clauses."""
    parts: list[str] = []
    for segment in _SEMICOLON_NON_POINT_RE.split(text):
        stripped = segment.strip()
        if not stripped:
            continue
        start = 0
        for match in re.finditer(r"\.\s+", stripped):
            before = stripped[start : match.start()]
            if _CLAUSE_PREFIX_NUM_RE.search(before):
                continue
            chunk = before.strip()
            if chunk:
                parts.extend(_split_legal_clause_conjunctions(chunk))
            start = match.end()
        tail = stripped[start:].strip()
        if tail:
            parts.extend(_split_legal_clause_conjunctions(tail))
    return parts


def _expand_subclause_with_context(
    base_text: str,
    arts: list[str],
    clauses: list[str],
    has_point: bool,
    active_art: str | None,
    active_clause: str | None,
) -> tuple[str, str | None, str | None]:
    if arts:
        return base_text, arts[-1], (clauses[-1] if len(clauses) == 1 else None)
    if clauses and active_art is not None:
        return (
            f"điều {active_art} {base_text}",
            active_art,
            (clauses[-1] if len(clauses) == 1 else None),
        )
    if has_point and active_art is not None:
        prefix = (
            f"điều {active_art} khoản {active_clause}"
            if active_clause is not None
            else f"điều {active_art}"
        )
        return f"{prefix} {base_text}", active_art, active_clause
    return base_text, active_art, active_clause


def _subclause_matches_ref(
    expanded_sub: str,
    effective_doc: str | None,
    sub_doc: str | None,
    seg_ref: str,
    clause_only_ref: str,
    *,
    has_point_req: bool,
    has_point: bool,
) -> bool:
    cands = [expanded_sub]
    if effective_doc is not None and sub_doc is None:
        cands.append(f"{effective_doc} {expanded_sub}")
    if has_point_req and has_point:
        return bool(_match_article_ref(seg_ref, cands))
    return bool(
        _match_article_ref(seg_ref, cands)
        or (clause_only_ref and _match_article_ref(clause_only_ref, cands))
    )


def _collect_matching_legal_subs(
    raw_subs: Sequence[str],
    sub_has_ref: Sequence[bool],
    sub_match_flags: Sequence[bool],
) -> str | None:
    if not any(sub_match_flags):
        return None
    if not any(
        has_ref and not matched
        for has_ref, matched in zip(sub_has_ref, sub_match_flags, strict=True)
    ):
        return None
    matched_subs: list[str] = []
    active_match: bool | None = None
    for sub, has_ref, is_match in zip(raw_subs, sub_has_ref, sub_match_flags, strict=True):
        if has_ref or is_match:
            active_match = is_match
            if is_match:
                matched_subs.append(sub)
        elif active_match is True:
            matched_subs.append(sub)
    return "\n".join(matched_subs) if matched_subs else None


def _matching_legal_subclauses_text(
    claim_text: str,
    seg_ref: str,
    clause_only_ref: str,
) -> str | None:
    raw_subs = _split_legal_subclauses(claim_text)
    if len(raw_subs) <= 1:
        return None

    doc_match = re.match(r"^(v76|l91)\b", seg_ref)
    seg_doc = doc_match.group(1) if doc_match else None
    has_point_req = bool(_parse_article_points(seg_ref))

    sub_has_ref: list[bool] = []
    sub_match_flags: list[bool] = []
    active_doc: str | None = None
    active_art: str | None = None
    active_clause: str | None = None

    for sub in raw_subs:
        masked_dbar, masked_folded, had_xref = _mask_internal_legal_xrefs(sub)
        sub_doc = _extract_sub_doc_alias(masked_dbar, masked_folded)
        if sub_doc is not None:
            active_doc = sub_doc

        arts = _DIEU_NUM_RE.findall(masked_folded)
        clauses = [
            num for grp in _KHOAN_NUM_RE.findall(masked_folded) for num in re.findall(r"\d+", grp)
        ]
        has_point = bool(_POINT_MENTION_RE.search(masked_dbar))
        sub_has_ref.append(bool(arts or clauses or has_point))

        base_text = masked_dbar if had_xref else sub
        expanded_sub, active_art, active_clause = _expand_subclause_with_context(
            base_text, arts, clauses, has_point, active_art, active_clause
        )
        sub_match_flags.append(
            _subclause_matches_ref(
                expanded_sub,
                sub_doc or active_doc or seg_doc,
                sub_doc,
                seg_ref,
                clause_only_ref,
                has_point_req=has_point_req,
                has_point=has_point,
            )
        )

    return _collect_matching_legal_subs(raw_subs, sub_has_ref, sub_match_flags)
