"""Vietnamese legal article, clause, and point reference matchers."""

from __future__ import annotations

import re
from collections.abc import Sequence

from eval._grade_parts.models import (
    _DOC_ALIASES,
    _fold_keep_d_bar,
    _normalize_text,
    _strip_diacritics,
)

_POINT_MENTION_RE = re.compile(r"(?:điểm|điem|diem)\s+[a-zđ](?!\w)", re.IGNORECASE)
_VN_POINT_ORDER: tuple[str, ...] = (
    "a",
    "b",
    "c",
    "d",
    "đ",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
)


def _expand_article_shorthand(text: str) -> str:
    """Expand '; khoản N' continuations under the same 'Điều M' without crossing articles."""
    pattern = re.compile(
        r"(\b(?:điều|đieu|dieu)\s+(\d+)\b(?:(?!\b(?:điều|đieu|dieu|v76|l91)\b)[^;\n])*);\s*"
        r"(?=(?:khoản|khoan)\b)",
        re.IGNORECASE,
    )
    prev = text
    for _ in range(4):
        updated = pattern.sub(lambda m: f"{m.group(1)}; điều {m.group(2)} ", prev)
        if updated == prev:
            break
        prev = updated
    return prev


def _parse_article_points(seg: str) -> list[str]:
    """Parse requested 'điểm [a-zđ]' letters from a normalized article_ref segment."""
    point_match = re.search(
        r"(?:điểm|điem|diem)\s+([a-zđ](?!\w)(?:\s*(?:[-–,&]|và|va)\s*[a-zđ](?!\w))*)",
        seg,
    )
    if point_match is None:
        return []
    point_spec = point_match.group(1).strip()
    range_match = re.fullmatch(r"([a-zđ])\s*[-–]\s*([a-zđ])", point_spec)
    if range_match is not None:
        start_pt, end_pt = range_match.group(1), range_match.group(2)
        if start_pt in _VN_POINT_ORDER and end_pt in _VN_POINT_ORDER:
            s_idx = _VN_POINT_ORDER.index(start_pt)
            e_idx = _VN_POINT_ORDER.index(end_pt)
            if s_idx <= e_idx:
                return list(_VN_POINT_ORDER[s_idx : e_idx + 1])
    cleaned = re.sub(r"\b(?:và|va)\b", " ", point_spec)
    return re.findall(r"(?<!\w)[a-zđ](?!\w)", cleaned)


def _match_point_without_clause(
    pt_list: str,
    art_tok: str,
    exp_norm: str,
    dbar: str,
) -> bool:
    forward_pt = rf"\b{art_tok}(?:(?!\b(?:điều|đieu|dieu|v76|l91)\b)[^.;\n]){{0,45}}?{pt_list}"
    if re.search(forward_pt, exp_norm) or re.search(forward_pt, dbar):
        return True
    fwd_art_pt_re = (
        r"\b(?:điều|đieu|dieu)\s+\d+\s*,?\s*(?:điểm|điem|diem)\s+[a-zđ](?!\w)"
        r"(?:\s*(?:[-–,&]|và|va)\s*[a-zđ](?!\w))*"
    )
    stripped_norm = re.sub(fwd_art_pt_re, " ; ", exp_norm)
    stripped_dbar = re.sub(fwd_art_pt_re, " ; ", dbar)
    reverse_pt = rf"{pt_list}(?:(?!\b(?:điều|đieu|dieu|v76|l91)\b)[^.;\n]){{0,35}}?\b{art_tok}"
    return bool(re.search(reverse_pt, stripped_norm) or re.search(reverse_pt, stripped_dbar))


def _match_point_with_clause(
    article_num: str,
    clause_num: str,
    point: str,
    pt_list: str,
    art_tok: str,
    exp_norm: str,
    dbar: str,
) -> bool:
    cl_list = rf"(?:khoản|khoan)\s*(?:\d+\s*(?:[-–,&]|và|va)\s*)*{clause_num}\b"
    # 1. Forward: Điều <art> ... khoản <cl> ... điểm <pt>
    forward_full = (
        rf"\b{art_tok}(?:(?!\b(?:điều|đieu|dieu|v76|l91)\b)[^.;\n]){{0,40}}?"
        rf"\b{cl_list}(?:(?!\b(?:điều|đieu|dieu|khoản|khoan|v76|l91)\b)[^.;\n]){{0,40}}?"
        rf"{pt_list}"
    )
    # 2. Semi-reverse: khoản <cl> Điều <art> ... điểm <pt>
    cl_art_pt = (
        rf"\b{cl_list}(?:(?!\b(?:điều|đieu|dieu|v76|l91)\b)[^.;\n]){{0,30}}?"
        rf"\b{art_tok}(?:(?!\b(?:điều|đieu|dieu|khoản|khoan|v76|l91)\b)[^.;\n]){{0,40}}?"
        rf"{pt_list}"
    )
    # 3. Article-point-clause: Điều <art> ... điểm <pt> ... khoản <cl>
    art_pt_cl = (
        rf"\b{art_tok}(?:(?!\b(?:điều|đieu|dieu|khoản|khoan|v76|l91)\b)[^.;\n]){{0,40}}?"
        rf"{pt_list}(?:(?!\b(?:điều|đieu|dieu|khoản|khoan|v76|l91)\b)[^.;\n]){{0,30}}?"
        rf"\b{cl_list}"
    )
    # 4. Slug: dieu_25_khoan_2_diem_dd / diem_đ / diem_a
    slug_pt = "(?:đ|dd)" if point == "đ" else re.escape(point)
    slug_full = (
        rf"(?:đieu|dieu|d)[_-]?{article_num}[_-]?(?:khoan|k)[_-]?{clause_num}"
        rf"[_-]?(?:điem|diem|pt)[_-]?{slug_pt}(?!\w)"
    )
    direct_checks = (
        (forward_full, exp_norm),
        (forward_full, dbar),
        (cl_art_pt, exp_norm),
        (cl_art_pt, dbar),
        (art_pt_cl, exp_norm),
        (art_pt_cl, dbar),
        (slug_full, dbar),
    )
    if any(re.search(pat, txt) for pat, txt in direct_checks):
        return True

    # 5. Standard Vietnamese reverse: điểm ... <pt> ... khoản ... <cl> ... Điều <art>
    fwd_clause_re = (
        r"\b(?:điều|đieu|dieu)\s+\d+\s*,?\s*(?:khoản|khoan)\s+\d+"
        r"(?:\s*(?:[-–,&]|và|va)\s*(?:(?:khoản|khoan)\s+)?\d+)*"
        r"(?:\s*,?\s*(?:điểm|điem|diem)\s+[a-zđ](?!\w)"
        r"(?:\s*(?:[-–,&]|và|va)\s*[a-zđ](?!\w))*)?"
    )
    stripped_norm = re.sub(fwd_clause_re, " ; ", exp_norm)
    stripped_dbar = re.sub(fwd_clause_re, " ; ", dbar)
    reverse_full = (
        rf"{pt_list}"
        rf"(?:(?!\b(?:điều|đieu|dieu|khoản|khoan|điểm|điem|diem|v76|l91)\b)[^.;\n]){{0,30}}?"
        rf"\b{cl_list}(?:(?!\b(?:điều|đieu|dieu|v76|l91)\b)[^.;\n]){{0,30}}?\b{art_tok}"
    )
    return bool(re.search(reverse_full, stripped_norm) or re.search(reverse_full, stripped_dbar))


def _match_plain_clause(
    article_num: str,
    clause_num: str,
    exp_norm: str,
    exp_folded: str,
) -> bool:
    # Forward order: "Điều <art> ... khoản ... <cl>"
    forward_norm = (
        rf"\bđiều\s+{article_num}\b(?:(?!\b(?:điều|v76|l91)\b)[^.;\n]){{0,40}}?"
        rf"\bkhoản\s*(?:\d+\s*(?:[-–,&]|và)\s*)*{clause_num}\b"
    )
    forward_folded = (
        rf"\bdieu\s+{article_num}\b(?:(?!\b(?:dieu|v76|l91)\b)[^.;\n]){{0,40}}?"
        rf"\bkhoan\s*(?:\d+\s*(?:[-–,&]|va)\s*)*{clause_num}\b"
    )
    slug_folded = rf"(?:dieu|d)[_-]?{article_num}[_-]?(?:khoan|k)[_-]?{clause_num}\b"

    if (
        re.search(forward_norm, exp_norm)
        or re.search(forward_folded, exp_folded)
        or re.search(slug_folded, exp_folded)
    ):
        return True

    # Reverse order: "khoản ... <cl> ... Điều <art>" (skip clauses owned by an earlier Điều)
    stripped_forward_norm = re.sub(
        r"\bđiều\s+\d+\s*,?\s*khoản\s+\d+(?:\s*(?:[-–,&]|và)\s*(?:khoản\s+)?\d+)*",
        " ; ",
        exp_norm,
    )
    stripped_forward_folded = re.sub(
        r"\bdieu\s+\d+\s*,?\s*khoan\s+\d+(?:\s*(?:[-–,&]|va)\s*(?:khoan\s+)?\d+)*",
        " ; ",
        exp_folded,
    )
    reverse_norm = (
        rf"\bkhoản\s*(?:\d+\s*(?:[-–,&]|và)\s*)*{clause_num}\b"
        rf"(?:(?!\b(?:điều|v76|l91)\b)[^.;\n]){{0,30}}?\bđiều\s+{article_num}\b"
    )
    reverse_folded = (
        rf"\bkhoan\s*(?:\d+\s*(?:[-–,&]|va)\s*)*{clause_num}\b"
        rf"(?:(?!\b(?:dieu|v76|l91)\b)[^.;\n]){{0,30}}?\bdieu\s+{article_num}\b"
    )
    return bool(
        re.search(reverse_norm, stripped_forward_norm)
        or re.search(reverse_folded, stripped_forward_folded)
    )


def _match_clause_in_text(
    article_num: str,
    clause_num: str | None,
    item_norm: str,
    item_folded: str,
    *,
    point: str | None = None,
    item_dbar: str | None = None,
) -> bool:
    exp_norm = _expand_article_shorthand(item_norm)
    exp_folded = _strip_diacritics(exp_norm)

    if point is not None:
        dbar = _expand_article_shorthand(
            item_dbar if item_dbar is not None else _fold_keep_d_bar(item_norm)
        )
        pt_esc = re.escape(point)
        pt_list = rf"(?:điểm|điem|diem)\s*(?:[a-zđ](?!\w)\s*(?:[-–,&]|và|va)\s*)*{pt_esc}(?!\w)"
        art_tok = rf"(?:điều|đieu|dieu)\s+{article_num}\b"
        if clause_num is None:
            return _match_point_without_clause(pt_list, art_tok, exp_norm, dbar)
        return _match_point_with_clause(
            article_num, clause_num, point, pt_list, art_tok, exp_norm, dbar
        )

    if clause_num is None:
        return bool(
            re.search(rf"\bđiều\s+{article_num}\b", exp_norm)
            or re.search(rf"\bdieu\s+{article_num}\b", exp_folded)
            or re.search(rf"(?:dieu|d)[_-]?{article_num}\b", exp_folded)
        )

    return _match_plain_clause(article_num, clause_num, exp_norm, exp_folded)


def _split_article_ref_segments(article_ref: str) -> list[str]:
    """Split semicolon-delimited article_ref into standalone segments carrying doc prefix."""
    ref_norm = _normalize_text(article_ref)
    doc_match = re.match(r"^(v76|l91)\b", ref_norm)
    default_doc = doc_match.group(1) if doc_match else None
    raw_segments = [seg.strip() for seg in ref_norm.split(";") if seg.strip()]
    resolved: list[str] = []
    for seg in raw_segments:
        if default_doc is not None and re.match(r"^(v76|l91)\b", seg) is None:
            resolved.append(f"{default_doc} {seg}")
        else:
            resolved.append(seg)
    return resolved


def _strip_diem_from_ref(seg_ref: str) -> str:
    """Return the article/clause prefix of a segment without its 'điểm ...' suffix."""
    stripped = re.sub(
        r",?\s*(?:điểm|điem|diem)\s+[a-zđ](?!\w)(?:\s*(?:[-–,&]|và|va)\s*[a-zđ](?!\w))*",
        "",
        seg_ref,
    )
    return _normalize_text(stripped)


def _parse_clause_numbers(clause_spec: str) -> list[str]:
    range_match = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", clause_spec)
    if range_match:
        return [str(c) for c in range(int(range_match.group(1)), int(range_match.group(2)) + 1)]
    return re.findall(r"\d+", clause_spec)


def _any_entry_matches_clause(
    article_num: str,
    clause_num: str | None,
    entries: Sequence[tuple[str, str, str]],
    *,
    point: str | None = None,
) -> bool:
    if point is not None:
        return any(
            _match_clause_in_text(
                article_num, clause_num, norm, folded, point=point, item_dbar=dbar
            )
            for norm, folded, dbar in entries
        )
    return any(
        _match_clause_in_text(article_num, clause_num, norm, folded) for norm, folded, _ in entries
    )


def _match_article_segment(
    seg: str,
    default_doc: str | None,
    entries: Sequence[tuple[str, str, str]],
) -> bool:
    seg_doc_match = re.match(r"^(v76|l91)\b", seg)
    seg_doc = seg_doc_match.group(1) if seg_doc_match else default_doc
    if seg_doc is not None:
        aliases = _DOC_ALIASES[seg_doc]
        if not any(
            alias in norm or alias in folded for norm, folded, _ in entries for alias in aliases
        ):
            return False

    art_match = re.search(r"(?:điều|dieu)\s+(\d+)", seg)
    if art_match is None:
        return any(re.search(rf"{re.escape(seg)}(?!\w)", norm) for norm, _, _ in entries)
    article_num = art_match.group(1)

    clause_match = re.search(r"(?:khoản|khoan)\s+(\d+(?:\s*[-–,]\s*\d+)*)", seg)
    points = _parse_article_points(seg)
    clauses: list[str | None] = (
        list(_parse_clause_numbers(clause_match.group(1))) if clause_match is not None else [None]
    )
    target_points: list[str | None] = list(points) if points else [None]
    return all(
        _any_entry_matches_clause(article_num, cl, entries, point=pt)
        for cl in clauses
        for pt in target_points
    )


def _match_article_ref(article_ref: str, texts: Sequence[str]) -> bool:
    entries = [
        (norm, _strip_diacritics(norm), _fold_keep_d_bar(norm))
        for raw in texts
        if raw.strip()
        for norm in [_normalize_text(raw)]
    ]
    ref_norm = _normalize_text(article_ref)

    if any(re.search(rf"{re.escape(ref_norm)}(?!\w)", norm) for norm, _, _ in entries):
        return True

    doc_match = re.match(r"^(v76|l91)\b", ref_norm)
    default_doc = doc_match.group(1) if doc_match else None
    segments = [seg.strip() for seg in ref_norm.split(";") if seg.strip()]
    if not segments:
        return False
    return all(_match_article_segment(seg, default_doc, entries) for seg in segments)
