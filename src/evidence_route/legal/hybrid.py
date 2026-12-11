"""Query-level OOS gate, directed companion pinning, and vector/hybrid RRF ranking."""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from evidence_route.contracts import LegalPassage
from evidence_route.legal import scoring as sc
from evidence_route.legal import vector_contracts as vc
from evidence_route.legal.vector_index import LegalVectorIndex
from evidence_route.shared.text_norm import fold_ascii

_ANCHOR_SINGLETONS = frozenset({"v76", "l91"})
_L91_TITLE = ("luat", "bao", "ve", "du", "lieu", "ca", "nhan")
_INST0 = (False, False, False, False)
_ANCHOR_PHRASES = tuple(
    tuple(p.split()) for p in (
        "du lieu|vi dien tu|trung gian|thanh toan ho|thu ho|chi ho|bu tru|sinh trac|"
        "chuyen tien dien tu|cong thanh toan|tai khoan dam bao|chuyen mach|dac diem vat ly|"
        "thuoc tinh vat ly|dac diem sinh hoc|xuyen bien gioi|thong tin ca nhan|mang xa hoi|"
        "truyen thong truc tuyen|danh gia tac dong|chap nhan thanh toan|ngan hang hop tac|"
        "ngan hang lien ket|thanh vien quyet toan|dien toan dam may|chuoi khoi|vu tru ao|"
        "tri tue nhan tao|ghi am|ghi hinh|vi tri ca nhan|vu thanh toan"
    ).split("|")
)  # fmt: skip
_OOS_SINGLETONS = frozenset({"gtgt", "tndn", "tncn", "margin"})
_OOS_PHRASES = tuple(
    tuple(p.split()) for p in (
        "thue suat|thue thu nhap|thue gia tri|quyet toan thue|khau tru thue|thue chuyen nhuong|"
        "le phi truoc ba|tiet kiem|tien gui|lai suat vay|cho vay|ky quy chung khoan|"
        "tuoi nghi huu|moi gioi bat dong san"
    ).split("|")
)  # fmt: skip
_OOS_VAT_PHRASES = (("khau", "tru", "vat"), ("hoa", "don", "vat"), ("thue", "vat"))
_OOS_COOCCUR = ((("ky", "quy"), ("chung", "khoan")),)
_V76_CIRCULAR_YEARS = {"40": "2024", "41": "2025", "22": "2026"}
_NAMED_INST = frozenset({("thong", "tu"), ("nghi", "dinh"), ("quyet", "dinh")})
_INST_KINDS, _REV_SKIP = frozenset({"tt", "nd", "qd", "vbhn"}), frozenset({",", "cua"})
_STAT_TAGS = frozenset(
    "vbhn tt nd qd nq ttlt pl ct cv tb hd nhnn btc bca cp ttg bct bxd byt btp tct ubck".split()
)
_CL_SEP, _CL_JOIN = frozenset({",", "+", "&"}), frozenset({",", "+", "&", "va", "hoac"})
_CL_UNITS = frozenset("trieu ty nghin dong vnd ngay thang nam gio phut lan nguoi".split())


@dataclass(frozen=True)
class IntraArticleCompanionGraph:
    forward_targets: tuple[tuple[int, ...], ...]
    specific_reverse: tuple[tuple[int, ...], ...]
    umbrella_reverse: tuple[tuple[int, ...], ...]


def _rkey(entries: Sequence[sc._IndexedPassage], s: float, i: int) -> tuple[float, str, str]:
    return (-s, entries[i].passage.ref, entries[i].passage.doc_id)


def _has(toks: tuple[str, ...], phrases: tuple[tuple[str, ...], ...]) -> bool:
    return any(toks[i : i + len(p)] == p for p in phrases for i in range(len(toks) - len(p) + 1))


def _toks(t: str) -> tuple[str, ...]:
    return tuple("".join(c if c.isascii() and c.isalnum() else " " for c in fold_ascii(t)).split())


def _is_digits(tok: str) -> bool:
    return bool(tok) and tok.isascii() and tok.isdigit()


def _is_year(tok: str) -> bool:
    return len(tok) == 4 and _is_digits(tok)


def _is_qh(tok: str) -> bool:
    return len(tok) >= 3 and tok[:2] == "qh" and _is_digits(tok[2:])


def _check_named_inst(toks: tuple[str, ...], i: int) -> tuple[bool, bool, bool, bool]:
    n, off = len(toks), 1 if (is_luat := toks[i] == "luat") else 2
    k = i + off + (1 if i + off < n and toks[i + off] == "so" else 0)
    if k >= n or not _is_digits(toks[k]):
        return _INST0
    num, j = toks[k], k + 1 + (1 if k + 1 < n and toks[k + 1] == "nam" else 0)
    yr = toks[j] if j < n and _is_year(toks[j]) else None
    j += 1 if yr else 0
    kind, iss = (toks[j], toks[j + 1]) if j + 1 < n and toks[j] in _INST_KINDS else (None, None)
    if not is_luat and toks[i : i + 2] == ("thong", "tu"):
        ey = _V76_CIRCULAR_YEARS.get(num)
        bad = bool(kind and (kind != "tt" or iss != "nhnn" or ey is None)) or bool(yr and yr != ey)
        return (False, False, False, True) if bad else (ey is not None, False, False, False)
    if yr is None or (is_luat and j < n and toks[j] in _INST_KINDS):
        return _INST0
    if is_luat:
        ok_l = num == "91" and yr == "2025" and (j >= n or not _is_qh(toks[j]) or toks[j] == "qh15")
        return False, ok_l, False, not ok_l
    ok_13 = (
        toks[i : i + 2] == ("nghi", "dinh") and num == "13" and yr == "2023"
        and (kind is None or (kind == "nd" and iss == "cp"))
    )  # fmt: skip
    return False, False, ok_13, not ok_13


def _classify_inst_code(toks: tuple[str, ...], i: int) -> tuple[bool, bool, bool, bool]:
    n = len(toks)
    if i + 1 >= n or not _is_digits(num := toks[i]):
        return _INST0
    if i + 2 < n and _is_year(toks[i + 1]) and _is_qh(toks[i + 2]):
        ok_l = num == "91" and toks[i + 1] == "2025" and toks[i + 2] == "qh15"
        return False, ok_l, False, not ok_l
    yr = toks[i + 1] if i + 2 < n and _is_year(toks[i + 1]) else None
    j = i + (2 if yr else 1)
    if (not yr and i > 0 and _is_digits(toks[i - 1])) or j >= n or toks[j] not in _INST_KINDS:
        return _INST0
    if (kind := toks[j]) == "vbhn":
        bad = num != "76" or yr is not None
        return (not bad and (j + 1 >= n or toks[j + 1] == "nhnn")), False, False, bad
    if j + 1 >= n or _is_digits(toks[j + 1]):
        return _INST0
    iss, ey = toks[j + 1], _V76_CIRCULAR_YEARS.get(num)
    ok_v = iss == "nhnn" and kind == "tt" and ey is not None and (yr is None or yr == ey)
    ok_13 = kind == "nd" and num == "13" and yr == "2023" and iss == "cp"
    return ok_v, False, ok_13, not (ok_v or ok_13)


def _has_l91_title(toks: tuple[str, ...]) -> bool:
    n, m = len(toks), len(_L91_TITLE)
    for i in range(n - m + 1):
        if toks[i : i + m] == _L91_TITLE:
            k = i + m + (1 if i + m < n and toks[i + m] == "so" else 0)
            yr = k + 1 < n and _is_year(toks[k + 1]) and toks[k : k + 2] != ("91", "2025")
            if not (k < n and _is_digits(toks[k]) and (_classify_inst_code(toks, k)[3] or yr)):
                return True
    return False


def _classify_slash_code(seg: str) -> tuple[bool, bool, bool, bool]:
    p = [x for x in seg.replace("-", "/").split("/") if x]
    if len(p) < 2 or not _is_digits(num := p[0]):
        return _INST0
    yr, r = (p[1], p[2:]) if len(p) >= 3 and _is_year(p[1]) else (None, p[1:])
    if not (any(x in _STAT_TAGS or _is_qh(x) for x in r) or (yr and any(x.isalpha() for x in r))):
        return _INST0
    ey = _V76_CIRCULAR_YEARS.get(num)
    ok_v = (yr is None and num == "76" and r in (["vbhn"], ["vbhn", "nhnn"])) or (
        r == ["tt", "nhnn"] and ey is not None and (yr is None or yr == ey)
    )
    ok_l = yr == "2025" and num == "91" and r == ["qh15"]
    ok_13 = yr == "2023" and num == "13" and r == ["nd", "cp"]
    return ok_v, ok_l, ok_13, not (ok_v or ok_l or ok_13)


def _scan_instrument_refs(
    toks: tuple[str, ...], raw_text: str | None = None
) -> tuple[bool, bool, bool, bool]:
    v76, l91, trans, bad = _INST0
    for i in range(len(toks)):
        named = toks[i] == "luat" or toks[i : i + 2] in _NAMED_INST
        if named or raw_text is None:
            v, lk, tr, c = (_check_named_inst if named else _classify_inst_code)(toks, i)
            v76, l91, trans, bad = v76 or v, l91 or lk, trans or tr, bad or c
    for tok in "".join(
        c if c.isascii() and (c.isalnum() or c in ("/", "-")) else " "
        for c in fold_ascii(raw_text or "")
    ).split():
        if "/" in (seg := tok.strip("/-")):
            v, lk, tr, c = _classify_slash_code(seg)
            v76, l91, trans, bad = v76 or v, l91 or lk, trans or tr, bad or c
    return v76, l91, trans, bad


def _infer_statute_docs(q_norm: str) -> frozenset[str]:
    t = _toks(q_norm)
    has_c, has_l, has_trans, has_ext = _scan_instrument_refs(t, q_norm)
    l91 = (
        has_l or _has(t, (("bao", "ve", "du", "lieu"),))
        or ("luat" in t and _has(t, (("du", "lieu", "ca", "nhan"),))) or (has_trans and not has_ext)
    )  # fmt: skip
    v76 = has_c or (_has(t, (("trung", "gian", "thanh", "toan"),)) and not has_ext)
    return frozenset({"l91"} if l91 and not v76 else ({"v76"} if v76 and not l91 else ()))


def _parse_art_num(tok: str) -> str | None:
    if not (tok and tok.isascii()):
        return None
    suf = tok[-1] if len(tok) >= 2 and "a" <= tok[-1] <= "z" else ""
    head = tok[:-1] if suf else tok
    return f"{int(head)}{suf}" if head.isdigit() and 1 <= int(head) <= 999 else None


def _next_is_dieu(toks: list[str], idx: int) -> bool:
    j = next((k for k in range(idx, len(toks)) if toks[k] not in _REV_SKIP), len(toks))
    return j + 1 < len(toks) and toks[j] == "dieu" and _parse_art_num(toks[j + 1]) is not None


def _is_cl_num(toks: list[str], idx: int) -> bool:
    return (
        idx < len(toks) and _is_digits(toks[idx]) and 1 <= int(toks[idx]) <= 99
        and (idx + 1 >= len(toks) or toks[idx + 1] not in _CL_UNITS)
    )  # fmt: skip


def _scan_clause_group(toks: list[str], start: int) -> tuple[list[str], int]:
    nums, pos, n = list[str](), start, len(toks)
    while pos < n:
        k = pos
        while nums and k < n and toks[k] in _CL_JOIN:
            k += 1
        if (nums and k == pos) or not _is_cl_num(toks, k):
            break
        nums.append(str(int(toks[k])))
        pos = k + 1
    return nums, pos


def _scan_citation_events(toks: list[str], raw: list[str]) -> list[tuple[str, tuple[str, ...]]]:
    events, j, n, art_open, t_open = list[tuple[str, tuple[str, ...]]](), 0, len(toks), False, False
    while j < n:
        t = toks[j]
        if t == "dieu" and j + 1 < n and (art := _parse_art_num(toks[j + 1])):
            events.append(("art", (art,)))
            art_open, t_open, j = True, False, j + 2
        elif t == "khoan":
            nums, end = _scan_clause_group(toks, j + 1)
            prev, rp = (toks[j - 1], raw[j - 1]) if j else ("", "")
            rev = _next_is_dieu(toks, end)
            ok = prev not in ("tai", "chuyen") or (
                prev == "tai" and (rp == "t\u1ea1i" or (rp == "tai" and (rev or t_open)))
            )
            if ok and nums:
                events.append(("rev_cl" if rev else "cl", tuple(nums)))
            art_open, t_open, j = False, False, (end if ok else j + 1)
        elif art_open and t[:1] == "k" and _is_digits(t[1:]) and 1 <= int(t[1:]) <= 99:
            events.append(("fwd_cl", (str(int(t[1:])),)))
            t_open, j = False, j + 1
        else:
            t_open, art_open, j = (art_open and t == "tai"), (art_open and t in _CL_JOIN), j + 1
    return events


def extract_explicit_citations(raw_query: str) -> tuple[frozenset[tuple[str, str]], frozenset[str]]:
    """Extract article-scoped ``(article, clause)`` pairs and explicit article numbers."""
    raw_toks = "".join(
        c if (c.isalnum() or c in ("/", "%"))
        else (f" {c} " if c in _CL_SEP else (" " if c.isspace() else " ; "))
        for c in unicodedata.normalize("NFC", raw_query).lower()
    ).split()  # fmt: skip
    pairs, arts, pending = set[tuple[str, str]](), set[str](), list[str]()
    open_art: str | None = None
    last_art: str | None = None
    for kind, vals in _scan_citation_events([fold_ascii(t) for t in raw_toks], raw_toks):
        if kind == "art":
            art = vals[0]
            arts.add(art)
            last_art, open_art = art, (None if pending else art)
            pairs.update((art, cl) for cl in pending)
            pending.clear()
        elif kind == "fwd_cl" and last_art is not None:
            pairs.add((last_art, vals[0]))
        elif kind == "rev_cl" or open_art is None:
            pending.extend(vals)
        else:
            pairs.update((open_art, cl) for cl in vals)
    if pending and last_art is not None:
        pairs.update((last_art, cl) for cl in pending)
    return frozenset(pairs), frozenset(arts)


def has_statutory_domain_anchor(folded_tokens: Sequence[str]) -> bool:
    """Return True if ``folded_tokens`` contain a V76 or L91 statutory domain anchor."""
    t = tuple(folded_tokens)
    return bool(t) and (
        any(_scan_instrument_refs(t)[:3]) or bool(frozenset(t) & _ANCHOR_SINGLETONS)
        or _has(t, _ANCHOR_PHRASES)
    )  # fmt: skip


def is_unanchored_out_of_scope_domain(raw_query: str) -> bool:
    """Return True if ``raw_query`` triggers an out-of-scope domain without V76/L91 anchors."""
    if not (toks := _toks(raw_query)):
        return False
    tok_set, (v76, l91, tr, ext) = frozenset(toks), _scan_instrument_refs(toks, raw_query)
    exp = v76 or l91 or tr or bool(tok_set & _ANCHOR_SINGLETONS) or _has_l91_title(toks)
    if ext and not exp:
        return True
    if exp or has_statutory_domain_anchor(toks):
        return False
    if (tok_set & _OOS_SINGLETONS) or _has(toks, _OOS_PHRASES):
        return True
    nfc = unicodedata.normalize("NFC", raw_query).lower()
    raw_words = "".join(c if c.isalnum() else " " for c in nfc).split()
    raw_set = frozenset(raw_words)
    has_vat = "vat" in raw_set and _has(toks, _OOS_VAT_PHRASES)
    has_lai = any(
        w == "lai"
        or (fold_ascii(w) == "lai" and 0x0303 in map(ord, unicodedata.normalize("NFD", w)))
        for w in raw_words
    )
    has_int = has_lai and ("gui" in tok_set or "vay" in raw_set or _has(toks, (("ngan", "hang"),)))
    return has_vat or has_int or any(_has(toks, (a,)) and _has(toks, (b,)) for a, b in _OOS_COOCCUR)


def build_intra_article_companion_graph(
    entries: Sequence[sc._IndexedPassage],
) -> IntraArticleCompanionGraph:
    """Build directed forward, specific-reverse (1..2), and umbrella-reverse (>=3) edges."""
    by_art: dict[tuple[str, str], dict[str, list[int]]] = {}
    fwd, spec, umb = ([[] for _ in entries] for _ in range(3))
    for i, e in enumerate(entries):
        if e.doc_id_norm and e.article_num and e.clause_num:
            am = by_art.setdefault((e.doc_id_norm, e.article_num), {})
            am.setdefault(e.clause_num, []).append(i)
    for i, e in enumerate(entries):
        if not (e.doc_id_norm and e.article_num and e.clause_num and e.intra_article_clauses):
            continue
        amap, seen = by_art.get((e.doc_id_norm, e.article_num), {}), {i}
        rev = spec if len(e.intra_article_clauses) <= 2 else umb
        for j in (k for cl in e.intra_article_clauses for k in amap.get(cl, ())):
            if j not in seen:
                seen.add(j)
                fwd[i].append(j)
                rev[j].append(i)
    return IntraArticleCompanionGraph(*(tuple(map(tuple, g)) for g in (fwd, spec, umb)))


def _prepare_signals(
    entries: Sequence[sc._IndexedPassage], qf: sc._QueryFeatures, raw_cos: NDArray[np.float32],
    bm25: Sequence[float], cfg: vc.HybridRetrievalConfig, *, raw_query: str | None = None,
) -> tuple[list[float], list[float], list[int]]:  # fmt: skip
    eff_docs = qf.q_mentioned_docs or _infer_statute_docs(qf.q_norm)
    pairs, exp_arts = extract_explicit_citations(raw_query if raw_query is not None else qf.q_norm)
    pair_arts, all_arts = frozenset(a for a, _ in pairs), qf.q_mentioned_articles | exp_arts
    eff, cites = list[float](), list[float]()
    for i, e in enumerate(entries):
        dm, am, _, _ = sc._match_entry_refs(e, qf)
        edm = dm or (bool(eff_docs) and e.doc_id_norm in eff_docs)
        art_m = am or bool(e.article_num and e.article_num in exp_arts)
        pm = bool(e.article_num and e.clause_num and (e.article_num, e.clause_num) in pairs)
        art_has_p = bool(e.article_num and e.article_num in pair_arts)
        dp = cfg.doc_conflict_penalty if eff_docs and not edm else 0.0
        qref = bool(e.quote_referenced_articles & all_arts)
        ap = cfg.article_conflict_penalty if all_arts and not (art_m or qref) else 0.0
        eff.append(float(raw_cos[i]) - dp - ap)
        cb = (0.08 if pm else 0.04) if edm else ((0.06 if pm else 0.02) if not eff_docs else 0.0)
        cites.append(cb if art_m and (pm or not art_has_p) else 0.0)
    med, q_toks = float(np.median(np.asarray(eff, np.float64))), _toks(qf.q_norm)
    ha = (
        has_statutory_domain_anchor(q_toks) or bool(eff_docs)
        or (bool(all_arts) and not _scan_instrument_refs(q_toks, qf.q_norm)[3])
    )  # fmt: skip
    mv, mr, g = cfg.min_vector_score, cfg.min_vector_dense_rescue, cfg.min_vector_margin_over_median
    ls = cfg.min_bm25_lexical_support
    qual = [
        i for i, v in enumerate(eff)
        if v >= mv and ((ha and bm25[i] >= ls) or (v >= mr and v - med >= g))
    ]  # fmt: skip
    return eff, cites, qual


def rank_vector_only(
    entries: Sequence[sc._IndexedPassage], qf: sc._QueryFeatures, raw_cos: NDArray[np.float32],
    bm25: Sequence[float], cfg: vc.HybridRetrievalConfig, *, raw_query: str | None = None,
) -> tuple[list[tuple[float, int]], list[float]]:  # fmt: skip
    """Rank passages in ``vector`` mode and return ``(primary_ranked, all_scores)``."""
    if not entries:
        return [], []
    eff, cites, qual = _prepare_signals(entries, qf, raw_cos, bm25, cfg, raw_query=raw_query)
    den, mv, qset = max(1.0 - cfg.min_vector_score, 1e-6), cfg.min_vector_score, set(qual)
    all_s = [
        (0.35 + 0.65 * min(max((eff[i] - mv) / den, 0.0), 1.0) + cites[i]) if i in qset
        else (0.30 * min(max((eff[i] + 1.0) / 2.0, 0.0), 1.0))
        for i in range(len(entries))
    ]  # fmt: skip
    return sorted(((all_s[i], i) for i in qual), key=lambda p: _rkey(entries, p[0], p[1])), all_s


def rank_hybrid_rrf(
    entries: Sequence[sc._IndexedPassage], qf: sc._QueryFeatures, raw_cos: NDArray[np.float32],
    bm25: Sequence[float], cfg: vc.HybridRetrievalConfig, *,
    min_bm25_score: float = sc._DEFAULT_MIN_SCORE, raw_query: str | None = None,
) -> tuple[list[tuple[float, int]], list[float]]:  # fmt: skip
    """Fuse BM25 and dense vector legs with RRF and return ``(primary_ranked, all_scores)``."""
    if not entries:
        return [], []
    eff, cites, qual = _prepare_signals(entries, qf, raw_cos, bm25, cfg, raw_query=raw_query)
    m, rk, bw, vw = cfg.candidate_pool_size, cfg.rrf_k, cfg.bm25_weight, cfg.vector_weight
    bc = (i for i, s in enumerate(bm25) if s >= min_bm25_score)
    b_leg = sorted(bc, key=lambda i: _rkey(entries, bm25[i], i))[:m]
    v_leg = sorted(qual, key=lambda i: _rkey(entries, eff[i], i))[:m]
    b_rk, v_rk = {i: r for r, i in enumerate(b_leg, 1)}, {i: r for r, i in enumerate(v_leg, 1)}
    if not (union := set(b_rk) | set(v_rk)):
        return [], [0.0] * len(entries)
    max_rrf, all_s = (bw + vw) / (rk + 1.0), []
    for i in range(len(entries)):
        bn, cn = min(max(bm25[i], 0.0), 1.5) / 1.5, min(max((eff[i] - 0.75) / 0.25, 0.0), 1.0)
        base, rb, rv = 0.18 * bn + 0.12 * cn, b_rk.get(i), v_rk.get(i)
        rrf = (bw / (rk + rb) if rb else 0.0) + (vw / (rk + rv) if rv else 0.0)
        all_s.append(max(0.35, 0.70 * (rrf / max_rrf) + base + cites[i]) if i in union else base)
    return sorted(((all_s[i], i) for i in union), key=lambda p: _rkey(entries, p[0], p[1])), all_s


def _explicit_pair_targets(
    top1: int, scores: Sequence[float], es: Sequence[sc._IndexedPassage],
    pairs: frozenset[tuple[str, str]], eff_docs: frozenset[str],
) -> tuple[int, list[int]]:  # fmt: skip
    t1 = es[top1]
    docs = eff_docs or (frozenset({t1.doc_id_norm}) if t1.doc_id_norm else frozenset())
    by_p: dict[tuple[str, str], list[int]] = {}
    for j, e in enumerate(es):
        p = (e.article_num or "", e.clause_num or "")
        if (not docs or e.doc_id_norm in docs) and p in pairs:
            by_p.setdefault(p, []).append(j)
    if not by_p:
        return top1, []
    best = sorted(
        (min(ix, key=lambda j: _rkey(es, scores[j], j)) for ix in by_p.values()),
        key=lambda j: _rkey(es, scores[j], j),
    )
    t1_p = (t1.article_num, t1.clause_num)
    if (not docs or t1.doc_id_norm in docs) and t1_p in pairs:
        return top1, [j for j in best if (es[j].article_num, es[j].clause_num) != t1_p]
    return (top1, []) if len(pairs) == 1 and scores[best[0]] < 0.35 else (best[0], best[1:])


def pin_intra_article_companions(
    primary_ranked: Sequence[tuple[float, int]], all_scores: Sequence[float],
    entries: Sequence[sc._IndexedPassage], graph: IntraArticleCompanionGraph, *, top_k: int,
    explicit_pairs: frozenset[tuple[str, str]] = frozenset(),
    effective_docs: frozenset[str] = frozenset(),
) -> list[LegalPassage]:  # fmt: skip
    """Pin explicit multi-clause targets or directed intra-article companions and dedupe."""
    if top_k <= 0 or not primary_ranked:
        return []
    top1, pinned, es, scs = primary_ranked[0][1], list[int](), entries, all_scores
    if explicit_pairs:
        top1, pinned = _explicit_pair_targets(top1, scs, es, explicit_pairs, effective_docs)
    if top_k == 1:
        return [es[top1].passage]
    if len(explicit_pairs) <= 1:
        ru = [j for j in graph.umbrella_reverse[top1] if scs[j] >= 0.35]
        pool = graph.forward_targets[top1] or graph.specific_reverse[top1] or ru
        pinned = [min(pool, key=lambda j: _rkey(es, scs[j], j))] if pool else []
    order = [top1, *pinned, *(idx for _, idx in primary_ranked)]
    for _, p_idx in primary_ranked[:2]:
        order.extend(sorted(graph.forward_targets[p_idx], key=lambda j: _rkey(es, scs[j], j)))
    out, seen = [], set[tuple[str, str]]()
    for p in (es[idx].passage for idx in order):
        if (k := (p.ref, p.quote)) not in seen:
            seen.add(k)
            out.append(p)
            if len(out) >= top_k:
                break
    return out


def execute_non_bm25_lookup(
    query: str, top_k: int, mode: vc.LegalRetrievalMode, entries: Sequence[sc._IndexedPassage],
    qf: sc._QueryFeatures, avg_len: float, idf_fn: Callable[[str], float], min_bm25: float,
    vec_idx: LegalVectorIndex, emb: vc.QueryEmbedder, graph: IntraArticleCompanionGraph,
    cfg: vc.HybridRetrievalConfig,
) -> list[LegalPassage]:  # fmt: skip
    """Run vector or hybrid RRF retrieval with OOS gating, companion pinning, and parent_context."""
    if not entries or top_k <= 0 or is_unanchored_out_of_scope_domain(query):
        return []
    raw_cos = vec_idx.search(query, embedder=emb)
    bm25 = [sc.score_indexed_passage(e, qf, avg_len=avg_len, idf_fn=idf_fn) for e in entries]
    prim, all_s = (
        rank_vector_only(entries, qf, raw_cos, bm25, cfg, raw_query=query) if mode == "vector" else
        rank_hybrid_rrf(entries, qf, raw_cos, bm25, cfg, min_bm25_score=min_bm25, raw_query=query)
    )  # fmt: skip
    pairs, _ = extract_explicit_citations(query)
    eff_docs = frozenset(qf.q_mentioned_docs) or _infer_statute_docs(qf.q_norm)
    chosen = pin_intra_article_companions(
        prim, all_s, entries, graph, top_k=top_k, explicit_pairs=pairs, effective_docs=eff_docs,
    ) if prim else []  # fmt: skip
    return [
        p if (not cfg.populate_parent_context or p.parent_context.strip())
        else p.model_copy(update={"parent_context": vc.resolve_statutory_parent_context(p)})
        for p in chosen
    ]  # fmt: skip


__all__ = [
    "IntraArticleCompanionGraph", "build_intra_article_companion_graph", "execute_non_bm25_lookup",
    "extract_explicit_citations", "has_statutory_domain_anchor",
    "is_unanchored_out_of_scope_domain", "pin_intra_article_companions", "rank_hybrid_rrf",
    "rank_vector_only",
]  # fmt: skip
