"""Query-level OOS gate, directed companion pinning, and vector/hybrid RRF ranking."""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from evidence_route.contracts import LegalPassage
from evidence_route.legal import scoring as sc
from evidence_route.legal import vector_contracts as vc
from evidence_route.legal.embedder import OnnxMultilingualE5Embedder
from evidence_route.legal.vector_index import LegalVectorIndex, compute_ev_rag_ids_sha256
from evidence_route.shared.text_norm import fold_ascii

_ANCHOR_SINGLETONS = frozenset({"v76", "l91", "vbhn", "qh15"})
_ANCHOR_PHRASES = (
    ("du", "lieu"), ("vi", "dien", "tu"), ("trung", "gian"), ("thanh", "toan", "ho"), ("thu", "ho"),
    ("chi", "ho"), ("bu", "tru"), ("sinh", "trac"), ("chuyen", "tien", "dien", "tu"),
    ("cong", "thanh", "toan"), ("tai", "khoan", "dam", "bao"),
)  # fmt: skip
_OOS_SINGLETONS = frozenset({"gtgt", "tndn", "tncn", "margin"})
_OOS_PHRASES = (
    ("thue", "suat"), ("thue", "thu", "nhap"), ("thue", "gia", "tri"), ("quyet", "toan", "thue"),
    ("khau", "tru", "thue"), ("khau", "tru", "vat"), ("hoa", "don", "vat"), ("thue", "vat"),
    ("thue", "chuyen", "nhuong"), ("le", "phi", "truoc", "ba"), ("tiet", "kiem"), ("tien", "gui"),
    ("lai", "suat", "vay"), ("cho", "vay"), ("ky", "quy", "chung", "khoan"),
    ("tuoi", "nghi", "huu"), ("moi", "gioi", "bat", "dong", "san"),
)  # fmt: skip
_OOS_COOCCUR = (
    (("lai", "suat"), ("ngan", "hang")), (("ky", "quy"), ("chung", "khoan")),
    (("hoa", "don"), ("vat",)), (("khau", "tru"), ("vat",)),
)  # fmt: skip
_V76_TITLES = (("trung", "gian", "thanh", "toan"), *(
    ("thong", "tu", *s, n) for n in ("40", "41", "22") for s in ((), ("so",))
))  # fmt: skip
_CL_SEP, _CL_JOIN = frozenset({",", "+", "&"}), frozenset({",", "+", "&", "va", "hoac"})
_CL_UNITS = frozenset({"trieu", "ty", "nghin", "dong", "vnd"})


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


def _infer_statute_docs(q_norm: str) -> frozenset[str]:
    t = _toks(q_norm)
    l91 = _has(t, (("bao", "ve", "du", "lieu"),)) or (
        "luat" in t and _has(t, (("du", "lieu", "ca", "nhan"),))
    )
    v76 = _has(t, _V76_TITLES)
    return frozenset({"l91"} if l91 and not v76 else ({"v76"} if v76 and not l91 else ()))


def extract_mentioned_clauses(text: str) -> frozenset[str]:
    """Extract all cited clause numbers from query text via pure token scanning."""
    toks = "".join(
        c if (c.isascii() and (c.isalnum() or c in ("/", "%")))
        else (f" {c} " if c in _CL_SEP else (" " if c.isspace() else " ; "))
        for c in fold_ascii(text)
    ).split()  # fmt: skip
    found, state = set[str](), 0
    for j, t in enumerate(toks):
        if t == "khoan":
            state = 1
        elif state in (1, 3) and t.isascii() and t.isdigit() and 1 <= int(t) <= 99 and (
            j + 1 >= len(toks) or toks[j + 1] not in _CL_UNITS
        ):  # fmt: skip
            found.add(str(int(t)))
            state = 2
        else:
            state = 3 if (state in (2, 3) and t in _CL_JOIN) else 0
    return frozenset(found)


def is_unanchored_out_of_scope_domain(raw_query: str) -> bool:
    """Return True if ``raw_query`` triggers an out-of-scope domain without V76/L91 anchors."""
    toks, tset = (t := _toks(raw_query)), frozenset(t)
    if not toks or (tset & _ANCHOR_SINGLETONS) or _has(toks, _ANCHOR_PHRASES):
        return False
    if (tset & _OOS_SINGLETONS) or _has(toks, _OOS_PHRASES):
        return True
    return any(_has(toks, (a,)) and _has(toks, (b,)) for a, b in _OOS_COOCCUR)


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
    bm25: Sequence[float], cfg: vc.HybridRetrievalConfig,
) -> tuple[list[float], list[float], list[int]]:  # fmt: skip
    eff_docs = qf.q_mentioned_docs or _infer_statute_docs(qf.q_norm)
    clauses, eff, cites = extract_mentioned_clauses(qf.q_norm), [], []
    for i, e in enumerate(entries):
        dm, am, cm, _ = sc._match_entry_refs(e, qf)
        edm = dm or (bool(eff_docs) and e.doc_id_norm in eff_docs)
        ecm = cm or (bool(clauses) and e.clause_num in clauses)
        dp = cfg.doc_conflict_penalty if eff_docs and not edm else 0.0
        qref = bool(e.quote_referenced_articles & qf.q_mentioned_articles)
        ap = cfg.article_conflict_penalty if qf.q_mentioned_articles and not (am or qref) else 0.0
        eff.append(float(raw_cos[i]) - dp - ap)
        cb = (0.08 if ecm else 0.04) if edm else ((0.06 if ecm else 0.02) if not eff_docs else 0.0)
        cites.append(cb if am and (ecm or not clauses) else 0.0)
    med = float(np.median(np.asarray(eff, np.float64)))
    mv, mr, g = cfg.min_vector_score, cfg.min_vector_dense_rescue, cfg.min_vector_margin_over_median
    ls = cfg.min_bm25_lexical_support
    qual = [
        i for i, v in enumerate(eff) if v >= mv and (bm25[i] >= ls or (v >= mr and v - med >= g))
    ]
    return eff, cites, qual


def rank_vector_only(
    entries: Sequence[sc._IndexedPassage], qf: sc._QueryFeatures, raw_cos: NDArray[np.float32],
    bm25: Sequence[float], cfg: vc.HybridRetrievalConfig,
) -> tuple[list[tuple[float, int]], list[float]]:  # fmt: skip
    """Rank passages in ``vector`` mode and return ``(primary_ranked, all_scores)``."""
    if not entries:
        return [], []
    eff, cites, qual = _prepare_signals(entries, qf, raw_cos, bm25, cfg)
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
    min_bm25_score: float = sc._DEFAULT_MIN_SCORE,
) -> tuple[list[tuple[float, int]], list[float]]:  # fmt: skip
    """Fuse BM25 and dense vector legs with RRF and return ``(primary_ranked, all_scores)``."""
    if not entries:
        return [], []
    eff, cites, qual = _prepare_signals(entries, qf, raw_cos, bm25, cfg)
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


def pin_intra_article_companions(
    primary_ranked: Sequence[tuple[float, int]], all_scores: Sequence[float],
    entries: Sequence[sc._IndexedPassage], graph: IntraArticleCompanionGraph, *, top_k: int,
    mentioned_clauses: frozenset[str] = frozenset(),
) -> list[LegalPassage]:  # fmt: skip
    """Pin highest-priority directed intra-article companion at rank 2 and deduplicate to top_k."""
    if top_k <= 0 or not primary_ranked:
        return []
    top1, cl = primary_ranked[0][1], mentioned_clauses
    if top_k == 1:
        return [entries[top1].passage]
    t1, pinned = entries[top1], []
    if len(cl) >= 2 and t1.doc_id_norm and t1.article_num and t1.clause_num in cl:
        pinned = sorted((
            j for j, e in enumerate(entries) if j != top1 and e.clause_num in cl
            and (e.doc_id_norm, e.article_num) == (t1.doc_id_norm, t1.article_num)
        ), key=lambda j: _rkey(entries, all_scores[j], j))  # fmt: skip
    if not pinned:
        rs = [j for j in graph.specific_reverse[top1] if not cl or entries[j].clause_num in cl]
        ru = [j for j in graph.umbrella_reverse[top1] if all_scores[j] >= 0.35]
        pool = graph.forward_targets[top1] or rs or (
            [j for j in ru if entries[j].clause_num in cl] if cl else ru
        )  # fmt: skip
        pinned = [min(pool, key=lambda j: _rkey(entries, all_scores[j], j))] if pool else []
    order = [top1, *pinned, *(idx for _, idx in primary_ranked[1:])]
    for _, p_idx in primary_ranked[:2]:
        ft = graph.forward_targets[p_idx]
        order.extend(sorted(ft, key=lambda j: _rkey(entries, all_scores[j], j)))
    out, seen = [], set[tuple[str, str]]()
    for p in (entries[idx].passage for idx in order):
        if (k := (p.ref, p.quote)) not in seen:
            seen.add(k)
            out.append(p)
            if len(out) >= top_k:
                break
    return out


def _vec_meta(ip: Path | None, mp: Path | None) -> tuple[Path, Path, vc.LegalVectorMeta | None]:
    r_ip = ip or vc.DEFAULT_LEGAL_VECTORS_PATH
    r_mp = mp or (r_ip.with_suffix(".meta.json") if ip else vc.DEFAULT_LEGAL_VECTORS_META_PATH)
    try:
        return r_ip, r_mp, vc.LegalVectorMeta.model_validate_json(r_mp.read_text("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return r_ip, r_mp, None


def _compute_cache_descriptor(
    mode: vc.LegalRetrievalMode, min_s: float, def_min: float, def_corp: bool,
    ps: Sequence[LegalPassage], vi: LegalVectorIndex | None, paths: tuple[Path | None, Path | None],
    emb: vc.QueryEmbedder | None, cfg: vc.HybridRetrievalConfig,
) -> str:  # fmt: skip
    if mode == "bm25" and def_corp and min_s == def_min:
        return "bm25:default"
    ev = compute_ev_rag_ids_sha256(ps)[1]
    sig = vi.embeddings_npy_sha256 if vi else ("none" if mode == "bm25" else "")
    if not sig:
        r_ip, r_mp, m = _vec_meta(*paths)
        if m and (m.passage_count, m.ev_rag_ids_sha256) == (len(ps), ev):
            sig = m.embeddings_npy_sha256
        for p in () if sig else (r_mp, r_ip):
            with contextlib.suppress(OSError):
                sig = hashlib.sha256(p.read_bytes()).hexdigest()
                break
        sig = sig or f"missing:{r_ip.name}"
    fp = emb.fingerprint if emb else vc.DEFAULT_PINNED_E5_MODEL.fingerprint
    raw = "\n".join((mode, f"{min_s:.6f}", ev, sig, fp.model_dump_json(), cfg.model_dump_json()))
    return f"{mode}:{hashlib.sha256(raw.encode()).hexdigest()[:16]}"


def _resolve_vector_index(
    ps: Sequence[LegalPassage], mode: vc.LegalRetrievalMode, vi: LegalVectorIndex | None,
    paths: tuple[Path | None, Path | None], emb: vc.QueryEmbedder | None,
) -> tuple[LegalVectorIndex, vc.QueryEmbedder]:  # fmt: skip
    inj, r_emb = emb is not None, emb or OnnxMultilingualE5Embedder.from_local_dir()
    ev, fp = compute_ev_rag_ids_sha256(ps)[1], r_emb.fingerprint
    if vi is not None:
        vi.verify_compatible_embedder(r_emb)
        if vi.passage_count != len(ps) or vi.ev_rag_ids_sha256 != ev:
            raise vc.LegalVectorIntegrityError("Injected LegalVectorIndex mismatches passages.")
        return vi, r_emb
    ip, mp, m = _vec_meta(*paths)
    exp = paths[0] is not None or paths[1] is not None
    ok = bool(m and (m.passage_count, m.ev_rag_ids_sha256, m.fingerprint) == (len(ps), ev, fp))
    if exp or (ip.is_file() and (ok or (not inj and mp.is_file()))):
        return LegalVectorIndex.load_verified(ip, mp, passages=ps, expected_fingerprint=fp), r_emb
    if inj:
        return LegalVectorIndex.build_from_passages(ps, embedder=r_emb), r_emb
    raise vc.LegalVectorUnavailableError(f"Missing legal vector snapshot ({ip}) for {mode}.")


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
        rank_vector_only(entries, qf, raw_cos, bm25, cfg) if mode == "vector"
        else rank_hybrid_rrf(entries, qf, raw_cos, bm25, cfg, min_bm25_score=min_bm25)
    )  # fmt: skip
    cl = extract_mentioned_clauses(qf.q_norm)
    chosen = pin_intra_article_companions(
        prim, all_s, entries, graph, top_k=top_k, mentioned_clauses=cl
    ) if prim else []  # fmt: skip
    return [
        p if (not cfg.populate_parent_context or p.parent_context.strip())
        else p.model_copy(update={"parent_context": vc.resolve_statutory_parent_context(p)})
        for p in chosen
    ]  # fmt: skip


__all__ = [
    "IntraArticleCompanionGraph", "build_intra_article_companion_graph", "execute_non_bm25_lookup",
    "extract_mentioned_clauses", "is_unanchored_out_of_scope_domain",
    "pin_intra_article_companions", "rank_hybrid_rrf", "rank_vector_only",
]  # fmt: skip
