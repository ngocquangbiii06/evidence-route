"""W0-1 mechanical DAG, air-gap AST, vector contract, and retrieval metric tests (v3.5)."""

from __future__ import annotations

import ast
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evidence_route import legal
from evidence_route.contracts import EvidenceItem, LegalPassage
from scripts import v35_retrieval_metrics as rm


def test_v35_line_budgets_and_airgap_ast_invariants() -> None:
    """Enforce v3.5 package/total caps and AST zero-re, zero-network, leaf-DAG rules."""
    root = Path(__file__).resolve().parents[2] / "src" / "evidence_route"
    ldir = root / "legal"
    cnt = {p: len(p.read_text("utf-8").splitlines()) for p in root.rglob("*.py")}
    for pkg, cap in (("legal", 5_090), ("orchestrator", 3_640), ("rules", 2_240), ("api", 1_060)):
        assert sum(n for p, n in cnt.items() if p.is_relative_to(root / pkg)) <= cap
    assert all(n <= 500 for p, n in cnt.items() if p.is_relative_to(ldir))
    assert cnt[root / "mcp_servers" / "legal.py"] <= 215 and sum(cnt.values()) <= 26_220
    assert (ldir / "vector_contracts.py").is_file()
    net = frozenset("httpx urllib requests socket huggingface_hub".split())
    leaf = frozenset("contracts shared legal".split())
    for name in "vector_contracts.py onnx_inspect.py embedder.py vector_index.py hybrid.py".split():
        if not (path := ldir / name).is_file():
            continue
        for node in ast.walk(ast.parse(path.read_text("utf-8"), filename=str(path))):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"Relative import disallowed in {name}"
                mods = [node.module] if node.module else []
            for mod in mods:
                top = mod.split(".", 1)[0]
                assert top != "re" and top not in net, f"{name} imports {mod!r}"
                assert top != "evidence_route" or mod.split(".")[1] in leaf


def test_v35_vector_contracts_and_text_helpers() -> None:
    """Validate pinned E5 fingerprint, metas, HybridConfig, QueryEmbedder, and text helpers."""
    fp, h64 = legal.DEFAULT_PINNED_E5_MODEL.fingerprint, "a" * 64
    assert (fp.model_id, fp.dimension, fp.max_length) == (legal.E5_MODEL_ID, 384, 512)
    assert legal.VALID_LEGAL_RETRIEVAL_MODES == ("bm25", "vector", "hybrid")
    assert legal.is_hex_digest(fp.model_revision, length=40) and legal.is_hex_digest(fp.onnx_sha256)
    assert legal.is_hex_digest(fp.tokenizer_sha256)
    assert issubclass(legal.LegalVectorIntegrityError, legal.LegalVectorError)
    assert issubclass(legal.LegalVectorUnavailableError, legal.LegalVectorError)
    m = dict(fingerprint=fp, embeddings_npy_sha256=h64, archive_sha256=h64)
    assert legal.LegalVectorMeta(
        corpus_sha256=h64, passage_count=376, ev_rag_ids_sha256=h64, embed_inputs_sha256=h64, **m
    )
    assert legal.QueryVectorFixtureMeta(query_count=72, query_hashes_sha256=h64, **m)
    for bad in (
        {"model_revision": "z" * 40}, {"onnx_sha256": "A" * 64}, {"onnx_relpath": "/abs/m.onnx"},
        {"external_shards": (("../e.data", h64),)}, {"external_shards": (("s.data", "bad"),)},
    ):  # fmt: skip
        with pytest.raises(ValidationError):
            legal.EmbedderFingerprint(**{**fp.model_dump(), **bad})
    assert legal.HybridRetrievalConfig().rrf_k == 60
    for bad_cfg in (
        {"bm25_weight": 0.0, "vector_weight": 0.0}, {"min_vector_score": float("nan")},
        {"min_vector_score": 0.90, "min_vector_dense_rescue": 0.85}, {"candidate_pool_size": 51},
    ):  # fmt: skip
        with pytest.raises(ValidationError):
            legal.HybridRetrievalConfig(**bad_cfg)
    ns = SimpleNamespace(fingerprint=fp, encode_queries=bool, encode_passages=bool)
    assert isinstance(ns, legal.QueryEmbedder)
    q = legal.normalize_query_for_embedding(unicodedata.normalize("NFD", " query:  hạn  mức ví "))
    assert q == "query: hạn mức ví" and legal.normalize_query_for_embedding(q) == q
    for empty_like in ("", "   ", "query: ", "query:", "  query:  query: "):
        assert legal.normalize_query_for_embedding(empty_like) == "query: "
    for p_empty in ("", "   ", "passage: ", "passage:"):
        assert legal.normalize_query_for_embedding(p_empty, prefix="passage: ") == "passage: "
    p = LegalPassage(doc_id="L91", ref="L91:Điều 24 khoản 1", dieu="24", khoan="1",
        so_hieu="91/2025/QH15", quote="Bảo vệ trẻ em.")  # fmt: skip
    ctx = legal.resolve_statutory_parent_context(p)
    assert ctx.startswith("L91 (91/2025/QH15) — Điều 24:") and len(ctx) <= 160
    up = p.model_copy
    assert legal.resolve_statutory_parent_context(up(update={"parent_context": " A  B "})) == "A B"
    fmt = legal.format_passage_for_embedding(up(update={"parent_context": "passage: X"}))
    assert fmt.startswith("passage: X | L91:Điều 24 khoản 1:") and not fmt.startswith("passage: p")


def test_v35_retrieval_metrics_and_loader(tmp_path: Path) -> None:
    """Verify compound multi-clause scoring, EV_RAG dedup, wrong-doc=0, OOS error, and loader."""
    sc = rm.score_retrieval_case
    assert rm.canonicalize_statutory_ref("L91:Điều 8 khoản 4 điểm a") == ("L91", "8", "4")
    c_comp = rm.LegalRetrievalCase(
        query_id="q_dpl", cohort="direct_citation", query="Mức phạt Điều 8 k4+k5 L91",
        expected_articles=("L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"),
    )  # fmt: skip
    c_oos = rm.LegalRetrievalCase(query_id="q_oos", cohort="out_of_scope", query="Lãi suất gửi NH")
    for bad in ({"expected_articles": ("V76:Điều 1",)}, {"cohort": "paraphrase", "query": "ab"}):
        with pytest.raises(ValidationError):
            rm.LegalRetrievalCase(**{**c_oos.model_dump(), **bad})
    w = sc(c_comp, [("EV_RAG_1111", "V76:Điều 8 khoản 4")], k=3)
    assert (w.recall_at_k, w.all_clauses_hit_at_k, w.mrr_at_k) == (0.0, 0.0, 0.0)
    ev5 = EvidenceItem(evidence_id="EV_RAG_0003", run_id="r", agent="legal", tool="t",
        source_ref="L91:Điều 8 khoản 5", source_version="v")  # fmt: skip
    hits = [("EV_RAG_0001", "V76:Điều 1")] * 2 + [("EV_RAG_0002", "L91:Điều 8 khoản 4"), ev5]
    sf, sp = sc(c_comp, hits, k=3), sc(c_comp, hits[:3], k=3)
    assert (sf.recall_at_k, sf.all_clauses_hit_at_k, sf.mrr_at_k) == (1.0, 1.0, 0.5)
    assert (sp.recall_at_k, sp.all_clauses_hit_at_k) == (0.5, 0.0)
    se, sn = sc(c_oos, [], k=3, status="error"), sc(c_oos, [], k=3, status="insufficient")
    assert se.backend_error and se.false_hit is None and sn.false_hit is False
    ae = rm.aggregate_retrieval_metrics([se])["out_of_scope"]
    assert (ae.backend_error_count, ae.clean_negative_count, ae.false_hit_rate) == (1, 0, None)
    agg = rm.aggregate_retrieval_metrics([sf, sn, se])
    assert agg["direct_citation"].all_clauses_hit_at_k == 1.0
    assert (agg["out_of_scope"].false_hit_rate, agg["out_of_scope"].backend_error_count) == (0.0, 1)
    row = c_oos.model_dump_json().encode("utf-8")
    for raw, pat in ((b"\xef\xbb\xbf" + row, "BOM"), (row + b"\n" + row, "Duplicate")):
        (pf := tmp_path / f"{pat}.jsonl").write_bytes(raw)
        with pytest.raises(ValueError, match=pat):
            rm.load_legal_retrieval_cases(pf)
