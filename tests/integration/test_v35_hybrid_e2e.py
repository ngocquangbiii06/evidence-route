"""End-to-end integration tests for v3.5 hybrid legal retrieval wiring (W2-1)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from evidence_route import legal as _lg
from evidence_route import rules as _r
from evidence_route.api.app import create_app
from evidence_route.contracts import EvidenceItem, ToolResult
from evidence_route.llm.replay import ReplayStore
from evidence_route.mcp_servers import legal as legal_mcp
from evidence_route.orchestrator.engine import OrchestratorEngine
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.result_select import _merge_legal_results
from evidence_route.orchestrator.runtime import EngineRunResult, build_default_mcp_pool
from evidence_route.orchestrator.single_agent import SingleAgentRunner
from evidence_route.orchestrator.verify_pipeline import evaluate_rules_and_verify
from evidence_route.planning import extract_premises

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGAL_CHUNKS_PATH = REPO_ROOT / "data/replay/legal_chunks.json"
QUERY_VECTORS_NPZ = REPO_ROOT / "tests/fixtures/legal_test_query_vectors.npz"
DEMO_PRESETS_PATH = REPO_ROOT / "configs/demo_presets.json"

DPL_QUERY = (
    "Nếu toàn công ty bị xử phạt vi phạm hành chính trong năm 2026 do vi phạm quy định "
    "chuyển dữ liệu cá nhân xuyên biên giới, căn cứ doanh thu năm 2025 trong bộ dữ liệu BI "
    "và Luật Bảo vệ dữ liệu cá nhân, mức phạt tiền tối đa áp dụng là bao nhiêu VND?"
)
DPL_LEGAL_QUERY = (
    "L91 Nếu toàn công ty bị xử phạt vi phạm hành chính trong năm 2026 do vi phạm quy định "
    "chuyển dữ liệu cá nhân xuyên biên giới, căn cứ doanh thu năm 2025 và Luật Bảo vệ dữ "
    "liệu cá nhân, mức phạt tiền tối đa áp dụng là bao nhiêu VND?"
)
EWALLET_MULTI_QUERY = (
    "Kiểm tra tổng hợp hóa đơn r0008 (khách hàng cá nhân không phải đơn vị chấp nhận thanh "
    "toán, đã chi trước đó 50.000.000 đồng qua cùng ví điện tử trong tháng 01/2026): (1) tổng "
    "chi tháng có vượt hạn mức 100 triệu đồng theo V76 không, (2) hóa đơn chiếm bao nhiêu % "
    "doanh thu kênh EWallet tháng 01/2026, và (3) yêu cầu về tổng số dư tài khoản đảm bảo "
    "thanh toán ví điện tử theo V76 Điều 27 khoản 1 là gì?"
)


class _StubEmbedder:
    fingerprint: _lg.EmbedderFingerprint = _lg.DEFAULT_PINNED_E5_MODEL.fingerprint

    def encode_queries(self, items: Sequence[str]) -> NDArray[np.float32]:
        arr = np.zeros((len(items), self.fingerprint.dimension), dtype=np.float32)
        arr[:, 0] = 1.0 if items else 0.0
        return arr

    encode_passages = encode_queries


@pytest.fixture(scope="module")
def precomputed_embedder() -> _lg.PrecomputedQueryEmbedder:
    return _lg.PrecomputedQueryEmbedder.from_files(
        QUERY_VECTORS_NPZ, QUERY_VECTORS_NPZ.with_suffix(".meta.json")
    )


def _legal_result(refs: Sequence[str], *, run_id: str) -> ToolResult:
    by_ref = {p["ref"]: p for p in json.loads(LEGAL_CHUNKS_PATH.read_text("utf-8"))["passages"]}
    passages = [by_ref[r] for r in refs]
    evs = [
        EvidenceItem(
            evidence_id=_lg.make_legal_evidence_id(p["ref"], p["quote"]), run_id=run_id,
            agent="legal", tool="legal_lookup", source_ref=p["ref"],
            source_version=_lg.LEGAL_SOURCE_VERSION, value=p["ref"], quote=p["quote"],
        )
        for p in passages
    ]  # fmt: skip
    return ToolResult(status="ok", evidence=evs, data={"corpus": "legal", "passages": passages})


def _bi_2025_result(run_id: str) -> ToolResult:
    ev = EvidenceItem(
        evidence_id="EV_BI_dpl2025rev", run_id=run_id, agent="bi", tool="aggregate_metric",
        source_ref="bi:Revenue", source_version="bi-demo-v1", value=Decimal("84000000000"),
        unit="VND", quote="coverage=[2025-01-01, 2026-04-01) period=[2025-01-01, 2026-01-01)",
    )  # fmt: skip
    sc = dict(metric_id="Revenue", unit="VND", scale=0, start="2025-01-01", end="2026-01-01")
    cv = {"start": "2025-01-01", "end": "2026-04-01"}
    return ToolResult(status="ok", evidence=[ev], data={"scope": sc, "coverage": cv})


def _assert_parent_context_merged(legal_results: Sequence[ToolResult], run_id: str) -> None:
    merged = _merge_legal_results([*legal_results, legal_results[0]], run_id=run_id)
    assert merged is not None and merged.status == "ok" and merged.evidence
    by_key = {(p["ref"], p["quote"]): p for p in merged.data.get("passages", [])}
    for ev in merged.evidence:
        assert ev.evidence_id.startswith("EV_RAG_")
        matched = by_key.get((ev.source_ref, ev.quote))
        assert matched and isinstance(matched.get("parent_context"), str)
        assert matched["parent_context"].strip() != ""


def _assert_grounded(
    res: EngineRunResult | dict[str, Any], *, rule_id: str, refs: set[str], extra_prefix: str
) -> None:
    d = res.model_dump(mode="json") if isinstance(res, EngineRunResult) else res
    assert d["response"]["status"] == "answered"
    claims = d["response"]["claims"]
    derived = [c for c in claims if c["kind"] == "derived" and c["rule_id"] == rule_id]
    by_id = {ev["evidence_id"]: ev for ev in d["evidence"]}
    cited = derived[0]["evidence_ids"]
    rag_refs = {by_id[eid]["source_ref"] for eid in cited if eid.startswith("EV_RAG_")}
    assert all(any(ref.startswith(req) for ref in rag_refs) for req in refs)
    assert any(eid.startswith(extra_prefix) for eid in cited)
    assert any(eid.startswith("EV_CALC_") for eid in cited)


def _make_spied_pool(emb: _lg.PrecomputedQueryEmbedder, bucket: list[ToolResult]) -> MCPToolPool:
    pool = build_default_mcp_pool(mode="offline", legal_retrieval_mode="hybrid", legal_embedder=emb)
    orig = pool.call_tool

    async def _wrapped(**kwargs: Any) -> ToolResult:
        res = await orig(**kwargs)
        if kwargs.get("agent") == "legal":
            bucket.append(res)
        return res

    pool.call_tool = _wrapped  # type: ignore[method-assign]
    return pool


def test_dpl_penalty_requires_both_clauses_and_hard_abstains() -> None:
    run_id, trace_id = "run_dpl_clause_check", "trace_dpl_clause_check"
    bi_res, prems = _bi_2025_result(run_id), {"violation_year": 2026}
    for unrelated in (["V76:Điều 26 khoản 1"], ["L91:Điều 8 khoản 3"]):
        out = _r.evaluate_dpl_cross_border_penalty_cap(
            run_id=run_id, bi_result=bi_res,
            legal_result=_legal_result(unrelated, run_id=run_id), premises=prems,
        )  # fmt: skip
        assert out.status == "abstained" and out.reason_code == "legal_statute_mismatch"
        assert not out.calc_evidence and not out.derived_claims
    for single in (["L91:Điều 8 khoản 4"], ["L91:Điều 8 khoản 5"]):
        leg = _legal_result(single, run_id=run_id)
        out = _r.evaluate_dpl_cross_border_penalty_cap(
            run_id=run_id, bi_result=bi_res, legal_result=leg, premises=prems
        )
        assert out.status == "abstained" and out.reason_code == "missing_statutory_clause_mismatch"
        resp, evs, _ = evaluate_rules_and_verify(
            run_id=run_id, trace_id=trace_id, query=DPL_QUERY, premises=extract_premises(DPL_QUERY),
            subtask_results={"bi_1": bi_res, "leg_1": leg}, planned_agents=("bi", "legal"),
        )  # fmt: skip
        assert resp.status == "abstained" and not evs
    both_leg = _legal_result(["L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"], run_id=run_id)
    ok_out = _r.evaluate_dpl_cross_border_penalty_cap(
        run_id=run_id, bi_result=bi_res, legal_result=both_leg, premises=prems
    )
    assert ok_out.status == "ok" and len(ok_out.derived_claims) == 1
    rag_ids = [eid for eid in ok_out.derived_claims[0].evidence_ids if eid.startswith("EV_RAG_")]
    assert rag_ids == [ev.evidence_id for ev in both_leg.evidence]

    # W2-01: single 8(4) with cross-reference tail or duplicated EV_RAG ID must hard-abstain.
    ev4, ev5 = both_leg.evidence[0], both_leg.evidence[1]
    for bad_ref, exp_rc in (
        ("L91:Điều 8 khoản 4, dẫn chiếu Điều 9 khoản 5", "missing_statutory_clause_mismatch"),
        ("L91:Điều 8 khoản 4; dẫn chiếu khoản 5", "missing_statutory_clause_mismatch"),
        ("L91:Điều 8 khoản 4 (xem khoản 5)", "missing_statutory_clause_mismatch"),
        ("L91:Điều 9 khoản 5, dẫn chiếu Điều 8 khoản 4", "legal_statute_mismatch"),
        ("L91:Điều 8, dẫn chiếu Điều 9 khoản 5", "legal_statute_mismatch"),
    ):
        leg_x = ToolResult(status="ok", evidence=[ev4.model_copy(update={"source_ref": bad_ref})])
        ox = _r.evaluate_dpl_cross_border_penalty_cap(
            run_id=run_id, bi_result=bi_res, legal_result=leg_x, premises=prems
        )
        assert ox.status == "abstained" and ox.reason_code == exp_rc and not ox.derived_claims
        rx, ex, _ = evaluate_rules_and_verify(
            run_id=run_id, trace_id=trace_id, query=DPL_QUERY, premises=extract_premises(DPL_QUERY),
            subtask_results={"bi_1": bi_res, "leg_1": leg_x}, planned_agents=("bi", "legal"),
        )  # fmt: skip
        assert rx.status == "abstained" and not ex
    dup_id_leg = ToolResult(
        status="ok", evidence=[ev4, ev5.model_copy(update={"evidence_id": ev4.evidence_id})]
    )
    od = _r.evaluate_dpl_cross_border_penalty_cap(
        run_id=run_id, bi_result=bi_res, legal_result=dup_id_leg, premises=prems
    )
    assert od.status == "abstained" and od.reason_code == "missing_statutory_clause_mismatch"
    rev_leg = ToolResult(status="ok", evidence=[ev5, ev4])
    orv = _r.evaluate_dpl_cross_border_penalty_cap(
        run_id=run_id, bi_result=bi_res, legal_result=rev_leg, premises=prems
    )
    assert orv.status == "ok"
    assert [i for i in orv.derived_claims[0].evidence_ids if i.startswith("EV_RAG_")] == [
        ev5.evidence_id, ev4.evidence_id,
    ]  # fmt: skip


def test_w2_01_dpl_contiguous_primary_clause_guard() -> None:
    run_id, trace_id = "run_w201_r2", "trace_w201_r2"
    bi_res, prems = _bi_2025_result(run_id), {"violation_year": 2026}
    ev4, ev5 = _legal_result(["L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"], run_id=run_id).evidence
    for spoof_ref in (
        "L91:Điều 8 \u2013 xem khoản 5 Điều 9",
        "L91:Điều 8 xem khoản 5 Điều 9",
        "L91:Điều 8 - xem khoản 5 Điều 9",
        "L91:Điều 8 khoản 5 Điều 9",
    ):
        leg_s = ToolResult(
            status="ok", evidence=[ev4, ev5.model_copy(update={"source_ref": spoof_ref})]
        )
        out = _r.evaluate_dpl_cross_border_penalty_cap(
            run_id=run_id, bi_result=bi_res, legal_result=leg_s, premises=prems
        )
        assert out.status == "abstained" and out.reason_code == "missing_statutory_clause_mismatch"
        rs, es, _ = evaluate_rules_and_verify(
            run_id=run_id, trace_id=trace_id, query=DPL_QUERY, premises=extract_premises(DPL_QUERY),
            subtask_results={"bi_1": bi_res, "leg_1": leg_s}, planned_agents=("bi", "legal"),
        )  # fmt: skip
        assert rs.status == "abstained" and not es
    k5_rev = ToolResult(
        status="ok", evidence=[ev4, ev5.model_copy(update={"source_ref": "L91:Khoản 5 Điều 8"})]
    )
    ok = _r.evaluate_dpl_cross_border_penalty_cap(
        run_id=run_id, bi_result=bi_res, legal_result=k5_rev, premises=prems
    )
    assert ok.status == "ok"
    leg4 = ToolResult(status="ok", evidence=[ev4])
    q_m = "Dựa trên doanh thu công ty, tính mức phạt tối đa vi phạm chuyển dữ liệu xuyên biên giới."
    for p_m in (None, {"violation_year": None}, extract_premises(q_m)):
        om = _r.evaluate_dpl_cross_border_penalty_cap(
            run_id=run_id, bi_result=bi_res, legal_result=leg4, premises=p_m
        )
        assert om.status == "needs_clarification" and not om.derived_claims and not om.calc_evidence
    p25 = extract_premises("Dựa trên doanh thu năm 2025, tính mức phạt tối đa chuyển dữ liệu.")
    assert p25.violation_year is None and not p25.missing_premise_keys
    or25 = _r.evaluate_dpl_cross_border_penalty_cap(
        run_id=run_id, bi_result=bi_res, legal_result=leg4, premises=p25
    )
    assert or25.status == "abstained" and or25.reason_code == "missing_statutory_clause_mismatch"


def test_hybrid_e2e_dpl_and_ewallet_across_m_k_s_and_api(
    precomputed_embedder: _lg.PrecomputedQueryEmbedder,
) -> None:
    dpl_refs, ew_refs = {"L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"}, {"V76:Điều 26"}
    r_dpl, r_ew = _r.RULE_DPL_CROSS_BORDER_PENALTY_CAP, _r.RULE_EWALLET_MONTHLY_LIMIT

    async def _run_all() -> None:
        for variant in ("M", "K"):
            d_leg, e_leg = list[ToolResult](), list[ToolResult]()
            d_res = await OrchestratorEngine(
                mcp_pool=_make_spied_pool(precomputed_embedder, d_leg), variant=variant
            ).run(DPL_QUERY)
            _assert_grounded(d_res, rule_id=r_dpl, refs=dpl_refs, extra_prefix="EV_BI_")
            _assert_parent_context_merged(d_leg, d_res.run_id)
            e_res = await OrchestratorEngine(
                mcp_pool=_make_spied_pool(precomputed_embedder, e_leg), variant=variant
            ).run(EWALLET_MULTI_QUERY, attached_receipt_ids=["r0008"])
            _assert_grounded(e_res, rule_id=r_ew, refs=ew_refs, extra_prefix="EV_REC_")
            assert len(e_leg) >= 2
            _assert_parent_context_merged(e_leg, e_res.run_id)
        s_pool = build_default_mcp_pool(
            mode="offline", legal_retrieval_mode="hybrid", legal_embedder=precomputed_embedder
        )
        s_dpl = await SingleAgentRunner(mcp_pool=s_pool).run(DPL_QUERY)
        _assert_grounded(s_dpl, rule_id=r_dpl, refs=dpl_refs, extra_prefix="EV_BI_")
        s_ew = await SingleAgentRunner(mcp_pool=s_pool).run(
            EWALLET_MULTI_QUERY, attached_receipt_ids=["r0008"]
        )
        _assert_grounded(s_ew, rule_id=r_ew, refs=ew_refs, extra_prefix="EV_REC_")

    anyio.run(_run_all)
    preset = next(
        p for p in json.loads(DEMO_PRESETS_PATH.read_text("utf-8"))
        if p["preset_id"] == "flagship_120m_answered"
    )  # fmt: skip
    app = create_app(
        mode="offline", legal_retrieval_mode="hybrid", legal_embedder=precomputed_embedder
    )
    with TestClient(app) as client:
        d = client.post("/v1/query", json={"query": DPL_QUERY, "variant": "M"}).json()
        _assert_grounded(d, rule_id=r_dpl, refs=dpl_refs, extra_prefix="EV_BI_")
        q_ew, att_ew = preset["query"], preset["attached_receipt_ids"]
        body = {"query": q_ew, "attached_receipt_ids": att_ew, "variant": "M"}
        e = client.post("/v1/query", json=body).json()
        _assert_grounded(e, rule_id=r_ew, refs=ew_refs, extra_prefix="EV_REC_")


def test_mcp_pool_cache_isolation_and_custom_replay_version(
    tmp_path: Path, precomputed_embedder: _lg.PrecomputedQueryEmbedder
) -> None:
    store, emb = ReplayStore(tmp_path), precomputed_embedder
    l_kw: dict[str, Any] = {
        "role": "legal", "agent": "legal", "tool": "legal_lookup",
        "args": {"query": DPL_LEGAL_QUERY, "top_k": 3},
    }  # fmt: skip
    r_kw: dict[str, Any] = {
        "role": "receipt", "agent": "receipt", "tool": "receipt_get",
        "args": {"receipt_id": "r0001"}, "attached_receipt_ids": ["r0001"],
    }  # fmt: skip
    b_kw: dict[str, Any] = {"role": "bi", "agent": "bi", "tool": "describe_dataset", "args": {}}

    def _pool(mode: str, **kw: Any) -> MCPToolPool:
        return build_default_mcp_pool(
            mode="offline", replay_store=store, legal_retrieval_mode=mode, **kw
        )

    def _pctx(res: ToolResult) -> str:
        return str(res.data["passages"][0]["parent_context"])

    async def _run() -> None:
        b_rec, b_ro = _pool("bm25", record_replay=True), _pool("bm25", replay_only=True)
        h_ro = _pool("hybrid", replay_only=True, legal_embedder=emb)
        h_rec = _pool("hybrid", record_replay=True, legal_embedder=emb)
        r_b = await b_rec.call_tool(run_id="run_c1", **l_kw)
        assert r_b.status == "ok" and _pctx(r_b) == ""
        assert (await b_rec.call_tool(run_id="run_c1", **r_kw)).status == "ok"
        assert (await b_rec.call_tool(run_id="run_c1", **b_kw)).status == "ok"
        miss = await h_ro.call_tool(run_id="run_c2", **l_kw)
        assert miss.status == "error" and "REPLAY_CACHE_MISS" in miss.warnings
        assert (await h_ro.call_tool(run_id="run_c2", **r_kw)).status == "ok"
        assert (await h_ro.call_tool(run_id="run_c2", **b_kw)).status == "ok"
        r_h = await h_rec.call_tool(run_id="run_c3", **l_kw)
        assert r_h.status == "ok" and _pctx(r_h).strip()
        assert _pctx(await b_ro.call_tool(run_id="run_c4", **l_kw)) == ""
        assert _pctx(await h_ro.call_tool(run_id="run_c4", **l_kw)).strip()

    anyio.run(_run)
    for desc, exp_leg in (
        ("bm25:default", "v_custom"),
        ("hybrid:0123456789abcdef", "v_custom:hybrid:0123456789abcdef"),
    ):
        p = MCPToolPool(
            replay_version="v_custom",
            agent_cache_descriptors={"legal": desc, "receipt": "x", "bi": "y"},
        )
        assert [p._effective_replay_version(a) for a in ("legal", "receipt", "bi")] == [
            exp_leg, "v_custom", "v_custom",
        ]  # fmt: skip


def test_runtime_rejects_http_rag_with_non_bm25_or_embedder(
    monkeypatch: pytest.MonkeyPatch, precomputed_embedder: _lg.PrecomputedQueryEmbedder
) -> None:
    monkeypatch.setenv("TRUST_LAYER_RAG_URL", "http://127.0.0.1:9999")
    monkeypatch.delenv("EVIDENCE_ROUTE_LEGAL_RETRIEVAL_MODE", raising=False)
    for kw in (
        {"mode": "live", "use_local_legal_corpus": False, "legal_retrieval_mode": "hybrid"},
        {"mode": "live", "use_local_legal_corpus": False, "legal_embedder": _StubEmbedder()},
    ):
        with pytest.raises(ValueError, match="HTTP legal backend"):
            build_default_mcp_pool(**kw)
    monkeypatch.setenv("EVIDENCE_ROUTE_LEGAL_RETRIEVAL_MODE", "vector")
    with pytest.raises(ValueError, match="HTTP legal backend"):
        build_default_mcp_pool(mode="live", use_local_legal_corpus=False)
    with pytest.raises(ValueError, match="Unsupported legal_retrieval_mode"):
        build_default_mcp_pool(mode="offline", legal_retrieval_mode="invalid")
    pool_ok = build_default_mcp_pool(
        mode="live", use_local_legal_corpus=True,
        legal_retrieval_mode="hybrid", legal_embedder=precomputed_embedder,
    )  # fmt: skip
    assert pool_ok._effective_replay_version("legal").startswith("v2:hybrid:")


def test_legal_mcp_cli_validation_and_default_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("EVIDENCE_ROUTE_LEGAL_")}
    base_env["PYTHONPATH"] = str(REPO_ROOT / "src")
    cmd, url = [sys.executable, "-m", "evidence_route.mcp_servers.legal"], "http://127.0.0.1:9999"
    cases = (
        (["--base-url", url, "--retrieval-mode", "hybrid"], {}),
        (["--retrieval-mode", "vector"], {"EVIDENCE_ROUTE_LEGAL_URL": url}),
        ([], {"EVIDENCE_ROUTE_LEGAL_URL": url, "EVIDENCE_ROUTE_LEGAL_RETRIEVAL_MODE": "hybrid"}),
        (["--retrieval-mode", "invalid_mode"], {}),
    )
    for cli_args, extra_env in cases:
        proc = subprocess.run(
            [*cmd, *cli_args], env={**base_env, **extra_env},
            capture_output=True, text=True, encoding="utf-8", check=False, timeout=30,
        )  # fmt: skip
        assert proc.returncode == 2, proc.stderr
    captured: list[Any] = []
    dummy = type("_Srv", (), {"run": staticmethod(lambda t: None)})()
    for var in ("LEGAL_URL", "LEGAL_PASSAGES", "LEGAL_RETRIEVAL_MODE"):
        monkeypatch.delenv(f"EVIDENCE_ROUTE_{var}", raising=False)
    monkeypatch.setattr(
        legal_mcp, "build_legal_server",
        lambda b, default_run_id="run_local": (captured.append(b), dummy)[1],
    )  # fmt: skip
    legal_mcp.main(["--retrieval-mode", "hybrid"])
    assert len(captured) == 1 and isinstance(captured[0], _lg.InMemoryLegalBackend)
    assert captured[0].retrieval_mode == "hybrid" and len(captured[0]._passages) == 376


def test_lazy_startup_and_legal_backend_error_on_missing_model_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVIDENCE_ROUTE_EMBED_MODEL_DIR", str(tmp_path / "missing_e5_model"))
    pool = build_default_mcp_pool(mode="offline", legal_retrieval_mode="hybrid")
    app = create_app(mode="offline", legal_retrieval_mode="hybrid")
    kw: dict[str, Any] = {
        "role": "legal", "agent": "legal", "tool": "legal_lookup",
        "args": {"query": "Hạn mức giao dịch ví điện tử cá nhân", "top_k": 3},
        "run_id": "run_lazy_err",
    }  # fmt: skip
    res = anyio.run(lambda: pool.call_tool(**kw))
    assert res.status == "error" and "LEGAL_BACKEND_ERROR" in res.warnings
    q = "Theo Luật Bảo vệ dữ liệu cá nhân, thời hạn thông báo vi phạm là bao lâu?"
    with TestClient(app) as client:
        api_res = client.post("/v1/query", json={"query": q, "variant": "M"})
        assert api_res.status_code == 200 and api_res.json()["response"]["status"] == "abstained"
        trace = client.get(f"/v1/traces/{api_res.json()['trace_id']}").json()["trace"]
        assert any(s["agent"] == "legal" and s["status"] == "error" for s in trace)


def test_w2_04_default_corpus_snapshot_fails_closed_with_injected_embedder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    precomputed_embedder: _lg.PrecomputedQueryEmbedder,
) -> None:  # fmt: skip
    class _SpyEmbedder(_StubEmbedder):
        def __init__(self, inner: _lg.PrecomputedQueryEmbedder | None = None) -> None:
            self._inner, self.passage_calls = inner, 0

        def encode_queries(self, items: Sequence[str]) -> NDArray[np.float32]:
            return (
                self._inner.encode_queries(items) if self._inner else super().encode_queries(items)
            )

        def encode_passages(self, items: Sequence[str]) -> NDArray[np.float32]:
            self.passage_calls += 1
            return super().encode_passages(items)

    corrupt_meta = tmp_path / "corrupt.meta.json"
    corrupt_meta.write_text("{not-json", encoding="utf-8")
    kw: dict[str, Any] = {
        "role": "legal", "agent": "legal", "tool": "legal_lookup",
        "args": {"query": DPL_LEGAL_QUERY, "top_k": 3}, "run_id": "run_w204",
    }  # fmt: skip
    for attr, bad_path, exc_cls in (
        ("DEFAULT_LEGAL_VECTORS_PATH", tmp_path / "missing.npz", _lg.LegalVectorUnavailableError),
        ("DEFAULT_LEGAL_VECTORS_META_PATH", corrupt_meta, _lg.LegalVectorIntegrityError),
    ):
        with monkeypatch.context() as mp:
            mp.setattr(_lg.vector_contracts, attr, bad_path)
            spy = _SpyEmbedder(precomputed_embedder)
            for emb in (precomputed_embedder, spy):
                pool = build_default_mcp_pool(
                    mode="offline", legal_retrieval_mode="hybrid", legal_embedder=emb
                )
                res = anyio.run(lambda p=pool: p.call_tool(**kw))
                assert res.status == "error" and res.warnings == ["LEGAL_BACKEND_ERROR"]
            bk = _lg.InMemoryLegalBackend.from_json_file(retrieval_mode="hybrid", embedder=spy)
            with pytest.raises(exc_cls):
                anyio.run(bk.lookup, DPL_LEGAL_QUERY, 3)
            assert spy.passage_calls == 0

    custom_spy = _SpyEmbedder()
    full_376 = _lg.InMemoryLegalBackend.from_json_file()._passages
    custom_bk = _lg.InMemoryLegalBackend(full_376[:3], retrieval_mode="hybrid", embedder=custom_spy)
    assert anyio.run(lambda: custom_bk.lookup("dịch vụ trung gian thanh toán", 2))
    assert custom_spy.passage_calls == 1

    # W2-04 R2: cloned repo_root with byte-identical legal_chunks.json must fail closed on missing
    # .npz or corrupt .meta.json (0 in-memory rebuilds), and direct 376-passage init also requires
    # a verified snapshot.
    tmp_repo = tmp_path / "cloned_repo"
    (tmp_repo / "data" / "replay").mkdir(parents=True)
    shutil.copy2(LEGAL_CHUNKS_PATH, tmp_repo / "data/replay/legal_chunks.json")
    shutil.copytree(REPO_ROOT / "configs", tmp_repo / "configs")
    shutil.copytree(REPO_ROOT / "data/receipts", tmp_repo / "data/receipts")
    for setup_corrupt in (False, True):
        if setup_corrupt:
            shutil.copy2(_lg.DEFAULT_LEGAL_VECTORS_PATH, tmp_repo / "data/replay/legal_vectors.npz")
            (tmp_repo / "data/replay/legal_vectors.meta.json").write_text("{bad", encoding="utf-8")
        spy_r = _SpyEmbedder(precomputed_embedder)
        for emb in (precomputed_embedder, spy_r):
            pool_r = build_default_mcp_pool(
                repo_root=tmp_repo, mode="offline",
                legal_retrieval_mode="hybrid", legal_embedder=emb,
            )  # fmt: skip
            res_r = anyio.run(lambda p=pool_r: p.call_tool(**kw))
            assert res_r.status == "error" and res_r.warnings == ["LEGAL_BACKEND_ERROR"]
        assert spy_r.passage_calls == 0
    with monkeypatch.context() as mp:
        mp.setattr(_lg.vector_contracts, "DEFAULT_LEGAL_VECTORS_PATH", tmp_path / "no_shipped.npz")
        spy_376 = _SpyEmbedder(precomputed_embedder)
        bk_376 = _lg.InMemoryLegalBackend(full_376, retrieval_mode="hybrid", embedder=spy_376)
        with pytest.raises(_lg.LegalVectorUnavailableError):
            anyio.run(bk_376.lookup, DPL_LEGAL_QUERY, 3)
        assert spy_376.passage_calls == 0
