"""Unit tests for scripts/v35_hybrid_eval.py (strict offline benchmark and M_v3 replay)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anyio
import pytest

from eval.common.telemetry import CaseIsolatedReplayStore
from eval.datasets.schema import EvalCase, RequiredFact
from eval.runner.isolation import build_locked_llm_client
from evidence_route import legal as _lg
from evidence_route.contracts import LLMResponse, LLMUsage
from evidence_route.orchestrator import engine as _eng
from scripts import v35_hybrid_eval as mod
from scripts.v35_retrieval_metrics import load_legal_retrieval_cases

_FIX = {c.query_id: c.query for c in load_legal_retrieval_cases(mod.DEFAULT_RETRIEVAL_FIXTURE_PATH)}
V76_Q, L91_Q, _M = _FIX["v35_cite_001"], _FIX["v35_cite_011"], "claude-haiku-5-5"


class _FailEmbedder:
    fingerprint = _lg.DEFAULT_PINNED_E5_MODEL.fingerprint

    def encode_queries(self, queries: Any) -> Any:
        raise _lg.LegalVectorUnavailableError("simulated backend error")

    def encode_passages(self, passages: Any) -> Any:
        return self.encode_queries(passages)


def _case(cid: str, fam: Any, ag: Any, q: str, val: int, src: Any, **kw: Any) -> EvalCase:
    f = RequiredFact(fact_id="f", description="F", expected_value=val, unit="VND",
                     source_agent=src, article_ref=kw.pop("ref", None))  # fmt: skip
    return EvalCase(case_id=cid, split="dev", scenario_id=kw.pop("sid", "s01"), scenario_family=fam,
                    required_agents=ag, expected_behavior="answer", required_facts=[f],
                    query=q, **kw)  # fmt: skip


_V76 = _case("dev_001", "legal_only", ["legal"], V76_Q, 100_000_000, "legal", sid="v76",
             expected_articles=["V76:Điều 26 khoản 1"], ref="V76:Điều 26 khoản 1")  # fmt: skip
_DPL = _case("dev_002", "bi_legal", ["bi", "legal"],
    "Toàn công ty bị xử phạt vi phạm hành chính trong năm 2026, căn cứ doanh thu 2025, tối đa?",
    4_200_000_000, "rules", sid="dpl_2026", ref="L91:Điều 8 khoản 4",
    expected_rule_id="dpl_cross_border_penalty_cap",
    expected_articles=["L91:Điều 8 khoản 4", "L91:Điều 8 khoản 5"])  # fmt: skip
_BI_T = ("bi", "aggregate_metric", {"metric_id": "Revenue", "start": "2025-01-01",
                                    "end": "2026-01-01"})  # fmt: skip
_LP = (["legal"], None, [("legal", "legal_lookup", {"query": V76_Q, "top_k": 5})])
_DP = (["bi", "legal"], "dpl_cross_border_penalty_cap",
       [_BI_T, ("legal", "legal_lookup", {"query": L91_Q, "top_k": 5})])  # fmt: skip


async def _seed(tmp: Path, tag: str, cases: Any, plans: Any) -> tuple[Path, Path]:
    ds, rr = tmp / f"{tag}.jsonl", tmp / f"rr_{tag}"
    ds.write_text("\n".join(c.model_dump_json() for c in cases) + "\n", encoding="utf-8")
    store: Any = CaseIsolatedReplayStore(base_dir=rr / "rep_1/M_v3")
    idx, u = [0], LLMUsage(tokens_in=1, tokens_out=1)

    def _fake(_m: Any, _t: Any, sc: Any) -> LLMResponse:
        ag, rid, rs = plans[idx[0]]
        subs = [{"subtask_id": f"t_{a}", "agent": a, "tool": t, "args": ar} for a, t, ar in rs]
        b = {"agents": ag, "out_of_scope": False, "reason": "ok"} if sc.__name__[0] == "R" else {
            "intent": "e", "rule_id": rid, "subtasks": subs}  # fmt: skip
        return LLMResponse(model=_M, content=json.dumps(b), usage=u)

    eng = _eng.OrchestratorEngine(mcp_pool=_eng.build_default_mcp_pool(mode="offline"), variant="M",
        llm_client=build_locked_llm_client(mode="offline", replay_store=store, model=_M,
            read_replay=False, record_replay=True, fallback_fn=_fake, environ={}))  # fmt: skip
    for i, c in enumerate(cases):
        idx[0] = i
        store.set_active_case(c.case_id)
        await eng.run(c.query, attached_receipt_ids=c.attached_receipt_ids)
    return ds, rr


def _cli(cap: pytest.CaptureFixture[str], nm: str, ds: Path, rr: Path, *ex: str) -> Any:
    rc = mod.main(["--skip-benchmark", "--use-precomputed-fixture", "--dataset", nm,
                   "--dataset-path", str(ds), "--replay-root", str(rr), *ex])  # fmt: skip
    io = cap.readouterr()
    return rc, json.loads(io.out)["offline_m_v3_replay"], io.out, io.err


def test_require_complete_failure_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    kw: Any = {"dataset_name": "dev", "dataset_path": tmp_path / "m.jsonl",
               "replay_root": tmp_path, "use_precomputed_fixture": True}  # fmt: skip
    r_abs = mod.run_offline_m_v3_replay(**kw, require_complete=True)
    assert r_abs["status"] == "error" and r_abs["error_code"] == "cache_absent"
    assert mod.run_offline_m_v3_replay(**kw, require_complete=False)["status"] == "cache_absent"
    assert _cli(capsys, "dev", tmp_path / "m.jsonl", tmp_path)[:2] == (1, r_abs)
    ds2, rr2 = anyio.run(_seed, tmp_path, "ds2", [_V76, _DPL], [_LP, _DP])
    sorted((rr2 / "rep_1/M_v3/llm").glob("*.json"))[-1].unlink()
    rc, p, _, _ = _cli(capsys, "ds2", ds2, rr2)
    assert rc == 1 and p["error_type"] == "StrictAblationMissError"
    (ds1 := tmp_path / "ds1.jsonl").write_text(_V76.model_dump_json() + "\n", encoding="utf-8")
    berr = mod.run_offline_m_v3_replay(dataset_name="ds1", dataset_path=ds1, replay_root=rr2,
                                       embedder=_FailEmbedder())  # fmt: skip
    assert berr["status"] == "error" and berr["error_code"] == "legal_backend_error"
    monkeypatch.setattr(_lg.PrecomputedQueryEmbedder, "from_files",
                        classmethod(lambda *a, **k: _FailEmbedder()))  # fmt: skip
    assert _cli(capsys, "ds1", ds1, rr2)[:2] == (1, berr)
    bi_c = _case("dev_003", "bi_only", ["bi"], "Tổng doanh thu năm 2025?", 84_000_000_000, "bi")
    ds_b, rr_b = anyio.run(_seed, tmp_path, "bi", [bi_c], [(["bi"], None, [_BI_T])])
    rc, p, _, _ = _cli(capsys, "bi", ds_b, rr_b)
    assert rc == 1 and p["error_code"] == "zero_vector_queries"


def test_three_arm_synthetic_m_v3_offline_replay(tmp_path: Path) -> None:
    ds, rr = anyio.run(_seed, tmp_path, "synth", [_V76, _DPL], [_LP, _DP])
    res = mod.run_offline_m_v3_replay(dataset_name="synth", dataset_path=ds, replay_root=rr,
        use_precomputed_fixture=True, require_complete=True)  # fmt: skip
    assert res["status"] == "ok" and res["n_cases"] == 2 and res["n_legal_cases"] == 2
    avs, cis, h = list(res["arms"].values()), res["paired_cis"], res["arms"]["hybrid"]
    assert all((a["n_cases"], a["legal_backend_errors"], a["dpl_incomplete_clause_count"]) ==
        (2, 0, 0) and 0 < a["llm_requests"] == a["llm_cache_hits"] for a in avs)  # fmt: skip
    assert [a["vector_queries_executed"] > 0 for a in avs] == [False, True, True]
    assert h["derived_claims_total"] >= 1 and h["derived_claims_with_2plus_ev"] >= 1
    assert set(cis) == {"hybrid_minus_bm25_task_success_ci", "hybrid_minus_vector_task_success_ci",
                        "hybrid_minus_bm25_legal_recall_ci"} and all(cis.values())  # fmt: skip


def test_check_split_leak_proof_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cq, sp = "Quy định CANARY_QUERY_SECRET_9900 về hạn mức ví điện tử là gì?", "dev_v3_check"
    cs = [_V76.model_copy(update={"case_id": f"{sp}_001", "split": sp, "scenario_id": "chk_1"}),
          _V76.model_copy(update={"case_id": f"{sp}_778", "split": sp,
                                  "scenario_id": "canary_id_7788", "query": cq})]  # fmt: skip
    ds, rr, out = *anyio.run(_seed, tmp_path, "custom_eval", cs, [_LP, _LP]), tmp_path / "o.json"
    rc0, d0, o0, e0 = _cli(capsys, "custom_eval", ds, rr, "--output-json", str(out))
    assert rc0 == 0 and d0["aggregate_only"] is True
    assert mod.run_retrieval_benchmark(use_precomputed_fixture=True,
    open_tune_datasets=[("custom_eval", ds)])["error_code"] == "check_split_forbidden"  # fmt: skip
    sorted((rr / "rep_1/M_v3/llm").glob("*.json"))[-1].unlink()
    rc1, _, o1, e1 = _cli(capsys, "custom_eval", ds, rr, "--output-json", str(out))
    ds.write_text(json.dumps({"case_id": "canary_id_7788", "split": sp, "query": cq}) + "\n",
                  encoding="utf-8")  # fmt: skip
    rc2, _, o2, e2 = _cli(capsys, "custom_eval", ds, rr, "--output-json", str(out))
    assert rc1 == 1 and rc2 == 1 and e1 == "" and e2 == ""
    for s in ("canary_id_7788", f"{sp}_778", "CANARY_QUERY_SECRET_9900"):
        assert all(s not in b for b in (o0, e0, o1, o2, out.read_text("utf-8")))


def test_cli_benchmark_only_precomputed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert mod.main([]) == 2
    capsys.readouterr()
    f = tmp_path / "b.json"
    assert mod.main(["--benchmark-only", "--use-precomputed-fixture", "--output-json", str(f)]) == 0
    d = json.loads(capsys.readouterr().out)["retrieval_benchmark"]
    co, md = {"paraphrase", "direct_citation", "out_of_scope"}, d["clean_room_72"]["modes"]
    assert d["status"] == "ok" and d["clean_room_72"]["case_count"] == 72
    assert all(set(md[m]["k3"]) == co == set(md[m]["k5"]) for m in ("bm25", "vector", "hybrid"))
    lat = d["latency"]
    assert lat["cold_onnx_init_ms"] is None and lat["warm_onnx_query_ms"] is None
    assert lat["precomputed_fixture_lookup_ms"]["count"] == 72
    assert json.loads(f.read_text("utf-8"))["retrieval_benchmark"] == d
