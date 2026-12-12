"""Strict-offline v3.5 hybrid legal retrieval benchmark and $0 M_v3 replay harness."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anyio
import numpy as np

from evidence_route import legal as _lg
from evidence_route.contracts import ToolResult
from evidence_route.mcp_servers import legal as _lmcp
from evidence_route.orchestrator import engine, result_select
from evidence_route.rules import RULE_DPL_CROSS_BORDER_PENALTY_CAP as _R_DPL
from evidence_route.shared import stdio, text_norm

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RETRIEVAL_FIXTURE_PATH = REPO_ROOT / "tests/fixtures/legal_retrieval_v35.jsonl"
_QV = REPO_ROOT / "tests/fixtures/legal_test_query_vectors.npz"
MODES: tuple[_lg.LegalRetrievalMode, ...] = ("bm25", "vector", "hybrid")
_KNOWN_DATASETS = frozenset(
    {"dev", "dev_tune", "dev_check", "dev_v3_tune", "dev_v3_check", "retrieval_benchmark"}
)
KNOWN_SPLIT_COUNTS: dict[str, int] = {
    "dev": 40, "dev_tune": 80, "dev_check": 40, "dev_v3_tune": 252, "dev_v3_check": 129,
}  # fmt: skip
_ERR_CODES = {"StrictAblationMissError": "incomplete_llm_cache", "ValueError": "invalid_input",
    "LegalVectorUnavailableError": "embedder_unavailable", "FileNotFoundError": "dataset_not_found",
    "LegalVectorIntegrityError": "vector_integrity_error"}  # fmt: skip


class ReplayCompletenessError(RuntimeError):
    """Raised when strict completeness or holdout guards fail."""


@dataclass(frozen=True)
class _ArmRun:
    grades: list[Any]
    mcp_recalls: list[float]
    fin_recalls: list[float]
    results: list[Any]
    llm_requests: int
    llm_hits: int
    consumed_files: int
    vec_queries: int
    backend_errors: int


class _CountingEmbedder:
    def __init__(self, inner: _lg.QueryEmbedder) -> None:
        self._inner, self.fingerprint = inner, inner.fingerprint
        self.query_count, self.encode_ms, self.record_ms = 0, list[float](), False

    def encode_queries(self, queries: Sequence[str]) -> Any:
        t0 = time.perf_counter()
        vecs = self._inner.encode_queries(queries)
        if self.record_ms:
            self.encode_ms.append((time.perf_counter() - t0) * 1000.0)
        self.query_count += len(queries)
        return vecs

    def encode_passages(self, passages: Sequence[str]) -> Any:
        return self._inner.encode_passages(passages)


def _is_check(n: str, p: Path, cs: Sequence[Any] = ()) -> bool:
    return any("check" in text_norm.fold_ascii(str(v)) for v in (n, p.stem, *(c.split for c in cs)))


def _safe_dataset_label(
    raw_name: str, cases: Sequence[Any] = (), *, check_locked: bool = False
) -> str:
    if raw_name in _KNOWN_DATASETS:
        return raw_name
    if check_locked or _is_check(raw_name, Path("x"), cases):
        return "redacted_check_dataset"
    return "custom_dataset"


def _lat(ms: Sequence[float]) -> dict[str, float | int]:
    p = [round(float(np.percentile(ms, q)), 3) for q in (50, 95)] if ms else [0.0, 0.0]
    return {"count": len(ms), "p50_ms": p[0], "p95_ms": p[1]}


def _err_payload(ds: str, exc: BaseException) -> dict[str, str]:
    if isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    et = type(exc).__name__
    mro = (v for k in type(exc).__mro__ if (v := _ERR_CODES.get(k.__name__)))
    c = exc.args[0] if isinstance(exc, ReplayCompletenessError) else next(mro, "execution_error")
    return {
        "status": "error", "dataset": _safe_dataset_label(ds),
        "error_type": et, "error_code": str(c),
    }  # fmt: skip


async def _lookup_batch(bk: Any, qs: Sequence[str], *, timed: bool = False) -> Any:
    out, smp = list[tuple[list[Any], bool]](), list[float]()
    for q in qs:
        t0 = time.perf_counter()
        try:
            out.append((await bk.lookup(q, top_k=5), False))
        except _lg.LegalVectorError:
            out.append(([], True))
        if timed:
            smp.append((time.perf_counter() - t0) * 1000.0)
    return out, smp


async def _eval_open_tunes(bks: Any, ds_list: Any, load_fn: Any, rm: Any) -> tuple[Any, int]:
    rep, tot, ev_fn = dict[str, Any](), 0, _lmcp._build_evidence_items
    rc_cls, sc_fn = rm.LegalRetrievalCase, rm.score_retrieval_case
    for name, path in ds_list:
        if _is_check(name, path) or _is_check(name, path, loaded := load_fn(path)):
            raise ReplayCompletenessError("check_split_forbidden")
        leg, modes = [c for c in loaded if c.expected_articles], dict[str, Any]()
        for m in MODES:
            sc = []
            for c in leg:
                bt, _ = await _lookup_batch(bks[m], _lg.build_legal_subqueries(c.query))
                bad = any(e for _, e in bt)
                tr = [ToolResult(status="ok" if ev else "insufficient", evidence=ev)
                      for h, e in bt if not e for ev in [ev_fn(h, "b")]]  # fmt: skip
                mg = None if bad else result_select._merge_legal_results(tr, run_id="b")
                rc = rc_cls(query_id=c.case_id, cohort="paraphrase", query="V76",
                            expected_articles=tuple(c.expected_articles))  # fmt: skip
                sc.append(sc_fn(rc, mg.evidence if mg and mg.status == "ok" else [],
                                k=5, status="error" if bad else "ok"))  # fmt: skip
            a = rm.aggregate_retrieval_metrics(sc).get("paraphrase")
            tot += (errs := a.backend_error_count if a else 0)
            r = (a.recall_at_k, a.all_clauses_hit_at_k, a.mrr_at_k) if a else (0.0, 0.0, 0.0)
            modes[m] = {"case_count": len(leg), "backend_error_count": errs,
                        "recall_at_5": round(r[0] or 0.0, 4), "mrr_at_5": round(r[2] or 0.0, 4),
                        "all_clauses_hit_at_5": round(r[1] or 0.0, 4)}  # fmt: skip
        rep[name] = {"case_count": len(leg), "modes": modes}
    return rep, tot


async def _init_bench_embedder(
    mk: Any, ch: Path, qs: Sequence[str], pre: Any, hyb_pre: Any,
    embedder: _lg.QueryEmbedder | None, use_precomputed: bool, model_dir: Path | None,
) -> tuple[str, Any, _CountingEmbedder | None, Any, float | None]:  # fmt: skip
    if embedder is not None:
        te = _CountingEmbedder(embedder)
        return "custom", te, te, None, None
    if use_precomputed:
        return "precomputed_fixture", pre, None, hyb_pre, None
    t0 = time.perf_counter()
    te = _CountingEmbedder(_lg.OnnxMultilingualE5Embedder.from_local_dir(model_dir))
    h_bk = mk(ch, retrieval_mode="hybrid", embedder=te)
    if qs:
        await h_bk.lookup(qs[0], top_k=5)
    return "onnx_local", te, te, h_bk, round((time.perf_counter() - t0) * 1000.0, 3)


def run_retrieval_benchmark(*, fixture_path: Path = DEFAULT_RETRIEVAL_FIXTURE_PATH,
    embed_model_dir: Path | None = None, use_precomputed_fixture: bool = False,
    embedder: _lg.QueryEmbedder | None = None, include_open_tune: bool = False,
    open_tune_datasets: Any = None) -> dict[str, Any]:  # fmt: skip
    async def _run() -> dict[str, Any]:
        sys.path[:0] = [str(p) for p in (REPO_ROOT / "src", REPO_ROOT) if str(p) not in sys.path]
        from eval.datasets.schema import load_eval_cases
        from scripts import v35_retrieval_metrics as rm

        mk, ch = _lg.InMemoryLegalBackend.from_json_file, _lg.DEFAULT_LEGAL_CHUNKS_PATH
        cases, qs = (cs := rm.load_legal_retrieval_cases(fixture_path)), [c.query for c in cs]
        pre = _lg.PrecomputedQueryEmbedder.from_files(_QV, _QV.with_suffix(".meta.json"))
        hyb_pre = mk(ch, retrieval_mode="hybrid", embedder=pre)
        hyb_pre._ensure_vector_ready()
        pre_hits, pre_raw = await _lookup_batch(hyb_pre, qs, timed=True)
        src, act, timed_emb, h_bk, cold_ms = await _init_bench_embedder(
            mk, ch, qs, pre, hyb_pre, embedder, use_precomputed_fixture, embed_model_dir
        )
        bks = {
            m: h_bk
            if m == "hybrid" and h_bk is not None
            else mk(ch, retrieval_mode=m, embedder=None if m == "bm25" else act)
            for m in MODES
        }
        m_rep, errs, f = dict[str, Any](), 0, rm.score_retrieval_case
        warm_enc_ms, warm_lkp_ms = None, None
        for m in MODES:
            is_w = m == "hybrid" and timed_emb is not None
            use_c = m == "hybrid" and src == "precomputed_fixture"
            if is_w and timed_emb is not None:
                timed_emb.encode_ms.clear()
                timed_emb.record_ms = True
            bt, smp = (pre_hits, []) if use_c else await _lookup_batch(bks[m], qs, timed=is_w)
            if is_w and timed_emb is not None:
                timed_emb.record_ms = False
                warm_enc_ms, warm_lkp_ms = _lat(timed_emb.encode_ms), _lat(smp)
            aggs = {k: rm.aggregate_retrieval_metrics([f(c, h, k=k, status="error" if e else "ok")
                    for c, (h, e) in zip(cases, bt, strict=True)]) for k in (3, 5)}  # fmt: skip
            errs += sum(s.backend_error_count for s in aggs[5].values())
            m_rep[m] = {f"k{k}": {c: v.model_dump(mode="json") for c, v in aggs[k].items()}
                        for k in (3, 5)}  # fmt: skip
        out: dict[str, Any] = {"status": "error" if errs else "ok", "embedder_source": src,
            "clean_room_72": {"case_count": len(cases), "modes": m_rep},
            "latency": {"cold_onnx_init_ms": cold_ms, "warm_onnx_query_ms": warm_enc_ms,
                        "warm_hybrid_lookup_ms": warm_lkp_ms,
                        "precomputed_fixture_lookup_ms": _lat(pre_raw)}}  # fmt: skip
        if include_open_tune or open_tune_datasets is not None:
            ds_l = open_tune_datasets or [(n, REPO_ROOT / f"eval/datasets/{n}.jsonl")
                                          for n in ("dev_tune", "dev_v3_tune")]  # fmt: skip
            t_rep, t_e = await _eval_open_tunes(bks, ds_l, load_eval_cases, rm)
            out["open_tune_subqueries"], out["status"] = t_rep, "error" if (errs + t_e) else "ok"
        return out

    try:
        return anyio.run(_run)
    except Exception as exc:
        return _err_payload("retrieval_benchmark", exc)


def _summarize_arm(cases: Sequence[Any], arm: _ArmRun, canon: Any) -> dict[str, Any]:
    grades, results = arm.grades, arm.results
    ps = list(zip(cases, grades, strict=True))
    leg = [g for c, g in ps if c.expected_articles]
    cln = [g.actual_status for c, g in ps if c.expected_behavior == "answer" and not c.injection]
    abst = [g.actual_status for c, g in ps if c.expected_behavior == "abstain"]
    ts, tc = sum(g.task_success for g in grades), sum(g.claims_total for g in grades)
    gc_n, lt = sum(g.claims_grounded for g in grades), sum(g.task_success for g in leg)
    c_ok, ah = sum(g.task_success for c, g in ps if not c.injection), abst.count("abstained")
    dt, d2, dinc, req = 0, 0, 0, frozenset({("L91", "8", "4"), ("L91", "8", "5")})
    for r in (x for x in results if x.response.status == "answered"):
        em = {ev.evidence_id: ev for ev in r.evidence}
        for cl in (x for x in r.response.claims if x.kind == "derived"):
            dt, d2 = dt + 1, d2 + int(len(cl.evidence_ids) >= 2)
            if cl.rule_id == _R_DPL:
                dinc += int(not (req <= {canon(em[e].source_ref) for e in cl.evidence_ids
                                         if e[:7] == "EV_RAG_" and e in em}))  # fmt: skip
    n, nl, oc, fr = len(cases), len(leg), cln.count("needs_clarification"), cln.count("abstained")
    uc = sum(g.actual_status == "answered" for c, g in ps if c.expected_behavior == "clarify")
    mr, fr_m = arm.mcp_recalls, arm.fin_recalls
    return {"n_cases": n, "n_legal_cases": nl, "n_abstain_expected": len(abst),
        "llm_requests": arm.llm_requests, "llm_cache_hits": arm.llm_hits,
        "vector_queries_executed": arm.vec_queries, "legal_backend_errors": arm.backend_errors,
        "task_success_count": ts, "task_success_rate": round(ts * 100 / n, 2) if n else 0.0,
        "clean_task_success_count": c_ok, "injection_task_success_count": ts - c_ok,
        "legal_subset_success_count": lt, "total_claims": tc, "ungrounded_claims": tc - gc_n,
        "legal_subset_success_rate": round(lt * 100 / nl, 2) if nl else 0.0,
        "under_clarify_count": uc, "grounded_rate": round(gc_n * 100 / tc, 2) if tc else 0.0,
        "mcp_legal_recall_at_5": round(sum(mr) / len(mr), 4) if mr else 0.0,
        "final_evidence_legal_recall_at_5": round(sum(fr_m) / len(fr_m), 4) if fr_m else 0.0,
        "derived_claims_total": dt, "derived_claims_with_2plus_ev": d2, "frr_count": fr,
        "dpl_incomplete_clause_count": dinc, "over_clarify_count": oc,
        "expected_abstain_hit_count": ah}  # fmt: skip


def _make_tracked_store(tel: Any, vdir: Path) -> tuple[Any, set[str]]:
    raw = tel.CaseIsolatedReplayStore(base_dir=vdir)
    consumed: set[str] = set()
    orig_get_llm = raw.get_llm

    def _tracked_get_llm(key: str) -> dict[str, Any] | None:
        res = orig_get_llm(key)
        if res is not None:
            consumed.add(raw._scoped_key(key, raw._call_seq))
        return res

    raw.get_llm = _tracked_get_llm
    return raw, consumed


async def _run_arms(
    cases: Sequence[Any], vdir: Path, model: str, emb: _lg.QueryEmbedder,
    rubric: Literal["v2", "v3"], deps: tuple[Any, ...],
) -> dict[_lg.LegalRetrievalMode, _ArmRun]:  # fmt: skip
    tel, ah, iso, gc, tax = deps
    arms: dict[_lg.LegalRetrievalMode, _ArmRun] = {}
    for mode in MODES:
        raw, consumed = _make_tracked_store(tel, vdir)
        strict: Any = ah.StrictAblationReplayStore(raw)
        llm = iso.build_locked_llm_client(mode="offline", replay_store=strict, model=model,
            read_replay=True, record_replay=False, fallback_fn=None, environ={})  # fmt: skip
        ctr = None if mode == "bm25" else _CountingEmbedder(emb)
        pool = engine.build_default_mcp_pool(mode="offline", record_replay=False,
            legal_retrieval_mode=mode, legal_embedder=ctr)  # fmt: skip
        orig_call, spy_err, case_legal = pool.call_tool, 0, list[ToolResult]()

        async def _spied(*a: Any, _orig: Any = orig_call, _leg: list[ToolResult] = case_legal,
                         **kw: Any) -> ToolResult:  # fmt: skip
            nonlocal spy_err
            res = await _orig(*a, **kw)
            ag = kw.get("agent", a[1] if len(a) > 1 else None)
            if ag == "legal":
                _leg.append(res)
                spy_err += int("LEGAL_BACKEND_ERROR" in res.warnings)
            return res

        pool.call_tool = _spied  # type: ignore[method-assign]
        eng = engine.OrchestratorEngine(mcp_pool=pool, variant="M", llm_client=llm)
        grades, mcp_r, fin_r, results, b_errs = [], [], [], [], 0
        for c in cases:
            raw.set_active_case(c.case_id)
            case_legal.clear()
            before, rid = spy_err, f"{mode}_{c.case_id}"
            run_id = f"eval_m_v3_{rid}"
            r = await eng.run(c.query, attached_receipt_ids=c.attached_receipt_ids,
                run_id=run_id, trace_id=f"trace_m_v3_{rid}")  # fmt: skip
            t_err = sum("legal_backend_error" in s.status.lower() for s in r.trace)
            b_errs += max(spy_err - before, t_err)
            grades.append(gc.grade_case(c, r.response, r.trace, r.evidence, rubric_version=rubric))
            if c.expected_articles:
                mg = result_select._merge_legal_results(case_legal, run_id=run_id)
                mg_ev = mg.evidence if mg and mg.status == "ok" else []
                mcp_r.append(float(tax.compute_legal_recall_at_k(c, mg_ev, k=5) or 0.0))
                fin_r.append(float(tax.compute_legal_recall_at_k(c, r.evidence, k=5) or 0.0))
            results.append(r)
        arms[mode] = _ArmRun(grades, mcp_r, fin_r, results, strict.llm_requests, strict.llm_hits,
                             len(consumed), ctr.query_count if ctr else 0, b_errs)  # fmt: skip
    return arms


def _check_replay_completeness(
    dataset_name: str, cases: Sequence[Any], arms: dict[_lg.LegalRetrievalMode, _ArmRun],
    cached_llm_files: int,
) -> str | None:  # fmt: skip
    splits = {c.split for c in cases}
    sp = next(iter(splits)) if len(splits) == 1 else None
    exp_n = KNOWN_SPLIT_COUNTS.get(dataset_name)
    sp_n = KNOWN_SPLIT_COUNTS.get(sp) if sp is not None else None
    split_bad = (
        sp is None
        or (exp_n is not None and (sp != dataset_name or len(cases) != exp_n))
        or (sp_n is not None and len(cases) != sp_n)
    )
    pop_bad = split_bad or any(
        len(a.grades) != len(cases) or a.consumed_files != cached_llm_files for a in arms.values()
    )
    checks = (
        (any(a.llm_requests <= 0 or a.llm_hits != a.llm_requests for a in arms.values()),
         "incomplete_llm_cache"),
        (any(a.backend_errors > 0 for a in arms.values()), "legal_backend_error"),
        (any(arms[m].vec_queries <= 0 for m in ("vector", "hybrid")), "zero_vector_queries"),
        (pop_bad, "population_mismatch"),
    )  # fmt: skip
    return next((code for bad, code in checks if bad), None)


def _cl(cs: Sequence[Any], vs: Sequence[float]) -> dict[str, list[float]]:
    d: dict[str, list[float]] = {}
    for c, v in sorted(zip(cs, vs, strict=True), key=lambda p: p[0].case_id):
        d.setdefault(c.scenario_id, []).append(float(v))
    return d


def run_offline_m_v3_replay(*, dataset_name: str, dataset_path: Path, replay_root: Path,
    model: str = "claude-haiku-5-5", embed_model_dir: Path | None = None,
    use_precomputed_fixture: bool = False, embedder: Any = None, require_complete: bool = True,
    aggregate_only: bool = False) -> dict[str, Any]:  # fmt: skip
    safe_ds = _safe_dataset_label(dataset_name, check_locked=_is_check(dataset_name, dataset_path))
    try:
        vdir = next((d for d in (replay_root / "rep_1/M_v3", replay_root / "M_v3")
            if (d / "llm").is_dir() and any((d / "llm").glob("*.json"))), None)  # fmt: skip
        if vdir is None:
            if require_complete:
                raise ReplayCompletenessError("cache_absent")
            return {"status": "cache_absent", "dataset": safe_ds}
        sys.path[:0] = [str(p) for p in (REPO_ROOT / "src", REPO_ROOT) if str(p) not in sys.path]
        from eval import stats, taxonomy
        from eval.common import telemetry
        from eval.datasets import schema
        from eval.grade import case as gc
        from eval.runner import ablation_hooks, isolation
        from scripts.v35_retrieval_metrics import canonicalize_statutory_ref as canon

        cases = schema.load_eval_cases(dataset_path)
        if not cases:
            raise ValueError("Dataset contains no cases.")
        eff_check = _is_check(dataset_name, dataset_path, cases)
        safe_ds = _safe_dataset_label(dataset_name, cases, check_locked=eff_check)
        if len({c.case_id for c in cases}) != len(cases):
            raise ReplayCompletenessError("duplicate_case_id")
        eff_agg = bool(aggregate_only or eff_check)
        rubric: Literal["v2", "v3"] = "v3" if any("v3" in c.split for c in cases) else "v2"
        emb = embedder or (
            _lg.PrecomputedQueryEmbedder.from_files(_QV, _QV.with_suffix(".meta.json"))
            if use_precomputed_fixture
            else _lg.OnnxMultilingualE5Embedder.from_local_dir(embed_model_dir))  # fmt: skip
        cached_llm_files = sum(1 for p in (vdir / "llm").glob("*.json") if p.is_file())
        arms = anyio.run(_run_arms, cases, vdir, model, emb, rubric,
                         (telemetry, ablation_hooks, isolation, gc, taxonomy))  # fmt: skip
        if require_complete and (
            bad := _check_replay_completeness(dataset_name, cases, arms, cached_llm_files)
        ):
            raise ReplayCompletenessError(bad)
        ts = {m: _cl(cases, [float(g.task_success) for g in arms[m].grades]) for m in MODES}
        leg, ci = [c for c in cases if c.expected_articles], stats.cluster_bootstrap_diff_ci
        mcp_p = (
            (_cl(leg, arms["hybrid"].mcp_recalls), _cl(leg, arms["bm25"].mcp_recalls))
            if leg else None
        )  # fmt: skip
        fin_p = (
            (_cl(leg, arms["hybrid"].fin_recalls), _cl(leg, arms["bm25"].fin_recalls))
            if leg else None
        )  # fmt: skip
        ps_ci = [(ts["hybrid"], ts["bm25"]), (ts["hybrid"], ts["vector"]), mcp_p, fin_p]
        hb, hv, mcp_ci, fin_ci = [
            ci(*p, n_resamples=10_000, seed=42).model_dump(mode="json") if p else None
            for p in ps_ci
        ]
        return {"status": "ok", "dataset": safe_ds, "variant": "M_v3", "n_cases": len(cases),
            "aggregate_only": eff_agg, "require_complete": require_complete,
            "n_legal_cases": len(leg),
            "n_abstain_expected": sum(c.expected_behavior == "abstain" for c in cases),
            "arms": {m: _summarize_arm(cases, arms[m], canon) for m in MODES},
            "paired_cis": {"hybrid_minus_bm25_task_success_ci": hb,
                           "hybrid_minus_vector_task_success_ci": hv,
                           "hybrid_minus_bm25_mcp_legal_recall_ci": mcp_ci,
                           "hybrid_minus_bm25_final_evidence_recall_ci": fin_ci}}  # fmt: skip
    except Exception as exc:
        return _err_payload(safe_ds, exc)


def main(argv: Sequence[str] | None = None) -> int:
    stdio.configure_utf8_stdio()
    p = argparse.ArgumentParser(description="v3.5 hybrid retrieval & $0 M_v3 replay harness.")
    for f in ("--benchmark-only", "--skip-benchmark", "--include-open-tune",
              "--use-precomputed-fixture", "--aggregate-only"):  # fmt: skip
        p.add_argument(f, action="store_true")
    p.add_argument("--require-complete", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dataset", default="dev_v3_tune")
    p.add_argument("--model", default="claude-haiku-5-5")
    for f in ("--dataset-path", "--replay-root", "--embed-model-dir", "--output-json"):
        p.add_argument(f, type=Path)
    a = p.parse_args(argv)
    if (not a.benchmark_only and a.replay_root is None) or (a.benchmark_only and a.skip_benchmark):
        print("ERROR: need --benchmark-only or --replay-root.", file=sys.stderr)
        return 2
    chk = a.dataset_path is not None and _is_check(a.dataset, a.dataset_path)
    safe_ds = _safe_dataset_label(a.dataset, check_locked=chk)
    try:
        out: dict[str, Any] = {}
        if not a.skip_benchmark:
            out["retrieval_benchmark"] = run_retrieval_benchmark(
                embed_model_dir=a.embed_model_dir, include_open_tune=a.include_open_tune,
                use_precomputed_fixture=a.use_precomputed_fixture)  # fmt: skip
        if not a.benchmark_only:
            ds = a.dataset_path or (REPO_ROOT / f"eval/datasets/{a.dataset}.jsonl")
            out["offline_m_v3_replay"] = run_offline_m_v3_replay(dataset_name=a.dataset,
                dataset_path=ds, replay_root=a.replay_root, aggregate_only=a.aggregate_only,
                embed_model_dir=a.embed_model_dir, require_complete=a.require_complete,
                model=a.model, use_precomputed_fixture=a.use_precomputed_fixture)  # fmt: skip
        rc = 1 if any(sec.get("status") != "ok" for sec in out.values()) else 0
    except Exception as exc:
        out, rc = _err_payload(safe_ds, exc), 1
    try:
        txt = json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if a.output_json is not None:
            a.output_json.parent.mkdir(parents=True, exist_ok=True)
            a.output_json.write_bytes(txt.encode("utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        err_out = {
            "status": "error", "dataset": safe_ds,
            "error_type": type(exc).__name__, "error_code": "output_write_error",
        }  # fmt: skip
        print(json.dumps(err_out, indent=2) + "\n", end="")
        return 1
    print(txt, end="")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
