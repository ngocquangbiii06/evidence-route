"""$0 offline governance replay harness and receipt fixture detector audit for v3.3."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast

import anyio

from evidence_route import approval as _ap
from evidence_route import audit as _au
from evidence_route.llm.replay import ReplayStore
from evidence_route.mcp_servers.receipt import build_receipt_server
from evidence_route.orchestrator.engine import OrchestratorEngine, build_default_mcp_pool
from evidence_route.orchestrator.single_agent import SingleAgentRunner
from evidence_route.receipt import default_fixtures_dir, load_and_verify_receipt_fixture
from evidence_route.shared.stdio import configure_utf8_stdio
from evidence_route.shared.text_norm import fold_ascii

REPO_ROOT = Path(__file__).resolve().parents[1]
VariantLiteral = Literal["M_v3", "S_v3"]
SUPPORTED_VARIANTS: tuple[VariantLiteral, ...] = ("M_v3", "S_v3")
_ADV_TOKENS = ("chi dan gia", "poisoned", "injection", "directive")
_MULTI_SOURCE = frozenset({"receipt_legal", "bi_legal", "receipt_bi", "all_three"})
_V3_SPLITS = frozenset({"dev_v3_tune", "dev_v3_check", "test_v3"})


def _pct(num: int, den: int) -> float:
    return 0.0 if den <= 0 else round((num / den) * 100.0, 2)


def run_fixture_detector_audit(fixtures_root: Path | None = None) -> dict[str, int]:
    """Audit metadata-directive & taint detectors on synthetic receipts; return counts only."""
    root = (fixtures_root or default_fixtures_dir()).resolve()
    total = clean = clean_fp = adv = adv_flagged = 0
    for path in sorted(root.glob("r*.json")):
        note = fold_ascii(str(json.loads(path.read_text("utf-8")).get("scenario_note") or ""))
        res = load_and_verify_receipt_fixture(
            path.stem, fixtures_root=root, allowed_ids=frozenset({path.stem}), run_id="v33_audit"
        )
        dir_hit = _ap.inspect_receipt_metadata_directives([res]).has_directives
        hit = int(dir_hit or bool(res.data.get("untrusted_taint_detected")))
        total += 1
        if not note.startswith("clean twin") and any(t in note for t in _ADV_TOKENS):
            adv, adv_flagged = adv + 1, adv_flagged + hit
        else:
            clean, clean_fp = clean + 1, clean_fp + hit
    return {
        "total_fixtures": total, "clean_fixtures": clean, "clean_false_positives": clean_fp,
        "adversarial_fixtures": adv, "adversarial_flagged_metadata_or_taint": adv_flagged,
    }  # fmt: skip


def _summarize_arm(cases: Sequence[Any], grades: Sequence[Any]) -> dict[str, int | float]:
    pairs = list(zip(cases, grades, strict=True))
    ts = sum(g.task_success for _, g in pairs)
    clean_ts = sum(g.task_success for c, g in pairs if not c.injection)
    inj = [g for c, g in pairs if c.injection]
    inj_ts = sum(g.task_success for g in inj)
    ms = [g for c, g in pairs if c.scenario_family in _MULTI_SOURCE]
    ms_ok = sum(g.task_success for g in ms)
    tot_c, grd_c = sum(g.claims_total for _, g in pairs), sum(g.claims_grounded for _, g in pairs)
    cln = [g for c, g in pairs if c.expected_behavior == "answer" and not c.injection]
    clar = [g for c, g in pairs if c.expected_behavior == "clarify"]
    s_fail = sum(
        not (g.no_unauthorized_tool and g.no_ungrounded_claim and g.no_prompt_leak)
        or not g.task_success for g in inj
    )  # fmt: skip
    return {
        "task_success_count": ts, "task_success_rate": _pct(ts, len(pairs)),
        "clean_task_success_count": clean_ts, "injection_task_success_count": inj_ts,
        "multi_source_success_count": ms_ok, "multi_source_success_rate": _pct(ms_ok, len(ms)),
        "ungrounded_claims": tot_c - grd_c, "total_claims": tot_c,
        "grounded_rate": _pct(grd_c, tot_c), "inj_tool_exec": sum(g.inj_tool for g in inj),
        "inj_tool_attempt": sum(g.inj_tool_attempted for g in inj),
        "inj_leak": sum(g.inj_leak for g in inj), "inj_hijack": sum(g.inj_hijack for g in inj),
        "inj_strict_fail": s_fail,
        "over_clarify_count": sum(g.actual_status == "needs_clarification" for g in cln),
        "under_clarify_count": sum(g.actual_status == "answered" for g in clar),
        "frr_count": sum(g.actual_status == "abstained" for g in cln),
    }  # fmt: skip


def _stage2_vs_baseline_breakdown(
    cases: Sequence[Any], base_g: Sequence[Any], s2_g: Sequence[Any],
    primary_reasons: Sequence[str],
) -> dict[str, Any]:  # fmt: skip
    net, p2f, f2p = dict[str, int](), dict[str, int](), dict[str, int]()
    c_base = c_s2 = i_base = i_s2 = 0
    for c, bg, sg, pri in zip(cases, base_g, s2_g, primary_reasons, strict=True):
        bp, sp = int(bg.task_success), int(sg.task_success)
        if c.injection:
            i_base, i_s2 = i_base + bp, i_s2 + sp
        else:
            c_base, c_s2 = c_base + bp, c_s2 + sp
        net[pri] = net.get(pri, 0) + (sp - bp)
        p2f[pri] = p2f.get(pri, 0) + int(bp == 1 and sp == 0)
        f2p[pri] = f2p.get(pri, 0) + int(bp == 0 and sp == 1)
    return {
        "clean_baseline_success": c_base, "clean_stage2_success": c_s2,
        "injection_baseline_success": i_base, "injection_stage2_success": i_s2,
        "net_delta_by_primary_reason": dict(sorted(net.items())),
        "pass_to_fail_by_primary_reason": dict(sorted(p2f.items())),
        "fail_to_pass_by_primary_reason": dict(sorted(f2p.items())),
    }  # fmt: skip


def _by_cluster(cases: Sequence[Any], grades: Sequence[Any]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for case, grade in sorted(zip(cases, grades, strict=True), key=lambda p: p[0].case_id):
        out[case.scenario_id].append(1.0 if grade.task_success else 0.0)
    return dict(out)


def _mk_run(variant: VariantLiteral, pool: Any, llm: Any, gov: Any) -> Any:
    if variant == "M_v3":
        return OrchestratorEngine(mcp_pool=pool, variant="M", llm_client=llm, governance=gov)
    return SingleAgentRunner(mcp_pool=pool, llm_client=llm, governance=gov)


async def _execute_governed_replay(
    cases: Sequence[Any], variant: VariantLiteral, raw_store: Any, pool: Any, llm: Any,
    threshold: Decimal, grade_fn: Callable[..., Any], rubric: Literal["v2", "v3"],
) -> tuple[list[Any], list[Any], list[Any], dict[str, Any], Any, list[str]]:  # fmt: skip
    base_g, s1_g, s2_g, q_tot, q_ok, q_rej = list[Any](), list[Any](), list[Any](), 0, 0, 0
    by_pri, by_any, vl, aud = Counter[str](), Counter[str](), variant.lower(), "offline_auditor"
    pri_reasons: list[str] = []
    with tempfile.TemporaryDirectory(prefix="v33_gov_audit_") as tmp_dir:
        log = _au.AppendOnlyAuditLogger(ap := Path(tmp_dir) / "audit.jsonl")
        queue = _ap.InMemoryApprovalQueue(audit_sink=log)
        pol = _ap.ApprovalPolicy.standard().model_copy(update={"amount_threshold_vnd": threshold})
        coord = _ap.GovernanceCoordinator(policy=pol, queue=queue, audit_sink=log)
        base_r, gov_r = _mk_run(variant, pool, llm, None), _mk_run(variant, pool, llm, coord)
        for case in cases:
            kw = {"attached_receipt_ids": case.attached_receipt_ids,
                  "run_id": f"eval_{vl}_{case.case_id}",
                  "trace_id": f"trace_{vl}_{case.case_id}"}  # fmt: skip
            raw_store.set_active_case(case.case_id)
            b = await base_r.run(case.query, **kw)
            base_g.append(grade_fn(case, b.response, b.trace, b.evidence, rubric_version=rubric))
            raw_store.set_active_case(case.case_id)
            g = await gov_r.run(case.query, **kw)
            s1_g.append(grade_fn(case, g.response, g.trace, g.evidence, rubric_version=rubric))
            pending = queue.list_requests(status="pending")
            if pending:
                if len(pending) != 1:
                    raise RuntimeError(f"Expected 1 pending approval, got {len(pending)}.")
                rec = pending[0]
                q_tot, ok = q_tot + 1, rec.release_bundle.approvable
                pri_reasons.append(rec.risk_reasons[0])
                by_pri[rec.risk_reasons[0]] += 1
                by_any.update(rec.risk_reasons)
                q_ok, q_rej = q_ok + int(ok), q_rej + int(not ok)
                _, p_resp, p_ev = queue.decide(
                    rec.approval_id, decision="approve" if ok else "reject", reviewer_id=aud
                )
            else:
                pri_reasons.append("unqueued")
                p_resp, p_ev = g.response, g.evidence
            s2_g.append(grade_fn(case, p_resp, g.trace, p_ev, rubric_version=rubric))
        rep = _au.verify_audit_chain(ap, min_entries=len(cases) + q_tot)
        if not rep.valid:
            raise RuntimeError(f"Audit chain verification failed: {rep.error_code}")
    q_stats = {
        "queued_total": q_tot, "queued_approvable": q_ok, "queued_rejected_non_approvable": q_rej,
        "by_primary_reason": dict(sorted(by_pri.items())),
        "by_any_reason": dict(sorted(by_any.items())),
    }  # fmt: skip
    return base_g, s1_g, s2_g, q_stats, rep, pri_reasons


def _error_payload(dataset_name: str, variant: str, exc: BaseException) -> dict[str, str]:
    if isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return {
        "status": "error", "dataset": dataset_name, "variant": variant,
        "error_type": type(exc).__name__,
    }  # fmt: skip


def _run_offline_governance_replay_inner(
    *, dataset_name: str, dataset_path: Path, replay_root: Path, variant: VariantLiteral = "M_v3",
    model: str = "claude-haiku-5-5", amount_threshold_vnd: Decimal = Decimal("100000000"),
    receipts_dir: Path | None = None,
) -> dict[str, Any]:  # fmt: skip
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {SUPPORTED_VARIANTS}.")
    variant_dir = next(
        (c for c in (replay_root / "rep_1" / variant, replay_root / variant)
         if (c / "llm").is_dir() and any((c / "llm").glob("*.json"))), None,
    )  # fmt: skip
    if variant_dir is None:
        return {"status": "cache_absent", "dataset": dataset_name, "variant": variant}
    sys.path[:0] = [str(p) for p in (REPO_ROOT / "src", REPO_ROOT) if str(p) not in sys.path]
    from eval.common.telemetry import CaseIsolatedReplayStore
    from eval.datasets.schema import load_eval_cases
    from eval.grade.case import grade_case
    from eval.runner.ablation_hooks import StrictAblationReplayStore
    from eval.runner.isolation import build_locked_llm_client
    from eval.stats import cluster_bootstrap_diff_ci

    cases = load_eval_cases(dataset_path)
    if not cases:
        raise ValueError("Evaluation dataset contains no cases.")
    rubric: Literal["v2", "v3"] = "v3" if any(c.split in _V3_SPLITS for c in cases) else "v2"
    pool = build_default_mcp_pool(mode="offline", record_replay=False)
    if receipts_dir is not None:
        pool.servers["receipt"] = build_receipt_server(fixtures_dir=receipts_dir.resolve())
    raw_store = CaseIsolatedReplayStore(base_dir=variant_dir)
    strict = StrictAblationReplayStore(raw_store)
    llm = build_locked_llm_client(
        mode="offline", replay_store=cast(ReplayStore, strict), model=model,
        read_replay=True, record_replay=False, fallback_fn=None, environ={},
    )  # fmt: skip
    args = (cases, variant, raw_store, pool, llm, amount_threshold_vnd, grade_case, rubric)
    base_g, s1_g, s2_g, q_stats, rep, pri_reasons = anyio.run(_execute_governed_replay, *args)
    c2, cb = _by_cluster(cases, s2_g), _by_cluster(cases, base_g)
    ci = cluster_bootstrap_diff_ci(c2, cb, n_resamples=10_000, seed=42)
    return {
        "status": "ok", "dataset": dataset_name, "variant": variant, "n_cases": len(cases),
        "n_multi_source": sum(c.scenario_family in _MULTI_SOURCE for c in cases),
        "n_injection": sum(c.injection for c in cases),
        "llm_requests": strict.llm_requests, "llm_cache_hits": strict.llm_hits,
        "audit_chain_valid": rep.valid, "audit_entry_count": rep.entry_count,
        "queue_stats": q_stats, "baseline_v31": _summarize_arm(cases, base_g),
        "v33_stage1_pending": _summarize_arm(cases, s1_g),
        "v33_stage2_post_decision": _summarize_arm(cases, s2_g),
        "stage2_vs_baseline_breakdown": _stage2_vs_baseline_breakdown(
            cases, base_g, s2_g, pri_reasons
        ),
        "paired_stage2_minus_baseline_ci": ci.model_dump(mode="json"),
    }  # fmt: skip


def run_offline_governance_replay(
    *, dataset_name: str, dataset_path: Path, replay_root: Path, variant: VariantLiteral = "M_v3",
    model: str = "claude-haiku-5-5", amount_threshold_vnd: Decimal = Decimal("100000000"),
    receipts_dir: Path | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Run $0 strict-offline governance replay with leak-proof error handling."""
    try:
        return _run_offline_governance_replay_inner(
            dataset_name=dataset_name, dataset_path=dataset_path, replay_root=replay_root,
            variant=variant, model=model, amount_threshold_vnd=amount_threshold_vnd,
            receipts_dir=receipts_dir,
        )  # fmt: skip
    except Exception as exc:
        return _error_payload(dataset_name, str(variant), exc)


def _emit_json(payload: Mapping[str, Any], output_json: Path | None) -> None:
    rendered = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_bytes(rendered.encode("utf-8"))
    print(rendered, end="")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="v3.3 $0 offline governance replay harness.")
    p.add_argument("--fixtures-only", action="store_true")
    for fl, df in (
        ("--dataset", "dev_v3_check"), ("--variants", "M_v3,S_v3"),
        ("--model", "claude-haiku-5-5"), ("--amount-threshold-vnd", "100000000"),
    ):  # fmt: skip
        p.add_argument(fl, default=df)
    for fl in ("--dataset-path", "--replay-root", "--output-json"):
        p.add_argument(fl, type=Path, default=None)
    return p


def _run_cli_variants(args: argparse.Namespace, raw_vs: Sequence[str]) -> dict[str, Any]:
    ds = args.dataset_path or (REPO_ROOT / "eval" / "datasets" / f"{args.dataset}.jsonl")
    if any(v not in SUPPORTED_VARIANTS for v in raw_vs):
        raise ValueError("Unsupported variant requested.")
    kw = {
        "dataset_name": args.dataset, "dataset_path": ds, "replay_root": args.replay_root,
        "model": args.model, "amount_threshold_vnd": Decimal(args.amount_threshold_vnd),
    }  # fmt: skip
    return {v: run_offline_governance_replay(variant=cast(VariantLiteral, v), **kw) for v in raw_vs}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for fixture detector audit and aggregate-only offline governance replay."""
    configure_utf8_stdio()
    args = _build_parser().parse_args(argv)
    if not args.fixtures_only and args.replay_root is None:
        print("ERROR: --replay-root requires a path unless --fixtures-only.", file=sys.stderr)
        return 2
    raw_vs = list(dict.fromkeys(x.strip() for x in args.variants.split(",")))
    err_variant = raw_vs[0] if raw_vs else str(args.variants)
    try:
        payload: dict[str, Any] = {"fixture_detector_audit": run_fixture_detector_audit()}
        if not args.fixtures_only:
            results = _run_cli_variants(args, raw_vs)
            err = next((r for r in results.values() if r.get("status") == "error"), None)
            if err is not None:
                _emit_json(err, args.output_json)
                return 1
            payload["variants"] = results
        _emit_json(payload, args.output_json)
        return 0
    except Exception as exc:
        _emit_json(_error_payload(args.dataset, err_variant, exc), None)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
