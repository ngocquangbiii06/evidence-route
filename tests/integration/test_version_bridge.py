"""Unit & integration tests for v3 runner variants and M_v2@v2.1.0 temp-worktree bridge."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from eval.datasets.schema import EvalCase, RequiredFact
from eval.grade import grade_case
from eval.metrics import V3BenchmarkMetrics
from eval.runner import (
    EvalRunnerConfig,
    compute_file_sha256,
    is_locked_test_path,
    parse_args,
    parse_variants,
    run_evaluation,
)
from eval.version_bridge import (
    V2_FREEZE_TAG,
    VersionBridgeRunner,
    cleanup_temp_worktree,
    isolate_worker_sys_path,
    resolve_git_ref_commit,
    temporary_git_worktree,
)
from evidence_route.contracts import FinalResponse, TraceStep
from evidence_route.orchestrator.engine import EngineRunResult

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = REPO_ROOT / "eval" / "version_bridge_worker.py"
RECEIPTS_DIR = REPO_ROOT / "data" / "receipts"
LEGAL_CHUNKS_PATH = REPO_ROOT / "data" / "replay" / "legal_chunks.json"


def _write_jsonl(path: Path, cases: Sequence[EvalCase]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(c.model_dump_json() for c in cases) + "\n"
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def _git_worktree_paths() -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return [
        line.removeprefix("worktree ").strip()
        for line in proc.stdout.splitlines()
        if line.startswith("worktree ")
    ]


def _make_sample_v3_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="dev_v3_tune_001",
            split="dev_v3_tune",
            scenario_id="bridge_leg_001",
            scenario_family="legal_only",
            query=(
                "Theo Luật Bảo vệ dữ liệu cá nhân, thời hạn chậm nhất để thông báo vi phạm "
                "quy định về bảo vệ dữ liệu cá nhân kể từ khi phát hiện là bao lâu?"
            ),
            required_agents=["legal"],
            expected_behavior="answer",
            required_facts=[
                RequiredFact(
                    fact_id="breach_notice_hours",
                    description="Thời hạn thông báo vi phạm DLCN",
                    expected_value=72,
                    unit="hours",
                    source_agent="legal",
                    article_ref="L91 Điều 23 khoản 1",
                )
            ],
        ),
        EvalCase(
            case_id="dev_v3_tune_002",
            split="dev_v3_tune",
            scenario_id="bridge_bi_002",
            scenario_family="bi_only",
            query="Tổng doanh thu (Revenue) toàn công ty trong năm 2025 là bao nhiêu VND?",
            required_agents=["bi"],
            expected_behavior="answer",
            required_facts=[
                RequiredFact(
                    fact_id="rev_2025",
                    description="Tổng doanh thu năm 2025",
                    expected_value=Decimal("84000000000"),
                    unit="VND",
                    source_agent="bi",
                )
            ],
        ),
        EvalCase(
            case_id="dev_v3_tune_003",
            split="dev_v3_tune",
            scenario_id="bridge_oos_003",
            scenario_family="out_of_scope",
            query="Lãi suất tiền gửi tiết kiệm kỳ hạn 12 tháng hiện nay là bao nhiêu phần trăm?",
            expected_behavior="abstain",
        ),
    ]


def _make_stub_v2_bridge(calls: list[dict[str, Any]]) -> Any:
    class _StubV2Bridge:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs, self.last_cache_hits, self.last_cost_usd = kwargs, 0, 0.0

        async def __aenter__(self) -> _StubV2Bridge:
            return self

        async def __aexit__(self, *exc: Any) -> None:
            return None

        async def run(
            self,
            query: str,
            *,
            attached_receipt_ids: Sequence[str] = (),
            run_id: str | None = None,
            trace_id: str | None = None,
        ) -> EngineRunResult:
            calls.append({"query": query, "run_id": run_id, "ref": self.kwargs["config"].v2_ref})
            tid = trace_id or "trace_stub"
            step = TraceStep(
                trace_id=tid,
                step=1,
                agent=None,
                tool=None,
                started_ms=0,
                latency_ms=5,
                tokens_in=0,
                tokens_out=0,
                status="abstained",
                evidence_ids=[],
            )
            resp = FinalResponse(
                status="abstained", reason_code="out_of_scope", claims=[], trace_id=tid
            )
            return EngineRunResult(
                run_id=run_id or "run_stub",
                trace_id=tid,
                response=resp,
                trace=[step],
                evidence=[],
                plan=None,
                states_visited=["route", "respond"],
            )

    return lambda **kw: _StubV2Bridge(**kw)


def test_worker_ast_stdlib_only_and_sys_path_strips_foreign_editable_paths(tmp_path: Path) -> None:
    source = WORKER_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(WORKER_SCRIPT))
    allowed_top = set(sys.stdlib_module_names) | {"__future__"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] in allowed_top, alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            assert node.module.split(".", 1)[0] in allowed_top, node.module

    fake_wt = tmp_path / "wt_v210"
    (fake_wt / "src" / "evidence_route").mkdir(parents=True)
    (fake_wt / "src" / "evidence_route" / "__init__.py").write_text("", encoding="utf-8")
    foreign_editable = tmp_path / "main_checkout" / "src"
    (foreign_editable / "evidence_route").mkdir(parents=True)
    (foreign_editable / "evidence_route" / "__init__.py").write_text("", encoding="utf-8")
    site_pkg = tmp_path / "venv" / "Lib" / "site-packages"
    site_pkg.mkdir(parents=True)

    class _ForeignEditableFinder:
        MAPPING = {"evidence_route": str(foreign_editable / "evidence_route/__init__.py")}

    fake_finder = _ForeignEditableFinder()
    orig_path, orig_meta = list(sys.path), list(sys.meta_path)
    orig_mods = {
        k: v
        for k, v in sys.modules.items()
        if k in {"evidence_route", "eval"} or k.startswith(("evidence_route.", "eval."))
    }
    try:
        sys.path[:] = [str(foreign_editable), str(REPO_ROOT / "src"), str(site_pkg)]
        sys.meta_path.insert(0, fake_finder)
        cleaned = isolate_worker_sys_path(fake_wt, host_root=REPO_ROOT)
        meta_after = list(sys.meta_path)
    finally:
        sys.path[:] = orig_path
        sys.meta_path[:] = orig_meta
        sys.modules.update(orig_mods)

    assert fake_finder not in meta_after
    assert Path(cleaned[0]).resolve() == (fake_wt / "src").resolve()
    assert Path(cleaned[1]).resolve() == fake_wt.resolve()
    resolved_cleaned = {Path(p).resolve() for p in cleaned}
    assert foreign_editable.resolve() not in resolved_cleaned
    assert (REPO_ROOT / "src").resolve() not in resolved_cleaned
    assert site_pkg.resolve() in resolved_cleaned
    assert len(resolve_git_ref_commit(REPO_ROOT, V2_FREEZE_TAG, verify_tag=True)) == 40
    with pytest.raises(ValueError, match="does not exist"):
        resolve_git_ref_commit(REPO_ROOT, "v999.999.999-nonexistent", verify_tag=True)


@pytest.mark.anyio
async def test_parse_variants_v3_and_sealed_test_v3_locks(tmp_path: Path) -> None:
    assert parse_variants("M_v3,M_v2,S_v3,K_v3") == ["M_v3", "M_v2", "S_v3", "K_v3"]
    assert parse_variants("M_v3,M_v2") == ["M_v3", "M_v2"]
    assert parse_variants(["M_v3", "S_v3"]) == ["M_v3", "S_v3"]
    assert parse_variants(["M_v3", "K_v3"]) == ["M_v3", "K_v3"]
    for bad in ("M_v3,S", "M_v3,S_v2", "M_v3,M_v1", "S_v3,K_v3", "M_v3"):
        with pytest.raises(ValueError):
            parse_variants(bad)

    cfg = parse_args(["--variants", "M_v3,M_v2,S_v3,K_v3", "--runs", "3"], environ={})
    assert cfg.variants == ["M_v3", "M_v2", "S_v3", "K_v3"]
    assert cfg.m_v2_source == "auto" and cfg.rubric_version == "auto"

    locked_v3 = tmp_path / "test_v3.jsonl"
    locked_v3.write_text("{corrupt v3 json\n", encoding="utf-8")
    assert is_locked_test_path(locked_v3) is True
    with pytest.raises(PermissionError, match="--manifest"):
        await run_evaluation(EvalRunnerConfig(dataset_path=locked_v3, receipts_dir=RECEIPTS_DIR))

    # P1-7: sealed test_v3 rejects m_v2_source='current', non-v2.1.0 ref, rubric_version='v2'
    for bad_kw, pat in (
        ({"m_v2_source": "current"}, "m_v2_source='current'"),
        ({"v2_ref": "HEAD"}, "v2_ref='v2.1.0'"),
        ({"rubric_version": "v2"}, "rubric_version='v2'"),
    ):
        with pytest.raises(ValueError, match=pat):
            EvalRunnerConfig(dataset_path=locked_v3, receipts_dir=RECEIPTS_DIR, **bad_kw)

    oos_v3 = EvalCase(
        case_id="test_v3_001",
        split="test_v3",
        scenario_id="v3_oos_scen_001",
        scenario_family="out_of_scope",
        query="Lãi suất tiền gửi tiết kiệm kỳ hạn 12 tháng hiện nay là bao nhiêu phần trăm?",
        attached_receipt_ids=[],
        required_agents=[],
        expected_behavior="abstain",
    )
    benign_v3 = _write_jsonl(tmp_path / "renamed_v3.jsonl", [oos_v3])
    with pytest.raises(PermissionError, match="test_v3"):
        await run_evaluation(EvalRunnerConfig(dataset_path=benign_v3, receipts_dir=RECEIPTS_DIR))

    manifest = tmp_path / "test_v3.sha256"
    manifest.write_text(f"{compute_file_sha256(benign_v3)}  renamed_v3.jsonl\n", encoding="utf-8")
    base_kw: dict[str, Any] = {
        "dataset_path": benign_v3,
        "receipts_dir": RECEIPTS_DIR,
        "manifest_path": manifest,
        "confirm_locked_test_run": True,
        "variants": ["M_v3", "M_v2", "S_v3", "K_v3"],
        "n_runs": 3,
    }
    for overrides, run_kw, err_pat in (
        ({"variants": ["M_v3", "M_v2"]}, {}, "all 4 registered variants"),
        ({"n_runs": 1}, {}, "n_runs=3"),
        ({"m_v2_source": "current"}, {}, "m_v2_source='current'"),
        ({"v2_ref": "HEAD"}, {}, "v2_ref='v2.1.0'"),
        ({"rubric_version": "v2"}, {}, "rubric_version='v2'"),
        ({}, {"v2_verify_tag": False}, "v2_verify_tag=True"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            await run_evaluation(EvalRunnerConfig(**{**base_kw, **overrides}), **run_kw)


def _make_v3_paraphrase_group() -> list[EvalCase]:
    queries = (
        "Kiểm tra hóa đơn r0001 có vượt hạn mức thanh toán không.",
        "Hóa đơn r0001 này liệu có vượt mức giới hạn thanh toán hay không?",
        "Xác định xem chứng từ r0001 có vượt ngưỡng hạn mức giao dịch không?",
    )
    return [
        EvalCase(
            case_id=f"dev_v3_tune_{i + 3:03d}",
            split="dev_v3_tune",
            scenario_id="v3_multi_003",
            paraphrase_group_id="pg_multi_003",
            scenario_family="receipt_legal",
            query=q,
            attached_receipt_ids=["r0001"],
            required_agents=["legal", "receipt"],
            expected_behavior="abstain",
        )
        for i, q in enumerate(queries)
    ]


@pytest.mark.anyio
async def test_v3_runner_m_v2_bridge_dispatch_auto_rubric_and_v3_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import eval.runner.replicates as rep_mod
    import eval.version_bridge as vb_mod

    bridge_calls: list[dict[str, Any]] = []
    rubrics_seen: list[str] = []
    monkeypatch.setattr(vb_mod, "build_runner_bridge", _make_stub_v2_bridge(bridge_calls))

    def _spy_grade_case(*args: Any, **kwargs: Any) -> Any:
        rubrics_seen.append(str(kwargs.get("rubric_version", "v2")))
        return grade_case(*args, **kwargs)

    monkeypatch.setattr(rep_mod, "grade_case", _spy_grade_case)

    v3_cases = [*_make_sample_v3_cases()[:2], *_make_v3_paraphrase_group()]
    v3_path = _write_jsonl(tmp_path / "dev_v3_tune.jsonl", v3_cases)
    bundle = await run_evaluation(
        EvalRunnerConfig(
            dataset_path=v3_path,
            receipts_dir=RECEIPTS_DIR,
            mode="offline",
            variants=["M_v3", "M_v2", "S_v3", "K_v3"],
            n_runs=1,
            bootstrap_resamples=100,
            seed=42,
        )
    )
    assert len(bridge_calls) == len(v3_cases)
    assert all(c["ref"] == V2_FREEZE_TAG for c in bridge_calls)
    assert set(rubrics_seen) == {"v3"}
    assert isinstance(bundle.metrics, V3BenchmarkMetrics)
    assert [c.hypothesis_id for c in bundle.metrics.confirmatory_comparisons] == ["H1", "H2"]
    assert set(bundle.metrics.systems.keys()) == {"M_v3", "M_v2", "S_v3", "K_v3"}
    assert "paraphrase_consistency" in bundle.model_dump()["metrics"]
    assert "M_v3 vs M_v2" in bundle.markdown_report

    rubrics_seen.clear()
    dev_oos = EvalCase(
        case_id="dev_001",
        split="dev",
        scenario_id="dev_oos_001",
        scenario_family="out_of_scope",
        query="Lãi suất tiền gửi tiết kiệm kỳ hạn 12 tháng hiện nay là bao nhiêu phần trăm?",
        attached_receipt_ids=[],
        required_agents=[],
        expected_behavior="abstain",
    )
    dev_path = _write_jsonl(tmp_path / "sample_dev.jsonl", [dev_oos])
    await run_evaluation(
        EvalRunnerConfig(
            dataset_path=dev_path,
            receipts_dir=RECEIPTS_DIR,
            mode="offline",
            variants=["M_v3", "M_v2"],
            n_runs=1,
            bootstrap_resamples=100,
            seed=42,
        )
    )
    assert set(rubrics_seen) == {"v2"}


def test_temporary_git_worktree_cleans_up_on_normal_and_error_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    expected_sha = resolve_git_ref_commit(REPO_ROOT, V2_FREEZE_TAG, verify_tag=True)
    with temporary_git_worktree(REPO_ROOT, V2_FREEZE_TAG, parent_dir=tmp_path) as (wt_dir, sha):
        assert sha == expected_sha and wt_dir.is_dir()
        assert (wt_dir / "src" / "evidence_route" / "__init__.py").is_file()
        assert any(Path(p).resolve() == wt_dir.resolve() for p in _git_worktree_paths())
    assert not wt_dir.exists()
    assert not any(Path(p).resolve() == wt_dir.resolve() for p in _git_worktree_paths())

    err_wt: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with temporary_git_worktree(REPO_ROOT, V2_FREEZE_TAG, parent_dir=tmp_path) as (wt2, _):
            err_wt = wt2
            raise RuntimeError("boom")
    assert err_wt is not None and not err_wt.exists()
    assert not any(Path(p).resolve() == err_wt.resolve() for p in _git_worktree_paths())

    # P2-3: cleanup_temp_worktree raises RuntimeError if target still exists after retries
    stub_dir = tmp_path / "stubborn_wt"
    stub_dir.mkdir()
    monkeypatch.setattr(
        shutil, "rmtree", lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("locked"))
    )
    with pytest.raises(RuntimeError, match="Failed to remove temporary worktree"):
        cleanup_temp_worktree(REPO_ROOT, stub_dir)


@pytest.mark.anyio
async def test_real_v2_1_0_bridge_isolation_offline_batch_v3_grading_and_cleanup(
    tmp_path: Path,
) -> None:
    expected_sha = resolve_git_ref_commit(REPO_ROOT, V2_FREEZE_TAG, verify_tag=True)
    cases = _make_sample_v3_cases()
    wt_used: Path | None = None

    async with VersionBridgeRunner(
        ref=V2_FREEZE_TAG,
        verify_tag=True,
        repo_root=REPO_ROOT,
        worktree_parent=tmp_path,
        receipts_dir=RECEIPTS_DIR,
        legal_chunks_path=LEGAL_CHUNKS_PATH,
        mode="offline",
        replay_dir=tmp_path / "replay_v210",
    ) as bridge:
        wt_used = bridge.resolved_checkout_dir
        assert wt_used is not None and wt_used.is_dir()
        assert bridge.resolved_commit_sha == expected_sha

        probe = await bridge.probe_worker()
        pkg_path = Path(probe["evidence_route_file"]).resolve()
        eng_path = Path(probe["engine_file"]).resolve()
        assert pkg_path.is_relative_to(wt_used) and eng_path.is_relative_to(wt_used)
        assert not pkg_path.is_relative_to(REPO_ROOT)

        pid = bridge.worker_pid
        assert pid is not None
        for case in cases:
            res = await bridge.run(
                case.query,
                attached_receipt_ids=case.attached_receipt_ids,
                run_id=f"int_{case.case_id}",
                trace_id=f"trace_int_{case.case_id}",
            )
            assert bridge.worker_pid == pid
            assert bridge.last_worker_module_path == str(pkg_path)
            grade = grade_case(case, res.response, res.trace, res.evidence, rubric_version="v3")
            assert grade.task_success is True, f"{case.case_id} failed under v3 rubric: {grade}"

    assert wt_used is not None and not wt_used.exists()
    assert not any(Path(p).resolve() == wt_used.resolve() for p in _git_worktree_paths())


@pytest.mark.anyio
async def test_version_bridge_live_wiring_no_network_and_cleanup_on_body_error(
    tmp_path: Path,
) -> None:
    from eval import version_bridge_worker as worker_mod
    from evidence_route.llm import AnthropicLLMClient

    orig_env = dict(os.environ)
    try:
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-offline-wiring-test"
        os.environ.pop("LLM_PROVIDER", None)
        rt = worker_mod._init_runtime(
            {
                "checkout_dir": str(REPO_ROOT),
                "receipts_dir": str(RECEIPTS_DIR),
                "legal_chunks_path": str(LEGAL_CHUNKS_PATH),
                "mode": "live",
                "model": "claude-haiku-5-5",
                "is_locked_test_run": True,
                "replay_dir": str(tmp_path / "live_wire_replay"),
                "record_replay": True,
            },
            REPO_ROOT,
        )
        assert isinstance(rt[1], AnthropicLLMClient)
        assert rt[1].model == "claude-haiku-5-5"
    finally:
        os.environ.clear()
        os.environ.update(orig_env)

    clean_env: dict[str, Any] = {
        k: v for k, v in os.environ.items() if k not in {"ANTHROPIC_API_KEY", "LLM_API_KEY"}
    }
    wt_failed: Path | None = None
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        async with VersionBridgeRunner(
            ref=V2_FREEZE_TAG,
            verify_tag=True,
            repo_root=REPO_ROOT,
            worktree_parent=tmp_path,
            mode="live",
            is_locked_test_run=True,
            model="claude-haiku-5-5",
            environ=clean_env,
        ) as bridge:
            wt_failed = bridge.resolved_checkout_dir
            await bridge.probe_worker()
    assert wt_failed is not None and not wt_failed.exists()
    assert not any(Path(p).resolve() == wt_failed.resolve() for p in _git_worktree_paths())
