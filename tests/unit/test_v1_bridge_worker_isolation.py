"""Isolation and real-subprocess verification tests for eval/v1_bridge_worker.py."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from eval.common.telemetry import (
    collect_env_secrets,
    extract_client_secrets,
    merge_secrets,
    normalize_cache_hits,
    normalize_cost_usd,
)
from eval.v1_bridge import (
    V1_FREEZE_COMMIT_PREFIX,
    V1FreezeBridgeRunner,
    ensure_v1_freeze_worktree,
    verify_v1_freeze_checkout,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = REPO_ROOT / "eval" / "v1_bridge_worker.py"
BRIDGE_SCRIPT = REPO_ROOT / "eval" / "v1_bridge.py"
RECEIPTS_DIR = REPO_ROOT / "data" / "receipts"
LEGAL_CHUNKS_PATH = REPO_ROOT / "data" / "replay" / "legal_chunks.json"
BI_DEMO_DIR = REPO_ROOT / "configs" / "bi_demo"

_LEGAL_QUERY = (
    "Theo Luật Bảo vệ dữ liệu cá nhân, thời hạn chậm nhất để thông báo vi phạm "
    "quy định về bảo vệ dữ liệu cá nhân kể từ khi phát hiện là bao lâu?"
)
_OOS_QUERY = "Lãi suất tiền gửi tiết kiệm kỳ hạn 12 tháng hiện nay là bao nhiêu phần trăm?"


@contextmanager
def _temp_v1_freeze_worktree(tmp_path: Path):
    """Create a detached v1-freeze worktree and always remove it cleanly."""
    wt_dir = tmp_path / "v1-freeze-wt"
    created = False
    try:
        checkout = ensure_v1_freeze_worktree(REPO_ROOT, worktree_dir=wt_dir)
        created = True
        head_sha = verify_v1_freeze_checkout(checkout)
        assert head_sha.startswith(V1_FREEZE_COMMIT_PREFIX)
        yield checkout
    finally:
        if created or wt_dir.exists():
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "worktree", "remove", "--force", str(wt_dir)],
                capture_output=True,
                check=False,
            )


def _isolated_v1_env(v1_checkout: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    v1_src = str((v1_checkout / "src").resolve())
    v1_root = str(v1_checkout.resolve())
    env["PYTHONPATH"] = os.pathsep.join([v1_src, v1_root])
    return env


def _run_worker_script_once(
    script_path: Path,
    v1_checkout: Path,
    replay_dir: Path,
    request_obj: dict[str, Any],
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-u",
        "-P",
        str(script_path),
        "--worker",
        "--v1-checkout-dir",
        str(v1_checkout.resolve()),
        "--receipts-dir",
        str(RECEIPTS_DIR),
        "--legal-chunks-path",
        str(LEGAL_CHUNKS_PATH),
        "--bi-demo-dir",
        str(BI_DEMO_DIR),
        "--mode",
        "offline",
        "--replay-dir",
        str(replay_dir),
    ]
    wire_in = json.dumps(request_obj, ensure_ascii=False) + "\n"
    proc = subprocess.run(
        cmd,
        input=wire_in,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_isolated_v1_env(v1_checkout),
        cwd=str(v1_checkout),
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"{script_path.name} failed ({proc.returncode}): {proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, f"Expected 1 NDJSON response line, got {len(lines)}: {proc.stdout!r}"
    return json.loads(lines[0])


def test_v1_bridge_worker_ast_has_zero_v2_or_eval_imports() -> None:
    source = WORKER_SCRIPT.read_text(encoding="utf-8")
    assert "evidence_route.shared" not in source

    tree = ast.parse(source, filename=str(WORKER_SCRIPT))
    allowed_top = set(sys.stdlib_module_names) | {"__future__"}

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root not in {"eval", "evidence_route"}, f"Forbidden top import: {alias.name}"
                assert root in allowed_top, f"Non-stdlib top-level import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            root = node.module.split(".", 1)[0]
            assert root not in {"eval", "evidence_route"}, f"Forbidden top import: {node.module}"
            assert root in allowed_top, f"Non-stdlib top-level import: {node.module}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "eval" and not alias.name.startswith("eval.")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module != "eval" and not node.module.startswith("eval.")


def test_shared_telemetry_helpers_and_bridge_worker_reexport() -> None:
    from eval import v1_bridge, v1_bridge_worker

    assert v1_bridge._WorkerCountingLLMClient is v1_bridge_worker._WorkerCountingLLMClient
    assert normalize_cache_hits(3) == 3
    assert normalize_cache_hits(True) == 0
    assert normalize_cache_hits(-1) == 0
    assert normalize_cost_usd(Decimal("0.0125")) == pytest.approx(0.0125)
    assert normalize_cost_usd(float("nan")) == 0.0
    assert normalize_cost_usd(False) == 0.0

    env = {"LLM_API_KEY": " sk-alpha ", "ANTHROPIC_API_KEY": "sk-beta"}
    assert collect_env_secrets(env) == ("sk-alpha", "sk-beta")

    class _FakeClient:
        _api_key = "sk-client"

    assert extract_client_secrets(_FakeClient(), env) == ("sk-client", "sk-alpha", "sk-beta")
    assert merge_secrets(("sk-a",), ("sk-a", "sk-b", "")) == ("sk-a", "sk-b")


@pytest.mark.anyio
async def test_real_v1_freeze_worktree_direct_worker_and_bridge_runner(tmp_path: Path) -> None:
    with _temp_v1_freeze_worktree(tmp_path) as v1_checkout:
        # 1. Direct isolated subprocess against eval/v1_bridge_worker.py --worker (0 v2 sys.path).
        direct_payload = _run_worker_script_once(
            WORKER_SCRIPT,
            v1_checkout,
            tmp_path / "replay_direct",
            {
                "query": _LEGAL_QUERY,
                "attached_receipt_ids": [],
                "run_id": "run_iso_direct_001",
                "trace_id": "trace_iso_direct_001",
            },
        )
        assert direct_payload["ok"] is True
        assert direct_payload["run_id"] == "run_iso_direct_001"
        assert direct_payload["response"]["status"] == "answered"

        # 2. Backwards-compatible direct subprocess against eval/v1_bridge.py --worker.
        compat_payload = _run_worker_script_once(
            BRIDGE_SCRIPT,
            v1_checkout,
            tmp_path / "replay_compat",
            {
                "query": _OOS_QUERY,
                "attached_receipt_ids": [],
                "run_id": "run_iso_compat_001",
                "trace_id": "trace_iso_compat_001",
            },
        )
        assert compat_payload["ok"] is True
        assert compat_payload["response"]["status"] == "abstained"

        # 3. Host V1FreezeBridgeRunner persistent subprocess with verified v1-freeze SHA.
        async with V1FreezeBridgeRunner(
            v1_checkout_dir=v1_checkout,
            receipts_dir=RECEIPTS_DIR,
            legal_chunks_path=LEGAL_CHUNKS_PATH,
            bi_demo_dir=BI_DEMO_DIR,
            mode="offline",
            replay_dir=tmp_path / "replay_bridge",
            verify_commit=True,
        ) as bridge:
            pid = bridge.worker_pid
            assert pid is not None
            res = await bridge.run(
                _LEGAL_QUERY,
                attached_receipt_ids=(),
                run_id="run_iso_bridge_001",
                trace_id="trace_iso_bridge_001",
            )
            assert res.run_id == "run_iso_bridge_001"
            assert res.response.status == "answered"
            assert any(ev.evidence_id.startswith("EV_RAG_") for ev in res.evidence)
            res_oos = await bridge.run(
                _OOS_QUERY,
                attached_receipt_ids=(),
                run_id="run_iso_bridge_002",
                trace_id="trace_iso_bridge_002",
            )
            assert bridge.worker_pid == pid
            assert res_oos.response.status == "abstained"
