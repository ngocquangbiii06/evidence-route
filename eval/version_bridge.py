"""Temporary-worktree subprocess bridge for pinned M_v2@v2.1.0 execution."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AsyncExitStack, ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any, Literal

import anyio
from anyio.abc import Process
from anyio.streams.buffered import BufferedByteReceiveStream
from pydantic import ValidationError

from eval.common.telemetry import (
    collect_env_secrets,
    normalize_cache_hits,
    normalize_cost_usd,
    scrub_text_secrets,
)
from eval.version_bridge_worker import BRIDGE_CONFIG_ENV, isolate_worker_sys_path
from evidence_route.orchestrator.engine import EngineRunResult

V2_FREEZE_TAG = "v2.1.0"
_HOST_ROOT = Path(__file__).resolve().parents[1]
_MAX_WIRE, _STDERR_CAP = 16 * 1024 * 1024, 32_768


def _git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-C", str(repo_dir), *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def resolve_git_ref_commit(
    repo_root: Path, ref: str = V2_FREEZE_TAG, *, verify_tag: bool = True
) -> str:
    """Resolve ``ref`` to a commit SHA, requiring a real git tag when ``verify_tag=True``."""
    root = Path(repo_root).resolve()
    if verify_tag and _git(root, "show-ref", "--verify", "--quiet", f"refs/tags/{ref}").returncode:
        raise ValueError(f"Required git tag {ref!r} does not exist in {root}.")
    rev = _git(root, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    if rev.returncode != 0 or not rev.stdout.strip():
        raise ValueError(f"Unable to resolve git ref {ref!r} in {root}: {rev.stderr.strip()}")
    return rev.stdout.strip().lower()


def cleanup_temp_worktree(repo_root: Path, worktree_dir: Path) -> None:
    """Force-remove a temporary git worktree and prune stale metadata safely on Windows."""
    root, target = Path(repo_root).resolve(), Path(worktree_dir)
    rm = _git(root, "worktree", "remove", "--force", str(target))

    def _onexc(fn: Any, p: str, _e: BaseException) -> None:
        with suppress(OSError):
            os.chmod(p, stat.S_IWRITE)
            fn(p)

    last_err: OSError | None = None
    for i in range(4):
        if not target.exists():
            break
        try:
            shutil.rmtree(target, onexc=_onexc)
        except OSError as exc:
            last_err = exc
            if i < 3:
                time.sleep(0.08 * (i + 1))
    if rm.returncode != 0 or target.exists():
        _git(root, "worktree", "prune")
    if target.exists():
        detail = f": {last_err}" if last_err is not None else ""
        raise RuntimeError(f"Failed to remove temporary worktree {target}{detail}")


@contextmanager
def temporary_git_worktree(
    repo_root: Path,
    ref: str = V2_FREEZE_TAG,
    *,
    verify_tag: bool = True,
    parent_dir: Path | None = None,
) -> Iterator[tuple[Path, str]]:
    """Create a detached temporary git worktree outside the repo and always clean it up."""
    root = Path(repo_root).resolve()
    expected = resolve_git_ref_commit(root, ref, verify_tag=verify_tag)
    base = Path(tempfile.mkdtemp(prefix="er-v2-bridge-", dir=parent_dir)).resolve()
    wt_dir, added = base / "wt", False
    try:
        add = _git(root, "worktree", "add", "--detach", str(wt_dir), ref)
        if add.returncode != 0:
            raise RuntimeError(f"git worktree add failed for {ref!r}: {add.stderr.strip()}")
        added = True
        sha = _git(wt_dir, "rev-parse", "--verify", "HEAD").stdout.strip().lower()
        branch = _git(wt_dir, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        if branch != "HEAD" or not sha.startswith(expected):
            raise ValueError(f"Bad worktree state at {wt_dir}: branch={branch!r} sha={sha!r}")
        yield wt_dir, sha
    finally:
        if added or wt_dir.exists():
            cleanup_temp_worktree(root, wt_dir)
        shutil.rmtree(base, ignore_errors=True)


class VersionBridgeRunner:
    """Async context manager executing pinned ``M_v2@v2.1.0`` in an isolated temporary worktree."""

    def __init__(
        self,
        *,
        ref: str = V2_FREEZE_TAG,
        verify_tag: bool = True,
        checkout_dir: Path | None = None,
        repo_root: Path | None = None,
        mode: Literal["offline", "live"] = "offline",
        environ: Mapping[str, str] | None = None,
        **opts: Any,
    ) -> None:
        if mode not in {"offline", "live"}:
            raise ValueError(f"Unsupported bridge mode {mode!r}; expected 'offline' or 'live'.")
        self._repo_root = (repo_root or _HOST_ROOT).resolve()
        self._ref, self._verify_tag, self._mode = ref, verify_tag, mode
        self._checkout_dir, self._opts = checkout_dir, dict(opts)
        self._worker_module: str | None = opts.get("worker_module")
        self._timeout = float(opts.get("request_timeout_seconds", 300.0))
        self._environ = dict(environ) if environ is not None else dict(os.environ)
        self.resolved_checkout_dir: Path | None = None
        self.resolved_commit_sha: str | None = None
        self.last_worker_module_path: str | None = None
        self.last_cache_hits = self.last_tokens_in = self.last_tokens_out = 0
        self.last_cost_usd = self.last_latency_ms = 0.0
        self._wt_stack: ExitStack | None = None
        self._proc_stack: AsyncExitStack | None = None
        self._proc: Process | None = None
        self._stdout: BufferedByteReceiveStream | None = None
        self._stderr_file: Any = None
        self._lock = anyio.Lock()

    @property
    def worker_pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def _scrub(self, text: str) -> str:
        return scrub_text_secrets(text, secrets=collect_env_secrets(self._environ))

    def _stderr_note(self) -> str:
        if self._stderr_file is None:
            return ""
        self._stderr_file.flush()
        self._stderr_file.seek(0)
        raw = self._stderr_file.read()[-_STDERR_CAP:].decode("utf-8", errors="replace").strip()
        return f"; worker stderr: {self._scrub(raw)}" if raw else ""

    def _build_env(self, wt: Path) -> dict[str, str]:
        src, root, o = (wt / "src").resolve(), self._repo_root, self._opts
        drop = {wt, src} | (
            {root, (root / "src").resolve()} if not self._worker_module and wt != root else set()
        )
        kept = [
            p
            for p in self._environ.get("PYTHONPATH", "").split(os.pathsep)
            if p.strip() and Path(p).resolve() not in drop
        ]
        rdir = o.get("replay_dir")
        cfg = {
            "checkout_dir": str(wt),
            "receipts_dir": str(Path(o.get("receipts_dir") or root / "data/receipts").resolve()),
            "legal_chunks_path": str(
                Path(o.get("legal_chunks_path") or root / "data/replay/legal_chunks.json").resolve()
            ),
            "mode": self._mode,
            "is_locked_test_run": bool(o.get("is_locked_test_run", False)),
            "replay_dir": str(Path(rdir).resolve()) if rdir else None,
            "record_replay": bool(o.get("record_replay", False)),
            "model": o.get("model"),
            "prompt_version": str(o.get("prompt_version") or "v2"),
            "data_version": str(o.get("data_version") or "v2"),
        }
        return {
            **self._environ,
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": os.pathsep.join([str(src), str(wt), *kept]),
            BRIDGE_CONFIG_ENV: json.dumps(cfg, ensure_ascii=False),
        }

    async def _spawn_worker(self, checkout: Path) -> None:
        wt, stack = checkout.resolve(), AsyncExitStack()
        worker = Path(__file__).with_name("version_bridge_worker.py").resolve()
        cmd = (
            [sys.executable, "-u", "-m", self._worker_module]
            if self._worker_module
            else [sys.executable, "-u", "-P", str(worker)]
        )
        try:
            err_f = stack.enter_context(tempfile.TemporaryFile())
            proc = await anyio.open_process(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_f,
                env=self._build_env(wt),
                cwd=str(wt),
            )
            await stack.enter_async_context(proc)
            assert proc.stdin is not None and proc.stdout is not None
            self._proc_stack, self._proc, self._stderr_file = stack, proc, err_f
            self._stdout = BufferedByteReceiveStream(proc.stdout)
        except BaseException:
            await stack.aclose()
            self._proc_stack = self._proc = self._stdout = self._stderr_file = None
            raise

    async def _stop_worker(self, *, force: bool = False) -> None:
        proc, stack = self._proc, self._proc_stack
        self._proc = self._proc_stack = self._stdout = self._stderr_file = None
        if proc is not None:
            with suppress(Exception):
                if proc.stdin is not None:
                    await proc.stdin.aclose()
            if not force:
                with anyio.move_on_after(5.0):
                    await proc.wait()
            for fn in (proc.terminate, proc.kill):
                if proc.returncode is not None:
                    break
                with suppress(ProcessLookupError):
                    fn()
                with anyio.move_on_after(1.5):
                    await proc.wait()
        if stack is not None:
            await stack.aclose()

    async def __aenter__(self) -> VersionBridgeRunner:
        wt_stack = ExitStack()
        try:
            if self._checkout_dir is not None:
                checkout = self._checkout_dir.resolve()
                if not checkout.is_dir():
                    raise ValueError(f"Bridge checkout directory does not exist: {checkout}")
                sha = _git(checkout, "rev-parse", "--verify", "HEAD").stdout.strip().lower()
                if self._verify_tag and not sha.startswith(
                    resolve_git_ref_commit(self._repo_root, self._ref)
                ):
                    raise ValueError(f"Checkout {checkout} at {sha!r} != {self._ref!r}.")
            else:
                checkout, sha = wt_stack.enter_context(
                    temporary_git_worktree(
                        self._repo_root,
                        self._ref,
                        verify_tag=self._verify_tag,
                        parent_dir=self._opts.get("worktree_parent"),
                    )
                )
            self._wt_stack, self.resolved_checkout_dir, self.resolved_commit_sha = (
                wt_stack,
                checkout,
                sha,
            )
            await self._spawn_worker(checkout)
            return self
        except BaseException:
            await self._stop_worker(force=True)
            wt_stack.close()
            self._wt_stack = None
            raise

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        wt_stack, self._wt_stack = self._wt_stack, None
        try:
            await self._stop_worker(force=False)
        finally:
            if wt_stack is not None:
                wt_stack.close()

    async def _send_json(self, obj: Mapping[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._stdout is None:
            raise RuntimeError("VersionBridgeRunner must be entered with 'async with' before use.")
        wire = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._lock:
            try:
                with anyio.fail_after(self._timeout):
                    await self._proc.stdin.send(wire)
                    raw = await self._stdout.receive_until(b"\n", _MAX_WIRE)
            except TimeoutError as exc:
                note = self._stderr_note()
                await self._stop_worker(force=True)
                if self.resolved_checkout_dir is not None:
                    await self._spawn_worker(self.resolved_checkout_dir)
                raise RuntimeError(f"v2.1 bridge timed out after {self._timeout:g}s{note}") from exc
            except (anyio.IncompleteRead, anyio.EndOfStream, anyio.BrokenResourceError) as exc:
                note = self._stderr_note()
                await self._stop_worker(force=True)
                raise RuntimeError(f"v2.1 bridge worker exited unexpectedly{note}") from exc
        try:
            payload = json.loads(raw.rstrip(b"\r").decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"v2.1 bridge invalid JSON: {exc.msg}{self._stderr_note()}"
            ) from None
        if not isinstance(payload, dict):
            raise RuntimeError("v2.1 bridge returned non-object JSON payload.")
        if payload.get("ok") is False:
            kind = str(payload.get("error_type") or "WorkerError")
            msg = self._scrub(str(payload.get("error") or ""))
            raise RuntimeError(f"v2.1 bridge failed ({kind}): {msg}")
        return payload

    async def probe_worker(self) -> dict[str, Any]:
        """Ping the active subprocess and return its loaded module paths and ``sys.path``."""
        payload = await self._send_json({"op": "ping"})
        if isinstance(payload.get("evidence_route_file"), str):
            self.last_worker_module_path = payload["evidence_route_file"]
        return payload

    async def run(
        self,
        query: str,
        *,
        attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None,
        trace_id: str | None = None,
    ) -> EngineRunResult:
        """Execute one query on pinned ``M_v2@v2.1.0`` and decode ``EngineRunResult``."""
        req = {
            "query": query,
            "attached_receipt_ids": list(attached_receipt_ids),
            "run_id": run_id or f"run_{uuid.uuid4().hex[:12]}",
            "trace_id": trace_id or f"trace_{uuid.uuid4().hex[:12]}",
        }
        self.last_cache_hits = self.last_tokens_in = self.last_tokens_out = 0
        self.last_cost_usd = self.last_latency_ms = 0.0
        payload = await self._send_json(req)
        self.last_cache_hits = normalize_cache_hits(payload.get("cache_hits", 0))
        self.last_cost_usd = normalize_cost_usd(payload.get("cost_usd", 0.0))
        self.last_tokens_in = normalize_cache_hits(payload.get("tokens_in", 0))
        self.last_tokens_out = normalize_cache_hits(payload.get("tokens_out", 0))
        self.last_latency_ms = normalize_cost_usd(payload.get("latency_ms", 0.0))
        if isinstance(payload.get("evidence_route_file"), str):
            self.last_worker_module_path = payload["evidence_route_file"]
        raw_res = payload.get("result") or (
            payload if isinstance(payload.get("response"), Mapping) else None
        )
        if not isinstance(raw_res, Mapping):
            raise RuntimeError("v2.1 bridge returned malformed payload: missing 'result'.")
        try:
            return EngineRunResult.model_validate(raw_res)
        except (ValidationError, TypeError, ValueError) as exc:
            raise RuntimeError(f"v2.1 bridge invalid result: {self._scrub(str(exc))}") from None


def build_runner_bridge(
    *,
    config: Any,
    repo_root: Path,
    effective_model: str | None,
    is_locked_test_run: bool,
    replay_dir: Path,
    checkout_dir: Path | None = None,
    verify_tag: bool = True,
    environ: Mapping[str, str] | None = None,
) -> VersionBridgeRunner:
    """Construct a ``VersionBridgeRunner`` from ``EvalRunnerConfig`` for ``M_v2@v2.1.0``."""
    return VersionBridgeRunner(
        ref=getattr(config, "v2_ref", V2_FREEZE_TAG),
        verify_tag=verify_tag,
        checkout_dir=checkout_dir,
        repo_root=repo_root,
        mode=config.mode,
        environ=environ,
        receipts_dir=config.receipts_dir,
        is_locked_test_run=is_locked_test_run,
        replay_dir=replay_dir,
        record_replay=config.record_replay,
        model=effective_model,
        data_version=config.data_version,
    )


__all__ = [
    "BRIDGE_CONFIG_ENV",
    "V2_FREEZE_TAG",
    "VersionBridgeRunner",
    "build_runner_bridge",
    "cleanup_temp_worktree",
    "isolate_worker_sys_path",
    "resolve_git_ref_commit",
    "temporary_git_worktree",
]
