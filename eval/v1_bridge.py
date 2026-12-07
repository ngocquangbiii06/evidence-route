"""Persistent NDJSON subprocess bridge executing v1-freeze M_v1 on v2 shared data."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import anyio
from anyio.abc import ByteReceiveStream, Process
from anyio.streams.buffered import BufferedByteReceiveStream

if TYPE_CHECKING:
    from evidence_route.orchestrator.engine import EngineRunResult

V1_FREEZE_TAG = "v1-freeze"
V1_FREEZE_COMMIT_PREFIX = "d93b628"
DEFAULT_V1_WORKTREE_DIR = Path(
    os.environ.get("EVIDENCE_ROUTE_V1_WORKTREE_DIR") or Path(tempfile.gettempdir(), "er-v1-freeze")
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MAX_NDJSON_LINE_BYTES = 16 * 1024 * 1024
_STDERR_BUFFER_LIMIT = 32_768
_SHUTDOWN_TIMEOUT_SECONDS = 5.0


def _run_git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _git_stdout(repo_dir: Path, args: Sequence[str], error_prefix: str, fallback_err: str) -> str:
    proc = _run_git(repo_dir, *args)
    if proc.returncode != 0:
        raise ValueError(f"{error_prefix}: {proc.stderr.strip() or fallback_err}")
    return proc.stdout.strip()


def verify_v1_freeze_checkout(
    checkout_dir: Path, *, expected_prefix: str = V1_FREEZE_COMMIT_PREFIX
) -> str:
    """Verify that ``checkout_dir`` is pinned to ``v1-freeze`` (not ``main`` or another SHA)."""
    resolved = Path(checkout_dir).resolve()
    if not resolved.is_dir():
        raise ValueError(f"v1-freeze checkout directory does not exist: {resolved}")

    branch_name = _git_stdout(
        resolved,
        ("rev-parse", "--abbrev-ref", "HEAD"),
        f"Failed to inspect git branch at {resolved}",
        "not a git checkout",
    )
    if branch_name == "main":
        raise ValueError(
            f"Refusing to run M_v1 against branch 'main' at {resolved}; "
            f"expected detached {V1_FREEZE_TAG} ({expected_prefix})."
        )

    head_sha = _git_stdout(
        resolved,
        ("rev-parse", "HEAD"),
        f"Failed to resolve git HEAD at {resolved}",
        "unable to resolve HEAD",
    ).lower()
    if not head_sha.startswith(expected_prefix.lower()):
        raise ValueError(
            f"Checkout at {resolved} is at commit {head_sha!r} (branch={branch_name!r}), "
            f"expected {V1_FREEZE_TAG} prefix {expected_prefix!r}."
        )
    return head_sha


def ensure_v1_freeze_worktree(
    repo_root: Path, worktree_dir: Path = DEFAULT_V1_WORKTREE_DIR
) -> Path:
    """Reuse or create a detached ``v1-freeze`` worktree from env or tempdir."""
    root, target = Path(repo_root).resolve(), Path(worktree_dir)

    if target.exists():
        if (target / ".git").exists():
            verify_v1_freeze_checkout(target)
            return target
        if target.is_dir() and any(target.iterdir()):
            raise ValueError(
                f"Worktree path {target} already exists and is not a git worktree checkout."
            )

    tag_commit = _git_stdout(
        root,
        ("rev-parse", f"{V1_FREEZE_TAG}^{{commit}}"),
        f"Unable to resolve {V1_FREEZE_TAG!r} in {root}",
        f"tag {V1_FREEZE_TAG!r} not found",
    ).lower()
    if not tag_commit.startswith(V1_FREEZE_COMMIT_PREFIX.lower()):
        raise ValueError(
            f"Tag {V1_FREEZE_TAG!r} points to {tag_commit!r}, "
            f"expected prefix {V1_FREEZE_COMMIT_PREFIX!r}."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    add_proc = _run_git(root, "worktree", "add", "--detach", str(target), V1_FREEZE_TAG)
    if add_proc.returncode != 0:
        raise RuntimeError(
            f"git worktree add failed for {target}: "
            f"{add_proc.stderr.strip() or add_proc.stdout.strip()}"
        )

    verify_v1_freeze_checkout(target)
    return target


def _scrub_with_env_secrets(text: str, environ: Mapping[str, str]) -> str:
    from eval.common.telemetry import collect_env_secrets, scrub_text_secrets

    return scrub_text_secrets(text, secrets=collect_env_secrets(environ))


def _resolve_optional_path(path: Path | None, default: Path) -> Path:
    return (Path(path) if path is not None else default).resolve()


class V1FreezeBridgeRunner:
    """Async context manager running v1's M engine inside one persistent NDJSON subprocess."""

    def __init__(
        self,
        *,
        v1_checkout_dir: Path | None = None,
        repo_root: Path | None = None,
        worktree_dir: Path = DEFAULT_V1_WORKTREE_DIR,
        receipts_dir: Path | None = None,
        legal_chunks_path: Path | None = None,
        bi_demo_dir: Path | None = None,
        mode: Literal["offline", "live"] = "offline",
        is_locked_test_run: bool = False,
        replay_dir: Path | None = None,
        record_replay: bool = False,
        model: str | None = None,
        prompt_version: str = "v1",
        data_version: str = "v1",
        verify_commit: bool = True,
        worker_module: str | None = None,
        environ: Mapping[str, str] | None = None,
        request_timeout_seconds: float = 300.0,
    ) -> None:
        effective_mode = mode.strip().lower()
        if effective_mode not in {"offline", "live"}:
            raise ValueError(f"Unsupported bridge mode {mode!r}; expected 'offline' or 'live'.")

        self._repo_root = (repo_root or _REPO_ROOT).resolve()
        self._worktree_dir = Path(worktree_dir)
        self._explicit_checkout_dir = (
            Path(v1_checkout_dir).resolve() if v1_checkout_dir is not None else None
        )
        self._verify_commit = bool(verify_commit)
        if self._explicit_checkout_dir is not None:
            if self._verify_commit:
                verify_v1_freeze_checkout(self._explicit_checkout_dir)
            elif not self._explicit_checkout_dir.is_dir():
                raise ValueError(
                    f"v1 checkout directory does not exist: {self._explicit_checkout_dir}"
                )

        self._receipts_dir = _resolve_optional_path(receipts_dir, self._repo_root / "data/receipts")
        self._legal_chunks_path = _resolve_optional_path(
            legal_chunks_path, self._repo_root / "data/replay/legal_chunks.json"
        )
        self._bi_demo_dir = _resolve_optional_path(bi_demo_dir, self._repo_root / "configs/bi_demo")
        self._mode: Literal["offline", "live"] = "live" if effective_mode == "live" else "offline"
        self._is_locked_test_run = bool(is_locked_test_run)
        self._replay_dir = Path(replay_dir).resolve() if replay_dir is not None else None
        self._record_replay = bool(record_replay)
        self._model = model
        self._prompt_version = prompt_version
        self._data_version = data_version
        self._worker_module = worker_module
        self._environ = dict(environ) if environ is not None else dict(os.environ)
        self._request_timeout_seconds = float(request_timeout_seconds)

        self.resolved_checkout_dir: Path | None = self._explicit_checkout_dir
        self.last_cache_hits: int = 0
        self.last_cost_usd: float = 0.0

        self._exit_stack: AsyncExitStack | None = None
        self._process: Process | None = None
        self._stdout_stream: BufferedByteReceiveStream | None = None
        self._stderr_chunks, self._io_lock = bytearray(), anyio.Lock()

    @property
    def worker_pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def _resolve_checkout(self) -> Path:
        if self._explicit_checkout_dir is not None:
            if self._verify_commit:
                verify_v1_freeze_checkout(self._explicit_checkout_dir)
            return self._explicit_checkout_dir
        return ensure_v1_freeze_worktree(self._repo_root, worktree_dir=self._worktree_dir)

    def _build_subprocess_env(self, checkout_dir: Path) -> dict[str, str]:
        env = dict(self._environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        v1_src, v1_root = str((checkout_dir / "src").resolve()), str(checkout_dir.resolve())
        skip_paths = {v1_src, v1_root}
        if self._worker_module is None and checkout_dir.resolve() != self._repo_root:
            skip_paths.update({str((self._repo_root / "src").resolve()), str(self._repo_root)})

        filtered = [
            p
            for p in env.get("PYTHONPATH", "").split(os.pathsep)
            if p.strip() and str(Path(p).resolve()) not in skip_paths
        ]
        env["PYTHONPATH"] = os.pathsep.join([v1_src, v1_root, *filtered])
        bridge_cfg = {
            "v1_checkout_dir": v1_root,
            "receipts_dir": str(self._receipts_dir),
            "legal_chunks_path": str(self._legal_chunks_path),
            "bi_demo_dir": str(self._bi_demo_dir),
            "mode": self._mode,
            "is_locked_test_run": self._is_locked_test_run,
            "replay_dir": str(self._replay_dir) if self._replay_dir is not None else None,
            "record_replay": self._record_replay,
            "model": self._model,
            "prompt_version": self._prompt_version,
            "data_version": self._data_version,
        }
        env["EVIDENCE_ROUTE_V1_BRIDGE_CONFIG"] = json.dumps(bridge_cfg, ensure_ascii=False)
        return env

    def _build_worker_command(self, checkout_dir: Path) -> list[str]:
        if self._worker_module is not None:
            return [sys.executable, "-u", "-m", self._worker_module]

        worker_script = Path(__file__).with_name("v1_bridge_worker.py").resolve()
        cmd = [sys.executable, "-u", "-P", str(worker_script), "--worker"]
        kv_flags = (
            ("--v1-checkout-dir", str(checkout_dir.resolve())),
            ("--receipts-dir", str(self._receipts_dir)),
            ("--legal-chunks-path", str(self._legal_chunks_path)),
            ("--bi-demo-dir", str(self._bi_demo_dir)),
            ("--mode", self._mode),
            ("--prompt-version", self._prompt_version),
            ("--data-version", self._data_version),
            ("--replay-dir", str(self._replay_dir) if self._replay_dir is not None else None),
            ("--model", self._model),
        )
        for flag, value in kv_flags:
            if value is not None:
                cmd.extend([flag, value])
        if self._record_replay:
            cmd.append("--record-replay")
        if self._is_locked_test_run:
            cmd.append("--is-locked-test-run")
        return cmd

    async def _drain_stderr(self, stream: ByteReceiveStream) -> None:
        try:
            async for chunk in stream:
                self._stderr_chunks.extend(chunk)
                if len(self._stderr_chunks) > _STDERR_BUFFER_LIMIT:
                    del self._stderr_chunks[: len(self._stderr_chunks) - _STDERR_BUFFER_LIMIT]
        except anyio.ClosedResourceError:
            return

    def _stderr_detail(self) -> str:
        raw = self._stderr_chunks.decode("utf-8", errors="replace").strip()
        if not raw:
            return ""
        tail = _scrub_with_env_secrets(raw, self._environ)
        return f"; worker stderr: {tail}" if tail else ""

    async def _start_worker(self) -> None:
        checkout_dir = self._resolve_checkout()
        self.resolved_checkout_dir = checkout_dir
        self._stderr_chunks = bytearray()

        cmd = self._build_worker_command(checkout_dir)
        env = self._build_subprocess_env(checkout_dir)

        stack, pipe = AsyncExitStack(), subprocess.PIPE
        try:
            proc = await anyio.open_process(
                cmd, stdin=pipe, stdout=pipe, stderr=pipe, env=env, cwd=str(checkout_dir)
            )
            await stack.enter_async_context(proc)
            if proc.stdin is None or proc.stdout is None or proc.stderr is None:
                raise RuntimeError("V1FreezeBridgeRunner failed to open subprocess stdio pipes.")

            tg = await stack.enter_async_context(anyio.create_task_group())
            tg.start_soon(self._drain_stderr, proc.stderr)
            self._exit_stack, self._process = stack, proc
            self._stdout_stream = BufferedByteReceiveStream(proc.stdout)
        except BaseException:
            await stack.aclose()
            self._exit_stack = self._process = self._stdout_stream = None
            raise

    async def _stop_worker(self, *, force: bool = False) -> None:
        proc, stack = self._process, self._exit_stack
        self._exit_stack = self._process = self._stdout_stream = None

        if proc is not None:
            try:
                if proc.stdin is not None:
                    await proc.stdin.aclose()
            except Exception:
                pass
            if not force:
                with anyio.move_on_after(_SHUTDOWN_TIMEOUT_SECONDS):
                    await proc.wait()
            wait_sec = 1.0 if force else 2.0
            for signal_fn in (proc.terminate, proc.kill):
                if proc.returncode is not None:
                    break
                try:
                    signal_fn()
                except ProcessLookupError:
                    break
                with anyio.move_on_after(wait_sec):
                    await proc.wait()

        if stack is not None:
            await stack.aclose()

    async def _restart_worker(self, *, suppress_errors: bool = False) -> None:
        try:
            await self._stop_worker(force=True)
            await self._start_worker()
        except Exception:
            if not suppress_errors:
                raise

    async def __aenter__(self) -> V1FreezeBridgeRunner:
        await self._start_worker()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._stop_worker(force=False)

    async def _exchange_ndjson(self, wire_line: bytes) -> bytes:
        async with self._io_lock:
            if self._process is None or self._process.stdin is None or self._stdout_stream is None:
                await self._start_worker()
            proc, stdout_stream = self._process, self._stdout_stream
            assert proc is not None and proc.stdin is not None and stdout_stream is not None
            try:
                with anyio.fail_after(self._request_timeout_seconds):
                    await proc.stdin.send(wire_line)
                    return await stdout_stream.receive_until(b"\n", _MAX_NDJSON_LINE_BYTES)
            except TimeoutError as exc:
                detail = self._stderr_detail()
                await self._restart_worker(suppress_errors=True)
                raise RuntimeError(
                    f"v1-freeze worker timed out after {self._request_timeout_seconds:g}s{detail}"
                ) from exc
            except (anyio.IncompleteRead, anyio.EndOfStream, anyio.BrokenResourceError) as exc:
                detail = self._stderr_detail()
                await self._restart_worker(suppress_errors=True)
                raise RuntimeError(f"v1-freeze worker exited unexpectedly{detail}") from exc

    def _decode_worker_payload(
        self, raw_line: bytes, *, effective_run_id: str, effective_trace_id: str
    ) -> EngineRunResult:
        from pydantic import ValidationError

        from eval.common.telemetry import normalize_cache_hits, normalize_cost_usd
        from evidence_route.orchestrator.engine import EngineRunResult

        try:
            payload = json.loads(raw_line.rstrip(b"\r").decode("utf-8"))
        except json.JSONDecodeError as exc:
            detail = self._stderr_detail()
            raise RuntimeError(f"v1-freeze worker returned invalid JSON: {exc.msg}{detail}") from (
                None
            )
        if not isinstance(payload, dict):
            raise RuntimeError("v1-freeze worker returned non-object JSON payload.")
        if payload.get("ok") is False:
            err_type = str(payload.get("error_type") or "WorkerError")
            safe_msg = _scrub_with_env_secrets(
                str(payload.get("error") or "unknown error"), self._environ
            )
            raise RuntimeError(f"v1-freeze worker failed ({err_type}): {safe_msg}")

        self.last_cache_hits = normalize_cache_hits(payload.get("cache_hits", 0))
        self.last_cost_usd = normalize_cost_usd(payload.get("cost_usd", 0.0))

        raw_response = payload.get("response")
        if not isinstance(raw_response, Mapping):
            raise RuntimeError(
                "v1-freeze worker returned malformed payload: missing or non-object 'response'."
            )
        result_dict = {
            "run_id": payload.get("run_id") or effective_run_id,
            "trace_id": payload.get("trace_id") or effective_trace_id,
            "response": raw_response,
            "trace": payload.get("trace", []),
            "evidence": payload.get("evidence", []),
            "plan": payload.get("plan"),
            "states_visited": payload.get("states_visited") or ["route", "verify", "respond"],
        }
        try:
            return EngineRunResult.model_validate_json(json.dumps(result_dict, ensure_ascii=False))
        except (ValidationError, TypeError, ValueError) as exc:
            safe_msg = _scrub_with_env_secrets(str(exc), self._environ)
            raise RuntimeError(
                f"v1-freeze worker returned invalid EngineRunResult payload: {safe_msg}"
            ) from None

    async def run(
        self,
        query: str,
        *,
        attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None,
        trace_id: str | None = None,
    ) -> EngineRunResult:
        """Execute one query against the persistent v1-freeze worker subprocess."""
        if self._process is None or self._process.stdin is None or self._stdout_stream is None:
            raise RuntimeError(
                "V1FreezeBridgeRunner must be used inside an 'async with' context before run()."
            )

        self.last_cache_hits = 0
        self.last_cost_usd = 0.0
        eff_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        eff_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:12]}"
        request_obj = {
            "query": query,
            "attached_receipt_ids": list(attached_receipt_ids),
            "run_id": eff_run_id,
            "trace_id": eff_trace_id,
        }
        wire_line = json.dumps(request_obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        raw_line = await self._exchange_ndjson(wire_line.encode("utf-8"))
        return self._decode_worker_payload(
            raw_line, effective_run_id=eff_run_id, effective_trace_id=eff_trace_id
        )


def _worker_main(argv: Sequence[str] | None = None) -> int:
    mod_name = "_evidence_route_v1_bridge_worker"
    module = sys.modules.get(mod_name)
    if module is None:
        worker_path = Path(__file__).with_name("v1_bridge_worker.py").resolve()
        spec = importlib.util.spec_from_file_location(mod_name, worker_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load v1 bridge worker from {worker_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    return int(module.main(argv))


def __getattr__(name: str) -> Any:
    if name in {"_WorkerCountingLLMClient", "_WorkerTelemetry", "_sanitize_worker_sys_path"}:
        from eval import v1_bridge_worker

        return getattr(v1_bridge_worker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_V1_WORKTREE_DIR",
    "V1_FREEZE_COMMIT_PREFIX",
    "V1_FREEZE_TAG",
    "V1FreezeBridgeRunner",
    "ensure_v1_freeze_worktree",
    "verify_v1_freeze_checkout",
]


if __name__ == "__main__":
    raise SystemExit(_worker_main())
