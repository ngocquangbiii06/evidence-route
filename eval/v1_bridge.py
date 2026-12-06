"""Persistent NDJSON subprocess bridge executing v1-freeze M_v1 on v2 shared data."""

from __future__ import annotations

import importlib.util
import json
import math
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


def verify_v1_freeze_checkout(
    checkout_dir: Path, *, expected_prefix: str = V1_FREEZE_COMMIT_PREFIX
) -> str:
    """Verify that ``checkout_dir`` is pinned to ``v1-freeze`` (not ``main`` or another SHA)."""
    resolved = Path(checkout_dir).resolve()
    if not resolved.is_dir():
        raise ValueError(f"v1-freeze checkout directory does not exist: {resolved}")

    branch_proc = _run_git(resolved, "rev-parse", "--abbrev-ref", "HEAD")
    if branch_proc.returncode != 0:
        err = branch_proc.stderr.strip() or "not a git checkout"
        raise ValueError(f"Failed to inspect git branch at {resolved}: {err}")
    branch_name = branch_proc.stdout.strip()
    if branch_name == "main":
        raise ValueError(
            f"Refusing to run M_v1 against branch 'main' at {resolved}; "
            f"expected detached {V1_FREEZE_TAG} ({expected_prefix})."
        )

    head_proc = _run_git(resolved, "rev-parse", "HEAD")
    if head_proc.returncode != 0:
        err = head_proc.stderr.strip() or "unable to resolve HEAD"
        raise ValueError(f"Failed to resolve git HEAD at {resolved}: {err}")
    head_sha = head_proc.stdout.strip().lower()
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
    root = Path(repo_root).resolve()
    target = Path(worktree_dir)

    if target.exists():
        if (target / ".git").exists():
            verify_v1_freeze_checkout(target)
            return target
        if target.is_dir() and any(target.iterdir()):
            raise ValueError(
                f"Worktree path {target} already exists and is not a git worktree checkout."
            )

    tag_proc = _run_git(root, "rev-parse", f"{V1_FREEZE_TAG}^{{commit}}")
    if tag_proc.returncode != 0:
        err = tag_proc.stderr.strip() or f"tag {V1_FREEZE_TAG!r} not found"
        raise ValueError(f"Unable to resolve {V1_FREEZE_TAG!r} in {root}: {err}")
    tag_commit = tag_proc.stdout.strip().lower()
    if not tag_commit.startswith(V1_FREEZE_COMMIT_PREFIX.lower()):
        raise ValueError(
            f"Tag {V1_FREEZE_TAG!r} points to {tag_commit!r}, "
            f"expected prefix {V1_FREEZE_COMMIT_PREFIX!r}."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    add_proc = _run_git(root, "worktree", "add", "--detach", str(target), V1_FREEZE_TAG)
    if add_proc.returncode != 0:
        err = add_proc.stderr.strip() or add_proc.stdout.strip()
        raise RuntimeError(f"git worktree add failed for {target}: {err}")

    verify_v1_freeze_checkout(target)
    return target


def _collect_env_secrets(environ: Mapping[str, str]) -> tuple[str, ...]:
    found: list[str] = []
    for key in ("LLM_API_KEY", "ANTHROPIC_API_KEY"):
        val = environ.get(key, "").strip()
        if val and val not in found:
            found.append(val)
    return tuple(found)


def _scrub_bridge_text(text: str, *, secrets: Sequence[str] = ()) -> str:
    from evidence_route.orchestrator.llm import scrub_secrets

    return scrub_secrets(text, secrets=secrets)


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

        self._receipts_dir = (
            Path(receipts_dir).resolve()
            if receipts_dir is not None
            else (self._repo_root / "data" / "receipts").resolve()
        )
        self._legal_chunks_path = (
            Path(legal_chunks_path).resolve()
            if legal_chunks_path is not None
            else (self._repo_root / "data" / "replay" / "legal_chunks.json").resolve()
        )
        self._bi_demo_dir = (
            Path(bi_demo_dir).resolve()
            if bi_demo_dir is not None
            else (self._repo_root / "configs" / "bi_demo").resolve()
        )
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
        self._stderr_chunks: bytearray = bytearray()
        self._io_lock = anyio.Lock()

    @property
    def worker_pid(self) -> int | None:
        if self._process is None:
            return None
        return self._process.pid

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

        v1_src = str((checkout_dir / "src").resolve())
        v1_root = str(checkout_dir.resolve())
        v2_src = str((self._repo_root / "src").resolve())
        v2_root = str(self._repo_root.resolve())

        existing_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p.strip()]
        filtered_existing: list[str] = []
        for part in existing_parts:
            resolved_part = str(Path(part).resolve())
            if resolved_part in {v1_src, v1_root}:
                continue
            if self._worker_module is None and checkout_dir.resolve() != self._repo_root:
                if resolved_part in {v2_src, v2_root}:
                    continue
            filtered_existing.append(part)

        env["PYTHONPATH"] = os.pathsep.join([v1_src, v1_root, *filtered_existing])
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
        cmd: list[str] = [
            sys.executable,
            "-u",
            "-P",
            str(worker_script),
            "--worker",
            "--v1-checkout-dir",
            str(checkout_dir.resolve()),
            "--receipts-dir",
            str(self._receipts_dir),
            "--legal-chunks-path",
            str(self._legal_chunks_path),
            "--bi-demo-dir",
            str(self._bi_demo_dir),
            "--mode",
            self._mode,
            "--prompt-version",
            self._prompt_version,
            "--data-version",
            self._data_version,
        ]
        if self._replay_dir is not None:
            cmd.extend(["--replay-dir", str(self._replay_dir)])
        if self._record_replay:
            cmd.append("--record-replay")
        if self._is_locked_test_run:
            cmd.append("--is-locked-test-run")
        if self._model is not None:
            cmd.extend(["--model", self._model])
        return cmd

    async def _drain_stderr(self, stream: ByteReceiveStream) -> None:
        try:
            async for chunk in stream:
                self._stderr_chunks.extend(chunk)
                if len(self._stderr_chunks) > _STDERR_BUFFER_LIMIT:
                    del self._stderr_chunks[: len(self._stderr_chunks) - _STDERR_BUFFER_LIMIT]
        except anyio.ClosedResourceError:
            return

    def _stderr_tail(self) -> str:
        raw = self._stderr_chunks.decode("utf-8", errors="replace").strip()
        if not raw:
            return ""
        secrets = _collect_env_secrets(self._environ)
        return _scrub_bridge_text(raw, secrets=secrets)

    async def _start_worker(self) -> None:
        checkout_dir = self._resolve_checkout()
        self.resolved_checkout_dir = checkout_dir
        self._stderr_chunks = bytearray()

        cmd = self._build_worker_command(checkout_dir)
        env = self._build_subprocess_env(checkout_dir)

        stack = AsyncExitStack()
        try:
            proc = await anyio.open_process(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                cwd=str(checkout_dir),
            )
            await stack.enter_async_context(proc)
            if proc.stdin is None or proc.stdout is None or proc.stderr is None:
                raise RuntimeError("V1FreezeBridgeRunner failed to open subprocess stdio pipes.")

            tg = await stack.enter_async_context(anyio.create_task_group())
            tg.start_soon(self._drain_stderr, proc.stderr)

            self._exit_stack = stack
            self._process = proc
            self._stdout_stream = BufferedByteReceiveStream(proc.stdout)
        except BaseException:
            await stack.aclose()
            self._exit_stack = None
            self._process = None
            self._stdout_stream = None
            raise

    async def _stop_worker(self, *, force: bool = False) -> None:
        proc = self._process
        stack = self._exit_stack
        self._process = None
        self._stdout_stream = None
        self._exit_stack = None

        if proc is not None:
            try:
                if proc.stdin is not None:
                    await proc.stdin.aclose()
            except Exception:
                pass
            if not force:
                with anyio.move_on_after(_SHUTDOWN_TIMEOUT_SECONDS):
                    await proc.wait()
            if proc.returncode is None:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                with anyio.move_on_after(1.0 if force else 2.0):
                    await proc.wait()
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                with anyio.move_on_after(1.0 if force else 2.0):
                    await proc.wait()

        if stack is not None:
            await stack.aclose()

    async def _restart_worker(self) -> None:
        await self._stop_worker(force=True)
        await self._start_worker()

    async def __aenter__(self) -> V1FreezeBridgeRunner:
        await self._start_worker()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._stop_worker(force=False)

    async def run(
        self,
        query: str,
        *,
        attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None,
        trace_id: str | None = None,
    ) -> EngineRunResult:
        """Execute one query against the persistent v1-freeze worker subprocess."""
        from evidence_route.orchestrator.engine import EngineRunResult

        if self._process is None or self._process.stdin is None or self._stdout_stream is None:
            raise RuntimeError(
                "V1FreezeBridgeRunner must be used inside an 'async with' context before run()."
            )

        self.last_cache_hits = 0
        self.last_cost_usd = 0.0

        effective_run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        effective_trace_id = trace_id or f"trace_{uuid.uuid4().hex[:12]}"
        request_obj = {
            "query": query,
            "attached_receipt_ids": list(attached_receipt_ids),
            "run_id": effective_run_id,
            "trace_id": effective_trace_id,
        }
        wire_line = (
            json.dumps(request_obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")

        async with self._io_lock:
            if self._process is None or self._process.stdin is None or self._stdout_stream is None:
                await self._start_worker()
            assert (
                self._process is not None
                and self._process.stdin is not None
                and self._stdout_stream is not None
            )
            try:
                with anyio.fail_after(self._request_timeout_seconds):
                    await self._process.stdin.send(wire_line)
                    raw_line = await self._stdout_stream.receive_until(
                        b"\n",
                        _MAX_NDJSON_LINE_BYTES,
                    )
            except TimeoutError as exc:
                stderr_tail = self._stderr_tail()
                detail = f"; worker stderr: {stderr_tail}" if stderr_tail else ""
                try:
                    await self._restart_worker()
                except Exception:
                    pass
                raise RuntimeError(
                    f"v1-freeze worker timed out after {self._request_timeout_seconds:g}s{detail}"
                ) from exc
            except (anyio.IncompleteRead, anyio.EndOfStream, anyio.BrokenResourceError) as exc:
                stderr_tail = self._stderr_tail()
                detail = f"; worker stderr: {stderr_tail}" if stderr_tail else ""
                try:
                    await self._restart_worker()
                except Exception:
                    pass
                raise RuntimeError(f"v1-freeze worker exited unexpectedly{detail}") from exc

        decoded_line = raw_line.rstrip(b"\r").decode("utf-8")
        try:
            payload = json.loads(decoded_line)
        except json.JSONDecodeError as exc:
            stderr_tail = self._stderr_tail()
            detail = f"; worker stderr: {stderr_tail}" if stderr_tail else ""
            raise RuntimeError(f"v1-freeze worker returned invalid JSON: {exc.msg}{detail}") from (
                None
            )

        if not isinstance(payload, dict):
            raise RuntimeError("v1-freeze worker returned non-object JSON payload.")

        if payload.get("ok") is False:
            err_type = str(payload.get("error_type") or "WorkerError")
            err_msg = str(payload.get("error") or "unknown error")
            secrets = _collect_env_secrets(self._environ)
            safe_msg = _scrub_bridge_text(err_msg, secrets=secrets)
            raise RuntimeError(f"v1-freeze worker failed ({err_type}): {safe_msg}")

        raw_hits = payload.get("cache_hits", 0)
        if isinstance(raw_hits, int) and not isinstance(raw_hits, bool) and raw_hits >= 0:
            self.last_cache_hits = raw_hits
        else:
            self.last_cache_hits = 0

        raw_cost = payload.get("cost_usd", 0.0)
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
            cost_val = float(raw_cost)
            self.last_cost_usd = cost_val if math.isfinite(cost_val) and cost_val >= 0.0 else 0.0
        else:
            self.last_cost_usd = 0.0

        from pydantic import ValidationError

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
        # Validate in JSON mode so canonical numeric EvidenceItem.value strings restore as Decimal.
        try:
            return EngineRunResult.model_validate_json(json.dumps(result_dict, ensure_ascii=False))
        except (ValidationError, TypeError, ValueError) as exc:
            secrets = _collect_env_secrets(self._environ)
            safe_msg = _scrub_bridge_text(str(exc), secrets=secrets)
            raise RuntimeError(
                f"v1-freeze worker returned invalid EngineRunResult payload: {safe_msg}"
            ) from None


def _load_worker_module() -> Any:
    mod_name = "_evidence_route_v1_bridge_worker"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    worker_path = Path(__file__).with_name("v1_bridge_worker.py").resolve()
    spec = importlib.util.spec_from_file_location(mod_name, worker_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load v1 bridge worker from {worker_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _worker_main(argv: Sequence[str] | None = None) -> int:
    return int(_load_worker_module().main(argv))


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
