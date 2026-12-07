"""Standalone NDJSON worker subprocess for v1-freeze M_v1 (zero v2 imports)."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_worker_env_secrets(environ: Mapping[str, str]) -> tuple[str, ...]:
    found: list[str] = []
    for key in ("LLM_API_KEY", "ANTHROPIC_API_KEY"):
        val = environ.get(key, "").strip()
        if val and val not in found:
            found.append(val)
    return tuple(found)


@dataclass
class _WorkerTelemetry:
    calls: int = 0
    cache_hits: int = 0
    cost_usd: float = 0.0


class _WorkerCountingLLMClient:
    """Minimal telemetry wrapper used inside the isolated v1 worker subprocess."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._active: _WorkerTelemetry | None = None

    @contextmanager
    def capture(self) -> Iterator[_WorkerTelemetry]:
        telemetry = _WorkerTelemetry()
        self._active = telemetry
        try:
            yield telemetry
        finally:
            self._active = None

    async def complete(
        self,
        messages: Sequence[Any],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: Any = None,
    ) -> Any:
        response = await self.inner.complete(messages, tools=tools, schema=schema)
        is_cached = bool(getattr(response, "cache_hit", getattr(response, "cached", False)))
        raw_cost = getattr(getattr(response, "usage", None), "cost_usd", None)
        call_cost = float(raw_cost) if raw_cost is not None else 0.0
        if not math.isfinite(call_cost) or call_cost < 0.0:
            call_cost = 0.0

        if self._active is not None:
            self._active.calls += 1
            if is_cached:
                self._active.cache_hits += 1
            self._active.cost_usd = math.fsum((self._active.cost_usd, call_cost))
        return response


def _sanitize_worker_sys_path(v1_checkout_dir: Path) -> None:
    v1_root = v1_checkout_dir.resolve()
    v1_src = (v1_root / "src").resolve()
    v2_root = _REPO_ROOT.resolve()
    v2_src = (v2_root / "src").resolve()

    cleaned: list[str] = [str(v1_src), str(v1_root)]
    for entry in sys.path:
        if not entry:
            continue
        try:
            resolved = Path(entry).resolve()
        except OSError:
            cleaned.append(entry)
            continue
        if resolved in {v1_src, v1_root}:
            continue
        if v1_root != v2_root and resolved in {v2_src, v2_root}:
            continue
        cleaned.append(entry)
    sys.path[:] = cleaned


def _import_first_available(*module_names: str) -> Any:
    for idx, name in enumerate(module_names):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name or idx == len(module_names) - 1:
                raise
    raise RuntimeError("No module names provided to _import_first_available.")


def _import_v1_runtime(v1_checkout_dir: Path) -> dict[str, Any]:
    evidence_route = importlib.import_module("evidence_route")

    pkg_file = getattr(evidence_route, "__file__", None)
    if pkg_file is None or not Path(pkg_file).resolve().is_relative_to(v1_checkout_dir):
        raise RuntimeError(
            f"v1 worker imported evidence_route from unexpected location {pkg_file!r} "
            f"(expected under {v1_checkout_dir})."
        )

    return {
        "legal": importlib.import_module("evidence_route.mcp_servers.legal"),
        "receipt": importlib.import_module("evidence_route.mcp_servers.receipt"),
        "bi": _import_first_available(
            "evidence_route.orchestrator.bi_normalize", "evidence_route.bi"
        ),
        "engine": importlib.import_module("evidence_route.orchestrator.engine"),
        "llm": _import_first_available("evidence_route.orchestrator.llm", "evidence_route.llm"),
        "mcp_pool": importlib.import_module("evidence_route.orchestrator.mcp_pool"),
        "replay": _import_first_available(
            "evidence_route.orchestrator.replay", "evidence_route.llm.replay"
        ),
    }


def _load_legal_backend(legal_chunks_path: Path, v1_legal: Any) -> Any:
    from pydantic import ValidationError

    try:
        return v1_legal.InMemoryLegalBackend.from_json_file(legal_chunks_path)
    except ValidationError:
        raw_legal = json.loads(legal_chunks_path.read_text(encoding="utf-8"))
        raw_items = raw_legal if isinstance(raw_legal, list) else raw_legal.get("passages", [])
        allowed_fields = set(v1_legal.LegalPassage.model_fields.keys())
        passages = [
            v1_legal.LegalPassage.model_validate(
                {k: v for k, v in item.items() if k in allowed_fields}
            )
            for item in raw_items
        ]
        return v1_legal.InMemoryLegalBackend(passages)


def _build_worker_mcp_pool(
    args: argparse.Namespace,
    v1_checkout_dir: Path,
    runtime: Mapping[str, Any],
) -> Any:
    legal_backend = _load_legal_backend(Path(args.legal_chunks_path).resolve(), runtime["legal"])
    bi_demo_dir = Path(args.bi_demo_dir).resolve()
    receipts_dir = Path(args.receipts_dir).resolve()
    config_path = v1_checkout_dir / "configs" / "agents.yaml"

    v1_bi = runtime["bi"]
    servers = {
        "legal": runtime["legal"].build_legal_server(legal_backend),
        "bi": v1_bi.build_bi_demo_server(
            csv_path=bi_demo_dir / "sales_vnd.csv",
            contract_path=bi_demo_dir / "business_config.json",
            policy_path=bi_demo_dir / "data_policy.json",
        ),
        "receipt": runtime["receipt"].build_receipt_server(fixtures_dir=receipts_dir),
    }
    normalizers = {
        "bi": lambda tool, raw, _args, run_id: v1_bi.normalize_bi_result(tool, raw, run_id=run_id)
    }
    return runtime["mcp_pool"].MCPToolPool(
        config_path=config_path,
        servers=servers,
        normalizers=normalizers,
        replay_store=None,
        replay_only=False,
        record_replay=False,
    )


def _build_run_scoped_replay_store(
    replay_store_cls: type[Any],
    base_dir: Path | None,
    *,
    read_replay: bool,
) -> Any:
    class _RunScopedReplayStore(replay_store_cls):  # type: ignore[valid-type,misc]
        def __init__(self, store_dir: Path | None, *, allow_read: bool) -> None:
            super().__init__(base_dir=store_dir)
            self._allow_read = bool(allow_read)
            self._active_run_id: str | None = None
            self._seq: int = 0
            self._pending_key: str | None = None

        def set_active_run(self, active_run_id: str) -> None:
            self._active_run_id = active_run_id
            self._seq = 0
            self._pending_key = None

        def _scoped_key(self, key: str, seq: int) -> str:
            if not self._active_run_id:
                return key
            return hashlib.sha256(f"{self._active_run_id}\0{seq}\0{key}".encode()).hexdigest()

        def get_llm(self, key: str) -> dict[str, Any] | None:
            if not self._allow_read:
                return None
            self._seq += 1
            self._pending_key = key
            hit = super().get_llm(self._scoped_key(key, self._seq))
            if hit is not None:
                self._pending_key = None
            return hit

        def put_llm(self, key: str, payload: dict[str, Any]) -> Path:
            if self._pending_key != key:
                self._seq += 1
            self._pending_key = None
            return super().put_llm(self._scoped_key(key, self._seq), payload)

    return _RunScopedReplayStore(base_dir, allow_read=read_replay)


def _build_worker_engine(
    args: argparse.Namespace,
    v1_checkout_dir: Path,
    runtime: Mapping[str, Any],
    env: Mapping[str, str],
) -> tuple[Any, Any, _WorkerCountingLLMClient, Any]:
    v1_llm = runtime["llm"]
    effective_mode = str(args.mode).strip().lower()
    provider = v1_llm.resolve_llm_provider(args.model or env.get("LLM_MODEL"), env)
    resolved_api_key = v1_llm.resolve_llm_api_key(provider, env)
    if args.is_locked_test_run and effective_mode == "live" and not resolved_api_key:
        raise ValueError(
            "Locked live test runs require an API key (LLM_API_KEY or ANTHROPIC_API_KEY); "
            "silent offline fallback is disallowed."
        )

    locked_params: dict[str, Any] = {}
    if provider != "anthropic":
        locked_params["temperature"] = v1_llm.LOCKED_TEMPERATURE

    replay_store = _build_run_scoped_replay_store(
        runtime["replay"].ReplayStore,
        Path(args.replay_dir) if args.replay_dir else None,
        read_replay=(effective_mode != "live"),
    )
    base_llm_client = v1_llm.build_default_llm_client(
        mode=effective_mode,
        replay_store=replay_store,
        model=args.model,
        params=locked_params,
        prompt_version=args.prompt_version,
        data_version=args.data_version,
        replay_only=True if effective_mode == "offline" else None,
        record_replay=bool(args.record_replay),
        fallback_fn=None,
        pacer=v1_llm.TokenBucketPacer(),
        environ=env,
    )
    counting_client = _WorkerCountingLLMClient(base_llm_client)
    mcp_pool = _build_worker_mcp_pool(args, v1_checkout_dir, runtime)
    engine = runtime["engine"].OrchestratorEngine(
        mcp_pool=mcp_pool,
        variant="M",
        llm_client=counting_client,
    )
    return engine, base_llm_client, counting_client, replay_store


def _write_ndjson(proto_out: Any, obj: Mapping[str, Any]) -> None:
    line = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
    proto_out.write(line.encode("utf-8"))
    proto_out.flush()


async def _handle_worker_request(
    text_line: str,
    *,
    engine: Any,
    counting_client: _WorkerCountingLLMClient,
    replay_store: Any,
) -> dict[str, Any]:
    req = json.loads(text_line)
    if not isinstance(req, dict):
        raise ValueError("Worker request must be a JSON object.")
    query = str(req["query"])
    attached = tuple(req.get("attached_receipt_ids") or ())
    raw_run_id = req.get("run_id")
    effective_req_run_id = (
        str(raw_run_id).strip()
        if isinstance(raw_run_id, str) and raw_run_id.strip()
        else f"run_{uuid.uuid4().hex[:12]}"
    )
    trace_id = req.get("trace_id")
    replay_store.set_active_run(effective_req_run_id)

    with counting_client.capture() as telemetry:
        result = await engine.run(
            query,
            attached_receipt_ids=attached,
            run_id=effective_req_run_id,
            trace_id=trace_id,
        )

    return {
        "ok": True,
        "run_id": result.run_id,
        "trace_id": result.trace_id,
        "response": result.response.model_dump(mode="json"),
        "trace": [step.model_dump(mode="json") for step in result.trace],
        "evidence": [ev.model_dump(mode="json") for ev in result.evidence],
        "plan": result.plan.model_dump(mode="json") if result.plan is not None else None,
        "states_visited": list(result.states_visited),
        "cache_hits": telemetry.cache_hits,
        "cost_usd": telemetry.cost_usd,
    }


async def _worker_event_loop(args: argparse.Namespace) -> int:
    import anyio

    v1_checkout_dir = Path(args.v1_checkout_dir).resolve()
    _sanitize_worker_sys_path(v1_checkout_dir)

    # Keep raw FD-1 stdout strictly for NDJSON responses; redirect stray prints to stderr.
    proto_out = sys.stdout.buffer
    sys.stdout = sys.stderr

    runtime = _import_v1_runtime(v1_checkout_dir)
    env = dict(os.environ)
    secrets = _collect_worker_env_secrets(env)
    engine, base_llm_client, counting_client, replay_store = _build_worker_engine(
        args, v1_checkout_dir, runtime, env
    )
    v1_llm = runtime["llm"]

    async with AsyncExitStack() as stack:
        if isinstance(base_llm_client, v1_llm.OpenAICompatLLMClient):
            await stack.enter_async_context(base_llm_client)

        while True:
            raw_line = await anyio.to_thread.run_sync(sys.stdin.buffer.readline)
            if not raw_line:
                break
            text_line = raw_line.decode("utf-8").strip()
            if not text_line:
                continue
            try:
                response_obj = await _handle_worker_request(
                    text_line,
                    engine=engine,
                    counting_client=counting_client,
                    replay_store=replay_store,
                )
                _write_ndjson(proto_out, response_obj)
            except Exception as exc:
                safe_error = v1_llm.scrub_secrets(str(exc), secrets=secrets)
                _write_ndjson(
                    proto_out,
                    {"ok": False, "error_type": type(exc).__name__, "error": safe_error},
                )

    return 0


def _parse_worker_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent v1-freeze NDJSON worker subprocess.")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--v1-checkout-dir", required=True)
    parser.add_argument("--receipts-dir", required=True)
    parser.add_argument("--legal-chunks-path", required=True)
    parser.add_argument("--bi-demo-dir", required=True)
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--replay-dir", default=None)
    parser.add_argument("--record-replay", action="store_true")
    parser.add_argument("--is-locked-test-run", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--prompt-version", default="v1")
    parser.add_argument("--data-version", default="v1")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    import anyio

    args = _parse_worker_args(argv)
    return anyio.run(_worker_event_loop, args)


if __name__ == "__main__":
    raise SystemExit(main())
