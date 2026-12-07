"""Isolated NDJSON worker subprocess for pinned M_v2@v2.1.0 (stdlib top-level)."""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
import uuid
from collections.abc import Mapping
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

_HOST_ROOT = Path(__file__).resolve().parents[1]
_SITE_DIRS = frozenset({"site-packages", "dist-packages"})
BRIDGE_CONFIG_ENV = "EVIDENCE_ROUTE_VERSION_BRIDGE_CONFIG"


def _is_foreign_editable_finder(finder: Any, target: Path) -> bool:
    mod = (getattr(finder, "__module__", "") or "").lower()
    name = (getattr(finder, "__name__", None) or type(finder).__name__).lower()
    if "editable" not in mod and "editable" not in name and "redirectingfinder" not in name:
        return False
    paths: list[str] = []
    for attr in ("MAPPING", "_mapping", "mapping", "_redirections", "path", "_path"):
        val = getattr(finder, attr, None)
        if isinstance(val, Mapping):
            paths.extend(str(v) for v in val.values() if isinstance(v, (str, Path)))
        elif isinstance(val, (str, Path)):
            paths.append(str(val))
    if not paths:
        return True
    try:
        return any(not Path(p).resolve().is_relative_to(target) for p in paths)
    except OSError:
        return True


def isolate_worker_sys_path(checkout_dir: Path, *, host_root: Path | None = None) -> list[str]:
    """Pin ``checkout_dir/src`` first and strip foreign editable/host paths and meta finders."""
    target, h_root = Path(checkout_dir).resolve(), (host_root or _HOST_ROOT).resolve()
    t_src, host_dirs = (target / "src").resolve(), {h_root, (h_root / "src").resolve()}
    pinned, seen = [str(t_src), str(target)], {t_src, target}
    for entry in sys.path:
        if not entry:
            continue
        try:
            res = Path(entry).resolve()
        except OSError:
            pinned.append(entry)
            continue
        has_pkg = (res / "evidence_route/__init__.py").is_file() or (
            res / "src/evidence_route/__init__.py"
        ).is_file()
        foreign = not res.is_relative_to(target) and (
            (target != h_root and res in host_dirs)
            or (res.name.lower() not in _SITE_DIRS and has_pkg)
        )
        if res not in seen and not foreign:
            seen.add(res)
            pinned.append(entry)
    sys.path[:] = pinned
    sys.meta_path[:] = [f for f in sys.meta_path if not _is_foreign_editable_finder(f, target)]
    for k in list(sys.modules):
        if k in {"evidence_route", "eval"} or k.startswith(("evidence_route.", "eval.")):
            del sys.modules[k]
    return list(sys.path)


def _assert_modules_within_checkout(checkout: Path) -> None:
    t_src = (checkout / "src").resolve()
    for name, mod in list(sys.modules.items()):
        if name != "evidence_route" and not name.startswith("evidence_route."):
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file and not Path(mod_file).resolve().is_relative_to(t_src):
            raise RuntimeError(f"Module {name!r} loaded outside {t_src}: {mod_file}")


def _init_runtime(cfg: Mapping[str, Any], checkout: Path) -> tuple[Any, ...]:
    pkg = importlib.import_module("evidence_route")
    eng = importlib.import_module("evidence_route.orchestrator.engine")
    p_file = Path(getattr(pkg, "__file__", "") or "").resolve()
    e_file = Path(getattr(eng, "__file__", "") or "").resolve()
    if not p_file.is_relative_to(checkout) or not e_file.is_relative_to(checkout):
        raise RuntimeError(f"evidence_route loaded outside {checkout}: {p_file}, {e_file}")
    llm = importlib.import_module("evidence_route.llm")
    tel = importlib.import_module("eval.common.telemetry")
    env, mode = dict(os.environ), str(cfg.get("mode", "offline")).strip().lower()
    prov = llm.resolve_llm_provider(cfg.get("model") or env.get("LLM_MODEL"), env)
    if cfg.get("is_locked_test_run") and mode == "live" and not llm.resolve_llm_api_key(prov, env):
        raise ValueError("Locked live v2.1 bridge run requires LLM_API_KEY or ANTHROPIC_API_KEY.")
    rdir = Path(cfg["replay_dir"]) if cfg.get("replay_dir") else None
    store = tel.CaseIsolatedReplayStore(base_dir=rdir)
    base = llm.build_default_llm_client(
        mode=mode,
        replay_store=store,
        model=cfg.get("model"),
        params={} if prov == "anthropic" else {"temperature": llm.LOCKED_TEMPERATURE},
        prompt_version=str(cfg.get("prompt_version") or "v2"),
        data_version=str(cfg.get("data_version") or "v2"),
        replay_only=True if mode == "offline" else None,
        read_replay=mode != "live",
        record_replay=bool(cfg.get("record_replay", False)),
        pacer=llm.TokenBucketPacer(),
        environ=env,
    )
    cnt = tel.CountingLLMClient(base)
    pool = eng.build_default_mcp_pool(
        repo_root=checkout, mode="offline", record_replay=False, use_local_legal_corpus=True
    )
    rcpt = importlib.import_module("evidence_route.mcp_servers.receipt")
    pool.servers["receipt"] = rcpt.build_receipt_server(fixtures_dir=Path(cfg["receipts_dir"]))
    chunks = Path(cfg["legal_chunks_path"]).resolve()
    if chunks != (checkout / "data/replay/legal_chunks.json").resolve():
        leg = importlib.import_module("evidence_route.mcp_servers.legal")
        pool.servers["legal"] = leg.build_legal_server(
            leg.InMemoryLegalBackend.from_json_file(chunks)
        )
    engine = eng.OrchestratorEngine(mcp_pool=pool, variant="M", llm_client=cnt)
    _assert_modules_within_checkout(checkout)
    secrets = tel.collect_env_secrets(env)
    return engine, base, cnt, store, llm.scrub_secrets, secrets, str(p_file), str(e_file)


async def _serve(cfg: Mapping[str, Any]) -> int:
    import anyio

    out, sys.stdout = sys.stdout.buffer, sys.stderr
    eng, base, cnt, store, scrub, secrets, p_file, e_file = _init_runtime(
        cfg, Path(cfg["checkout_dir"]).resolve()
    )

    def _emit(obj: Mapping[str, Any]) -> None:
        out.write((json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        out.flush()

    async with AsyncExitStack() as stack:
        if hasattr(base, "__aenter__"):
            await stack.enter_async_context(base)
        while raw := await anyio.to_thread.run_sync(sys.stdin.buffer.readline):
            if not (line := raw.decode("utf-8").strip()):
                continue
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError("Worker request must be a JSON object.")
                if req.get("op") == "ping":
                    meta = {"ok": True, "pid": os.getpid(), "evidence_route_file": p_file}
                    _emit({**meta, "engine_file": e_file, "sys_path": list(sys.path)})
                    continue
                rid = str(req.get("run_id") or "").strip() or f"run_{uuid.uuid4().hex[:12]}"
                store.set_active_case(rid)
                t0 = time.perf_counter()
                with cnt.capture() as st:
                    res = await eng.run(
                        str(req["query"]),
                        attached_receipt_ids=tuple(req.get("attached_receipt_ids") or ()),
                        run_id=rid,
                        trace_id=req.get("trace_id"),
                    )
                _emit(
                    {
                        "ok": True,
                        "result": res.model_dump(mode="json"),
                        "cache_hits": st.cache_hits,
                        "cost_usd": st.cost_usd,
                        "tokens_in": sum(s.tokens_in for s in res.trace),
                        "tokens_out": sum(s.tokens_out for s in res.trace),
                        "latency_ms": (time.perf_counter() - t0) * 1000.0,
                        "evidence_route_file": p_file,
                    }
                )
            except Exception as exc:
                err = scrub(str(exc), secrets=secrets)
                _emit({"ok": False, "error_type": type(exc).__name__, "error": err})
    return 0


def main() -> int:
    if not (raw := os.environ.get(BRIDGE_CONFIG_ENV, "").strip()):
        raise RuntimeError(f"Missing {BRIDGE_CONFIG_ENV} environment variable.")
    cfg = json.loads(raw)
    isolate_worker_sys_path(Path(cfg["checkout_dir"]).resolve())
    import anyio

    return anyio.run(_serve, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
