"""Anti-leakage locks, replay-dir isolation, and shared pool/client builders."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from eval._runner_parts.config import (
    _LOCKED_TEST_FILENAMES,
    _REPO_ROOT,
    EvalMode,
    EvalRunnerConfig,
    VariantRunnerProtocol,
)
from eval.metrics import VariantName
from evidence_route.contracts import LLMClient
from evidence_route.llm import (
    DEFAULT_DATA_VERSION,
    DEFAULT_PROMPT_VERSION,
    LOCKED_TEMPERATURE,
    FallbackFn,
    ReplayLLMClient,
    TokenBucketPacer,
    build_default_llm_client,
    resolve_llm_api_key,
    resolve_llm_provider,
)
from evidence_route.llm.replay import ReplayStore
from evidence_route.mcp_servers.receipt import build_receipt_server
from evidence_route.orchestrator.engine import OrchestratorEngine, build_default_mcp_pool
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.single_agent import SingleAgentRunner


def is_locked_test_path(dataset_path: Path) -> bool:
    """Return True when dataset_path resides under private/ or targets test.jsonl/test_v2.jsonl."""
    for candidate in (dataset_path, Path(os.path.normpath(str(dataset_path)))):
        parts_lower = [part.lower() for part in candidate.parts]
        if "private" in parts_lower or candidate.name.lower() in _LOCKED_TEST_FILENAMES:
            return True
    return False


def build_locked_llm_client(
    *,
    mode: EvalMode = "offline",
    is_locked_test_run: bool = False,
    replay_store: ReplayStore | None = None,
    pacer: TokenBucketPacer | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    params: Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    data_version: str = DEFAULT_DATA_VERSION,
    read_replay: bool | None = None,
    record_replay: bool = False,
    fallback_fn: FallbackFn | None = None,
    environ: Mapping[str, str] | None = None,
) -> LLMClient:
    """Build one shared LLM client with pinned sampling settings and single-provider guarantees."""
    effective_mode = mode.strip().lower()
    if effective_mode not in {"offline", "live"}:
        raise ValueError(f"Unsupported evaluation mode {mode!r}; expected 'offline' or 'live'.")

    if is_locked_test_run and fallback_fn is not None:
        raise ValueError(
            "fallback_fn is forbidden on locked test runs (single-provider lock per plan §5)."
        )

    env = environ if environ is not None else os.environ
    provider = resolve_llm_provider(model or env.get("LLM_MODEL"), env)
    resolved_api_key = (
        api_key if api_key is not None else resolve_llm_api_key(provider, env)
    ).strip()
    if is_locked_test_run and effective_mode == "live" and not resolved_api_key:
        raise ValueError(
            "Locked live test runs require an API key (LLM_API_KEY or ANTHROPIC_API_KEY); "
            "silent offline fallback is disallowed."
        )

    locked_params: dict[str, Any] = dict(params) if params is not None else {}
    if provider != "anthropic":
        locked_params["temperature"] = LOCKED_TEMPERATURE

    resolved_store = replay_store if replay_store is not None else ReplayStore()
    resolved_pacer = pacer if pacer is not None else TokenBucketPacer()
    effective_fallback = None if is_locked_test_run else fallback_fn

    return build_default_llm_client(
        mode=effective_mode,
        replay_store=resolved_store,
        model=model,
        base_url=base_url,
        api_key=api_key,
        params=locked_params,
        max_tokens=max_tokens,
        prompt_version=prompt_version,
        data_version=data_version,
        replay_only=(effective_fallback is None) if effective_mode == "offline" else None,
        read_replay=True if read_replay is None else bool(read_replay),
        record_replay=bool(record_replay),
        fallback_fn=effective_fallback,
        pacer=resolved_pacer,
        environ=env,
    )


def _require_isolated_replay_dir(replay_dir: Path | None) -> None:
    """Locked live runs record into their own empty replay dir so no earlier reply is reused."""
    if replay_dir is None:
        raise ValueError(
            "Locked live test runs need --replay-dir pointing at a new, empty directory."
        )
    base = Path(replay_dir)
    if base.is_symlink():
        raise ValueError(
            f"Locked live test runs need an ordinary empty replay dir; symlink rejected at {base}."
        )
    if not base.exists():
        return
    if not base.is_dir():
        raise ValueError(
            f"Locked live test runs need --replay-dir to be a directory, got file {base}."
        )
    stack: list[Path] = [base]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                items = list(entries)
        except OSError as exc:
            raise ValueError(
                f"Locked live test runs need an empty readable replay dir; "
                f"{current} is unreadable ({exc})."
            ) from exc
        for entry in items:
            try:
                if entry.is_symlink():
                    raise ValueError(
                        f"Locked live test runs need an empty replay dir without symlinks; "
                        f"found symlink {entry.path}."
                    )
                is_subdir = entry.is_dir(follow_symlinks=False)
            except OSError as exc:
                raise ValueError(
                    f"Locked live test runs need an empty readable replay dir; "
                    f"failed inspecting {entry.path} ({exc})."
                ) from exc
            if is_subdir:
                stack.append(Path(entry.path))
            else:
                raise ValueError(
                    f"Locked live test runs need an empty replay dir; "
                    f"{entry.path} already exists under {base}."
                )


def _require_locked_live_replay_policy(*, record_replay: bool, replay_dir: Path | None) -> None:
    """Identical M/K requests must share one recorded reply, so recording is mandatory."""
    if not record_replay:
        raise ValueError(
            "Locked live test runs need --record-replay so identical requests share one reply."
        )
    _require_isolated_replay_dir(replay_dir)


def _innermost_llm_client(llm_client: LLMClient) -> LLMClient:
    seen: set[int] = set()
    client: Any = llm_client
    while id(client) not in seen and getattr(client, "inner", None) is not None:
        seen.add(id(client))
        client = client.inner
    return client


def _validate_injected_llm_client_for_locked_test(
    llm_client: LLMClient, *, mode: str = "offline"
) -> None:
    inner = _innermost_llm_client(llm_client)
    if mode == "live":
        if isinstance(inner, ReplayLLMClient):
            raise ValueError(
                "Locked live test runs cannot use an injected replay-only client; "
                "it would label replayed answers as live."
            )
        if getattr(inner, "replay_store", None) is not None:
            raise ValueError(
                "Locked live test runs cannot use an injected client with replay_store "
                "configured; it could reuse cached replies across cases."
            )
    if getattr(llm_client, "fallback_fn", None) is not None:
        raise ValueError(
            "Injected llm_client must have fallback_fn=None on locked test runs "
            "(single-provider lock per plan §5)."
        )
    params = getattr(llm_client, "params", None)
    if isinstance(params, Mapping) and "temperature" in params:
        temp = params["temperature"]
        if isinstance(temp, bool) or not isinstance(temp, (int, float)):
            raise ValueError(f"Locked test run requires temperature=0.0, got {temp!r}.")
        if float(temp) != LOCKED_TEMPERATURE:
            raise ValueError(f"Locked test run requires temperature=0.0, got {temp!r}.")


def _build_shared_mcp_pool(config: EvalRunnerConfig) -> MCPToolPool:
    pool = build_default_mcp_pool(mode="offline", record_replay=False)
    resolved_receipts = config.receipts_dir.resolve()
    default_receipts = (_REPO_ROOT / "data" / "receipts").resolve()
    if resolved_receipts != default_receipts:
        pool.servers["receipt"] = build_receipt_server(fixtures_dir=resolved_receipts)
    return pool


def _build_in_process_variant_runner(
    variant: VariantName,
    mcp_pool: MCPToolPool,
    llm_client: LLMClient,
) -> VariantRunnerProtocol:
    if variant in ("M", "M_v2"):
        return OrchestratorEngine(mcp_pool=mcp_pool, variant="M", llm_client=llm_client)
    if variant in ("K", "K_v2"):
        return OrchestratorEngine(mcp_pool=mcp_pool, variant="K", llm_client=llm_client)
    if variant in ("S", "S_v2"):
        return SingleAgentRunner(mcp_pool=mcp_pool, llm_client=llm_client)
    raise ValueError(f"Unsupported in-process variant {variant!r}.")
