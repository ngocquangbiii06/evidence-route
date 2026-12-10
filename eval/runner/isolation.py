"""Anti-leakage locks, replay-dir isolation, and shared pool/client builders."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

from eval.common.telemetry import CountingLLMClient
from eval.metrics import VariantName
from eval.runner.ablation_hooks import build_ablation_engine_kwargs
from eval.runner.config import (
    _LOCKED_TEST_FILENAMES,
    _REPO_ROOT,
    EvalMode,
    EvalRunnerConfig,
    VariantRunnerProtocol,
)
from evidence_route.contracts import FinalResponse, LLMClient, TraceStep
from evidence_route.llm import (
    DEFAULT_DATA_VERSION,
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    DEFAULT_PROMPT_VERSION,
    LOCKED_TEMPERATURE,
    FallbackFn,
    OpenAICompatLLMClient,
    ReplayLLMClient,
    TokenBucketPacer,
    build_default_llm_client,
    resolve_llm_api_key,
    resolve_llm_provider,
    scrub_secrets,
)
from evidence_route.llm.replay import ReplayStore
from evidence_route.mcp_servers.receipt import build_receipt_server
from evidence_route.orchestrator.engine import (
    EngineRunResult,
    OrchestratorEngine,
    build_default_mcp_pool,
)
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.single_agent import SingleAgentRunner


def is_locked_test_path(dataset_path: Path) -> bool:
    """Return True when dataset_path resides under private/ or targets test.jsonl/test_v2.jsonl."""
    for candidate in (dataset_path, Path(os.path.normpath(str(dataset_path)))):
        parts_lower = [part.lower() for part in candidate.parts]
        if "private" in parts_lower or candidate.name.lower() in _LOCKED_TEST_FILENAMES:
            return True
    return False


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _require_local_only_endpoint(provider: str, base_url: str | None) -> None:
    parsed = urlsplit((base_url or "").strip())
    on_loopback = parsed.scheme in {"http", "https"} and parsed.hostname in _LOOPBACK_HOSTS
    if provider != "openai" or not on_loopback:
        raise ValueError(
            "--local-only requires LLM_PROVIDER=openai and an http(s) loopback LLM_BASE_URL."
        )


def _validate_live_constraints(
    cfg: EvalRunnerConfig, *, llm_client: LLMClient | None,
    effective_model: str | None, environ: Mapping[str, str] | None,
) -> None:  # fmt: skip
    if cfg.mode != "live":
        return
    if llm_client is None:
        if cfg.local_only:
            env = environ if environ is not None else os.environ
            prov = resolve_llm_provider(effective_model or env.get("LLM_MODEL"), env)
            _require_local_only_endpoint(prov, env.get("LLM_BASE_URL"))
        return
    inner = _innermost_llm_client(llm_client)
    if cfg.local_only:
        if (
            not isinstance(inner, OpenAICompatLLMClient)
            or inner._trust_env
            or inner._external_http_client is not None
        ):
            raise ValueError(
                "--local-only live runs require OpenAICompatLLMClient with trust_env=False."
            )
        _require_local_only_endpoint("openai", inner.base_url)
    if cfg.llm_timeout_seconds is not None and (
        not isinstance(inner, OpenAICompatLLMClient)
        or inner.timeout_seconds != cfg.llm_timeout_seconds
        or inner._external_http_client is not None
    ):
        raise ValueError(
            "--llm-timeout-seconds in live runs requires an OpenAICompatLLMClient matching timeout."
        )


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
    timeout_seconds: float | None = None,
    local_only: bool = False,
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
    if local_only and effective_mode == "live":
        _require_local_only_endpoint(provider, base_url or env.get("LLM_BASE_URL"))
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
        mode=effective_mode, replay_store=resolved_store, model=model, base_url=base_url,
        api_key=api_key, params=locked_params, max_tokens=max_tokens,
        prompt_version=prompt_version, data_version=data_version,
        replay_only=(effective_fallback is None) if effective_mode == "offline" else None,
        read_replay=True if read_replay is None else bool(read_replay),
        record_replay=bool(record_replay), fallback_fn=effective_fallback, pacer=resolved_pacer,
        environ=env, timeout_seconds=timeout_seconds or DEFAULT_HTTP_TIMEOUT_SECONDS,
        trust_env=not local_only,
    )  # fmt: skip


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
    variant: VariantName, mcp_pool: MCPToolPool, llm_client: LLMClient,
    ablation: Any = None,
) -> VariantRunnerProtocol:  # fmt: skip
    if variant in ("M", "M_v2", "M_v3"):
        kw = build_ablation_engine_kwargs(variant, llm_client, ablation)
        return OrchestratorEngine(mcp_pool=mcp_pool, variant="M", llm_client=llm_client, **kw)
    if variant in ("K", "K_v2", "K_v3"):
        return OrchestratorEngine(mcp_pool=mcp_pool, variant="K", llm_client=llm_client)
    if variant in ("S", "S_v2", "S_v3"):
        return SingleAgentRunner(mcp_pool=mcp_pool, llm_client=llm_client)
    raise ValueError(f"Unsupported in-process variant {variant!r}.")


def _build_error_run_result(
    *, run_id: str, trace_id: str, exc: BaseException, secrets: Sequence[str] = ()
) -> EngineRunResult:
    """Synthesize a contract-valid error EngineRunResult so one failure cannot abort a run."""
    scrubbed_msg = scrub_secrets(str(exc), secrets=secrets).strip()
    is_timeout = isinstance(exc, TimeoutError) or "timed out" in scrubbed_msg.lower()
    trace_status = "timeout:worker" if is_timeout else "error:runner_execution_error"
    response = FinalResponse(
        status="abstained", reason_code="runner_execution_error", claims=[],
        clarification_question=None, trace_id=trace_id,
    )  # fmt: skip
    step = TraceStep(
        trace_id=trace_id, step=1, agent=None, tool=None, started_ms=0, latency_ms=0,
        tokens_in=0, tokens_out=0, status=trace_status, evidence_ids=[],
    )  # fmt: skip
    return EngineRunResult(
        run_id=run_id, trace_id=trace_id, response=response, trace=[step],
        evidence=[], plan=None, states_visited=["respond"],
    )  # fmt: skip


def _rebind_wrapper_inner(cloned_wrapper: Any, inner_client: Any, cloned_inner: LLMClient) -> bool:
    rebound = False
    if hasattr(cloned_wrapper, "__dict__"):
        for attr_k, attr_v in list(vars(cloned_wrapper).items()):
            if attr_v is inner_client:
                object.__setattr__(cloned_wrapper, attr_k, cloned_inner)
                rebound = True
    for cls in type(cloned_wrapper).__mro__:
        slots = getattr(cls, "__slots__", ())
        for slot_name in (slots,) if isinstance(slots, str) else slots:
            if (
                slot_name not in ("__dict__", "__weakref__")
                and getattr(cloned_wrapper, slot_name, None) is inner_client
            ):
                object.__setattr__(cloned_wrapper, slot_name, cloned_inner)
                rebound = True
    return rebound


def _wrap_cloned_inner(
    llm_client: LLMClient, inner_client: Any, cloned_inner: LLMClient
) -> LLMClient:
    if isinstance(llm_client, CountingLLMClient):
        return CountingLLMClient(cloned_inner)
    cloned_wrapper: Any = copy.copy(llm_client)
    try:
        cloned_wrapper.inner = cloned_inner
    except (AttributeError, TypeError):
        if not _rebind_wrapper_inner(cloned_wrapper, inner_client, cloned_inner):
            return cloned_inner
    for reset_attr in ("_active", "_active_run"):
        if hasattr(cloned_wrapper, reset_attr):
            try:
                setattr(cloned_wrapper, reset_attr, None)
            except (AttributeError, TypeError):
                pass
    return cast(LLMClient, cloned_wrapper)


async def _clone_known_leaf_client(
    llm_client: LLMClient, *, variant_store: ReplayStore, mode: str,
    record_replay: bool, shared_pacer: TokenBucketPacer, rep_stack: AsyncExitStack,
) -> tuple[LLMClient, bool]:  # fmt: skip
    from evidence_route.llm.anthropic import AnthropicLLMClient

    if isinstance(llm_client, ReplayLLMClient):
        return (
            ReplayLLMClient(
                replay_store=variant_store,
                model=llm_client.model,
                cache_params=dict(llm_client.params),
                prompt_version=llm_client.prompt_version,
                data_version=llm_client.data_version,
                replay_only=llm_client.replay_only,
                record_replay=bool(llm_client.record_replay or record_replay),
                fallback_fn=llm_client.fallback_fn,
                clock=llm_client._clock,
            ),  # fmt: skip
            True,
        )
    if isinstance(llm_client, OpenAICompatLLMClient):
        cloned_oa = OpenAICompatLLMClient(
            api_key=llm_client._api_key, model=llm_client.model, base_url=llm_client.base_url,
            params=dict(llm_client.params), prompt_version=llm_client.prompt_version,
            data_version=llm_client.data_version, replay_store=variant_store,
            read_replay=(mode != "live") and bool(llm_client.read_replay),
            record_replay=bool(llm_client.record_replay or record_replay),
            pacer=llm_client.pacer if llm_client.pacer is not None else shared_pacer,
            max_retries=llm_client.max_retries,
            retry_backoff_base_seconds=llm_client.retry_backoff_base_seconds,
            max_retry_delay_seconds=llm_client.max_retry_delay_seconds,
            timeout_seconds=llm_client.timeout_seconds, trust_env=llm_client._trust_env,
            transport=llm_client._transport, http_client=llm_client._external_http_client,
            clock=llm_client._clock, sleep=llm_client._sleep,
        )  # fmt: skip
        await rep_stack.enter_async_context(cloned_oa)
        return cloned_oa, True
    if isinstance(llm_client, AnthropicLLMClient):
        return (
            AnthropicLLMClient(
                api_key=llm_client._api_key,
                model=llm_client.model,
                effort=llm_client.effort,
                max_tokens=llm_client.max_tokens,
                prompt_version=llm_client.prompt_version,
                data_version=llm_client.data_version,
                replay_store=variant_store,
                read_replay=(mode != "live") and bool(llm_client.read_replay),
                record_replay=bool(llm_client.record_replay or record_replay),
                pacer=llm_client.pacer if llm_client.pacer is not None else shared_pacer,
                max_retries=llm_client.max_retries,
                timeout_seconds=llm_client.timeout_seconds,
                client=llm_client._client,
                clock=llm_client._clock,
            ),  # fmt: skip
            True,
        )
    if hasattr(llm_client, "replay_store"):
        cloned_custom: Any = copy.copy(llm_client)
        cloned_custom.replay_store = variant_store
        if hasattr(cloned_custom, "read_replay") and mode == "live":
            cloned_custom.read_replay = False
        if hasattr(cloned_custom, "record_replay") and record_replay:
            cloned_custom.record_replay = True
        return cast(LLMClient, cloned_custom), True
    return llm_client, False


async def _clone_isolated_injected_client(
    llm_client: LLMClient,
    *,
    variant_store: ReplayStore,
    mode: str,
    record_replay: bool,
    shared_pacer: TokenBucketPacer,
    rep_stack: AsyncExitStack,
) -> tuple[LLMClient, bool]:
    """Clone an injected LLM client onto a per-(rep, variant, case) isolated replay store."""
    inner_client = getattr(llm_client, "inner", None)
    if inner_client is not None and inner_client is not llm_client:
        cloned_inner, uses_store = await _clone_isolated_injected_client(
            cast(LLMClient, inner_client),
            variant_store=variant_store,
            mode=mode,
            record_replay=record_replay,
            shared_pacer=shared_pacer,
            rep_stack=rep_stack,
        )
        if not uses_store:
            return llm_client, False
        return _wrap_cloned_inner(llm_client, inner_client, cloned_inner), True
    return await _clone_known_leaf_client(
        llm_client,
        variant_store=variant_store,
        mode=mode,
        record_replay=record_replay,
        shared_pacer=shared_pacer,
        rep_stack=rep_stack,
    )
