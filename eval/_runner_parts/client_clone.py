"""Isolated LLM client cloning and synthetic error result builders."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from contextlib import AsyncExitStack
from typing import Any, cast

from eval.common.telemetry import (
    CaseIsolatedReplayStore as _CaseIsolatedReplayStore,
)
from eval.common.telemetry import (
    CountingLLMClient as _CountingLLMClient,
)
from evidence_route.contracts import FinalResponse, LLMClient, TraceStep
from evidence_route.llm import (
    OpenAICompatLLMClient,
    ReplayLLMClient,
    TokenBucketPacer,
    scrub_secrets,
)
from evidence_route.orchestrator.engine import EngineRunResult


def _build_error_run_result(
    *,
    run_id: str,
    trace_id: str,
    exc: BaseException,
    secrets: Sequence[str] = (),
) -> EngineRunResult:
    """Synthesize a contract-valid error EngineRunResult so one failure cannot abort a run."""
    scrubbed_msg = scrub_secrets(str(exc), secrets=secrets).strip()
    is_timeout = isinstance(exc, TimeoutError) or "timed out" in scrubbed_msg.lower()
    trace_status = "timeout:worker" if is_timeout else "error:runner_execution_error"
    response = FinalResponse(
        status="abstained",
        reason_code="runner_execution_error",
        claims=[],
        clarification_question=None,
        trace_id=trace_id,
    )
    trace = [
        TraceStep(
            trace_id=trace_id,
            step=1,
            agent=None,
            tool=None,
            started_ms=0,
            latency_ms=0,
            tokens_in=0,
            tokens_out=0,
            status=trace_status,
            evidence_ids=[],
        )
    ]
    return EngineRunResult(
        run_id=run_id,
        trace_id=trace_id,
        response=response,
        trace=trace,
        evidence=[],
        plan=None,
        states_visited=["respond"],
    )


def _rebind_wrapper_inner(cloned_wrapper: Any, inner_client: Any, cloned_inner: LLMClient) -> bool:
    rebound = False
    if hasattr(cloned_wrapper, "__dict__"):
        for attr_k, attr_v in list(vars(cloned_wrapper).items()):
            if attr_v is inner_client:
                object.__setattr__(cloned_wrapper, attr_k, cloned_inner)
                rebound = True
    for cls in type(cloned_wrapper).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot_name in slots:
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
    if isinstance(llm_client, _CountingLLMClient):
        return _CountingLLMClient(cloned_inner)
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


async def _clone_openai_client(
    llm_client: OpenAICompatLLMClient,
    *,
    variant_store: _CaseIsolatedReplayStore,
    mode: str,
    record_replay: bool,
    shared_pacer: TokenBucketPacer,
    rep_stack: AsyncExitStack,
) -> OpenAICompatLLMClient:
    cloned = OpenAICompatLLMClient(
        api_key=llm_client._api_key,
        model=llm_client.model,
        base_url=llm_client.base_url,
        params=dict(llm_client.params),
        prompt_version=llm_client.prompt_version,
        data_version=llm_client.data_version,
        replay_store=variant_store,
        read_replay=(mode != "live") and bool(llm_client.read_replay),
        record_replay=bool(llm_client.record_replay or record_replay),
        pacer=llm_client.pacer if llm_client.pacer is not None else shared_pacer,
        max_retries=llm_client.max_retries,
        retry_backoff_base_seconds=llm_client.retry_backoff_base_seconds,
        max_retry_delay_seconds=llm_client.max_retry_delay_seconds,
        timeout_seconds=llm_client.timeout_seconds,
        transport=llm_client._transport,
        http_client=llm_client._external_http_client,
        clock=llm_client._clock,
        sleep=llm_client._sleep,
    )
    await rep_stack.enter_async_context(cloned)
    return cloned


async def _clone_known_leaf_client(
    llm_client: LLMClient,
    *,
    variant_store: _CaseIsolatedReplayStore,
    mode: str,
    record_replay: bool,
    shared_pacer: TokenBucketPacer,
    rep_stack: AsyncExitStack,
) -> tuple[LLMClient, bool]:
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
            ),
            True,
        )

    if isinstance(llm_client, OpenAICompatLLMClient):
        return (
            await _clone_openai_client(
                llm_client,
                variant_store=variant_store,
                mode=mode,
                record_replay=record_replay,
                shared_pacer=shared_pacer,
                rep_stack=rep_stack,
            ),
            True,
        )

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
            ),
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
    variant_store: _CaseIsolatedReplayStore,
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
