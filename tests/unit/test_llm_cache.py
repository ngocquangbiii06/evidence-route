"""Unit tests for LLM cache keys, TokenBucketPacer, scrubbing, replay, and OpenAI-compat clients."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from pydantic import BaseModel

from evidence_route.contracts import (
    LLMClient,
    LLMMessage,
    LLMResponse,
    LLMUsage,
)
from evidence_route.orchestrator.llm import (
    DEFAULT_DATA_VERSION,
    DEFAULT_PROMPT_VERSION,
    LLMClientError,
    LLMRateLimitError,
    OpenAICompatLLMClient,
    ReplayCacheMissError,
    ReplayLLMClient,
    TokenBucketPacer,
    build_default_llm_client,
    compute_llm_cache_key,
    parse_retry_after,
    scrub_replay_payload,
    scrub_secrets,
)
from evidence_route.orchestrator.mcp_pool import DEFAULT_REPLAY_VERSION, MCPToolPool
from evidence_route.orchestrator.replay import ReplayStore, compute_replay_key


class RouteDecision(BaseModel):
    agents: list[str]
    intent: str


class AlternateDecision(BaseModel):
    agents: list[str]
    intent: str
    rule_id: str | None = None


class TraceIdStrSchema(BaseModel):
    trace_id: str


class TraceIdIntSchema(BaseModel):
    trace_id: int


def _sample_messages() -> list[LLMMessage]:
    return [
        LLMMessage(role="system", content="You are a strict router."),
        LLMMessage(role="user", content="Kiem tra han muc hoa don r0001."),
    ]


def _sample_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "legal_lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                    "required": ["query"],
                },
            },
        }
    ]


def _make_fake_timer() -> tuple[list[float], list[float], Any, Any]:
    now = [0.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    return now, sleeps, fake_clock, fake_sleep


def _openai_chat_payload(
    *,
    content: str | None = '{"agents": ["legal", "receipt"], "intent": "receipt_legal"}',
    model: str = "gpt-4o-mini",
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    payload: dict[str, Any] = {
        "id": "chatcmpl-test-001",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    if extra_fields:
        payload.update(extra_fields)
    return payload


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_clients_implement_llm_client_protocol(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")
    replay_client = ReplayLLMClient(replay_store=store)
    live_client = OpenAICompatLLMClient(
        api_key="sk-test-protocol-0001",
        replay_store=store,
    )
    default_offline = build_default_llm_client(replay_store=store, environ={})
    default_live = build_default_llm_client(
        replay_store=store,
        environ={"EVIDENCE_ROUTE_MODE": "live", "LLM_API_KEY": "sk-test-protocol-0002"},
    )

    assert isinstance(replay_client, LLMClient)
    assert isinstance(live_client, LLMClient)
    assert isinstance(default_offline, LLMClient)
    assert isinstance(default_live, LLMClient)


# ---------------------------------------------------------------------------
# Cache key determinism & sensitivity
# ---------------------------------------------------------------------------


def test_cache_key_deterministic_and_sensitive_to_every_component() -> None:
    base_kwargs: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "params": {"temperature": 0.0, "max_tokens": 1000, "top_p": 1.0},
        "prompt_version": "router-v1",
        "tools": _sample_tools(),
        "schema": RouteDecision,
        "messages": _sample_messages(),
        "data_version": "data-v1",
    }

    key_base = compute_llm_cache_key(**base_kwargs)
    assert len(key_base) == 64
    assert key_base == compute_llm_cache_key(**base_kwargs)

    # Reordered dict keys in params & tools and equivalent JSON schema dict produce identical key.
    reordered_key = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"top_p": 1.0, "max_tokens": 1000, "temperature": 0.0},
        prompt_version="router-v1",
        tools=[
            {
                "function": {
                    "parameters": {
                        "required": ["query"],
                        "properties": {"top_k": {"type": "integer"}, "query": {"type": "string"}},
                        "type": "object",
                    },
                    "name": "legal_lookup",
                },
                "type": "function",
            }
        ],
        schema=RouteDecision.model_json_schema(),
        messages=_sample_messages(),
        data_version="data-v1",
    )
    assert reordered_key == key_base

    # Sensitive keys inside params do not alter cache key.
    with_secret_param = compute_llm_cache_key(
        **{
            **base_kwargs,
            "params": {
                **base_kwargs["params"],
                "api_key": "sk-should-not-hash",
                "headers": {"Authorization": "Bearer secret"},
                "ocr_text": "raw ocr text",
            },
        }
    )
    assert with_secret_param == key_base

    # Changing any single input dimension produces a distinct key.
    mutations: dict[str, dict[str, Any]] = {
        "model": {"model": "gpt-4.1-mini"},
        "params": {"params": {"temperature": 0.0, "max_tokens": 2000, "top_p": 1.0}},
        "prompt_version": {"prompt_version": "router-v2"},
        "tools_none": {"tools": None},
        "tools_different": {
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "receipt_get", "parameters": {"type": "object"}},
                }
            ]
        },
        "schema_none": {"schema": None},
        "schema_different_model": {"schema": AlternateDecision},
        "schema_different_dict": {
            "schema": {"type": "object", "properties": {"intent": {"type": "string"}}}
        },
        "messages_content": {
            "messages": [
                LLMMessage(role="system", content="You are a strict router."),
                LLMMessage(role="user", content="Kiem tra han muc hoa don r0002."),
            ]
        },
        "messages_role": {
            "messages": [
                LLMMessage(role="user", content="You are a strict router."),
                LLMMessage(role="user", content="Kiem tra han muc hoa don r0001."),
            ]
        },
        "messages_name": {
            "messages": [
                LLMMessage(role="system", content="You are a strict router.", name="sys"),
                LLMMessage(role="user", content="Kiem tra han muc hoa don r0001."),
            ]
        },
        "data_version": {"data_version": "data-v2"},
    }

    seen_keys = {key_base}
    for label, override in mutations.items():
        mutated = compute_llm_cache_key(**{**base_kwargs, **override})
        assert mutated != key_base, f"Cache key did not change for mutation {label!r}"
        assert mutated not in seen_keys, f"Cache key collided for mutation {label!r}"
        seen_keys.add(mutated)


def test_cache_key_distinguishes_schemas_even_with_volatile_field_names() -> None:
    key_str = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"temperature": 0.0},
        prompt_version="v1",
        tools=None,
        schema=TraceIdStrSchema,
        messages=_sample_messages(),
    )
    key_int = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"temperature": 0.0},
        prompt_version="v1",
        tools=None,
        schema=TraceIdIntSchema,
        messages=_sample_messages(),
    )
    assert key_str != key_int


def test_cache_key_validation_errors() -> None:
    with pytest.raises(ValueError, match="model"):
        compute_llm_cache_key(
            model="   ",
            params={},
            prompt_version="v1",
            tools=None,
            schema=None,
            messages=_sample_messages(),
        )
    with pytest.raises(ValueError, match="prompt_version"):
        compute_llm_cache_key(
            model="gpt-4o-mini",
            params={},
            prompt_version="",
            tools=None,
            schema=None,
            messages=_sample_messages(),
        )
    with pytest.raises(ValueError, match="data_version"):
        compute_llm_cache_key(
            model="gpt-4o-mini",
            params={},
            prompt_version="v1",
            tools=None,
            schema=None,
            messages=_sample_messages(),
            data_version=" ",
        )
    with pytest.raises(ValueError, match="messages"):
        compute_llm_cache_key(
            model="gpt-4o-mini",
            params={},
            prompt_version="v1",
            tools=None,
            schema=None,
            messages=[],
        )


# ---------------------------------------------------------------------------
# TokenBucketPacer & Retry-After parsing
# ---------------------------------------------------------------------------


def test_token_bucket_pacer_burst_refill_and_cap() -> None:
    now, sleeps, fake_clock, fake_sleep = _make_fake_timer()
    pacer = TokenBucketPacer(
        requests_per_second=2.0,
        capacity=2.0,
        clock=fake_clock,
        sleep=fake_sleep,
    )

    async def _run() -> list[float]:
        waits: list[float] = []
        # Two immediate burst calls consume full capacity.
        waits.append(await pacer.acquire())
        waits.append(await pacer.acquire())
        # Third call must wait 1 / 2.0 = 0.5s.
        waits.append(await pacer.acquire())
        # Advance clock by 0.25s -> refills 0.5 tokens -> wait another 0.25s.
        now[0] += 0.25
        waits.append(await pacer.acquire())
        # Long idle period refills up to capacity=2.0 (capped, not unbounded).
        now[0] += 100.0
        waits.append(await pacer.acquire())
        waits.append(await pacer.acquire())
        waits.append(await pacer.acquire())
        return waits

    waits = asyncio.run(_run())
    assert waits == [0.0, 0.0, 0.5, 0.25, 0.0, 0.0, 0.5]
    assert sleeps == [0.5, 0.25, 0.5]


def test_token_bucket_pacer_does_not_loop_with_constant_clock() -> None:
    sleeps: list[float] = []

    async def recording_sleep(dt: float) -> None:
        sleeps.append(dt)

    pacer = TokenBucketPacer(
        requests_per_second=4.0,
        capacity=1.0,
        clock=lambda: 10.0,
        sleep=recording_sleep,
    )

    async def _run() -> tuple[float, float, float]:
        w1 = await pacer.acquire()
        w2 = await pacer.acquire()
        w3 = await pacer.acquire()
        return w1, w2, w3

    w1, w2, w3 = asyncio.run(_run())
    assert (w1, w2, w3) == (0.0, 0.25, 0.25)
    assert sleeps == [0.25, 0.25]


def test_token_bucket_pacer_concurrent_acquire_serializes_tokens() -> None:
    now, sleeps, fake_clock, fake_sleep = _make_fake_timer()
    pacer = TokenBucketPacer(
        requests_per_second=2.0,
        capacity=1.0,
        clock=fake_clock,
        sleep=fake_sleep,
    )
    waits: list[float] = []

    async def _worker() -> None:
        waits.append(await pacer.acquire())

    async def _run() -> None:
        async with anyio.create_task_group() as tg:
            for _ in range(4):
                tg.start_soon(_worker)

    asyncio.run(_run())
    assert sorted(waits) == [0.0, 0.5, 0.5, 0.5]
    assert len(sleeps) == 3
    assert now[0] == pytest.approx(1.5)


def test_token_bucket_pacer_validation() -> None:
    with pytest.raises(ValueError):
        TokenBucketPacer(requests_per_second=0.0)
    with pytest.raises(ValueError):
        TokenBucketPacer(requests_per_second=-1.0)
    with pytest.raises(ValueError):
        TokenBucketPacer(requests_per_second=float("nan"))
    with pytest.raises(ValueError):
        TokenBucketPacer(requests_per_second=2.0, capacity=0.0)

    pacer = TokenBucketPacer(requests_per_second=2.0, capacity=1.0)
    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        asyncio.run(pacer.acquire(2.0))


def test_parse_retry_after_handles_numeric_http_date_and_invalid() -> None:
    assert parse_retry_after("3") == 3.0
    assert parse_retry_after(" 1.5 ") == 1.5
    assert parse_retry_after("0") == 0.0
    assert parse_retry_after(2) == 2.0
    assert parse_retry_after(10.0, max_delay_seconds=5.0) == 5.0
    assert parse_retry_after("120", max_delay_seconds=30.0) == 30.0
    # HTTP-date: Wed, 21 Oct 2015 07:28:00 GMT == epoch 1445412480
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", now=1445412475.0) == 5.0
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", now=1445412500.0) == 0.0

    for bad in (None, "", "   ", "-1", -5, "NaN", "inf", "not-a-date", True):
        assert parse_retry_after(bad) is None


# ---------------------------------------------------------------------------
# Scrubbing
# ---------------------------------------------------------------------------


def test_scrub_secrets_and_replay_payload_strip_sensitive_fields() -> None:
    secret = "sk-" + "dummy-super-secret-9999"
    raw_text = (
        f"Failed with {secret}, Authorization: Bearer tok_abc12345, "
        'x-api-key="k_secret_42", headers={"Authorization": "Bearer xyz"}, '
        'ocr_text="RAW RECEIPT OCR DUMP"'
    )
    scrubbed_text = scrub_secrets(raw_text, secrets=(secret,))
    assert secret not in scrubbed_text
    assert "tok_abc12345" not in scrubbed_text
    assert "k_secret_42" not in scrubbed_text
    assert "RAW RECEIPT OCR DUMP" not in scrubbed_text
    assert "[REDACTED]" in scrubbed_text

    payload = {
        "content": f"Answer mentioning {secret}",
        "api_key": secret,
        "Authorization": f"Bearer {secret}",
        "x-api-key": "another-secret",
        "headers": {"Authorization": f"Bearer {secret}"},
        "ocr_text": "SENSITIVE OCR CONTENT",
        "nested": {
            "raw_ocr": "MORE OCR",
            "x_api_key": "hidden",
            "safe_value": "120000000",
        },
    }
    cleaned = scrub_replay_payload(payload, secrets=(secret,))
    serialized = json.dumps(cleaned)
    assert secret not in serialized
    assert "another-secret" not in serialized
    assert "SENSITIVE OCR CONTENT" not in serialized
    assert "MORE OCR" not in serialized
    assert "api_key" not in cleaned
    assert "Authorization" not in cleaned
    assert "x-api-key" not in cleaned
    assert "headers" not in cleaned
    assert "ocr_text" not in cleaned
    assert cleaned["nested"] == {"safe_value": "120000000"}


# ---------------------------------------------------------------------------
# ReplayLLMClient (offline default)
# ---------------------------------------------------------------------------


def test_replay_llm_client_hits_store_zero_network_even_with_api_key_in_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-must-never-be-used-offline-1234")

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ReplayLLMClient must NEVER instantiate httpx.AsyncClient")

    monkeypatch.setattr(httpx, "AsyncClient", _forbid_network)

    store = ReplayStore(tmp_path / "replay")
    client = ReplayLLMClient(replay_store=store, model="gpt-4o-mini", prompt_version="v1")
    messages = _sample_messages()
    cache_key = client.cache_key_for(messages, schema=RouteDecision)

    stored_response = LLMResponse(
        content='{"agents": ["legal"], "intent": "legal_only"}',
        parsed={"agents": ["legal"], "intent": "legal_only"},
        usage=LLMUsage(tokens_in=55, tokens_out=18, cost_usd=Decimal("0.00012")),
        model="gpt-4o-mini",
        cache_hit=False,
        latency_ms=42,
    )
    store.put_llm(cache_key, stored_response.model_dump(mode="json"))

    result = asyncio.run(client.complete(messages, schema=RouteDecision))
    assert result.cache_hit is True
    assert result.latency_ms >= 0
    assert result.parsed == {"agents": ["legal"], "intent": "legal_only"}
    assert result.usage.tokens_in == 55
    assert result.usage.cost_usd == Decimal("0.00012")


def test_replay_llm_client_raises_cache_miss_when_missing_or_replay_only(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")
    client = ReplayLLMClient(replay_store=store)
    with pytest.raises(ReplayCacheMissError) as exc_info:
        asyncio.run(client.complete(_sample_messages()))
    assert isinstance(exc_info.value, RuntimeError)

    called = [0]

    def _fallback(
        messages: Any,
        tools: Any,
        schema: Any,
    ) -> LLMResponse:
        called[0] += 1
        return LLMResponse(
            content="synthesized",
            usage=LLMUsage(tokens_in=10, tokens_out=5),
            model="gpt-4o-mini",
            cache_hit=False,
            latency_ms=1,
        )

    strict_client = ReplayLLMClient(
        replay_store=store,
        fallback_fn=_fallback,
        replay_only=True,
    )
    with pytest.raises(ReplayCacheMissError):
        asyncio.run(strict_client.complete(_sample_messages()))
    assert called[0] == 0


def test_replay_llm_client_fallback_records_scrubbed_snapshot_and_replays(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")
    calls = [0]

    async def _async_fallback(
        messages: Any,
        tools: Any,
        schema: Any,
    ) -> LLMResponse:
        calls[0] += 1
        return LLMResponse(
            content='{"agents": ["bi"], "intent": "bi_only"}',
            parsed={
                "agents": ["bi"],
                "intent": "bi_only",
                "ocr_text": "MUST_BE_STRIPPED",
                "headers": {"Authorization": "Bearer secret_token_xyz"},
            },
            usage=LLMUsage(tokens_in=25, tokens_out=10),
            model="gpt-4o-mini",
            cache_hit=False,
            latency_ms=3,
        )

    client = ReplayLLMClient(
        replay_store=store,
        fallback_fn=_async_fallback,
        record_replay=True,
    )
    messages = _sample_messages()

    first = asyncio.run(client.complete(messages))
    assert first.cache_hit is False
    assert first.latency_ms >= 0
    assert calls[0] == 1

    # Second identical call hits ReplayStore without invoking fallback_fn again.
    second = asyncio.run(client.complete(messages))
    assert second.cache_hit is True
    assert second.latency_ms >= 0
    assert calls[0] == 1
    assert second.parsed == {"agents": ["bi"], "intent": "bi_only"}

    # Verify saved JSON on disk contains no forbidden fields.
    key = client.cache_key_for(messages)
    saved_text = (tmp_path / "replay" / "llm" / f"{key}.json").read_text(encoding="utf-8")
    assert "MUST_BE_STRIPPED" not in saved_text
    assert "ocr_text" not in saved_text
    assert "Authorization" not in saved_text
    assert "secret_token_xyz" not in saved_text


# ---------------------------------------------------------------------------
# OpenAICompatLLMClient with httpx.MockTransport
# ---------------------------------------------------------------------------


def test_openai_compat_locks_temperature_caches_replay_and_scrubs_secrets(
    tmp_path: Path,
) -> None:
    secret_key = "sk-" + "dummy-very-secret-key-987654"
    store = ReplayStore(tmp_path / "replay")
    seen_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), dict(request.headers), body))
        return httpx.Response(
            200,
            json=_openai_chat_payload(
                content='{"agents": ["legal", "receipt"], "intent": "receipt_legal"}',
                tool_calls=[
                    {
                        "id": "call_legal_1",
                        "type": "function",
                        "function": {
                            "name": "legal_lookup",
                            "arguments": '{"query": "han muc vi dien tu", "top_k": 3}',
                        },
                    }
                ],
                extra_fields={
                    "api_key": secret_key,
                    "headers": {"Authorization": f"Bearer {secret_key}"},
                    "ocr_text": "SECRET_OCR_SHOULD_NOT_PERSIST",
                },
            ),
            headers={"x-api-key": "server-echo-secret"},
        )

    transport = httpx.MockTransport(handler)
    client = OpenAICompatLLMClient(
        api_key=secret_key,
        model="gpt-4o-mini",
        base_url="https://mock.llm.local/v1/",
        params={"temperature": 0.9, "max_tokens": 512, "api_key": "ignored-param-secret"},
        replay_store=store,
        transport=transport,
    )
    assert secret_key not in repr(client)
    assert client.params["temperature"] == 0.0
    assert "api_key" not in client.params

    messages = _sample_messages()
    tools = _sample_tools()

    first = asyncio.run(client.complete(messages, tools=tools, schema=RouteDecision))
    assert len(seen_requests) == 1
    url, req_headers, req_body = seen_requests[0]
    assert url == "https://mock.llm.local/v1/chat/completions"
    assert req_headers["authorization"] == f"Bearer {secret_key}"
    assert req_body["temperature"] == 0.0
    assert req_body["max_tokens"] == 512
    assert req_body["model"] == "gpt-4o-mini"
    assert req_body["tools"] == tools
    assert req_body["response_format"]["type"] == "json_schema"
    assert req_body["response_format"]["json_schema"]["name"] == "RouteDecision"

    assert first.cache_hit is False
    assert first.latency_ms >= 0
    assert first.parsed == {"agents": ["legal", "receipt"], "intent": "receipt_legal"}
    assert len(first.tool_calls) == 1
    assert first.tool_calls[0].name == "legal_lookup"
    assert first.tool_calls[0].arguments == {"query": "han muc vi dien tu", "top_k": 3}
    assert first.usage.tokens_in == 120
    assert first.usage.tokens_out == 40

    # 2nd identical request is served purely from ReplayStore with 0 HTTP calls.
    second = asyncio.run(client.complete(messages, tools=tools, schema=RouteDecision))
    assert len(seen_requests) == 1
    assert second.cache_hit is True
    assert second.latency_ms >= 0
    assert second.parsed == first.parsed
    assert second.tool_calls == first.tool_calls

    # Saved replay JSON contains zero secrets / Authorization / api_key / ocr_text.
    cache_key = client.cache_key_for(messages, tools=tools, schema=RouteDecision)
    saved_path = tmp_path / "replay" / "llm" / f"{cache_key}.json"
    assert saved_path.is_file()
    saved_raw = saved_path.read_text(encoding="utf-8")
    assert secret_key not in saved_raw
    assert "Authorization" not in saved_raw
    assert "authorization" not in saved_raw
    assert "api_key" not in saved_raw
    assert "x-api-key" not in saved_raw
    assert "server-echo-secret" not in saved_raw
    assert "SECRET_OCR_SHOULD_NOT_PERSIST" not in saved_raw

    # ReplayLLMClient hits the exact same snapshot recorded by OpenAICompatLLMClient!
    offline_replay = ReplayLLMClient(
        replay_store=store,
        model="gpt-4o-mini",
        params={"max_tokens": 512},
    )
    replayed = asyncio.run(offline_replay.complete(messages, tools=tools, schema=RouteDecision))
    assert replayed.cache_hit is True
    assert replayed.parsed == first.parsed
    assert replayed.tool_calls == first.tool_calls


def test_openai_compat_scrubs_echoed_secret_inside_response_content(tmp_path: Path) -> None:
    secret_key = "sk-echoed-secret-key-555555"
    store = ReplayStore(tmp_path / "replay")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_openai_chat_payload(
                content=f"Debug echo: {secret_key} and Bearer tok_secret_999",
            ),
        )

    client = OpenAICompatLLMClient(
        api_key=secret_key,
        replay_store=store,
        transport=httpx.MockTransport(handler),
    )
    messages = _sample_messages()
    asyncio.run(client.complete(messages))

    key = client.cache_key_for(messages)
    saved_raw = (tmp_path / "replay" / "llm" / f"{key}.json").read_text(encoding="utf-8")
    assert secret_key not in saved_raw
    assert "tok_secret_999" not in saved_raw
    assert "[REDACTED]" in saved_raw


def test_openai_compat_429_retry_after_and_503_with_injected_pacer_clock(
    tmp_path: Path,
) -> None:
    now, sleeps, fake_clock, fake_sleep = _make_fake_timer()
    pacer = TokenBucketPacer(
        requests_per_second=1.0,
        capacity=1.0,
        clock=fake_clock,
        sleep=fake_sleep,
    )
    store = ReplayStore(tmp_path / "replay")
    attempts = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        attempts[0] += 1
        if attempts[0] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "3"},
                json={"error": {"message": "Rate limit exceeded"}},
            )
        if attempts[0] == 2:
            return httpx.Response(
                503,
                headers={"Retry-After": "1.5"},
                json={"error": {"message": "Service temporarily unavailable"}},
            )
        return httpx.Response(
            200,
            json=_openai_chat_payload(content="recovered"),
        )

    client = OpenAICompatLLMClient(
        api_key="sk-retry-test-key-001",
        replay_store=store,
        pacer=pacer,
        max_retries=3,
        transport=httpx.MockTransport(handler),
    )

    messages = _sample_messages()
    resp = asyncio.run(client.complete(messages))
    assert attempts[0] == 3
    assert sleeps == [3.0, 1.5]
    assert now[0] == pytest.approx(4.5)
    assert resp.content == "recovered"
    assert resp.cache_hit is False
    assert resp.latency_ms == 4500

    # Cached replay makes 0 HTTP calls and 0 additional sleeps.
    cached = asyncio.run(client.complete(messages))
    assert attempts[0] == 3
    assert sleeps == [3.0, 1.5]
    assert cached.cache_hit is True


def test_openai_compat_respects_max_retries_and_scrubs_error_messages() -> None:
    secret_key = "sk-error-secret-key-777777"
    _, sleeps, fake_clock, fake_sleep = _make_fake_timer()
    pacer = TokenBucketPacer(
        requests_per_second=10.0,
        capacity=10.0,
        clock=fake_clock,
        sleep=fake_sleep,
    )
    attempts = [0]

    def handler_429(request: httpx.Request) -> httpx.Response:
        attempts[0] += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "2"},
            json={
                "error": {
                    "message": (
                        f"Rate limited for {secret_key} Authorization: Bearer {secret_key} "
                        'ocr_text="TOP_SECRET_OCR"'
                    )
                }
            },
        )

    client = OpenAICompatLLMClient(
        api_key=secret_key,
        pacer=pacer,
        max_retries=2,
        transport=httpx.MockTransport(handler_429),
    )

    with pytest.raises(LLMRateLimitError) as exc_info:
        asyncio.run(client.complete(_sample_messages()))

    # 1 initial call + 2 retries = 3 total attempts; only 2 sleeps (no sleep after final attempt).
    assert attempts[0] == 3
    assert sleeps == [2.0, 2.0]
    err_msg = str(exc_info.value)
    assert secret_key not in err_msg
    assert "TOP_SECRET_OCR" not in err_msg
    assert exc_info.value.__cause__ is None

    # Non-retryable 401 fails immediately without retrying and scrubs echoed key.
    auth_attempts = [0]

    def handler_401(request: httpx.Request) -> httpx.Response:
        auth_attempts[0] += 1
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": (
                        f"Incorrect API key provided: {secret_key} "
                        'x-api-key="bad_secret_val" headers={"Authorization": "Bearer abc"}'
                    )
                }
            },
        )

    auth_client = OpenAICompatLLMClient(
        api_key=secret_key,
        max_retries=3,
        transport=httpx.MockTransport(handler_401),
    )
    with pytest.raises(LLMClientError) as auth_exc:
        asyncio.run(auth_client.complete(_sample_messages()))
    assert auth_attempts[0] == 1
    auth_msg = str(auth_exc.value)
    assert secret_key not in auth_msg
    assert "bad_secret_val" not in auth_msg
    assert "Bearer abc" not in auth_msg


def test_openai_compat_async_context_manager_and_transport_error_scrubbing() -> None:
    secret_key = "sk-transport-secret-424242"

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            f"Connection refused while sending Authorization: Bearer {secret_key}",
            request=request,
        )

    async def _run() -> None:
        async with OpenAICompatLLMClient(
            api_key=secret_key,
            transport=httpx.MockTransport(failing_handler),
        ) as client:
            with pytest.raises(LLMClientError) as exc_info:
                await client.complete(_sample_messages())
            assert secret_key not in str(exc_info.value)
            assert exc_info.value.__cause__ is None

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Factory: build_default_llm_client
# ---------------------------------------------------------------------------


def test_build_default_llm_client_offline_default_and_explicit_live_gate(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path / "replay")

    # Default (no EVIDENCE_ROUTE_MODE) returns ReplayLLMClient even when LLM_API_KEY is set.
    c_default = build_default_llm_client(
        replay_store=store,
        environ={"LLM_API_KEY": "sk-present-but-mode-unset-123"},
    )
    assert isinstance(c_default, ReplayLLMClient)

    # Explicit offline returns ReplayLLMClient even when LLM_API_KEY is set.
    c_offline = build_default_llm_client(
        replay_store=store,
        environ={
            "EVIDENCE_ROUTE_MODE": "offline",
            "LLM_API_KEY": "sk-present-but-offline-123",
        },
    )
    assert isinstance(c_offline, ReplayLLMClient)

    # Explicit live WITHOUT LLM_API_KEY falls back safely to ReplayLLMClient.
    c_live_no_key = build_default_llm_client(
        replay_store=store,
        environ={"EVIDENCE_ROUTE_MODE": "live"},
    )
    assert isinstance(c_live_no_key, ReplayLLMClient)

    # Explicit live WITH LLM_API_KEY returns OpenAICompatLLMClient with temperature=0.0.
    c_live = build_default_llm_client(
        replay_store=store,
        environ={
            "EVIDENCE_ROUTE_MODE": "live",
            "LLM_API_KEY": "sk-explicit-live-key-999",
            "LLM_BASE_URL": "https://example.invalid/v1",
            "LLM_MODEL": "gpt-4o-mini",
        },
    )
    assert isinstance(c_live, OpenAICompatLLMClient)
    assert c_live.model == "gpt-4o-mini"
    assert c_live.base_url == "https://example.invalid/v1"
    assert c_live.params["temperature"] == 0.0

    # Invalid mode raises ValueError.
    with pytest.raises(ValueError, match="EVIDENCE_ROUTE_MODE"):
        build_default_llm_client(
            replay_store=store,
            environ={"EVIDENCE_ROUTE_MODE": "production"},
        )


def test_pacer_reused_across_separate_event_loops() -> None:
    _, sleeps, fake_clock, fake_sleep = _make_fake_timer()
    pacer = TokenBucketPacer(
        requests_per_second=2.0,
        capacity=1.0,
        clock=fake_clock,
        sleep=fake_sleep,
    )
    assert asyncio.run(pacer.acquire()) == 0.0
    assert asyncio.run(pacer.acquire()) == 0.5
    assert sleeps == [0.5]


def test_openai_compat_503_exponential_backoff_and_structured_schema_edges(
    tmp_path: Path,
) -> None:
    _, sleeps, fake_clock, fake_sleep = _make_fake_timer()
    pacer = TokenBucketPacer(
        requests_per_second=10.0,
        capacity=10.0,
        clock=fake_clock,
        sleep=fake_sleep,
    )
    store = ReplayStore(tmp_path / "replay")
    attempts = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        attempts[0] += 1
        if attempts[0] <= 2:
            return httpx.Response(503, json={"error": {"message": "Overloaded"}})
        payload = _openai_chat_payload(
            content='```json\n{"agents": ["bi"], "intent": "bi_only"}\n```',
        )
        payload["usage"]["cost_usd"] = "0.00045"
        return httpx.Response(200, json=payload)

    client = OpenAICompatLLMClient(
        api_key="sk-backoff-secret-11111",
        replay_store=store,
        pacer=pacer,
        max_retries=3,
        retry_backoff_base_seconds=0.5,
        transport=httpx.MockTransport(handler),
    )

    resp = asyncio.run(client.complete(_sample_messages(), schema=RouteDecision))
    assert attempts[0] == 3
    assert sleeps == [0.5, 1.0]
    assert resp.parsed == {"agents": ["bi"], "intent": "bi_only"}
    assert resp.usage.cost_usd == Decimal("0.00045")

    replayed = asyncio.run(client.complete(_sample_messages(), schema=RouteDecision))
    assert replayed.cache_hit is True
    assert replayed.usage.cost_usd == Decimal("0.00045")

    # Malformed structured output fails fast with scrubbed LLMClientError.
    bad_client = OpenAICompatLLMClient(
        api_key="sk-bad-json-secret-22222",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json=_openai_chat_payload(content='{"wrong": 1}'))
        ),
    )
    with pytest.raises(LLMClientError, match="schema validation"):
        asyncio.run(bad_client.complete(_sample_messages(), schema=RouteDecision))


def test_single_agent_live_openai_compat_preserves_assistant_tool_calls_and_cache_key(
    tmp_path: Path,
) -> None:
    from evidence_route.contracts import LLMToolCall
    from evidence_route.orchestrator.engine import build_default_mcp_pool
    from evidence_route.orchestrator.single_agent import SingleAgentRunner

    store = ReplayStore(tmp_path / "replay")
    captured_payloads: list[dict[str, Any]] = []
    legal_args = {
        "query": "L91 Điều 23 khoản 1 thời hạn thông báo vi phạm bảo vệ dữ liệu cá nhân 72 giờ",
        "top_k": 3,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if len(captured_payloads) == 1:
            return httpx.Response(
                200,
                json=_openai_chat_payload(
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_sa_legal_1",
                            "type": "function",
                            "function": {
                                "name": "legal_lookup",
                                "arguments": json.dumps(legal_args, ensure_ascii=False),
                            },
                        }
                    ],
                ),
            )
        return httpx.Response(
            200,
            json=_openai_chat_payload(
                content="Đã thu thập đủ bằng chứng pháp lý về thời hạn thông báo 72 giờ.",
                tool_calls=None,
            ),
        )

    client = OpenAICompatLLMClient(
        api_key="test-key-multi-turn",
        model="gpt-4o-mini",
        base_url="https://mock.llm.local/v1",
        replay_store=store,
        transport=httpx.MockTransport(handler),
    )
    runner = SingleAgentRunner(build_default_mcp_pool(), llm_client=client)
    result = asyncio.run(
        runner.run(
            "Theo Luật Bảo vệ dữ liệu cá nhân, thời hạn chậm nhất để thông báo vi phạm là bao lâu?",
            run_id="run_sa_live_protocol",
            trace_id="trace_sa_live_protocol",
        )
    )

    assert result.response.status == "answered"
    assert len(captured_payloads) == 2

    turn2_messages = captured_payloads[1]["messages"]
    assistant_indices = [
        idx for idx, msg in enumerate(turn2_messages) if msg.get("role") == "assistant"
    ]
    assert len(assistant_indices) == 1
    assistant_idx = assistant_indices[0]
    assistant_msg = turn2_messages[assistant_idx]
    tool_msg = turn2_messages[assistant_idx + 1]

    assert assistant_msg["content"] is None
    assert isinstance(assistant_msg.get("tool_calls"), list)
    assert len(assistant_msg["tool_calls"]) == 1
    first_tc = assistant_msg["tool_calls"][0]
    assert first_tc["id"] == "call_sa_legal_1"
    assert first_tc["type"] == "function"
    assert first_tc["function"]["name"] == "legal_lookup"
    assert json.loads(first_tc["function"]["arguments"]) == legal_args
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == first_tc["id"]

    # Cache keys stay bound to assistant tool_calls while preserving non-tool hash equivalence.
    base_msgs = _sample_messages()
    key_no_tc = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"temperature": 0.0},
        prompt_version="v1",
        tools=None,
        schema=None,
        messages=base_msgs,
    )
    key_empty_tc = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"temperature": 0.0},
        prompt_version="v1",
        tools=None,
        schema=None,
        messages=[LLMMessage(role=m.role, content=m.content, tool_calls=[]) for m in base_msgs],
    )
    assert key_empty_tc == key_no_tc

    tc_a = LLMToolCall(id="call_a", name="legal_lookup", arguments={"query": "L91"})
    tc_b = LLMToolCall(id="call_b", name="legal_lookup", arguments={"query": "V76"})
    key_tc_a = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"temperature": 0.0},
        prompt_version="v1",
        tools=None,
        schema=None,
        messages=[*base_msgs, LLMMessage(role="assistant", content="", tool_calls=[tc_a])],
    )
    key_tc_b = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"temperature": 0.0},
        prompt_version="v1",
        tools=None,
        schema=None,
        messages=[*base_msgs, LLMMessage(role="assistant", content="", tool_calls=[tc_b])],
    )
    assert key_tc_a != key_tc_b


def test_v2_default_prompt_data_and_replay_versions(tmp_path: Path) -> None:
    assert DEFAULT_PROMPT_VERSION == "v2"
    assert DEFAULT_DATA_VERSION == "v2"
    assert DEFAULT_REPLAY_VERSION == "v2"

    store = ReplayStore(tmp_path / "replay")
    replay_client = ReplayLLMClient(replay_store=store)
    live_client = OpenAICompatLLMClient(api_key="sk-test-v2-defaults", replay_store=store)
    assert replay_client.prompt_version == "v2"
    assert replay_client.data_version == "v2"
    assert live_client.prompt_version == "v2"
    assert live_client.data_version == "v2"

    pool_default = MCPToolPool()
    pool_v1 = MCPToolPool(replay_version="v1")
    assert pool_default.replay_version == "v2"
    assert pool_v1.replay_version == "v1"

    key_v2 = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"temperature": 0.0},
        prompt_version=DEFAULT_PROMPT_VERSION,
        tools=None,
        schema=None,
        messages=_sample_messages(),
    )
    key_v1 = compute_llm_cache_key(
        model="gpt-4o-mini",
        params={"temperature": 0.0},
        prompt_version="v1",
        tools=None,
        schema=None,
        messages=_sample_messages(),
        data_version="v1",
    )
    assert key_v2 != key_v1

    tool_key_v2 = compute_replay_key(
        "legal",
        "legal_lookup",
        {"query": "L91", "top_k": 5},
        version=pool_default.replay_version,
    )
    tool_key_v1 = compute_replay_key(
        "legal",
        "legal_lookup",
        {"query": "L91", "top_k": 5},
        version=pool_v1.replay_version,
    )
    assert tool_key_v2 != tool_key_v1
