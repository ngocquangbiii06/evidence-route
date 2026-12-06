"""Offline tests for the Anthropic (Claude) LLMClient adapter."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from anthropic.types import Message

from eval.runner import build_locked_llm_client
from evidence_route.contracts import ExecutionPlan, LLMMessage, LLMToolCall
from evidence_route.orchestrator.anthropic_llm import AnthropicLLMClient
from evidence_route.orchestrator.llm import (
    LLMClientError,
    ReplayLLMClient,
    build_default_llm_client,
    scrub_replay_payload,
)
from evidence_route.orchestrator.llm_router import RouteDecision
from evidence_route.orchestrator.replay import ReplayStore

MODEL = "claude-haiku-5-5"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "receipt_get",
            "description": "Read one attached receipt.",
            "parameters": {
                "type": "object",
                "properties": {"receipt_id": {"type": "string"}},
                "required": ["receipt_id"],
            },
        },
    }
]


def _message(content: list[dict[str, Any]], *, stop_reason: str = "end_turn") -> Message:
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 200},
        }
    )


class _FakeMessages:
    def __init__(self, responses: list[Message]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses: list[Message]) -> None:
        self.messages = _FakeMessages(responses)


def _client(responses: list[Message], **kwargs: Any) -> tuple[AnthropicLLMClient, _FakeClient]:
    fake = _FakeClient(responses)
    return AnthropicLLMClient(api_key="test-key", model=MODEL, client=fake, **kwargs), fake


def test_request_omits_sampling_converts_tools_and_parses_tool_calls() -> None:
    llm, fake = _client(
        [
            _message(
                [
                    {"type": "text", "text": "Checking."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "receipt_get",
                        "input": {"receipt_id": "r0001"},
                    },
                ],
                stop_reason="tool_use",
            )
        ]
    )
    resp = asyncio.run(
        llm.complete(
            [
                LLMMessage(role="system", content="You are a router."),
                LLMMessage(role="user", content="Check r0001"),
            ],
            tools=TOOLS,
        )
    )

    call = fake.messages.calls[0]
    assert call["model"] == MODEL
    assert call["system"] == "You are a router."
    assert call["messages"] == [{"role": "user", "content": "Check r0001"}]
    assert call["tools"] == [
        {
            "name": "receipt_get",
            "description": "Read one attached receipt.",
            "input_schema": TOOLS[0]["function"]["parameters"],
        }
    ]
    assert call["output_config"] == {"effort": "low"}
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(call)

    assert resp.content == "Checking."
    assert resp.tool_calls == [
        LLMToolCall(id="toolu_1", name="receipt_get", arguments={"receipt_id": "r0001"})
    ]
    assert resp.usage.tokens_in == 1000
    assert resp.usage.tokens_out == 200
    assert resp.usage.cost_usd == Decimal("0.0002")
    assert resp.model == MODEL


def test_closed_schema_uses_structured_output_format() -> None:
    llm, fake = _client(
        [_message([{"type": "text", "text": '{"agents": ["receipt"], "out_of_scope": false}'}])]
    )
    resp = asyncio.run(
        llm.complete([LLMMessage(role="user", content="route this")], schema=RouteDecision)
    )
    output_config = fake.messages.calls[0]["output_config"]
    assert output_config["effort"] == "low"
    assert output_config["format"]["type"] == "json_schema"
    assert output_config["format"]["schema"]["additionalProperties"] is False
    assert resp.parsed == {"agents": ["receipt"], "out_of_scope": False, "reason": ""}


def test_open_object_schema_asks_for_json_in_prompt_and_keeps_args() -> None:
    plan_json = (
        '```json\n{"intent": "check", "subtasks": [{"subtask_id": "s1", "agent": "receipt", '
        '"tool": "receipt_get", "args": {"receipt_id": "r0001"}}], "rule_id": null}\n```'
    )
    llm, fake = _client([_message([{"type": "text", "text": plan_json}])])
    resp = asyncio.run(
        llm.complete(
            [
                LLMMessage(role="system", content="Decompose."),
                LLMMessage(role="user", content="q"),
            ],
            schema=ExecutionPlan,
        )
    )
    call = fake.messages.calls[0]
    assert "format" not in call["output_config"]
    assert call["system"].startswith("Decompose.")
    assert "JSON Schema" in call["system"]
    assert resp.parsed is not None
    assert resp.parsed["subtasks"][0]["args"] == {"receipt_id": "r0001"}


def test_invalid_structured_json_returns_none_instead_of_raising() -> None:
    llm, _ = _client([_message([{"type": "text", "text": "not json"}])])
    resp = asyncio.run(
        llm.complete([LLMMessage(role="user", content="route")], schema=RouteDecision)
    )
    assert resp.parsed is None
    assert resp.content == "not json"


def test_refusal_returns_empty_response() -> None:
    llm, _ = _client([_message([], stop_reason="refusal")])
    resp = asyncio.run(llm.complete([LLMMessage(role="user", content="x")], tools=TOOLS))
    assert resp.content is None
    assert resp.tool_calls == []
    assert resp.parsed is None


def test_tool_loop_replays_raw_assistant_blocks_and_merges_tool_results() -> None:
    first = _message(
        [
            {"type": "thinking", "thinking": "", "signature": "sig_abc"},
            {"type": "tool_use", "id": "toolu_1", "name": "receipt_get", "input": {"a": 1}},
            {"type": "tool_use", "id": "toolu_2", "name": "receipt_get", "input": {"a": 2}},
        ],
        stop_reason="tool_use",
    )
    second = _message([{"type": "text", "text": "done"}])
    llm, fake = _client([first, second])

    history = [LLMMessage(role="user", content="q")]
    resp1 = asyncio.run(llm.complete(history, tools=TOOLS))
    history += [
        LLMMessage(role="assistant", content=resp1.content or "", tool_calls=resp1.tool_calls),
        LLMMessage(role="tool", name="receipt_get", tool_call_id="toolu_1", content="r1"),
        LLMMessage(role="tool", name="receipt_get", tool_call_id="toolu_2", content="r2"),
    ]
    asyncio.run(llm.complete(history, tools=TOOLS))

    sent = fake.messages.calls[1]["messages"]
    assert len(sent) == 3
    assert sent[1]["role"] == "assistant"
    assert sent[1]["content"] == list(first.content)
    assert sent[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "r1"},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": "r2"},
        ],
    }


def test_assistant_turn_without_raw_blocks_is_rebuilt_from_tool_calls() -> None:
    llm, fake = _client([_message([{"type": "text", "text": "ok"}])])
    history = [
        LLMMessage(role="user", content="q"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[LLMToolCall(id="toolu_9", name="receipt_get", arguments={"a": 9})],
        ),
        LLMMessage(role="tool", name="receipt_get", tool_call_id="toolu_9", content="r9"),
    ]
    asyncio.run(llm.complete(history, tools=TOOLS))
    assert fake.messages.calls[0]["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "toolu_9", "name": "receipt_get", "input": {"a": 9}}
        ],
    }


def test_replay_store_records_and_serves_cache_hits(tmp_path: Path) -> None:
    llm, fake = _client(
        [_message([{"type": "text", "text": "hello"}])],
        replay_store=ReplayStore(tmp_path),
    )
    messages = [LLMMessage(role="user", content="hi")]
    first = asyncio.run(llm.complete(messages))
    second = asyncio.run(llm.complete(messages))
    assert len(fake.messages.calls) == 1
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.content == "hello"


def test_build_default_llm_client_selects_anthropic_for_claude_models() -> None:
    live_env = {
        "EVIDENCE_ROUTE_MODE": "live",
        "LLM_MODEL": MODEL,
        "ANTHROPIC_API_KEY": "test-key",
    }
    assert isinstance(build_default_llm_client(environ=live_env), AnthropicLLMClient)

    explicit = {
        "EVIDENCE_ROUTE_MODE": "live",
        "LLM_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": "k",
    }
    client = build_default_llm_client(environ=explicit)
    assert isinstance(client, AnthropicLLMClient)

    no_key = {"EVIDENCE_ROUTE_MODE": "live", "LLM_MODEL": MODEL, "LLM_API_KEY": "openai-key"}
    assert isinstance(build_default_llm_client(environ=no_key), ReplayLLMClient)

    offline = {"LLM_MODEL": MODEL, "ANTHROPIC_API_KEY": "test-key"}
    assert isinstance(build_default_llm_client(environ=offline), ReplayLLMClient)


def test_locked_live_run_accepts_anthropic_key() -> None:
    client = build_locked_llm_client(
        mode="live",
        is_locked_test_run=True,
        model=MODEL,
        environ={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert isinstance(client, AnthropicLLMClient)


def test_offline_replay_client_reads_claude_recordings(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    live, _ = _client([_message([{"type": "text", "text": "recorded"}])], replay_store=store)
    messages = [LLMMessage(role="user", content="hi")]
    asyncio.run(live.complete(messages, tools=TOOLS))

    for offline in (
        build_default_llm_client(mode="offline", model=MODEL, replay_store=store, environ={}),
        build_locked_llm_client(
            mode="offline", is_locked_test_run=True, model=MODEL, replay_store=store, environ={}
        ),
    ):
        resp = asyncio.run(offline.complete(messages, tools=TOOLS))
        assert resp.content == "recorded"
        assert resp.cache_hit is True


def test_cached_tool_turn_restores_thinking_blocks_on_a_fresh_client(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    first = _message(
        [
            {"type": "thinking", "thinking": "", "signature": "sig_abc"},
            {"type": "tool_use", "id": "toolu_1", "name": "receipt_get", "input": {"a": 1}},
        ],
        stop_reason="tool_use",
    )
    warm, _ = _client([first], replay_store=store)
    history = [LLMMessage(role="user", content="q")]
    asyncio.run(warm.complete(history, tools=TOOLS))

    fresh, fake = _client([_message([{"type": "text", "text": "done"}])], replay_store=store)
    resp1 = asyncio.run(fresh.complete(history, tools=TOOLS))
    assert resp1.cache_hit is True
    history += [
        LLMMessage(role="assistant", content=resp1.content or "", tool_calls=resp1.tool_calls),
        LLMMessage(role="tool", name="receipt_get", tool_call_id="toolu_1", content="r1"),
    ]
    asyncio.run(fresh.complete(history, tools=TOOLS))
    sent_assistant = fake.messages.calls[0]["messages"][1]["content"]
    assert sent_assistant[0] == {"type": "thinking", "thinking": "", "signature": "sig_abc"}
    assert sent_assistant[1]["type"] == "tool_use"


def test_locked_factory_forwards_effort_and_max_tokens_without_temperature() -> None:
    client = build_locked_llm_client(
        mode="live",
        is_locked_test_run=True,
        model=MODEL,
        max_tokens=64,
        params={"effort": "high"},
        environ={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert isinstance(client, AnthropicLLMClient)
    assert client.max_tokens == 64
    assert client.effort == "high"
    assert "temperature" not in client.params
    assert "max_tokens=64" in repr(client)


def test_tool_message_without_call_id_is_rejected() -> None:
    llm, fake = _client([_message([{"type": "text", "text": "x"}])])
    history = [
        LLMMessage(role="user", content="q"),
        LLMMessage(
            role="assistant",
            content="",
            tool_calls=[LLMToolCall(id="toolu_9", name="receipt_get", arguments={})],
        ),
        LLMMessage(role="tool", name="receipt_get", content="r9"),
    ]
    with pytest.raises(LLMClientError, match="tool_call_id"):
        asyncio.run(llm.complete(history, tools=TOOLS))
    assert fake.messages.calls == []


def test_replay_scrub_drops_mapping_keys_that_contain_a_secret() -> None:
    marker = "SYNTHETIC-SECRET-MARKER-123"
    scrubbed = scrub_replay_payload(
        {"parsed": {marker: 1, "ok": {f"x{marker}y": 2}}}, secrets=(marker,)
    )
    assert marker not in json.dumps(scrubbed)
    assert scrubbed == {"parsed": {"ok": {}}}


def test_unknown_model_emits_pricing_warning_and_returns_none_cost() -> None:
    fake = _FakeClient([_message([{"type": "text", "text": "ok"}])])
    with pytest.warns(UserWarning, match=r"_PRICING"):
        llm = AnthropicLLMClient(
            api_key="test-key",
            model="claude-unknown-pricing-test",
            client=fake,
        )
    assert llm.prompt_version == "v2"
    assert llm.data_version == "v2"
    resp = asyncio.run(llm.complete([LLMMessage(role="user", content="hi")]))
    assert resp.usage.tokens_in == 1000
    assert resp.usage.tokens_out == 200
    assert resp.usage.cost_usd is None


def test_known_model_defaults_to_v2_without_pricing_warning() -> None:
    import warnings

    fake = _FakeClient([])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        llm = AnthropicLLMClient(api_key="test-key", model=MODEL, client=fake)
    assert llm.prompt_version == "v2"
    assert llm.data_version == "v2"
    assert not any("_PRICING" in str(w.message) for w in caught)


def test_read_replay_false_bypasses_cache_reads_while_recording_live_replies(
    tmp_path: Path,
) -> None:
    import httpx

    from evidence_route.orchestrator.llm import OpenAICompatLLMClient

    store = ReplayStore(tmp_path / "anthropic_store")
    messages = [LLMMessage(role="user", content="identical prompt")]

    # Warm the cache first.
    warm_llm, warm_fake = _client(
        [_message([{"type": "text", "text": "cached_first"}])],
        replay_store=store,
        record_replay=True,
    )
    first = asyncio.run(warm_llm.complete(messages))
    assert first.content == "cached_first"
    assert first.cache_hit is False
    assert len(warm_fake.messages.calls) == 1

    # With read_replay=False, AnthropicLLMClient must skip get_llm and overwrite with live reply.
    no_read_llm, no_read_fake = _client(
        [_message([{"type": "text", "text": "fresh_live"}])],
        replay_store=store,
        read_replay=False,
        record_replay=True,
    )
    second = asyncio.run(no_read_llm.complete(messages))
    assert len(no_read_fake.messages.calls) == 1
    assert second.cache_hit is False
    assert second.content == "fresh_live"

    # Verify the fresh live reply was still recorded to the replay store.
    reader = build_default_llm_client(mode="offline", model=MODEL, replay_store=store, environ={})
    replayed = asyncio.run(reader.complete(messages))
    assert replayed.cache_hit is True
    assert replayed.content == "fresh_live"

    # Also verify build_default_llm_client & build_locked_llm_client thread read_replay=False.
    built_anthropic = build_default_llm_client(
        mode="live",
        model=MODEL,
        replay_store=store,
        read_replay=False,
        environ={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert isinstance(built_anthropic, AnthropicLLMClient)
    assert built_anthropic.read_replay is False

    locked_anthropic = build_locked_llm_client(
        mode="live",
        is_locked_test_run=True,
        model=MODEL,
        replay_store=store,
        read_replay=False,
        environ={"ANTHROPIC_API_KEY": "test-key"},
    )
    assert isinstance(locked_anthropic, AnthropicLLMClient)
    assert locked_anthropic.read_replay is False

    # Same check for OpenAICompatLLMClient.
    openai_store = ReplayStore(tmp_path / "openai_store")
    call_counter = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_counter
        call_counter += 1
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": f"reply_{call_counter}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(_handler)
    oai_warm = OpenAICompatLLMClient(
        api_key="sk-test-openai-key-1234",
        model="gpt-4o-mini",
        replay_store=openai_store,
        record_replay=True,
        transport=transport,
    )
    oai_first = asyncio.run(oai_warm.complete(messages))
    assert oai_first.content == "reply_1"
    assert oai_first.cache_hit is False

    oai_noread = OpenAICompatLLMClient(
        api_key="sk-test-openai-key-1234",
        model="gpt-4o-mini",
        replay_store=openai_store,
        read_replay=False,
        record_replay=True,
        transport=transport,
    )
    oai_second = asyncio.run(oai_noread.complete(messages))
    assert call_counter == 2
    assert oai_second.cache_hit is False
    assert oai_second.content == "reply_2"

    built_oai = build_default_llm_client(
        mode="live",
        model="gpt-4o-mini",
        replay_store=openai_store,
        read_replay=False,
        environ={"LLM_API_KEY": "sk-test-openai-key-1234"},
    )
    assert isinstance(built_oai, OpenAICompatLLMClient)
    assert built_oai.read_replay is False
