"""Golden outbound request payload tests for AnthropicLLMClient (T19, 0 network calls)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import anthropic
import httpx2
from anthropic.types import Message

from evidence_route.contracts import ExecutionPlan, LLMMessage, LLMToolCall
from evidence_route.llm import ReplayLLMClient
from evidence_route.llm import anthropic as anthropic_llm
from evidence_route.llm.anthropic import AnthropicLLMClient, anthropic_cache_params
from evidence_route.llm.replay import ReplayStore
from evidence_route.routing import RouteDecision

MODEL = anthropic_llm.ANTHROPIC_DEFAULT_MODEL
EFFORT = anthropic_llm.ANTHROPIC_DEFAULT_EFFORT
MAX_TOKENS = anthropic_llm.ANTHROPIC_DEFAULT_MAX_TOKENS

TEST_SECRET = "sk-ant-golden-secret-xyz"
_RECEIPT_SCHEMA = {
    "type": "object",
    "properties": {"receipt_id": {"type": "string"}},
    "required": ["receipt_id"],
}
_LEGAL_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
    "required": ["query"],
}
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "receipt_get",
            "description": "Read one attached receipt.",
            "parameters": _RECEIPT_SCHEMA,
        },
    },
    {"name": "legal_lookup", "description": "Search legal clauses.", "input_schema": _LEGAL_SCHEMA},
]
EXPECTED_TOOLS: list[dict[str, Any]] = [
    {
        "name": "receipt_get",
        "description": "Read one attached receipt.",
        "input_schema": _RECEIPT_SCHEMA,
    },
    {"name": "legal_lookup", "description": "Search legal clauses.", "input_schema": _LEGAL_SCHEMA},
]


def _tool_use(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": args}


def _tool_result(call_id: str, content: str) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": call_id, "content": content}


TURN1_BLOCKS: list[dict[str, Any]] = [
    {"type": "thinking", "thinking": "Need receipt and law.", "signature": "sig_golden_1"},
    {"type": "text", "text": "Fetching both."},
    _tool_use("toolu_01", "receipt_get", {"receipt_id": "r0001"}),
    _tool_use("toolu_02", "legal_lookup", {"query": "han muc vi dien tu", "top_k": 3}),
]
TURN1_HISTORY = [
    LLMMessage(role="system", content="Use tools."),
    LLMMessage(role="user", content="Check r0001 vs law."),
]


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _payload_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


CLOSED_DIGEST = "55ad752be880eefddcba4820544a538617dc669072ec40a3d403995cb282ac6d"
OPEN_DIGEST = "33e6b5b934e5a491f6d0b790fae1e75359d927df727fc3c928d3df833a999f5c"
TURN1_DIGEST = "12dfcf7a79b1e6377342778a115259ff45e07c0079efd4284a015e691f1ef12b"
TURN2_DIGEST = "ab3d2f77b5afef0e8286f155328bba0c0ebc9e88ba853ddb68ca3e68a3b7bdf9"


def _base_payload(
    system: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    output_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_config: dict[str, Any] = {"effort": EFFORT}
    if output_format is not None:
        output_config["format"] = output_format
    payload: dict[str, Any] = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": system,
        "messages": messages,
        "output_config": output_config,
    }
    if tools is not None:
        payload["tools"] = tools
    return payload


def _http_message_json(
    content: list[dict[str, Any]],
    *,
    stop_reason: str = "end_turn",
    in_tok: int = 120,
    out_tok: int = 30,
) -> dict[str, Any]:
    return {
        "id": "msg_golden",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
    }


def _run_with_mock_http[ResultT](
    replies: Sequence[dict[str, Any]],
    action: Callable[[AnthropicLLMClient], Awaitable[ResultT]],
    *,
    replay_store: ReplayStore | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[ResultT, list[tuple[str, str, dict[str, Any]]]]:
    queue = list(replies)
    captured: list[tuple[str, str, dict[str, Any]]] = []

    def _handler(request: httpx2.Request) -> httpx2.Response:
        captured.append((request.method, request.url.path, json.loads(request.content.decode())))
        return httpx2.Response(200, json=queue.pop(0))

    async def _run() -> ResultT:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(_handler)) as http_client:
            sdk = anthropic.AsyncAnthropic(
                api_key=TEST_SECRET, http_client=http_client, max_retries=0
            )
            client = AnthropicLLMClient(
                api_key=TEST_SECRET, replay_store=replay_store, client=sdk, clock=clock
            )
            return await action(client)

    return asyncio.run(_run()), captured


class _RecordingSDKClient:
    def __init__(self, responses: Sequence[Message]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    async def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        return self._responses.pop(0)


def test_closed_schema_outbound_payload_matches_golden() -> None:
    reply = json.dumps({"agents": ["legal"], "out_of_scope": False, "reason": "ok"})
    msgs = [
        LLMMessage(role="system", content="Route query."),
        LLMMessage(role="user", content="Check law."),
    ]

    async def _call(cli: AnthropicLLMClient) -> tuple[Any, dict[str, Any]]:
        return await cli.complete(msgs, schema=RouteDecision), cli.params

    (response, params), captured = _run_with_mock_http(
        [_http_message_json([{"type": "text", "text": reply}])], _call
    )
    assert params == anthropic_cache_params(effort=EFFORT, max_tokens=MAX_TOKENS)
    assert len(captured) == 1 and captured[0][:2] == ("POST", "/v1/messages")
    payload = captured[0][2]
    expected = _base_payload(
        "Route query.",
        [{"role": "user", "content": "Check law."}],
        output_format={
            "type": "json_schema",
            "schema": anthropic.transform_schema(RouteDecision.model_json_schema()),
        },
    )
    assert payload == expected
    assert _payload_digest(payload) == CLOSED_DIGEST
    assert not {"temperature", "top_p", "top_k", "thinking", "tools"} & set(payload)
    assert response.parsed == {"agents": ["legal"], "out_of_scope": False, "reason": "ok"}


def test_open_object_schema_outbound_payload_matches_golden() -> None:
    subtask = {
        "subtask_id": "s1",
        "agent": "receipt",
        "tool": "receipt_get",
        "args": {"receipt_id": "r0001"},
    }
    plan_text = json.dumps({"intent": "check_receipt", "subtasks": [subtask], "rule_id": None})
    msgs = [
        LLMMessage(role="system", content="Decompose query."),
        LLMMessage(role="user", content="Check r0001."),
    ]
    response, captured = _run_with_mock_http(
        [_http_message_json([{"type": "text", "text": plan_text}])],
        lambda cli: cli.complete(msgs, schema=ExecutionPlan),
    )
    assert len(captured) == 1
    payload = captured[0][2]
    schema = ExecutionPlan.model_json_schema()
    for node in [schema, *schema["$defs"].values()]:
        node.pop("title")
        for prop in node["properties"].values():
            prop.pop("title", None)
    schema_json = _canonical_json(schema)
    expected_system = (
        "Decompose query.\n\n"
        "Reply with exactly one JSON object and nothing else (no prose, no code fences). "
        f"It must match this JSON Schema:\n{schema_json}"
    )
    assert payload == _base_payload(expected_system, [{"role": "user", "content": "Check r0001."}])
    assert _payload_digest(payload) == OPEN_DIGEST
    assert response.parsed is not None and response.parsed["subtasks"][0]["args"] == {
        "receipt_id": "r0001"
    }


async def _run_two_turn_tool_session(client: AnthropicLLMClient) -> tuple[str, str, Any, Any]:
    r1 = await client.complete(TURN1_HISTORY, tools=TOOLS)
    k1 = client.cache_key_for(TURN1_HISTORY, tools=TOOLS)
    turn2_history = [
        *TURN1_HISTORY,
        LLMMessage(role="assistant", content=r1.content or "", tool_calls=r1.tool_calls),
        LLMMessage(
            role="tool", name="receipt_get", tool_call_id="toolu_01", content='{"total":120000000}'
        ),
        LLMMessage(
            role="tool", name="legal_lookup", tool_call_id="toolu_02", content='{"passages":[]}'
        ),
    ]
    r2 = await client.complete(turn2_history, tools=TOOLS)
    k2 = client.cache_key_for(turn2_history, tools=TOOLS)
    return k1, k2, r2, await client.complete(TURN1_HISTORY, tools=TOOLS)


def test_multi_turn_tool_calling_and_replay_roundtrip_match_golden(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    ticks = iter([10.0, 10.125, 20.0, 20.250])
    replies = [
        _http_message_json(TURN1_BLOCKS, stop_reason="tool_use", in_tok=400, out_tok=80),
        _http_message_json(
            [{"type": "text", "text": f"Done checking ({TEST_SECRET})."}], in_tok=400, out_tok=80
        ),
    ]
    (k1, k2, r2, cached_r1), captured = _run_with_mock_http(
        replies, _run_two_turn_tool_session, replay_store=store, clock=lambda: next(ticks)
    )
    assert len(captured) == 2 and k1 == (
        "335aa7c9deac0de47fb8412935d6b98ad906008c89294fb40a48b7aa381a7765"
    )
    assert k2 == "3f295dff1e818ba4d7c125f004ceaeca68b825fc3357054f95214ec07623ef0f"
    turn1_msgs: list[dict[str, Any]] = [{"role": "user", "content": "Check r0001 vs law."}]
    turn2_msgs: list[dict[str, Any]] = [
        *turn1_msgs,
        {"role": "assistant", "content": TURN1_BLOCKS},
        {
            "role": "user",
            "content": [
                _tool_result("toolu_01", '{"total":120000000}'),
                _tool_result("toolu_02", '{"passages":[]}'),
            ],
        },
    ]
    assert captured[0][2] == _base_payload("Use tools.", turn1_msgs, tools=EXPECTED_TOOLS)
    assert captured[1][2] == _base_payload("Use tools.", turn2_msgs, tools=EXPECTED_TOOLS)
    assert _payload_digest(captured[0][2]) == TURN1_DIGEST
    assert _payload_digest(captured[1][2]) == TURN2_DIGEST
    assert cached_r1.cache_hit is True and r2.cache_hit is False
    _assert_stored_replay_records(store, k1, k2)


def _assert_stored_replay_records(store: ReplayStore, k1: str, k2: str) -> None:
    expected_calls = [
        {"id": "toolu_01", "name": "receipt_get", "arguments": {"receipt_id": "r0001"}},
        {
            "id": "toolu_02",
            "name": "legal_lookup",
            "arguments": {"query": "han muc vi dien tu", "top_k": 3},
        },
    ]
    assert store.get_llm(k1) == {
        "anthropic_content": TURN1_BLOCKS,
        "response": {
            "cache_hit": False,
            "content": "Fetching both.",
            "latency_ms": 125,
            "model": MODEL,
            "parsed": None,
            "tool_calls": expected_calls,
            "usage": {"tokens_in": 400, "tokens_out": 80, "cost_usd": "0.00008"},
        },
    }
    stored_k2 = store.get_llm(k2)
    assert stored_k2 is not None and TEST_SECRET not in _canonical_json(stored_k2)
    assert stored_k2["response"]["content"] == "Done checking ([REDACTED])."
    offline = ReplayLLMClient(
        replay_store=store,
        model=MODEL,
        replay_only=True,
        cache_params=anthropic_cache_params(effort=EFFORT, max_tokens=MAX_TOKENS),
    )
    replayed = asyncio.run(offline.complete(TURN1_HISTORY, tools=TOOLS))
    assert replayed.cache_hit is True and len(replayed.tool_calls) == 2
    assert replayed.content == "Fetching both."


def test_sdk_kwargs_reconstruct_assistant_tool_blocks_without_raw_cache() -> None:
    fake_sdk = _RecordingSDKClient(
        [Message.model_validate(_http_message_json([{"type": "text", "text": "rebuilt"}]))]
    )
    client = AnthropicLLMClient(api_key=TEST_SECRET, client=fake_sdk)
    tool_call = LLMToolCall(id="toolu_9", name="receipt_get", arguments={"receipt_id": "r0001"})
    history = [
        LLMMessage(role="system", content="First sys."),
        LLMMessage(role="system", content="Second sys."),
        LLMMessage(role="user", content="Run tool."),
        LLMMessage(role="assistant", content="Calling receipt tool.", tool_calls=[tool_call]),
        LLMMessage(role="tool", name="receipt_get", tool_call_id="toolu_9", content="{}"),
    ]
    asyncio.run(client.complete(history, tools=TOOLS))
    expected_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "Run tool."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Calling receipt tool."},
                _tool_use("toolu_9", "receipt_get", {"receipt_id": "r0001"}),
            ],
        },
        {"role": "user", "content": [_tool_result("toolu_9", "{}")]},
    ]
    assert fake_sdk.calls == [
        _base_payload("First sys.\n\nSecond sys.", expected_msgs, tools=EXPECTED_TOOLS)
    ]
