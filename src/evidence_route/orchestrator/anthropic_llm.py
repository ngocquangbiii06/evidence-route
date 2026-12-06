"""Claude (Anthropic Messages API) adapter implementing the EvidenceRoute LLMClient protocol."""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from typing import Any

import anthropic
from pydantic import BaseModel

from evidence_route.contracts import LLMMessage, LLMResponse, LLMToolCall, LLMUsage
from evidence_route.llm.anthropic import (
    _PRICING,
    ANTHROPIC_DEFAULT_EFFORT,
    ANTHROPIC_DEFAULT_MAX_TOKENS,
    ANTHROPIC_DEFAULT_MODEL,
    ANTHROPIC_HTTP_TIMEOUT_SECONDS,
    _build_anthropic_request,
    _convert_messages_to_anthropic,
    _estimate_cost_usd,
    anthropic_cache_params,
)
from evidence_route.llm.base import (
    DEFAULT_DATA_VERSION,
    DEFAULT_MAX_RETRIES,
    DEFAULT_PROMPT_VERSION,
    ClockFn,
    LLMClientError,
    LLMRateLimitError,
    TokenBucketPacer,
    _parse_structured_content,
    _ReplayCachedLLMClient,
    _require_non_empty_str,
)
from evidence_route.llm.replay import ReplayStore, scrub_secrets


class AnthropicLLMClient(_ReplayCachedLLMClient):
    """Claude client via the official ``anthropic`` SDK, with replay cache and pacing.

    Claude models reject sampling parameters, so no ``temperature`` is sent; runs are kept
    comparable by pinning the model and ``effort`` and by recording replies in the replay store.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = ANTHROPIC_DEFAULT_MODEL,
        effort: str = ANTHROPIC_DEFAULT_EFFORT,
        max_tokens: int = ANTHROPIC_DEFAULT_MAX_TOKENS,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        data_version: str = DEFAULT_DATA_VERSION,
        replay_store: ReplayStore | None = None,
        read_replay: bool = True,
        record_replay: bool = True,
        pacer: TokenBucketPacer | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout_seconds: float = ANTHROPIC_HTTP_TIMEOUT_SECONDS,
        client: Any | None = None,
        clock: ClockFn | None = None,
    ) -> None:
        self._api_key = _require_non_empty_str(api_key, "api_key")
        self.model = _require_non_empty_str(model, "model")
        if self.model not in _PRICING:
            warnings.warn(
                f"Model {self.model!r} is not in _PRICING; estimated cost will be None.",
                UserWarning,
                stacklevel=2,
            )
        self.effort = effort
        self.max_tokens = max_tokens
        self.prompt_version = prompt_version
        self.data_version = data_version
        self.replay_store = replay_store
        self.read_replay = bool(read_replay)
        self.record_replay = bool(record_replay)
        self.pacer = pacer
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._clock: ClockFn = clock if clock is not None else time.monotonic
        # Raw assistant content (incl. thinking blocks) keyed by its tool_use ids, so a
        # multi-turn tool loop sends earlier turns back unchanged.
        self._assistant_blocks: dict[tuple[str, ...], list[Any]] = {}
        self.params: dict[str, Any] = anthropic_cache_params(effort=effort, max_tokens=max_tokens)

    def __repr__(self) -> str:
        return (
            f"AnthropicLLMClient(model={self.model!r}, effort={self.effort!r}, "
            f"max_tokens={self.max_tokens}, sampling='provider default')"
        )

    def _on_replay_hit(self, response: LLMResponse, cached: dict[str, Any]) -> None:
        raw_blocks = cached.get("anthropic_content")
        if response.tool_calls and isinstance(raw_blocks, list):
            ids = tuple(tc.id for tc in response.tool_calls)
            self._assistant_blocks[ids] = raw_blocks

    def _sdk_client(self) -> Any:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                api_key=self._api_key,
                max_retries=self.max_retries,
                timeout=self.timeout_seconds,
            )
        return self._client

    def _convert_messages(self, messages: Sequence[LLMMessage]) -> tuple[str, list[dict[str, Any]]]:
        return _convert_messages_to_anthropic(messages, self._assistant_blocks)

    def _build_request(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
    ) -> dict[str, Any]:
        return _build_anthropic_request(
            model=self.model,
            effort=self.effort,
            max_tokens=self.max_tokens,
            messages=messages,
            tools=tools,
            schema=schema,
            assistant_blocks=self._assistant_blocks,
        )

    async def _create(self, request: dict[str, Any]) -> Any:
        if self.pacer is not None:
            await self.pacer.acquire()
        secrets = (self._api_key,)
        try:
            return await self._sdk_client().messages.create(**request)
        except anthropic.RateLimitError as exc:
            raise LLMRateLimitError(
                scrub_secrets(f"Claude rate limit after retries: {exc.message}", secrets=secrets)
            ) from None
        except anthropic.APIStatusError as exc:
            raise LLMClientError(
                scrub_secrets(f"Claude API error {exc.status_code}: {exc.message}", secrets=secrets)
            ) from None
        except anthropic.APIConnectionError as exc:
            raise LLMClientError(
                scrub_secrets(f"Claude connection error: {exc}", secrets=secrets)
            ) from None

    def _to_llm_response(
        self,
        message: Any,
        schema: type[BaseModel] | dict[str, Any] | None,
        latency_ms: int,
    ) -> LLMResponse:
        texts: list[str] = []
        tool_calls: list[LLMToolCall] = []
        if message.stop_reason != "refusal":
            for block in message.content:
                if block.type == "text":
                    texts.append(block.text)
                elif block.type == "tool_use":
                    arguments = block.input if isinstance(block.input, dict) else {}
                    tool_calls.append(
                        LLMToolCall(id=block.id, name=block.name, arguments=arguments)
                    )
        if tool_calls:
            self._assistant_blocks[tuple(tc.id for tc in tool_calls)] = list(message.content)

        content = "".join(texts) if texts else None
        parsed: dict[str, Any] | None = None
        if schema is not None and content is not None:
            try:
                parsed = _parse_structured_content(content, schema, secrets=(self._api_key,))
            except LLMClientError:
                parsed = None

        usage = message.usage
        cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
        cache_write = getattr(usage, "cache_creation_input_tokens", None) or 0
        return LLMResponse(
            content=content,
            parsed=parsed,
            tool_calls=tool_calls,
            usage=LLMUsage(
                tokens_in=usage.input_tokens + cache_read + cache_write,
                tokens_out=usage.output_tokens,
                cost_usd=_estimate_cost_usd(self.model, usage),
            ),
            model=message.model or self.model,
            latency_ms=latency_ms,
        )

    async def _complete_uncached(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
        *,
        cache_key: str,
    ) -> LLMResponse:
        request = self._build_request(messages, tools, schema)
        started = float(self._clock())
        message = await self._create(request)
        latency_ms = self._elapsed_ms(started)
        response = self._to_llm_response(message, schema, latency_ms)

        if self.replay_store is not None and self.record_replay:
            payload: dict[str, Any] = {"response": response.model_dump(mode="json")}
            if response.tool_calls:
                # Thinking blocks must go back unchanged in a tool loop, so keep them for
                # continuations that start from this cached turn.
                payload["anthropic_content"] = [
                    block.model_dump(mode="json", exclude_none=True) for block in message.content
                ]
            self._record_replay_payload(cache_key, payload, secrets=(self._api_key,))
        return response


__all__ = [
    "ANTHROPIC_DEFAULT_EFFORT",
    "ANTHROPIC_DEFAULT_MAX_TOKENS",
    "ANTHROPIC_DEFAULT_MODEL",
    "AnthropicLLMClient",
    "anthropic_cache_params",
]
