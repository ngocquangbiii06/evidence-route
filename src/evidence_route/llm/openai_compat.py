"""Offline ReplayLLMClient and OpenAI-compatible async HTTP LLM client."""

from __future__ import annotations

import inspect
import time
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from pydantic import BaseModel

from evidence_route.contracts import LLMMessage, LLMResponse
from evidence_route.llm.base import (
    DEFAULT_DATA_VERSION,
    DEFAULT_MODEL,
    DEFAULT_PROMPT_VERSION,
    ClockFn,
    FallbackFn,
    ReplayCacheMissError,
    _normalize_client_params,
    _ReplayCachedLLMClient,
    _require_non_empty_str,
    scrub_secrets,
)
from evidence_route.llm.replay import ReplayStore


def _extract_scrubbed_http_error(
    response: httpx.Response,
    *,
    secrets: Sequence[str] = (),
) -> str:
    detail = ""
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, Mapping):
        err_obj = payload.get("error")
        if isinstance(err_obj, Mapping):
            raw_msg = err_obj.get("message") or err_obj.get("code") or ""
            detail = str(raw_msg)
        elif err_obj is not None:
            detail = str(err_obj)
    if not detail:
        detail = response.reason_phrase or "HTTP error"

    cleaned = scrub_secrets(detail, secrets=secrets).strip()
    if len(cleaned) > 240:
        cleaned = cleaned[:237] + "..."
    return f"LLM endpoint returned HTTP {response.status_code}: {cleaned}"


class ReplayLLMClient(_ReplayCachedLLMClient):
    """Offline default LLM client backed exclusively by ReplayStore and optional fallback."""

    def __init__(
        self,
        *,
        replay_store: ReplayStore | None = None,
        model: str = DEFAULT_MODEL,
        params: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        data_version: str = DEFAULT_DATA_VERSION,
        replay_only: bool | None = None,
        record_replay: bool = False,
        fallback_fn: FallbackFn | None = None,
        clock: ClockFn | None = None,
        cache_params: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = _require_non_empty_str(model, "model")
        self.prompt_version = _require_non_empty_str(prompt_version, "prompt_version")
        self.data_version = _require_non_empty_str(data_version, "data_version")
        self.replay_store: ReplayStore = replay_store if replay_store is not None else ReplayStore()
        # cache_params lets the reader use the exact key params of the client that recorded
        # the replies (Claude records without temperature, which it rejects).
        self.params = (
            dict(cache_params)
            if cache_params is not None
            else _normalize_client_params(params, max_tokens=max_tokens)
        )
        self.fallback_fn = fallback_fn
        self.replay_only = (fallback_fn is None) if replay_only is None else bool(replay_only)
        self.read_replay = True
        self.record_replay = bool(record_replay)
        self._clock: ClockFn = clock if clock is not None else time.monotonic

    def __repr__(self) -> str:
        return (
            f"ReplayLLMClient(model={self.model!r}, params={self.params!r}, "
            f"replay_only={self.replay_only})"
        )

    async def _complete_uncached(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
        *,
        cache_key: str,
    ) -> LLMResponse:
        if self.replay_only or self.fallback_fn is None:
            raise ReplayCacheMissError(
                f"LLM replay cache miss for model={self.model!r}, key={cache_key}."
            )

        started = float(self._clock())
        raw_result = self.fallback_fn(messages, tools, schema)
        if inspect.isawaitable(raw_result):
            response = await raw_result
        else:
            response = raw_result
        if not isinstance(response, LLMResponse):
            raise TypeError(
                f"fallback_fn must return an LLMResponse, got {type(response).__name__}."
            )

        elapsed_ms = self._elapsed_ms(started)
        if response.latency_ms == 0 and elapsed_ms > 0:
            response = response.model_copy(update={"latency_ms": elapsed_ms})

        self._record_replay_payload(cache_key, response.model_dump(mode="json"))
        return response
