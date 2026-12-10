"""Offline ReplayLLMClient and OpenAI-compatible async HTTP LLM client."""

from __future__ import annotations

import inspect
import time
from collections.abc import Mapping, Sequence
from typing import Any

import anyio
import httpx
from pydantic import BaseModel

from evidence_route.contracts import LLMMessage, LLMResponse
from evidence_route.llm import base as _base
from evidence_route.llm.base import (
    LLMClientError,
    LLMRateLimitError,
    ReplayCacheMissError,
    TokenBucketPacer,
    _ReplayCachedLLMClient,
)
from evidence_route.llm.openai_parsers import (
    _parse_openai_response,
    _serialize_message_for_api,
)
from evidence_route.llm.replay import ReplayStore, scrub_secrets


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
            code = str(err_obj.get("code") or err_obj.get("type") or "").strip()
            msg = str(err_obj.get("message") or "").strip()
            detail = f"{code}: {msg}" if (code and msg and code != msg) else (msg or code)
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
        model: str = _base.DEFAULT_MODEL,
        params: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        prompt_version: str = _base.DEFAULT_PROMPT_VERSION,
        data_version: str = _base.DEFAULT_DATA_VERSION,
        replay_only: bool | None = None,
        record_replay: bool = False,
        fallback_fn: _base.FallbackFn | None = None,
        clock: _base.ClockFn | None = None,
        cache_params: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = _base._require_non_empty_str(model, "model")
        self.prompt_version = _base._require_non_empty_str(prompt_version, "prompt_version")
        self.data_version = _base._require_non_empty_str(data_version, "data_version")
        self.replay_store: ReplayStore = replay_store if replay_store is not None else ReplayStore()
        # cache_params lets the reader use the exact key params of the client that recorded
        # the replies (Claude records without temperature, which it rejects).
        self.params = (
            dict(cache_params)
            if cache_params is not None
            else _base._normalize_client_params(params, max_tokens=max_tokens)
        )
        self.fallback_fn = fallback_fn
        self.replay_only = (fallback_fn is None) if replay_only is None else bool(replay_only)
        self.read_replay = True
        self.record_replay = bool(record_replay)
        self._clock: _base.ClockFn = clock if clock is not None else time.monotonic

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


class OpenAICompatLLMClient(_ReplayCachedLLMClient):
    """OpenAI-compatible async HTTP client with replay cache, pacing, and locked temperature=0."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = _base.DEFAULT_MODEL,
        base_url: str = _base.DEFAULT_BASE_URL,
        params: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        prompt_version: str = _base.DEFAULT_PROMPT_VERSION,
        data_version: str = _base.DEFAULT_DATA_VERSION,
        replay_store: ReplayStore | None = None,
        read_replay: bool = True,
        record_replay: bool = True,
        pacer: TokenBucketPacer | None = None,
        max_retries: int = _base.DEFAULT_MAX_RETRIES,
        retry_backoff_base_seconds: float = 0.5,
        max_retry_delay_seconds: float = 60.0,
        timeout_seconds: float = _base.DEFAULT_HTTP_TIMEOUT_SECONDS,
        trust_env: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
        http_client: httpx.AsyncClient | None = None,
        clock: _base.ClockFn | None = None,
        sleep: _base.SleepFn | None = None,
    ) -> None:
        self._api_key = _base._require_non_empty_str(api_key, "api_key")
        self.model = _base._require_non_empty_str(model, "model")
        self.prompt_version = _base._require_non_empty_str(prompt_version, "prompt_version")
        self.data_version = _base._require_non_empty_str(data_version, "data_version")
        cleaned_url = _base._require_non_empty_str(base_url, "base_url").rstrip("/")
        if not cleaned_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        self.timeout_seconds = _base._require_positive_finite(timeout_seconds, "timeout_seconds")

        self.base_url = cleaned_url
        self.params = _base._normalize_client_params(params, max_tokens=max_tokens)
        self.replay_store = replay_store
        self.read_replay = bool(read_replay)
        self.record_replay = bool(record_replay)
        self.pacer = pacer
        self.max_retries = max_retries
        self.retry_backoff_base_seconds = max(0.0, float(retry_backoff_base_seconds))
        self.max_retry_delay_seconds = max(0.0, float(max_retry_delay_seconds))
        self._trust_env = bool(trust_env)
        self._transport = transport
        self._external_http_client = http_client
        self._managed_http_client: httpx.AsyncClient | None = None
        self._clock: _base.ClockFn = (
            clock if clock is not None else (pacer.clock if pacer is not None else time.monotonic)
        )
        self._sleep: _base.SleepFn = (
            sleep if sleep is not None else (pacer.sleep if pacer is not None else anyio.sleep)
        )

    def __repr__(self) -> str:
        return (
            f"OpenAICompatLLMClient(model={self.model!r}, base_url={self.base_url!r}, "
            f"temperature={self.params['temperature']!r})"
        )

    async def __aenter__(self) -> OpenAICompatLLMClient:
        if self._external_http_client is None and self._managed_http_client is None:
            self._managed_http_client = httpx.AsyncClient(
                transport=self._transport,
                timeout=self.timeout_seconds,
                trust_env=self._trust_env,
            )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._managed_http_client is not None:
            await self._managed_http_client.aclose()
            self._managed_http_client = None

    def _build_request_payload(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        for key, value in self.params.items():
            if key in {"model", "messages", "tools", "response_format"}:
                continue
            payload[key] = value
        payload["model"] = self.model
        payload["messages"] = [_serialize_message_for_api(msg) for msg in messages]
        # Always force temperature=0.0 in outbound payload (§5).
        payload["temperature"] = _base.LOCKED_TEMPERATURE

        if tools:
            payload["tools"] = [dict(tool) for tool in tools]

        schema_spec = _base._normalize_schema(schema)
        if schema_spec is not None:
            schema_name, schema_dict = schema_spec
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema_dict,
                    "strict": True,
                },
            }
        return payload

    async def _post_with_retries(
        self,
        http_client: httpx.AsyncClient,
        payload: dict[str, Any],
    ) -> httpx.Response:
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        secrets = (self._api_key,)

        for attempt in range(self.max_retries + 1):
            if self.pacer is not None:
                await self.pacer.acquire()
            try:
                response = await http_client.post(endpoint, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                raise LLMClientError(
                    scrub_secrets(
                        f"HTTP transport error calling LLM endpoint ({type(exc).__name__}): {exc}",
                        secrets=secrets,
                    )
                ) from None

            if response.status_code in _base.RETRYABLE_STATUS_CODES:
                error_msg = _extract_scrubbed_http_error(response, secrets=secrets)
                if (
                    response.status_code == 429
                    and error_msg.partition(": ")[2].partition(":")[0] == "insufficient_quota"
                ):
                    raise LLMClientError(error_msg)
                if attempt >= self.max_retries:
                    if response.status_code == 429:
                        raise LLMRateLimitError(
                            f"{error_msg} (exhausted {self.max_retries} retries)"
                        )
                    raise LLMClientError(f"{error_msg} (exhausted {self.max_retries} retries)")

                retry_after = _base.parse_retry_after(
                    response.headers.get("retry-after"),
                    max_delay_seconds=self.max_retry_delay_seconds,
                )
                if retry_after is not None:
                    delay = retry_after
                else:
                    delay = min(
                        self.retry_backoff_base_seconds * (2**attempt),
                        self.max_retry_delay_seconds,
                    )
                await self._sleep(delay)
                continue

            if response.status_code < 200 or response.status_code >= 300:
                raise LLMClientError(_extract_scrubbed_http_error(response, secrets=secrets))

            return response

        raise LLMClientError("LLM request failed after exhausting retries.")

    async def _complete_uncached(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None,
        schema: type[BaseModel] | dict[str, Any] | None,
        *,
        cache_key: str,
    ) -> LLMResponse:
        payload = self._build_request_payload(messages, tools=tools, schema=schema)
        started = float(self._clock())

        client = self._external_http_client or self._managed_http_client
        if client is not None:
            http_response = await self._post_with_retries(client, payload)
        else:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=self.timeout_seconds,
                trust_env=self._trust_env,
            ) as ephemeral_client:
                http_response = await self._post_with_retries(ephemeral_client, payload)

        latency_ms = self._elapsed_ms(started)
        secrets = (self._api_key,)

        try:
            body = http_response.json()
        except ValueError:
            raise LLMClientError("LLM endpoint returned invalid JSON payload.") from None
        if not isinstance(body, Mapping):
            raise LLMClientError("LLM endpoint returned non-object JSON payload.")

        llm_response = _parse_openai_response(
            body,
            default_model=self.model,
            schema=schema,
            latency_ms=latency_ms,
            secrets=secrets,
        )
        self._record_replay_payload(
            cache_key,
            llm_response.model_dump(mode="json"),
            secrets=secrets,
        )
        return llm_response
