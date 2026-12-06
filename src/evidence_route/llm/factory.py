"""LLM provider resolution and default client factory."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import httpx

from evidence_route.contracts import LLMClient
from evidence_route.llm.anthropic import (
    ANTHROPIC_DEFAULT_EFFORT,
    ANTHROPIC_DEFAULT_MAX_TOKENS,
    ANTHROPIC_DEFAULT_MODEL,
    AnthropicLLMClient,
    anthropic_cache_params,
)
from evidence_route.llm.base import (
    DEFAULT_BASE_URL,
    DEFAULT_DATA_VERSION,
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MODEL,
    DEFAULT_PROMPT_VERSION,
    FallbackFn,
    TokenBucketPacer,
)
from evidence_route.llm.openai_compat import OpenAICompatLLMClient, ReplayLLMClient
from evidence_route.llm.replay import ReplayStore


def resolve_llm_provider(model: str | None, environ: Mapping[str, str]) -> str:
    """Pick ``anthropic`` or ``openai`` from ``LLM_PROVIDER`` or the model name."""
    explicit = environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit in {"anthropic", "openai"}:
        return explicit
    if explicit:
        raise ValueError(
            f"Unsupported LLM_PROVIDER {explicit!r}; expected 'anthropic' or 'openai'."
        )
    return "anthropic" if (model or "").strip().startswith("claude-") else "openai"


def resolve_llm_api_key(provider: str, environ: Mapping[str, str]) -> str:
    """Read the API key for ``provider`` from the environment (empty string when unset)."""
    name = "ANTHROPIC_API_KEY" if provider == "anthropic" else "LLM_API_KEY"
    return environ.get(name, "").strip()


def _resolve_mode(mode: str | None, env: Mapping[str, str]) -> str:
    raw_mode = mode if mode is not None else env.get("EVIDENCE_ROUTE_MODE", "offline")
    effective_mode = raw_mode.strip().lower() or "offline"
    if effective_mode not in {"offline", "live"}:
        raise ValueError(
            f"Unsupported EVIDENCE_ROUTE_MODE {raw_mode!r}; expected 'offline' or 'live'."
        )
    return effective_mode


def _resolve_anthropic_settings(
    params: Mapping[str, Any] | None,
    max_tokens: int | None,
) -> tuple[str, int, dict[str, Any]]:
    effort = str((params or {}).get("effort") or ANTHROPIC_DEFAULT_EFFORT)
    resolved_max_tokens = max_tokens if max_tokens is not None else ANTHROPIC_DEFAULT_MAX_TOKENS
    cache_params = anthropic_cache_params(effort=effort, max_tokens=resolved_max_tokens)
    return effort, resolved_max_tokens, cache_params


def build_default_llm_client(
    *,
    mode: str | None = None,
    replay_store: ReplayStore | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    params: Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    data_version: str = DEFAULT_DATA_VERSION,
    replay_only: bool | None = None,
    read_replay: bool = True,
    record_replay: bool | None = None,
    fallback_fn: FallbackFn | None = None,
    pacer: TokenBucketPacer | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
    environ: Mapping[str, str] | None = None,
) -> LLMClient:
    """Build the default LLMClient from ``EVIDENCE_ROUTE_MODE`` (offline replay by default)."""
    env = environ if environ is not None else os.environ
    effective_mode = _resolve_mode(mode, env)
    resolved_store = replay_store if replay_store is not None else ReplayStore()
    provider = resolve_llm_provider(model or env.get("LLM_MODEL"), env)
    default_model = ANTHROPIC_DEFAULT_MODEL if provider == "anthropic" else DEFAULT_MODEL
    resolved_model = (model or env.get("LLM_MODEL") or default_model).strip()
    resolved_api_key = (
        api_key if api_key is not None else resolve_llm_api_key(provider, env)
    ).strip()

    anthropic_cache: dict[str, Any] | None = None
    anthropic_effort, anthropic_max_tokens = "", 0
    if provider == "anthropic":
        anthropic_effort, anthropic_max_tokens, anthropic_cache = _resolve_anthropic_settings(
            params, max_tokens
        )

    if effective_mode == "live" and resolved_api_key:
        shared: dict[str, Any] = {
            "api_key": resolved_api_key,
            "model": resolved_model,
            "prompt_version": prompt_version,
            "data_version": data_version,
            "replay_store": resolved_store,
            "read_replay": bool(read_replay),
            "record_replay": True if record_replay is None else record_replay,
            "pacer": pacer if pacer is not None else TokenBucketPacer(),
            "max_retries": max_retries,
        }
        if provider == "anthropic":
            return AnthropicLLMClient(
                effort=anthropic_effort, max_tokens=anthropic_max_tokens, **shared
            )
        resolved_base_url = (base_url or env.get("LLM_BASE_URL") or DEFAULT_BASE_URL).strip()
        return OpenAICompatLLMClient(
            base_url=resolved_base_url,
            params=params,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            transport=transport,
            **shared,
        )

    return ReplayLLMClient(
        replay_store=resolved_store,
        model=resolved_model,
        params=params,
        max_tokens=max_tokens,
        prompt_version=prompt_version,
        data_version=data_version,
        replay_only=replay_only,
        record_replay=False if record_replay is None else record_replay,
        fallback_fn=fallback_fn,
        cache_params=anthropic_cache,
    )
