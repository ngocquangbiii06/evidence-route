"""Frozen LLM data models and async LLMClient protocol for EvidenceRoute."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, StrictBool, StrictInt

from evidence_route.contracts.models import ContractModel, NonEmptyStr

MessageRole = Literal["system", "user", "assistant", "tool"]


class LLMToolCall(ContractModel):
    """Structured tool call returned by an LLM."""

    id: NonEmptyStr
    name: NonEmptyStr
    arguments: dict[str, Any]


class LLMMessage(ContractModel):
    """Single message sent to an OpenAI-compatible LLM client."""

    role: MessageRole
    content: str = ""
    name: NonEmptyStr | None = None
    tool_call_id: NonEmptyStr | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)


class LLMUsage(ContractModel):
    """Token and optional cost accounting for a single LLM completion."""

    tokens_in: StrictInt = Field(ge=0)
    tokens_out: StrictInt = Field(ge=0)
    cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))


class LLMResponse(ContractModel):
    """Normalized completion payload shared by live, cached, and replay LLM clients."""

    content: str | None = None
    parsed: dict[str, Any] | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    usage: LLMUsage
    model: NonEmptyStr
    cache_hit: StrictBool = False
    latency_ms: StrictInt = Field(default=0, ge=0)


@runtime_checkable
class LLMClient(Protocol):
    """Unified async interface implemented by live, cached, and replay LLM clients."""

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> LLMResponse: ...
