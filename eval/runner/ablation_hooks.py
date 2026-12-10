"""Ablation decomposer hook and strict offline replay store for M_v3."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from evidence_route.ablation import AblationProfile, resolve_ablation_profile
from evidence_route.contracts import LLMClient, SpecialistAgentName
from evidence_route.llm import ReplayStore
from evidence_route.llm.base import _deserialize_llm_response
from evidence_route.planning import Decomposer, DecompositionResult


class StrictAblationMissError(RuntimeError):
    """Offline ablation LLM miss (name/text avoid is_replay_miss_error tokens)."""


StrictAblationReplayMissError = StrictAblationMissError


class StrictAblationReplayStore:
    def __init__(self, inner: ReplayStore) -> None:
        self.inner, self.llm_requests, self.llm_hits = inner, 0, 0

    def get_llm(self, key: str) -> dict[str, Any]:
        self.llm_requests += 1
        try:
            payload = self.inner.get_llm(key)
        except Exception as exc:
            raise StrictAblationMissError(f"Strict ablation LLM unreadable: {key!r}") from exc
        if not isinstance(payload, dict):
            raise StrictAblationMissError(f"Strict ablation LLM miss: {key!r}")
        try:
            _deserialize_llm_response(payload)
        except Exception as exc:
            raise StrictAblationMissError(f"Strict ablation LLM invalid payload: {key!r}") from exc
        self.llm_hits += 1
        return payload

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class DataflowAblatedDecomposer:
    def __init__(self, inner: Decomposer) -> None:
        self.inner = inner

    async def decompose(
        self, query: str, agents: Sequence[SpecialistAgentName], *,
        attached_receipt_ids: Sequence[str] = (), llm_client: LLMClient | None = None,
    ) -> DecompositionResult:  # fmt: skip
        dc = await self.inner.decompose(
            query, agents, attached_receipt_ids=attached_receipt_ids, llm_client=llm_client
        )
        if dc.plan is None:
            return dc
        return dc.model_copy(update={"plan": dc.plan.model_copy(update={"rule_steps": ()})})

    async def __call__(
        self, query: str, agents: Sequence[SpecialistAgentName],
        attached_receipt_ids: Sequence[str] = (),
    ) -> DecompositionResult:  # fmt: skip
        return await self.decompose(query, agents, attached_receipt_ids=attached_receipt_ids)


def build_ablation_engine_kwargs(
    variant: str, llm_client: LLMClient, ablation: str | AblationProfile | None
) -> dict[str, Any]:
    if variant != "M_v3" or ablation is None:
        return {}
    p = ablation if isinstance(ablation, AblationProfile) else resolve_ablation_profile(ablation)
    kw: dict[str, Any] = {"ablation": p} if p is not None else {}
    if p is not None and not p.enable_dataflow:
        kw["decomposer"] = DataflowAblatedDecomposer(Decomposer(llm_client=llm_client))
    return kw
