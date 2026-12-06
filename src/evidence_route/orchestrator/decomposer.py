"""Query premise extraction and DAG ExecutionPlan decomposer for EvidenceRoute."""

from __future__ import annotations

from collections.abc import Sequence

from evidence_route.contracts import (
    ExecutionPlan,
    LLMClient,
    LLMMessage,
    SpecialistAgentName,
)
from evidence_route.planning.decomposer import (
    _DECOMPOSER_SYSTEM_PROMPT,
    _build_deterministic_plan,
)
from evidence_route.planning.llm_sanitize import (
    _parse_plan_draft,
    _sanitize_llm_plan,
)
from evidence_route.planning.models import (
    BIDimension,
    DecompositionResult,
    ExtractedPremises,
    PaymentMethod,
    _sanitize_untrusted_query,
    _valid_attached_receipt_ids,
)
from evidence_route.planning.periods import (
    _detect_breakdown_dimension as _detect_breakdown_dimension,
)
from evidence_route.planning.periods import (
    _extract_periods as _extract_periods,
)
from evidence_route.planning.periods import (
    _select_comparison_periods as _select_comparison_periods,
)
from evidence_route.planning.premises import extract_premises
from evidence_route.shared.json_utils import (
    is_replay_miss_error,
    serialize_llm_raw_output,
)

_serialize_llm_raw_output = serialize_llm_raw_output


_is_replay_miss_error = is_replay_miss_error


class Decomposer:
    """Decomposes sanitized queries into validated ExecutionPlan DAGs and ExtractedPremises."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    async def decompose(
        self,
        query: str,
        agents: Sequence[SpecialistAgentName],
        *,
        attached_receipt_ids: Sequence[str] = (),
        llm_client: LLMClient | None = None,
    ) -> DecompositionResult:
        """Build an ExecutionPlan DAG and ExtractedPremises from the sanitized query."""
        cleaned = _sanitize_untrusted_query(query)
        premises = extract_premises(query, attached_receipt_ids=attached_receipt_ids)
        deterministic_plan = _build_deterministic_plan(
            cleaned,
            agents,
            attached_receipt_ids,
            premises,
        )

        active_client = llm_client if llm_client is not None else self.llm_client
        if active_client is None or not agents:
            return DecompositionResult(plan=deterministic_plan, premises=premises, usage=None)

        valid_attached = _valid_attached_receipt_ids(attached_receipt_ids)
        attached_label = ", ".join(valid_attached) if valid_attached else "none"
        messages = [
            LLMMessage(role="system", content=_DECOMPOSER_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    f"Sanitized query: {cleaned}\n"
                    f"Authorized agents: {', '.join(agents)}\n"
                    f"Attached receipt IDs: {attached_label}"
                ),
            ),
        ]
        try:
            response = await active_client.complete(
                messages,
                tools=None,
                schema=ExecutionPlan,
            )
        except Exception as exc:
            if _is_replay_miss_error(exc):
                return DecompositionResult(plan=deterministic_plan, premises=premises, usage=None)
            raise

        raw_output_text = _serialize_llm_raw_output(response)
        draft = _parse_plan_draft(response)
        if draft is None:
            return DecompositionResult(
                plan=deterministic_plan,
                premises=premises,
                usage=response.usage,
                raw_output_text=raw_output_text,
            )

        sanitized_plan = _sanitize_llm_plan(
            draft,
            cleaned=cleaned,
            agents=agents,
            attached_receipt_ids=attached_receipt_ids,
            premises=premises,
            fallback=deterministic_plan,
        )
        return DecompositionResult(
            plan=sanitized_plan,
            premises=premises,
            usage=response.usage,
            raw_output_text=raw_output_text,
        )


__all__ = [
    "BIDimension",
    "Decomposer",
    "DecompositionResult",
    "ExtractedPremises",
    "PaymentMethod",
    "extract_premises",
]
