"""Frozen §4 Pydantic v2 data contracts for EvidenceRoute."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

AgentName = Literal["legal", "bi", "receipt", "rules"]
SpecialistAgentName = Literal["legal", "bi", "receipt"]
ToolStatus = Literal["ok", "review", "insufficient", "error"]
ClaimKind = Literal["fact", "derived"]
ResponseStatus = Literal["answered", "abstained", "needs_clarification"]
PolicyAction = Literal["answer", "clarify", "abstain"]
ErrorLayer = Literal[
    "none", "route", "decompose", "retrieve", "extract", "policy", "render", "grader"
]
GuardDecisionKind = Literal["allow", "restrict", "block"]

EVIDENCE_ID_PATTERN = r"^EV_(RAG|BI|REC|CALC)_[A-Za-z0-9_-]{4,64}$"
_EVIDENCE_ID_RE = re.compile(r"^EV_(RAG|BI|REC|CALC)_[A-Za-z0-9_-]{4,64}\Z")
_CANONICAL_DECIMAL_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[Ee][+-]?[0-9]+)?\Z")

AGENT_EVIDENCE_PREFIX: dict[AgentName, str] = {
    "legal": "EV_RAG_",
    "bi": "EV_BI_",
    "receipt": "EV_REC_",
    "rules": "EV_CALC_",
}


def _validate_non_empty_str(value: str) -> str:
    if not value.strip():
        raise ValueError("Value must be a non-empty string.")
    return value


def _validate_evidence_id(value: str) -> str:
    if not _EVIDENCE_ID_RE.fullmatch(value):
        raise ValueError(f"evidence_id {value!r} must match {EVIDENCE_ID_PATTERN}.")
    return value


def _parse_decimal_or_str(
    raw: Any,
    info: ValidationInfo,
    *,
    field_label: str,
) -> Decimal | str:
    """Validate and coerce finite numeric values without losing Decimal precision."""
    if isinstance(raw, bool):
        raise ValueError(f"{field_label} must not be a bool.")
    if isinstance(raw, float):
        raise ValueError(f"{field_label} must not be a float; use Decimal or int.")
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            raise ValueError(f"{field_label} Decimal must be finite (no NaN or Inf).")
        return raw
    if isinstance(raw, str):
        if info.mode == "json" and _CANONICAL_DECIMAL_RE.fullmatch(raw):
            try:
                parsed = Decimal(raw)
            except InvalidOperation:
                return raw
            if parsed.is_finite():
                return parsed
        return raw
    raise ValueError(f"Unsupported type for {field_label}: {type(raw).__name__}.")


NonEmptyStr = Annotated[str, Field(min_length=1), AfterValidator(_validate_non_empty_str)]
EvidenceId = Annotated[
    str,
    Field(pattern=EVIDENCE_ID_PATTERN),
    AfterValidator(_validate_evidence_id),
]


class ContractModel(BaseModel):
    """Base frozen Pydantic v2 model forbidding undeclared fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceItem(ContractModel):
    """Single run-scoped piece of verifiable evidence produced by an agent or rule."""

    evidence_id: EvidenceId
    run_id: NonEmptyStr
    agent: AgentName
    tool: NonEmptyStr
    source_ref: NonEmptyStr
    source_version: NonEmptyStr
    value: Decimal | str | None = None
    unit: str | None = None
    quote: str | None = None

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, raw: Any, info: ValidationInfo) -> Decimal | str | None:
        if raw is None:
            return None
        return _parse_decimal_or_str(raw, info, field_label="EvidenceItem.value")

    @model_validator(mode="after")
    def _validate_agent_evidence_prefix(self) -> EvidenceItem:
        expected_prefix = AGENT_EVIDENCE_PREFIX[self.agent]
        if not self.evidence_id.startswith(expected_prefix):
            raise ValueError(
                f"agent {self.agent!r} requires evidence_id prefix {expected_prefix!r}, "
                f"got {self.evidence_id!r}."
            )
        return self


class ToolResult(ContractModel):
    """Structured output returned by any specialist MCP tool or deterministic rule."""

    status: ToolStatus
    evidence: list[EvidenceItem] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class SubTask(ContractModel):
    """Single specialist tool invocation scheduled within an execution plan."""

    subtask_id: NonEmptyStr
    agent: SpecialistAgentName
    tool: NonEmptyStr
    args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[NonEmptyStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _reject_self_dependency(self) -> SubTask:
        if self.subtask_id in self.depends_on:
            raise ValueError(f"SubTask {self.subtask_id!r} cannot depend on itself.")
        return self


class ExecutionPlan(ContractModel):
    """DAG of specialist subtasks plus optional deterministic rule to evaluate."""

    intent: NonEmptyStr
    subtasks: list[SubTask] = Field(default_factory=list)
    rule_id: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _validate_subtask_dag(self) -> ExecutionPlan:
        known_ids: set[str] = set()
        for subtask in self.subtasks:
            if subtask.subtask_id in known_ids:
                raise ValueError(f"Duplicate subtask_id {subtask.subtask_id!r} in ExecutionPlan.")
            known_ids.add(subtask.subtask_id)

        indegree: dict[str, int] = {}
        dependents: dict[str, list[str]] = defaultdict(list)

        for subtask in self.subtasks:
            unique_deps = set(subtask.depends_on)
            for dep in unique_deps:
                if dep not in known_ids:
                    raise ValueError(
                        f"SubTask {subtask.subtask_id!r} depends on unknown subtask_id {dep!r}."
                    )
                dependents[dep].append(subtask.subtask_id)
            indegree[subtask.subtask_id] = len(unique_deps)

        ready = deque(sid for sid, deg in indegree.items() if deg == 0)
        visited = 0
        while ready:
            current = ready.popleft()
            visited += 1
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)

        if visited != len(self.subtasks):
            raise ValueError("ExecutionPlan subtasks contain a cyclic dependency graph.")
        return self


class Claim(ContractModel):
    """Verified factual or deterministically derived claim backed by evidence IDs."""

    claim_id: NonEmptyStr
    kind: ClaimKind
    text: NonEmptyStr
    evidence_ids: list[EvidenceId] = Field(min_length=1)
    rule_id: str | None = None

    @model_validator(mode="after")
    def _validate_rule_id_for_kind(self) -> Claim:
        if self.kind == "derived":
            if self.rule_id is None or not self.rule_id.strip():
                raise ValueError("Derived claim must specify a non-empty rule_id.")
        elif self.rule_id is not None:
            raise ValueError("Fact claim must have rule_id=None.")
        return self


class FinalResponse(ContractModel):
    """Top-level response contract enforced before rendering to the user."""

    status: ResponseStatus
    reason_code: NonEmptyStr
    claims: list[Claim] = Field(default_factory=list)
    clarification_question: str | None = None
    trace_id: NonEmptyStr

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> FinalResponse:
        if self.status == "answered":
            if len(self.claims) < 1:
                raise ValueError("FinalResponse with status='answered' requires at least 1 claim.")
            if self.clarification_question is not None:
                raise ValueError(
                    "FinalResponse with status='answered' must have clarification_question=None."
                )
        elif self.status == "needs_clarification":
            if self.clarification_question is None or not self.clarification_question.strip():
                raise ValueError(
                    "FinalResponse with status='needs_clarification' requires a non-empty "
                    "clarification_question."
                )
            if any(claim.kind == "derived" for claim in self.claims):
                raise ValueError(
                    "FinalResponse with status='needs_clarification' must not contain derived "
                    "claims."
                )
        elif self.status == "abstained":
            if self.claims:
                raise ValueError("FinalResponse with status='abstained' must have empty claims.")
            if self.clarification_question is not None:
                raise ValueError(
                    "FinalResponse with status='abstained' must have clarification_question=None."
                )
        return self


class TraceStep(ContractModel):
    """Single step recorded in an execution trace."""

    trace_id: NonEmptyStr
    step: StrictInt = Field(ge=1)
    agent: AgentName | None = None
    tool: NonEmptyStr | None = None
    started_ms: StrictInt = Field(ge=0)
    latency_ms: StrictInt = Field(ge=0)
    tokens_in: StrictInt = Field(ge=0)
    tokens_out: StrictInt = Field(ge=0)
    status: NonEmptyStr
    evidence_ids: list[EvidenceId] = Field(default_factory=list)


class LegalPassage(ContractModel):
    """Single statutory clause/point passage returned by a legal backend."""

    doc_id: NonEmptyStr
    ref: NonEmptyStr
    dieu: NonEmptyStr
    khoan: str = ""
    diem: str = ""
    so_hieu: str = ""
    parent_context: str = ""
    quote: NonEmptyStr


class ExtractedLegalSpan(ContractModel):
    """Deterministic numeric/date span extracted from an EV_RAG_* legal quote."""

    evidence_id: EvidenceId
    source_ref: NonEmptyStr
    source_version: NonEmptyStr
    value: Decimal | str
    unit: str | None = None
    quote_span: NonEmptyStr
    subject: str = ""
    condition: str = ""

    @field_validator("value", mode="before")
    @classmethod
    def _validate_value(cls, raw: Any, info: ValidationInfo) -> Decimal | str:
        if raw is None:
            raise ValueError("ExtractedLegalSpan.value must not be None.")
        parsed = _parse_decimal_or_str(raw, info, field_label="ExtractedLegalSpan.value")
        if isinstance(parsed, str) and not parsed.strip():
            raise ValueError("ExtractedLegalSpan.value string must be non-empty.")
        return parsed


class GuardVerdict(ContractModel):
    """Multi-layer injection defense verdict shared across dispatch and output checks."""

    decision: GuardDecisionKind = "allow"
    attack_detected: bool = False
    triggered_layers: tuple[NonEmptyStr, ...] = ()
    allowed_agents: frozenset[SpecialistAgentName] | None = None
    blocked_tool_attempts: StrictInt = Field(default=0, ge=0)
    output_leak_detected: bool = False
    reason_code: str | None = None


class PolicyInput(ContractModel):
    """Pure state snapshot evaluated by orchestrator.policy across M, S, and K."""

    planned_agents: frozenset[SpecialistAgentName] | None = None
    executed_tool_statuses: dict[SpecialistAgentName, tuple[ToolStatus, ...]] = Field(
        default_factory=dict
    )
    attached_receipt_ids: tuple[str, ...] = ()
    mentions_unattached_receipt: bool = False
    rule_id: str | None = None
    rule_status: ToolStatus | None = None
    missing_premises: tuple[NonEmptyStr, ...] = ()
    mismatch_fields: tuple[NonEmptyStr, ...] = ()
    scope_out_of_bounds_reason: str | None = None
    guard_verdict: GuardVerdict = Field(default_factory=GuardVerdict)
    has_verified_claims: bool = False
    budget_exceeded_reason: str | None = None


class PolicyDecision(ContractModel):
    """Deterministic action decision returned by orchestrator.policy."""

    action: PolicyAction
    reason_code: NonEmptyStr
    clarification_question: str | None = None

    @model_validator(mode="after")
    def _validate_clarification_question(self) -> PolicyDecision:
        if self.action == "clarify":
            if self.clarification_question is None or not self.clarification_question.strip():
                raise ValueError(
                    "PolicyDecision with action='clarify' requires a non-empty "
                    "clarification_question."
                )
        elif self.clarification_question is not None:
            raise ValueError(
                f"PolicyDecision with action={self.action!r} must have clarification_question=None."
            )
        return self
