"""Frozen §4 Pydantic v2 data contracts for EvidenceRoute."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

from evidence_route.contracts.dataflow import (
    AGENT_SOURCE_FIELDS,
    AGENT_TARGET_ARGS,
    ArgBinding,
    ContractModel,
    NonEmptyStr,
    QueryScope,
    RuleStep,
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


def _validate_evidence_id(value: str) -> str:
    if not _EVIDENCE_ID_RE.fullmatch(value):
        raise ValueError(f"evidence_id {value!r} must match {EVIDENCE_ID_PATTERN}.")
    return value


def _parse_decimal_or_str(raw: Any, info: ValidationInfo, *, field_label: str) -> Decimal | str:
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


EvidenceId = Annotated[
    str,
    Field(pattern=EVIDENCE_ID_PATTERN),
    AfterValidator(_validate_evidence_id),
]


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
        expected = AGENT_EVIDENCE_PREFIX[self.agent]
        if not self.evidence_id.startswith(expected):
            raise ValueError(f"agent {self.agent!r} needs {expected!r}, got {self.evidence_id!r}.")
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
    bindings: list[ArgBinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subtask(self) -> SubTask:
        if self.subtask_id in self.depends_on:
            raise ValueError(f"SubTask {self.subtask_id!r} cannot depend on itself.")
        allowed = AGENT_TARGET_ARGS[self.agent]
        targets = [b.target_arg for b in self.bindings]
        if any(b.source_subtask_id == self.subtask_id for b in self.bindings):
            raise ValueError(f"SubTask {self.subtask_id!r} cannot bind from itself.")
        if any(t not in allowed for t in targets):
            raise ValueError(f"Agent {self.agent!r} rejects binding target_arg in {targets!r}.")
        if len(targets) != len(set(targets)):
            raise ValueError(f"Duplicate binding target_arg in SubTask {self.subtask_id!r}.")
        has_bounds = any(t == "period_bounds" for t in targets)
        if has_bounds and any(t in ("start", "end") for t in targets):
            raise ValueError(f"SubTask {self.subtask_id!r} mixes period_bounds with start/end.")
        return self


def _step_receipt_lineage(step: RuleStep, by_id: dict[str, SubTask]) -> set[str]:
    stack, seen, receipts = list(step.inputs.values()), set[str](), set[str]()
    while stack:
        if (sid := stack.pop()) in seen:
            continue
        seen.add(sid)
        st = by_id[sid]
        receipts.add(sid) if st.agent == "receipt" else stack.extend(st.depends_on)
    return receipts


class ExecutionPlan(ContractModel):
    """DAG of specialist subtasks plus optional deterministic rule to evaluate."""

    intent: NonEmptyStr
    subtasks: list[SubTask] = Field(default_factory=list)
    rule_id: NonEmptyStr | None = None
    rule_steps: list[RuleStep] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_subtask_dag(self) -> ExecutionPlan:
        by_id: dict[str, SubTask] = {}
        for subtask in self.subtasks:
            if subtask.subtask_id in by_id:
                raise ValueError(f"Duplicate subtask_id {subtask.subtask_id!r} in ExecutionPlan.")
            by_id[subtask.subtask_id] = subtask
        indegree: dict[str, int] = {}
        dependents: dict[str, list[str]] = defaultdict(list)
        for subtask in self.subtasks:
            unique_deps = set(subtask.depends_on)
            for dep in unique_deps:
                if dep not in by_id:
                    raise ValueError(f"{subtask.subtask_id!r} unknown subtask_id {dep!r}.")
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
        self._validate_bindings(by_id)
        self._validate_rule_steps(by_id)
        return self

    def _validate_bindings(self, by_id: dict[str, SubTask]) -> None:
        for st in self.subtasks:
            deps = set(st.depends_on)
            for b in st.bindings:
                if b.source_subtask_id not in deps:
                    raise ValueError(f"Binding source {b.source_subtask_id!r} not in depends_on.")
                src = by_id[b.source_subtask_id]
                if b.source_field not in AGENT_SOURCE_FIELDS[src.agent]:
                    raise ValueError(f"Agent {src.agent!r} cannot emit field {b.source_field!r}.")

    def _validate_rule_steps(self, by_id: dict[str, SubTask]) -> None:
        if not self.rule_steps:
            return
        step_ids = [s.step_id for s in self.rule_steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("Duplicate rule step_id in ExecutionPlan.")
        if self.rule_id is not None and self.rule_id not in {s.rule_id for s in self.rule_steps}:
            raise ValueError(f"ExecutionPlan rule_id {self.rule_id!r} not in rule_steps.")
        for step in self.rule_steps:
            for slot, sid in step.inputs.items():
                target = by_id.get(sid)
                if target is None or target.agent != slot:
                    raise ValueError(f"RuleStep {step.step_id!r} invalid {slot!r} -> {sid!r}.")
            receipts = _step_receipt_lineage(step, by_id)
            if len(receipts) > 1:
                raise ValueError(f"RuleStep {step.step_id!r} mixes receipts: {sorted(receipts)}.")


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
                raise ValueError("FinalResponse status='answered' requires at least 1 claim.")
            if self.clarification_question is not None:
                raise ValueError("FinalResponse status='answered' forbids clarification_question.")
        elif self.status == "needs_clarification":
            if self.clarification_question is None or not self.clarification_question.strip():
                raise ValueError("status='needs_clarification' requires clarification_question.")
            if any(claim.kind == "derived" for claim in self.claims):
                raise ValueError("status='needs_clarification' must not contain derived claims.")
        elif self.status == "abstained":
            if self.claims:
                raise ValueError("FinalResponse status='abstained' must have empty claims.")
            if self.clarification_question is not None:
                raise ValueError("FinalResponse status='abstained' forbids clarification_question.")
        return self


class TraceStep(ContractModel):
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
    mandatory_missing_keys: tuple[NonEmptyStr, ...] = ()
    optional_missing_keys: tuple[NonEmptyStr, ...] = ()
    query_scope: QueryScope = "specific_transaction"
    mismatch_fields: tuple[NonEmptyStr, ...] = ()
    scope_out_of_bounds_reason: str | None = None
    guard_verdict: GuardVerdict = Field(default_factory=GuardVerdict)
    has_verified_claims: bool = False
    budget_exceeded_reason: str | None = None

    @property
    def blocking_missing_keys(self) -> tuple[str, ...]:
        opt = {k.strip() for k in self.optional_missing_keys}
        return tuple(k for k in self.missing_premises if k.strip() not in opt)

    @model_validator(mode="after")
    def _validate_missing_keys(self) -> PolicyInput:
        man = {k.strip() for k in self.mandatory_missing_keys}
        opt = {k.strip() for k in self.optional_missing_keys}
        missing = {k.strip() for k in self.missing_premises}
        if man & opt:
            raise ValueError(f"PolicyInput mandatory/optional keys overlap: {sorted(man & opt)}.")
        if extra := sorted((man | opt) - missing):
            raise ValueError(f"PolicyInput classified keys not in missing_premises: {extra}.")
        if self.query_scope == "general_rule" and self.mandatory_missing_keys:
            raise ValueError("PolicyInput general_rule scope forbids mandatory_missing_keys.")
        return self


class PolicyDecision(ContractModel):
    action: PolicyAction
    reason_code: NonEmptyStr
    clarification_question: str | None = None

    @model_validator(mode="after")
    def _validate_clarification_question(self) -> PolicyDecision:
        if self.action == "clarify":
            if self.clarification_question is None or not self.clarification_question.strip():
                raise ValueError("PolicyDecision action='clarify' needs clarification_question.")
        elif self.clarification_question is not None:
            raise ValueError(f"PolicyDecision action={self.action!r} forbids question.")
        return self
