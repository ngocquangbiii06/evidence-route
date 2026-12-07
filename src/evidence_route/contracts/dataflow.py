"""Closed dataflow and premise-requirement contracts for EvidenceRoute v3."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Literal, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    model_validator,
)

ReceiptBindingField = Literal[
    "payment_method", "issued_date", "issued_month", "issued_year", "currency"
]
BIBindingField = Literal["bi_period_start", "bi_period_end"]
BindingSourceField = ReceiptBindingField | BIBindingField
BindingTransform = Literal[
    "identity",
    "to_bi_channel",
    "month_bounds",
    "year_bounds",
    "prior_calendar_year_bounds",
    "to_legal_rule_topic",
]
BindingTargetArg = Literal[
    "start", "end", "period_bounds", "filters.Channel", "query", "rule_topic"
]
RuleInputSlot = Literal["receipt", "bi", "legal"]
KnownRuleId = Literal[
    "ewallet_monthly_limit", "dpl_cross_border_penalty_cap", "receipt_to_segment_revenue_ratio"
]
QueryScope = Literal["general_rule", "specific_transaction"]
PremiseRequirementKind = Literal["mandatory", "optional"]

_DATE_T = frozenset({"start", "end"})
_BOUNDS_T = _DATE_T | {"period_bounds"}
_BI_T = _BOUNDS_T | {"filters.Channel"}
_LEGAL_T = frozenset({"query", "rule_topic"})
_YEAR_F = frozenset({"issued_date", "issued_month", "issued_year"})
_TRANSFORM_COMPAT: dict[BindingTransform, tuple[frozenset[str], frozenset[str]]] = {
    "identity": (frozenset({"issued_date", "bi_period_start", "bi_period_end"}), _DATE_T),
    "month_bounds": (frozenset({"issued_date", "issued_month"}), _BOUNDS_T),
    "year_bounds": (_YEAR_F, _BOUNDS_T),
    "prior_calendar_year_bounds": (_YEAR_F, _BOUNDS_T),
    "to_bi_channel": (frozenset({"payment_method"}), frozenset({"filters.Channel"})),
    "to_legal_rule_topic": (frozenset({"payment_method", "currency"}), _LEGAL_T),
}
_R_F, _B_F = frozenset(get_args(ReceiptBindingField)), frozenset(get_args(BIBindingField))
AGENT_SOURCE_FIELDS = {"receipt": _R_F, "bi": _B_F, "legal": frozenset[str]()}
AGENT_TARGET_ARGS = {"receipt": frozenset[str](), "bi": _BI_T, "legal": _LEGAL_T}


def _validate_non_empty_str(value: str) -> str:
    if not value.strip():
        raise ValueError("Value must be a non-empty string.")
    return value


NonEmptyStr = Annotated[str, Field(min_length=1), AfterValidator(_validate_non_empty_str)]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArgBinding(ContractModel):
    target_arg: BindingTargetArg
    source_subtask_id: NonEmptyStr
    source_field: BindingSourceField
    transform: BindingTransform = "identity"

    @model_validator(mode="after")
    def _validate_compatibility(self) -> ArgBinding:
        sources, targets = _TRANSFORM_COMPAT[self.transform]
        if self.source_field not in sources or self.target_arg not in targets:
            raise ValueError(f"Bad {self.source_field}/{self.transform}/{self.target_arg}.")
        return self


class RuleStep(ContractModel):
    step_id: NonEmptyStr
    rule_id: KnownRuleId
    inputs: Mapping[RuleInputSlot, NonEmptyStr] = Field(min_length=1)

    @model_validator(mode="after")
    def _freeze_inputs(self) -> RuleStep:
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        return self

    @field_serializer("inputs")
    def _serialize_inputs(self, value: Mapping[RuleInputSlot, str]) -> dict[RuleInputSlot, str]:
        return dict(value)


class PremiseNeed(ContractModel):
    key: NonEmptyStr
    requirement: PremiseRequirementKind = "mandatory"
    rule_id: NonEmptyStr | None = None
    step_id: NonEmptyStr | None = None
