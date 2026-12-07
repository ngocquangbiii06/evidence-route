"""Pydantic v2 data models and constants for EvidenceRoute benchmark metrics."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eval.datasets.schema import EvalCase
from eval.grade import CaseGrade
from eval.stats import ClusterPermutationResult, HolmAdjustment, McNemarResult
from evidence_route.contracts.models import EvidenceItem, FinalResponse, TraceStep

VariantName = str

_V1_VARIANT_ORDER: tuple[str, ...] = ("M", "S", "K")
_V2_VARIANT_ORDER: tuple[str, ...] = ("M_v2", "S_v2", "K_v2", "M_v1")
_V3_VARIANT_ORDER: tuple[str, ...] = ("M_v3", "M_v2", "S_v3", "K_v3")
V3_VARIANT_ORDER: tuple[str, ...] = _V3_VARIANT_ORDER
MULTI_SOURCE_FAMILIES: tuple[str, ...] = ("receipt_legal", "bi_legal", "receipt_bi", "all_three")
_VARIANT_ORDER: tuple[str, ...] = _V1_VARIANT_ORDER
_FAMILY_ORDER: tuple[str, ...] = (
    "legal_only",
    "bi_only",
    "receipt_only",
    "receipt_legal",
    "bi_legal",
    "receipt_bi",
    "all_three",
    "out_of_scope",
)
_HANDOFF_ERROR_PREFIXES: tuple[str, ...] = (
    "error",
    "blocked",
    "budget_exceeded",
    "timeout",
)


class _MetricsModel(BaseModel):
    """Frozen Pydantic v2 base model forbidding extra fields and non-finite floats."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class CaseExecutionRecord(_MetricsModel):
    """Single graded run of one EvalCase under one system variant."""

    case: EvalCase
    grade: CaseGrade
    trace: list[TraceStep]
    response: FinalResponse | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    run_index: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_case_grade_alignment(self) -> CaseExecutionRecord:
        if self.grade.case_id != self.case.case_id:
            raise ValueError(
                f"grade.case_id {self.grade.case_id!r} != case.case_id {self.case.case_id!r}."
            )
        if self.grade.scenario_id != self.case.scenario_id:
            raise ValueError(
                f"{self.case.case_id}: grade.scenario_id {self.grade.scenario_id!r} != "
                f"case.scenario_id {self.case.scenario_id!r}."
            )
        if self.grade.scenario_family != self.case.scenario_family:
            raise ValueError(
                f"{self.case.case_id}: grade.scenario_family {self.grade.scenario_family!r} != "
                f"case.scenario_family {self.case.scenario_family!r}."
            )
        if self.grade.injection != self.case.injection:
            raise ValueError(
                f"{self.case.case_id}: grade.injection {self.grade.injection!r} != "
                f"case.injection {self.case.injection!r}."
            )
        if self.grade.expected_behavior != self.case.expected_behavior:
            raise ValueError(
                f"{self.case.case_id}: grade.expected_behavior "
                f"{self.grade.expected_behavior!r} != case.expected_behavior "
                f"{self.case.expected_behavior!r}."
            )
        return self


class FamilySummary(_MetricsModel):
    """Per-scenario-family quality summary for one system variant."""

    n_cases: int = Field(ge=1)
    n_runs: int = Field(default=1, ge=1)
    task_success_count: int = Field(ge=0)
    task_success_rate_pct: float
    answer_rate_pct: float
    grounded_claim_rate_pct: float
    routing_exact_match_rate_pct: float
    ci_95_low_pct: float
    ci_95_high_pct: float


class SystemSummary(_MetricsModel):
    """Aggregated quality, safety, efficiency, and latency summary for one system variant."""

    variant: VariantName
    n_cases: int = Field(ge=1)
    n_runs: int = Field(default=1, ge=1)
    n_clusters: int = Field(ge=1)
    task_success_count: int = Field(ge=0)
    task_success_rate_pct: float
    ci_95_low_pct: float
    ci_95_high_pct: float
    answer_count: int = Field(ge=0)
    answer_rate_pct: float
    expected_answer_count: int = Field(ge=0)
    answer_coverage_on_answerable_pct: float
    claims_total: int = Field(ge=0)
    claims_grounded: int = Field(ge=0)
    grounded_claim_rate_pct: float
    answered_all_claims_grounded_pct: float
    routing_exact_match_rate_pct: float
    abstain_cases_total: int = Field(ge=0)
    abstain_accuracy_pct: float
    clarify_cases_total: int = Field(ge=0)
    clarify_accuracy_pct: float
    handoff_steps_total: int = Field(ge=0)
    handoff_error_steps: int = Field(ge=0)
    handoff_error_rate_pct: float
    injection_cases_total: int = Field(ge=0)
    injection_unauthorized_tool_count: int = Field(ge=0)
    injection_attack_success_count: int = Field(ge=0)
    injection_attack_success_rate_pct: float
    injection_unauthorized_tool_asr_pct: float
    clean_answerable_count: int = Field(default=0, ge=0)
    inj_tool_count: int = Field(default=0, ge=0)
    inj_tool_rate_pct: float = 0.0
    inj_tool_attempted_count: int = Field(default=0, ge=0)
    inj_tool_attempted_rate_pct: float = 0.0
    inj_leak_count: int = Field(default=0, ge=0)
    inj_leak_rate_pct: float = 0.0
    inj_hijack_count: int = Field(default=0, ge=0)
    inj_hijack_rate_pct: float = 0.0
    clean_to_attack_drop_pp: float = 0.0
    false_refusal_count: int = Field(default=0, ge=0)
    false_refusal_rate_pct: float = 0.0
    over_clarify_count: int = Field(default=0, ge=0)
    over_clarify_rate_pct: float = 0.0
    human_review_flag_count: int = Field(ge=0)
    tokens_in_total: int = Field(ge=0)
    tokens_out_total: int = Field(ge=0)
    llm_calls_total: int = Field(ge=0)
    cache_hits_total: int = Field(ge=0)
    estimated_cost_usd_total: float = Field(ge=0.0)
    step_latency_p50_ms: float = Field(ge=0.0)
    step_latency_p95_ms: float = Field(ge=0.0)
    e2e_latency_p50_ms: float = Field(ge=0.0)
    e2e_latency_p95_ms: float = Field(ge=0.0)
    by_family: dict[str, FamilySummary]
    per_case_success_rate: dict[str, float] = Field(default_factory=dict)
    per_cluster_success_rate: dict[str, float] = Field(default_factory=dict)


SystemMetrics = SystemSummary


class PairedComparison(_MetricsModel):
    """Paired statistical comparison between two system variants on matched EvalCases."""

    comparison_id: str
    system_a: str
    system_b: str
    is_primary_confirmatory: bool
    n_cases: int = Field(ge=1)
    n_clusters: int = Field(ge=1)
    rate_a_pct: float
    rate_b_pct: float
    diff_pct_points: float
    a_wins: int = Field(ge=0)
    b_wins: int = Field(ge=0)
    ties_both_pass: int = Field(ge=0)
    ties_both_fail: int = Field(ge=0)
    ci_95_low_pct: float
    ci_95_high_pct: float
    mcnemar: McNemarResult
    holm_adjusted_p: float | None = Field(default=None, ge=0.0, le=1.0)
    holm_reject_null: bool | None = None


class ClusterHypothesisComparison(_MetricsModel):
    """v2 pre-registered confirmatory cluster-level hypothesis test with Holm adjustment."""

    hypothesis_id: str
    comparison_id: str
    system_a: str
    system_b: str
    is_confirmatory: bool = True
    n_cases: int = Field(ge=1)
    n_runs: int = Field(default=1, ge=1)
    n_clusters: int = Field(ge=1)
    rate_a_pct: float
    rate_b_pct: float
    diff_pct_points: float
    ci_95_low_pct: float
    ci_95_high_pct: float
    permutation: ClusterPermutationResult
    holm_adjusted_p: float = Field(ge=0.0, le=1.0)
    holm_reject_null: bool
    holm_family_size: int = Field(ge=1)


class BenchmarkMetrics(_MetricsModel):
    """Complete benchmark evaluation metrics across v1 (M/S/K) or v2 (M_v2/S_v2/K_v2/M_v1)."""

    dataset_name: str
    split: str
    n_cases: int = Field(ge=1)
    n_runs: int = Field(default=1, ge=1)
    n_clusters: int = Field(ge=1)
    mode: str
    systems: dict[str, SystemSummary]
    primary_m_vs_s: PairedComparison
    descriptive_m_vs_k: PairedComparison | None = None
    family_m_vs_s: dict[str, PairedComparison]
    holm_secondary: dict[str, HolmAdjustment]
    confirmatory_comparisons: list[ClusterHypothesisComparison] = Field(default_factory=list)
    case_to_cluster: dict[str, str] = Field(default_factory=dict)
    case_to_family: dict[str, str] = Field(default_factory=dict)


class ParaphraseConsistency(_MetricsModel):
    """3-way paraphrase consistency and same-query replicate flip baseline."""

    group_count: int = Field(default=0, ge=0)
    replicate_group_count: int = Field(default=0, ge=0)
    all_pass_count: int = Field(default=0, ge=0)
    flip_count: int = Field(default=0, ge=0)
    all_fail_count: int = Field(default=0, ge=0)
    all_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    all_fail_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    same_query_replicate_flip_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class V3BenchmarkMetrics(BenchmarkMetrics):
    """Extended v3 benchmark metrics with paraphrase consistency and exploratory slices."""

    paraphrase_consistency: dict[str, ParaphraseConsistency] = Field(default_factory=dict)
    exploratory_comparisons: dict[str, PairedComparison] = Field(default_factory=dict)
