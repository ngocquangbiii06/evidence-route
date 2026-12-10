"""Configuration, variant validation, and result bundle models for the eval runner."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from eval.grade import RubricVersion
from eval.metrics import (
    BenchmarkMetrics,
    CaseExecutionRecord,
    V3BenchmarkMetrics,
    VariantName,
)
from evidence_route.ablation import AblationArm
from evidence_route.contracts import LLMClient
from evidence_route.llm import DEFAULT_DATA_VERSION, DEFAULT_PROMPT_VERSION
from evidence_route.orchestrator.engine import EngineRunResult
from evidence_route.orchestrator.mcp_pool import MCPToolPool

EvalMode = Literal["offline", "live"]

DEFAULT_DATASET_PATH = Path("eval/datasets/dev.jsonl")
DEFAULT_RECEIPTS_DIR = Path("data/receipts")
DEFAULT_VARIANTS: tuple[VariantName, ...] = ("M", "S", "K")
DEFAULT_V2_VARIANTS: tuple[VariantName, ...] = ("M_v2", "S_v2", "K_v2", "M_v1")
DEFAULT_V3_VARIANTS: tuple[VariantName, ...] = ("M_v3", "M_v2", "S_v3", "K_v3")
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_SEED = 42
REGISTERED_TEST_V2_MODEL = "claude-haiku-5-5"
REGISTERED_TEST_V3_MODEL = "claude-haiku-5-5"

_V1_VALID_VARIANTS: frozenset[str] = frozenset({"M", "S", "K"})
_V1_REQUIRED_VARIANTS: frozenset[str] = frozenset({"M", "S"})
_V2_VALID_VARIANTS: frozenset[str] = frozenset({"M_v2", "S_v2", "K_v2", "M_v1"})
_V2_ONLY_VARIANTS: frozenset[str] = frozenset({"S_v2", "K_v2", "M_v1"})
_V2_COMPARATORS: frozenset[str] = frozenset({"M_v1", "S_v2"})
_V3_VALID_VARIANTS: frozenset[str] = frozenset(DEFAULT_V3_VARIANTS)
_V3_ONLY_VARIANTS: frozenset[str] = frozenset({"M_v3", "S_v3", "K_v3"})
_V3_COMPARATORS: frozenset[str] = frozenset({"M_v2", "S_v3", "K_v3"})
_VALID_VARIANTS: frozenset[str] = _V1_VALID_VARIANTS | _V2_VALID_VARIANTS | _V3_VALID_VARIANTS
V3_DATASET_SPLITS: frozenset[str] = frozenset({"dev_v3_tune", "dev_v3_check", "test_v3"})
_LOCKED_TEST_FILENAMES: frozenset[str] = frozenset({"test.jsonl", "test_v2.jsonl", "test_v3.jsonl"})
_LOCKED_TEST_SPLITS: frozenset[str] = frozenset({"test", "test_v2", "test_v3"})
_REPO_ROOT = Path(__file__).resolve().parents[2]


class VariantRunnerProtocol(Protocol):
    """Minimal async interface implemented by OrchestratorEngine and SingleAgentRunner."""

    async def run(
        self,
        query: str,
        *,
        attached_receipt_ids: Sequence[str] = (),
        run_id: str | None = None,
        trace_id: str | None = None,
    ) -> EngineRunResult: ...


VariantRunnerFactory = Callable[[VariantName, MCPToolPool, LLMClient], VariantRunnerProtocol]


def _is_v2_variants(variants: Sequence[str]) -> bool:
    return any(variant in _V2_VALID_VARIANTS for variant in variants)


def _is_v3_variants(variants: Sequence[str]) -> bool:
    return any(variant in _V3_ONLY_VARIANTS for variant in variants)


def _is_v3_split(split: str) -> bool:
    return any(part in V3_DATASET_SPLITS for part in split.split("+"))


def _resolve_use_v2_bridge(cfg: EvalRunnerConfig, variants: Sequence[str], split: str) -> bool:
    if cfg.m_v2_source == "tag":
        return True
    if cfg.m_v2_source == "current":
        return False
    return _is_v3_variants(variants) or _is_v3_split(split)


def _resolve_rubric_version(cfg: EvalRunnerConfig, split: str) -> RubricVersion:
    if cfg.rubric_version != "auto":
        return cfg.rubric_version
    return "v3" if _is_v3_split(split) else "v2"


def _validate_sealed_test_v3_overrides(
    cfg: EvalRunnerConfig, *, v2_verify_tag: bool = True
) -> None:
    if cfg.m_v2_source == "current":
        raise ValueError("Sealed test_v3 forbids m_v2_source='current'; M_v2 must run via v2.1.0.")
    if cfg.v2_ref != "v2.1.0":
        raise ValueError(f"Sealed test_v3 requires v2_ref='v2.1.0', got {cfg.v2_ref!r}.")
    if not v2_verify_tag:
        raise ValueError("Sealed test_v3 evaluation requires v2_verify_tag=True.")
    if cfg.rubric_version == "v2":
        raise ValueError("Sealed test_v3 forbids rubric_version='v2'; requires 'v3' or 'auto'.")


def _tokenize_variants(raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        tokens = [part.strip() for part in raw.split(",")]
        if not tokens or any(not tok for tok in tokens):
            raise ValueError(f"Invalid variants specification {raw!r}.")
        return tokens
    if isinstance(raw, Sequence):
        tokens = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Invalid variant entry {item!r}.")
            tokens.append(item.strip())
        return tokens
    raise ValueError(f"Unsupported variants value type: {type(raw).__name__}.")


def _validate_variant_family(seen: set[str], *, ablation: str | None = None) -> None:
    if ablation is not None and "M_v3" not in seen:
        raise ValueError(f"--ablation {ablation!r} requires the 'M_v3' variant.")
    has_v1, has_v3_only, has_v2 = (
        bool(seen & _V1_VALID_VARIANTS),
        bool(seen & _V3_ONLY_VARIANTS),
        bool(seen & _V2_VALID_VARIANTS),
    )
    if has_v1 and (has_v2 or has_v3_only):
        raise ValueError(f"Cannot mix v1 and v2/v3 variants in one evaluation run: {sorted(seen)}.")
    if has_v3_only and bool(seen & _V2_ONLY_VARIANTS):
        raise ValueError(f"Cannot mix v2 and v3 variants in one evaluation run: {sorted(seen)}.")
    if has_v3_only:
        if ablation is not None and seen == {"M_v3"}:
            return
        if "M_v3" not in seen or not (seen & _V3_COMPARATORS):
            raise ValueError("v3 variants require 'M_v3' and a comparator ('M_v2'/'S_v3'/'K_v3').")
        return
    if has_v2:
        if "M_v2" not in seen:
            raise ValueError("v2 variants require 'M_v2' and a comparator; missing ['M_v2'].")
        if not (seen & _V2_COMPARATORS):
            raise ValueError("v2 variants require at least one comparator ('M_v1' or 'S_v2').")
        return
    missing_required = sorted(_V1_REQUIRED_VARIANTS - seen)
    if missing_required:
        raise ValueError(f"Variants must include 'M' and 'S'; missing {missing_required}.")


def _validate_runner_flags(
    variants: Sequence[str],
    *,
    mode: str,
    ablation: str | None,
    local_only: bool,
    llm_timeout_seconds: float | None,
) -> None:
    seen = set(variants)
    _validate_variant_family(seen, ablation=ablation)
    if ablation is not None and ablation != "full" and mode != "offline":
        raise ValueError(f"--ablation {ablation!r} is offline replay-only and forbids --mode live.")
    if (local_only or llm_timeout_seconds is not None) and (
        bad := sorted(seen & _V2_VALID_VARIANTS)
    ):
        raise ValueError(
            f"Bridge/v2 variants {bad} do not support --local-only or --llm-timeout-seconds."
        )


def parse_variants(raw: str | Sequence[str], *, ablation: str | None = None) -> list[VariantName]:
    """Parse and validate a comma-separated string or sequence of v1, v2, or v3 system variants."""
    ordered = _parse_variant_tokens(raw)
    _validate_variant_family(set(ordered), ablation=ablation)
    return ordered


def _parse_variant_tokens(raw: str | Sequence[str]) -> list[VariantName]:
    ordered: list[VariantName] = []
    seen: set[str] = set()
    for token in _tokenize_variants(raw):
        if token not in _VALID_VARIANTS:
            raise ValueError(
                f"Unsupported variant {token!r}; allowed variants are 'M', 'S', 'K' (v1), "
                "'M_v2', 'S_v2', 'K_v2', 'M_v1' (v2), or 'M_v3', 'M_v2', 'S_v3', 'K_v3' (v3)."
            )
        if token in seen:
            raise ValueError(f"Duplicate variant {token!r} in variants list.")
        seen.add(token)
        ordered.append(cast(VariantName, token))
    return ordered


def _validate_runner_paths(
    *,
    dataset_path: Path,
    manifest_path: Path | None,
    output_json: Path | None,
    output_md: Path | None,
    adjudication_out: Path | None,
    adjudication_key_out: Path | None,
) -> None:
    if (adjudication_out is None) != (adjudication_key_out is None):
        raise ValueError("--adjudication-out and --adjudication-key-out must be provided together.")
    outs = [
        (f, p)
        for f, p in (
            ("--output-json", output_json),
            ("--output-md", output_md),
            ("--adjudication-out", adjudication_out),
            ("--adjudication-key-out", adjudication_key_out),
        )
        if p is not None
    ]
    if output_json is not None:
        outs.append(
            ("--output-json checkpoint", output_json.with_name(f"{output_json.name}.partial.json"))
        )
    seen: dict[Path, str] = {}
    for flag, path in outs:
        res = path.resolve()
        if res in seen:
            raise ValueError(
                f"{seen[res]} and {flag} must be distinct paths (both resolve to {res})."
            )
        seen[res] = flag
    inputs = [
        ("--dataset", dataset_path),
        *([("--manifest", manifest_path)] if manifest_path else []),
    ]
    for out_flag, out_path in outs:
        res_out = out_path.resolve()
        for in_flag, in_path in inputs:
            if res_out == in_path.resolve():
                raise ValueError(
                    f"{out_flag} must not resolve to input path {in_flag} ({res_out})."
                )


class EvalRunnerConfig(BaseModel):
    """Validated configuration for an EvidenceRoute evaluation benchmark run."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    dataset_path: Path = Field(default=DEFAULT_DATASET_PATH)
    receipts_dir: Path = Field(default=DEFAULT_RECEIPTS_DIR)
    mode: EvalMode = Field(default="offline")
    variants: list[VariantName] = Field(default_factory=lambda: list(DEFAULT_VARIANTS))
    n_runs: int = Field(default=1, ge=1, le=10)
    manifest_path: Path | None = None
    confirm_locked_test_run: bool = False
    bootstrap_resamples: int = Field(default=DEFAULT_BOOTSTRAP_RESAMPLES, ge=100)
    seed: int = Field(default=DEFAULT_SEED)
    output_json: Path | None = None
    output_md: Path | None = None
    adjudication_out: Path | None = None
    adjudication_key_out: Path | None = None
    model: str | None = None
    prompt_version: str = Field(default=DEFAULT_PROMPT_VERSION, min_length=1)
    data_version: str = Field(default=DEFAULT_DATA_VERSION, min_length=1)
    replay_dir: Path | None = None
    record_replay: bool = False
    v1_worktree_dir: Path | None = None
    m_v2_source: Literal["auto", "tag", "current"] = "auto"
    v2_ref: str = Field(default="v2.1.0", min_length=1)
    rubric_version: Literal["auto", "v2", "v3"] = "auto"
    ablation: AblationArm | None = None
    llm_timeout_seconds: float | None = Field(default=None, gt=0)
    local_only: bool = False

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("variants", mode="before")
    @classmethod
    def _validate_variants(cls, value: Any) -> list[VariantName]:
        return _parse_variant_tokens(value)

    @model_validator(mode="after")
    def _validate_variant_family_for_ablation(self) -> EvalRunnerConfig:
        _validate_runner_flags(
            self.variants, mode=self.mode, ablation=self.ablation,
            local_only=self.local_only, llm_timeout_seconds=self.llm_timeout_seconds,
        )  # fmt: skip
        return self

    @model_validator(mode="after")
    def _validate_adjudication_paths(self) -> EvalRunnerConfig:
        _validate_runner_paths(
            dataset_path=self.dataset_path,
            manifest_path=self.manifest_path,
            output_json=self.output_json,
            output_md=self.output_md,
            adjudication_out=self.adjudication_out,
            adjudication_key_out=self.adjudication_key_out,
        )
        if self.dataset_path.name.lower() == "test_v3.jsonl":
            _validate_sealed_test_v3_overrides(self)
        return self


class EvalRunBundle(BaseModel):
    """Complete artifacts and telemetry produced by one evaluation runner execution."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    config: EvalRunnerConfig
    dataset_name: str
    split: str
    is_locked_test_run: bool
    manifest_sha256: str | None = None
    execution_order: list[tuple[str, VariantName]]
    records_by_variant: dict[VariantName, list[CaseExecutionRecord]]
    metrics: V3BenchmarkMetrics | BenchmarkMetrics
    markdown_report: str
    json_report: str
    llm_client: str = ""
