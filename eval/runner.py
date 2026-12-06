"""Fair interleaved evaluation runner with SHA-256 manifest verification and anti-leakage locks."""

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, cast

import anyio
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from eval.datasets.schema import EvalCase, validate_eval_dataset
from eval.grade import grade_case
from eval.metrics import (
    BenchmarkMetrics,
    CaseExecutionRecord,
    VariantName,
    compute_benchmark_metrics,
)
from eval.report import (
    export_blind_adjudication_sheet,
    render_json_report,
    render_markdown_report,
    write_blind_adjudication_artifacts,
)
from eval.v1_bridge import DEFAULT_V1_WORKTREE_DIR, V1FreezeBridgeRunner
from evidence_route.contracts import (
    EvidenceItem,
    FinalResponse,
    LLMClient,
    LLMMessage,
    LLMResponse,
    TraceStep,
)
from evidence_route.mcp_servers.receipt import build_receipt_server
from evidence_route.orchestrator.engine import (
    EngineRunResult,
    OrchestratorEngine,
    build_default_mcp_pool,
)
from evidence_route.orchestrator.llm import (
    DEFAULT_DATA_VERSION,
    DEFAULT_PROMPT_VERSION,
    LOCKED_TEMPERATURE,
    FallbackFn,
    LLMClientError,
    OpenAICompatLLMClient,
    ReplayLLMClient,
    TokenBucketPacer,
    build_default_llm_client,
    resolve_llm_api_key,
    resolve_llm_provider,
    scrub_secrets,
)
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.orchestrator.replay import ReplayStore
from evidence_route.orchestrator.single_agent import SingleAgentRunner

EvalMode = Literal["offline", "live"]

DEFAULT_DATASET_PATH = Path("eval/datasets/dev.jsonl")
DEFAULT_RECEIPTS_DIR = Path("data/receipts")
DEFAULT_VARIANTS: tuple[VariantName, ...] = ("M", "S", "K")
DEFAULT_V2_VARIANTS: tuple[VariantName, ...] = ("M_v2", "S_v2", "K_v2", "M_v1")
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_SEED = 42
REGISTERED_TEST_V2_MODEL = "claude-haiku-5-5"

_V1_VALID_VARIANTS: frozenset[str] = frozenset({"M", "S", "K"})
_V1_REQUIRED_VARIANTS: frozenset[str] = frozenset({"M", "S"})
_V2_VALID_VARIANTS: frozenset[str] = frozenset({"M_v2", "S_v2", "K_v2", "M_v1"})
_V2_COMPARATORS: frozenset[str] = frozenset({"M_v1", "S_v2"})
_VALID_VARIANTS: frozenset[str] = _V1_VALID_VARIANTS | _V2_VALID_VARIANTS
_LOCKED_TEST_FILENAMES: frozenset[str] = frozenset({"test.jsonl", "test_v2.jsonl"})
_LOCKED_TEST_SPLITS: frozenset[str] = frozenset({"test", "test_v2"})
_SHA256_CHUNK_SIZE = 65_536
_BARE_SHA256_RE = re.compile(r"^(?P<digest>[0-9a-fA-F]{64})\Z")
_SHA256SUM_LINE_RE = re.compile(r"^(?P<digest>[0-9a-fA-F]{64})[ \t]+(?:\*)?(?P<filename>.+?)\Z")
_REPO_ROOT = Path(__file__).resolve().parents[1]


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


def parse_variants(raw: str | Sequence[str]) -> list[VariantName]:
    """Parse and validate a comma-separated string or sequence of v1 or v2 system variants.

    Preserves caller ordering, rejects duplicates, unknown variants, and mixed v1/v2 sets.
    - v1 runs accept subsets of ``('M', 'S', 'K')`` requiring both ``'M'`` and ``'S'``.
    - v2 runs accept subsets of ``('M_v2', 'S_v2', 'K_v2', 'M_v1')`` requiring ``'M_v2'``
      plus at least one confirmatory comparator (``'M_v1'`` or ``'S_v2'``).
    """
    if isinstance(raw, str):
        tokens = [part.strip() for part in raw.split(",")]
        if not tokens or any(not tok for tok in tokens):
            raise ValueError(
                f"Invalid variants specification {raw!r}; expected comma-separated subset of "
                "M,S,K or M_v2,S_v2,K_v2,M_v1."
            )
    elif isinstance(raw, Sequence):
        tokens = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"Invalid variant entry {item!r}; expected one of 'M', 'S', 'K' or "
                    "'M_v2', 'S_v2', 'K_v2', 'M_v1'."
                )
            tokens.append(item.strip())
    else:
        raise ValueError(f"Unsupported variants value type: {type(raw).__name__}.")

    ordered: list[VariantName] = []
    seen: set[str] = set()
    for token in tokens:
        if token not in _VALID_VARIANTS:
            raise ValueError(
                f"Unsupported variant {token!r}; allowed variants are 'M', 'S', 'K' (v1) "
                "or 'M_v2', 'S_v2', 'K_v2', 'M_v1' (v2)."
            )
        if token in seen:
            raise ValueError(f"Duplicate variant {token!r} in variants list.")
        seen.add(token)
        ordered.append(cast(VariantName, token))

    has_v1 = bool(seen & _V1_VALID_VARIANTS)
    has_v2 = bool(seen & _V2_VALID_VARIANTS)
    if has_v1 and has_v2:
        raise ValueError(f"Cannot mix v1 and v2 variants in one evaluation run: {sorted(seen)}.")

    if has_v2:
        if "M_v2" not in seen:
            raise ValueError(
                "v2 variants must include 'M_v2' and at least one comparator ('M_v1' or 'S_v2'); "
                "missing ['M_v2']."
            )
        if not (seen & _V2_COMPARATORS):
            raise ValueError(
                "v2 variants must include at least one comparator ('M_v1' or 'S_v2') "
                "alongside 'M_v2'."
            )
        return ordered

    missing_required = sorted(_V1_REQUIRED_VARIANTS - seen)
    if missing_required:
        raise ValueError(
            f"Variants must include both 'M' and 'S' for primary evaluation; "
            f"missing {missing_required}."
        )
    return ordered


def _default_mode_from_env(environ: Mapping[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ
    raw = env.get("EVIDENCE_ROUTE_MODE", "offline")
    cleaned = raw.strip().lower()
    return cleaned or "offline"


def is_locked_test_path(dataset_path: Path) -> bool:
    """Return True when dataset_path resides under private/ or targets test.jsonl/test_v2.jsonl."""
    candidates = (dataset_path, Path(os.path.normpath(str(dataset_path))))
    for candidate in candidates:
        parts_lower = [part.lower() for part in candidate.parts]
        if "private" in parts_lower or candidate.name.lower() in _LOCKED_TEST_FILENAMES:
            return True
    return False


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

    named_outputs: list[tuple[str, Path]] = []
    for flag, path in (
        ("--output-json", output_json),
        ("--output-md", output_md),
        ("--adjudication-out", adjudication_out),
        ("--adjudication-key-out", adjudication_key_out),
    ):
        if path is not None:
            named_outputs.append((flag, path))
    if output_json is not None:
        named_outputs.append(
            ("--output-json checkpoint", output_json.with_name(f"{output_json.name}.partial.json"))
        )

    seen_outputs: dict[Path, str] = {}
    for flag, path in named_outputs:
        resolved = path.resolve()
        if resolved in seen_outputs:
            raise ValueError(
                f"{seen_outputs[resolved]} and {flag} must be distinct paths "
                f"(both resolve to {resolved})."
            )
        seen_outputs[resolved] = flag

    named_inputs: list[tuple[str, Path]] = [("--dataset", dataset_path)]
    if manifest_path is not None:
        named_inputs.append(("--manifest", manifest_path))
    for out_flag, out_path in named_outputs:
        resolved_out = out_path.resolve()
        for in_flag, in_path in named_inputs:
            if resolved_out == in_path.resolve():
                raise ValueError(
                    f"{out_flag} must not resolve to input path {in_flag} ({resolved_out})."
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

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("variants", mode="before")
    @classmethod
    def _validate_variants(cls, value: Any) -> list[VariantName]:
        return parse_variants(value)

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
    metrics: BenchmarkMetrics
    markdown_report: str
    json_report: str
    llm_client: str = ""


def compute_file_sha256(path: Path) -> str:
    """Compute a chunked streaming SHA-256 lowercase hex digest for a file."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 verification: {target}")

    digest = hashlib.sha256()
    with target.open("rb") as handle:
        while chunk := handle.read(_SHA256_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _extract_manifest_basename(raw_filename: str) -> str:
    normalized = raw_filename.strip().replace("\\", "/")
    if not normalized or normalized.endswith("/"):
        return ""
    basename = PurePosixPath(normalized).name
    if basename in {"", ".", ".."}:
        return ""
    return basename


def _resolve_sibling_manifest_target(
    raw_filename: str,
    *,
    dataset_dir: Path,
    manifest_dir: Path,
) -> Path | None:
    normalized = raw_filename.strip().replace("\\", "/")
    rel = PurePosixPath(normalized)
    if rel.is_absolute() or ".." in rel.parts:
        return None

    resolved_dataset_dir = dataset_dir.resolve()
    resolved_manifest_dir = manifest_dir.resolve()
    resolved_manifest_parent = resolved_manifest_dir.parent
    resolved_repo_root = _REPO_ROOT.resolve()
    candidate_pairs: list[tuple[Path, Path]] = [
        (resolved_dataset_dir, resolved_dataset_dir / Path(*rel.parts)),
        (resolved_manifest_dir, resolved_manifest_dir / Path(*rel.parts)),
        (resolved_manifest_parent, resolved_manifest_parent / Path(*rel.parts)),
        (resolved_repo_root, resolved_repo_root / Path(*rel.parts)),
    ]

    seen: set[Path] = set()
    for base_dir, candidate in candidate_pairs:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_relative_to(base_dir):
            continue
        if resolved.is_file():
            return resolved
    return None


def verify_manifest_sha256(dataset_path: Path, manifest_path: Path) -> str:
    """Verify ``dataset_path`` and any matching sibling package files against a SHA-256 manifest.

    Supports standard ``sha256sum`` format (``<64-hex>  <filename>`` or
    ``<64-hex> *<filename>``) as well as a single-line bare ``<64-hex>`` digest.
    Raises ``FileNotFoundError`` if either file is missing, or ``ValueError`` if
    syntax is invalid, the expected filename does not match, or any digest mismatches.
    """
    target = Path(dataset_path)
    manifest = Path(manifest_path)

    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest}")
    if not target.is_file():
        raise FileNotFoundError(f"Dataset file not found: {target}")

    raw_text = manifest.read_text(encoding="utf-8-sig")
    non_empty_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not non_empty_lines:
        raise ValueError(f"Manifest file {manifest} is empty.")

    expected_digest: str | None = None
    parsed_entries: list[tuple[str, str, str]] = []

    if len(non_empty_lines) == 1:
        bare_match = _BARE_SHA256_RE.fullmatch(non_empty_lines[0])
        if bare_match is not None:
            expected_digest = bare_match.group("digest").lower()

    if expected_digest is None:
        matched_indices: list[int] = []
        seen_normalized_paths: set[str] = set()
        for line_no, line in enumerate(non_empty_lines, start=1):
            entry_match = _SHA256SUM_LINE_RE.fullmatch(line)
            if entry_match is None:
                raise ValueError(
                    f"Invalid SHA-256 manifest syntax in {manifest}:{line_no}: "
                    "expected '<64-hex>  <filename>' or a single bare '<64-hex>' digest."
                )
            raw_filename = entry_match.group("filename").strip()
            normalized_path = raw_filename.replace("\\", "/")
            rel_posix = PurePosixPath(normalized_path)
            if rel_posix.is_absolute() or ".." in rel_posix.parts:
                raise ValueError(f"Unsafe path in SHA-256 manifest {manifest}:{line_no}.")
            basename = _extract_manifest_basename(raw_filename)
            if not basename:
                raise ValueError(f"Invalid filename in SHA-256 manifest {manifest}:{line_no}.")
            if normalized_path in seen_normalized_paths:
                raise ValueError(f"Manifest {manifest} contains duplicate entry {raw_filename!r}.")
            seen_normalized_paths.add(normalized_path)
            digest_hex = entry_match.group("digest").lower()
            idx = len(parsed_entries)
            parsed_entries.append((digest_hex, raw_filename, basename))
            if basename == target.name:
                matched_indices.append(idx)

        if not matched_indices:
            raise ValueError(
                f"Manifest {manifest} does not contain a matching entry for {target.name!r}."
            )
        if len(matched_indices) > 1:
            raise ValueError(
                f"Manifest {manifest} contains duplicate entries matching {target.name!r}."
            )
        matched_idx = matched_indices[0]
        expected_digest = parsed_entries[matched_idx][0]
    else:
        matched_idx = -1

    actual_digest = compute_file_sha256(target)
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise ValueError(
            f"SHA-256 mismatch for {target.name!r}: "
            f"expected {expected_digest}, got {actual_digest}."
        )

    resolved_target = target.resolve()
    for idx, (entry_digest, raw_filename, _basename) in enumerate(parsed_entries):
        if idx == matched_idx:
            continue
        sibling_path = _resolve_sibling_manifest_target(
            raw_filename,
            dataset_dir=target.parent,
            manifest_dir=manifest.parent,
        )
        if sibling_path is None:
            raise FileNotFoundError(
                f"Sealed manifest member {raw_filename!r} listed in {manifest} was not found."
            )
        if sibling_path == resolved_target:
            continue
        sibling_actual = compute_file_sha256(sibling_path)
        if not hmac.compare_digest(sibling_actual, entry_digest):
            raise ValueError(
                f"SHA-256 mismatch for {raw_filename!r}: "
                f"expected {entry_digest}, got {sibling_actual}."
            )

    return actual_digest


def build_locked_llm_client(
    *,
    mode: EvalMode = "offline",
    is_locked_test_run: bool = False,
    replay_store: ReplayStore | None = None,
    pacer: TokenBucketPacer | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    params: Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    data_version: str = DEFAULT_DATA_VERSION,
    read_replay: bool | None = None,
    record_replay: bool = False,
    fallback_fn: FallbackFn | None = None,
    environ: Mapping[str, str] | None = None,
) -> LLMClient:
    """Build one shared LLM client with pinned sampling settings and single-provider guarantees.

    OpenAI-compatible providers get ``temperature=0.0``. Claude rejects sampling parameters, so
    its runs are pinned by model, ``effort`` and ``max_tokens`` instead (see the client ``repr``).

    On locked test runs (``is_locked_test_run=True``), ``fallback_fn`` is strictly forbidden
    so no mid-run provider switching can occur, and live mode requires an explicit API key.
    """
    effective_mode = mode.strip().lower()
    if effective_mode not in {"offline", "live"}:
        raise ValueError(f"Unsupported evaluation mode {mode!r}; expected 'offline' or 'live'.")

    if is_locked_test_run and fallback_fn is not None:
        raise ValueError(
            "fallback_fn is forbidden on locked test runs (single-provider lock per plan §5)."
        )

    env = environ if environ is not None else os.environ
    provider = resolve_llm_provider(model or env.get("LLM_MODEL"), env)
    resolved_api_key = (
        api_key if api_key is not None else resolve_llm_api_key(provider, env)
    ).strip()
    if is_locked_test_run and effective_mode == "live" and not resolved_api_key:
        raise ValueError(
            "Locked live test runs require an API key (LLM_API_KEY or ANTHROPIC_API_KEY); "
            "silent offline fallback is disallowed."
        )

    locked_params: dict[str, Any] = dict(params) if params is not None else {}
    if provider != "anthropic":
        locked_params["temperature"] = LOCKED_TEMPERATURE

    resolved_store = replay_store if replay_store is not None else ReplayStore()
    resolved_pacer = pacer if pacer is not None else TokenBucketPacer()
    effective_fallback = None if is_locked_test_run else fallback_fn

    return build_default_llm_client(
        mode=effective_mode,
        replay_store=resolved_store,
        model=model,
        base_url=base_url,
        api_key=api_key,
        params=locked_params,
        max_tokens=max_tokens,
        prompt_version=prompt_version,
        data_version=data_version,
        replay_only=(effective_fallback is None) if effective_mode == "offline" else None,
        read_replay=True if read_replay is None else bool(read_replay),
        record_replay=bool(record_replay),
        fallback_fn=effective_fallback,
        pacer=resolved_pacer,
        environ=env,
    )


class _CaseIsolatedReplayStore(ReplayStore):
    """ReplayStore scoping LLM cache keys by (active_case_id, call_seq) via SHA-256."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        super().__init__(base_dir=base_dir)
        self._active_case_id: str | None = None
        self._call_seq: int = 0
        self._pending_get_key: str | None = None

    def set_active_case(self, case_id: str) -> None:
        self._active_case_id = case_id
        self._call_seq = 0
        self._pending_get_key = None

    def _scoped_key(self, key: str, seq: int) -> str:
        if not self._active_case_id:
            return key
        raw = f"{self._active_case_id}\0{seq}\0{key}".encode()
        return hashlib.sha256(raw).hexdigest()

    def get_llm(self, key: str) -> dict[str, Any] | None:
        self._call_seq += 1
        self._pending_get_key = key
        scoped = self._scoped_key(key, self._call_seq)
        result = super().get_llm(scoped)
        if result is not None:
            self._pending_get_key = None
        return result

    def put_llm(self, key: str, payload: dict[str, Any]) -> Path:
        if self._pending_get_key == key:
            self._pending_get_key = None
        else:
            self._call_seq += 1
            self._pending_get_key = None
        scoped = self._scoped_key(key, self._call_seq)
        return super().put_llm(scoped, payload)


@dataclass
class _RunTelemetry:
    calls: int = 0
    cache_hits: int = 0
    cost_usd: float = 0.0


class _CountingLLMClient:
    """Shared LLMClient wrapper recording per-run cache hits and exact reported USD cost."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.total_calls = 0
        self.total_cache_hits = 0
        self.total_cost_usd = 0.0
        self._active_run: _RunTelemetry | None = None

    @contextmanager
    def capture(self) -> Iterator[_RunTelemetry]:
        if self._active_run is not None:
            raise RuntimeError("Concurrent telemetry capture on _CountingLLMClient is unsupported.")
        telemetry = _RunTelemetry()
        self._active_run = telemetry
        try:
            yield telemetry
        finally:
            self._active_run = None

    async def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[dict[str, Any]] | None = None,
        schema: type[BaseModel] | dict[str, Any] | None = None,
    ) -> LLMResponse:
        response = await self.inner.complete(messages, tools=tools, schema=schema)
        is_cached = bool(getattr(response, "cache_hit", getattr(response, "cached", False)))

        raw_cost = response.usage.cost_usd
        call_cost = float(raw_cost) if raw_cost is not None else 0.0
        if not math.isfinite(call_cost) or call_cost < 0.0:
            call_cost = 0.0

        self.total_calls += 1
        if is_cached:
            self.total_cache_hits += 1
        self.total_cost_usd = math.fsum((self.total_cost_usd, call_cost))

        if self._active_run is not None:
            self._active_run.calls += 1
            if is_cached:
                self._active_run.cache_hits += 1
            self._active_run.cost_usd = math.fsum((self._active_run.cost_usd, call_cost))

        return response


def _extract_client_secrets(
    llm_client: Any,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    found: list[str] = []
    api_key = getattr(llm_client, "_api_key", None)
    if isinstance(api_key, str) and api_key.strip():
        found.append(api_key.strip())
    env = environ if environ is not None else os.environ
    for env_name in ("LLM_API_KEY", "ANTHROPIC_API_KEY"):
        env_key = env.get(env_name, "")
        if isinstance(env_key, str) and env_key.strip() and env_key.strip() not in found:
            found.append(env_key.strip())
    return tuple(found)


def _scrub_trace_steps(
    trace: Sequence[TraceStep],
    *,
    secrets: Sequence[str] = (),
) -> list[TraceStep]:
    """Scrub secret strings from trace step statuses without altering valid structure."""
    scrubbed_steps: list[TraceStep] = []
    for step in trace:
        cleaned_status = scrub_secrets(step.status, secrets=secrets).strip()
        if cleaned_status and cleaned_status != step.status:
            scrubbed_steps.append(step.model_copy(update={"status": cleaned_status}))
        else:
            scrubbed_steps.append(step)
    return scrubbed_steps


def _scrub_final_response(
    response: FinalResponse,
    *,
    secrets: Sequence[str] = (),
) -> FinalResponse:
    """Scrub secret strings from FinalResponse fields while keeping contract validity."""
    cleaned_rc = scrub_secrets(response.reason_code, secrets=secrets).strip() or "redacted"
    cleaned_q = response.clarification_question
    if cleaned_q is not None:
        q_scrubbed = scrub_secrets(cleaned_q, secrets=secrets)
        cleaned_q = q_scrubbed if q_scrubbed.strip() else "[REDACTED]"
    cleaned_claims = []
    claims_changed = False
    for claim in response.claims:
        c_text = scrub_secrets(claim.text, secrets=secrets).strip() or "[REDACTED]"
        if c_text != claim.text:
            cleaned_claims.append(claim.model_copy(update={"text": c_text}))
            claims_changed = True
        else:
            cleaned_claims.append(claim)
    cleaned_trace_id = (
        scrub_secrets(response.trace_id, secrets=secrets).strip() or response.trace_id
    )
    if (
        cleaned_rc == response.reason_code
        and cleaned_q == response.clarification_question
        and not claims_changed
        and cleaned_trace_id == response.trace_id
    ):
        return response
    return response.model_copy(
        update={
            "reason_code": cleaned_rc,
            "clarification_question": cleaned_q,
            "claims": cleaned_claims,
            "trace_id": cleaned_trace_id,
        }
    )


def _scrub_evidence_items(
    evidence: Sequence[EvidenceItem],
    *,
    secrets: Sequence[str] = (),
) -> list[EvidenceItem]:
    """Scrub secret strings from EvidenceItem quotes, refs, units, and string values."""
    cleaned: list[EvidenceItem] = []
    for ev in evidence:
        updates: dict[str, Any] = {}
        cleaned_ref = scrub_secrets(ev.source_ref, secrets=secrets).strip() or "[REDACTED]"
        if cleaned_ref != ev.source_ref:
            updates["source_ref"] = cleaned_ref
        if ev.quote is not None:
            cleaned_quote = scrub_secrets(ev.quote, secrets=secrets)
            if cleaned_quote != ev.quote:
                updates["quote"] = cleaned_quote
        if isinstance(ev.value, str):
            cleaned_val = scrub_secrets(ev.value, secrets=secrets)
            if cleaned_val != ev.value:
                updates["value"] = cleaned_val
        if ev.unit is not None:
            cleaned_unit = scrub_secrets(ev.unit, secrets=secrets)
            if cleaned_unit != ev.unit:
                updates["unit"] = cleaned_unit
        cleaned.append(ev.model_copy(update=updates) if updates else ev)
    return cleaned


def _build_error_run_result(
    *,
    run_id: str,
    trace_id: str,
    exc: BaseException,
    secrets: Sequence[str] = (),
) -> EngineRunResult:
    """Synthesize a contract-valid error EngineRunResult so one failure cannot abort a run."""
    scrubbed_msg = scrub_secrets(str(exc), secrets=secrets).strip()
    is_timeout = isinstance(exc, TimeoutError) or "timed out" in scrubbed_msg.lower()
    trace_status = "timeout:worker" if is_timeout else "error:runner_execution_error"
    response = FinalResponse(
        status="abstained",
        reason_code="runner_execution_error",
        claims=[],
        clarification_question=None,
        trace_id=trace_id,
    )
    trace = [
        TraceStep(
            trace_id=trace_id,
            step=1,
            agent=None,
            tool=None,
            started_ms=0,
            latency_ms=0,
            tokens_in=0,
            tokens_out=0,
            status=trace_status,
            evidence_ids=[],
        )
    ]
    return EngineRunResult(
        run_id=run_id,
        trace_id=trace_id,
        response=response,
        trace=trace,
        evidence=[],
        plan=None,
        states_visited=["respond"],
    )


def _require_isolated_replay_dir(replay_dir: Path | None) -> None:
    """Locked live runs record into their own empty replay dir so no earlier reply is reused."""
    if replay_dir is None:
        raise ValueError(
            "Locked live test runs need --replay-dir pointing at a new, empty directory."
        )
    base = Path(replay_dir)
    if base.is_symlink():
        raise ValueError(
            f"Locked live test runs need an ordinary empty replay dir; symlink rejected at {base}."
        )
    if not base.exists():
        return
    if not base.is_dir():
        raise ValueError(
            f"Locked live test runs need --replay-dir to be a directory, got file {base}."
        )
    stack: list[Path] = [base]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                items = list(entries)
        except OSError as exc:
            raise ValueError(
                f"Locked live test runs need an empty readable replay dir; "
                f"{current} is unreadable ({exc})."
            ) from exc
        for entry in items:
            try:
                if entry.is_symlink():
                    raise ValueError(
                        f"Locked live test runs need an empty replay dir without symlinks; "
                        f"found symlink {entry.path}."
                    )
                is_subdir = entry.is_dir(follow_symlinks=False)
            except OSError as exc:
                raise ValueError(
                    f"Locked live test runs need an empty readable replay dir; "
                    f"failed inspecting {entry.path} ({exc})."
                ) from exc
            if is_subdir:
                stack.append(Path(entry.path))
            else:
                raise ValueError(
                    f"Locked live test runs need an empty replay dir; "
                    f"{entry.path} already exists under {base}."
                )


def _require_locked_live_replay_policy(*, record_replay: bool, replay_dir: Path | None) -> None:
    """Identical M/K requests must share one recorded reply, so recording is mandatory."""
    if not record_replay:
        raise ValueError(
            "Locked live test runs need --record-replay so identical requests share one reply."
        )
    _require_isolated_replay_dir(replay_dir)


def _innermost_llm_client(llm_client: LLMClient) -> LLMClient:
    seen: set[int] = set()
    client: Any = llm_client
    while id(client) not in seen and getattr(client, "inner", None) is not None:
        seen.add(id(client))
        client = client.inner
    return client


def _validate_injected_llm_client_for_locked_test(
    llm_client: LLMClient, *, mode: str = "offline"
) -> None:
    inner = _innermost_llm_client(llm_client)
    if mode == "live":
        if isinstance(inner, ReplayLLMClient):
            raise ValueError(
                "Locked live test runs cannot use an injected replay-only client; "
                "it would label replayed answers as live."
            )
        if getattr(inner, "replay_store", None) is not None:
            raise ValueError(
                "Locked live test runs cannot use an injected client with replay_store "
                "configured; it could reuse cached replies across cases."
            )
    if getattr(llm_client, "fallback_fn", None) is not None:
        raise ValueError(
            "Injected llm_client must have fallback_fn=None on locked test runs "
            "(single-provider lock per plan §5)."
        )
    params = getattr(llm_client, "params", None)
    if isinstance(params, Mapping) and "temperature" in params:
        temp = params["temperature"]
        if isinstance(temp, bool) or not isinstance(temp, (int, float)):
            raise ValueError(f"Locked test run requires temperature=0.0, got {temp!r}.")
        if float(temp) != LOCKED_TEMPERATURE:
            raise ValueError(f"Locked test run requires temperature=0.0, got {temp!r}.")


def _build_shared_mcp_pool(config: EvalRunnerConfig) -> MCPToolPool:
    pool = build_default_mcp_pool(
        mode="offline",
        record_replay=False,
    )
    resolved_receipts = config.receipts_dir.resolve()
    default_receipts = (_REPO_ROOT / "data" / "receipts").resolve()
    if resolved_receipts != default_receipts:
        pool.servers["receipt"] = build_receipt_server(fixtures_dir=resolved_receipts)
    return pool


def _resolve_dataset_split(cases: Sequence[EvalCase]) -> str:
    splits = sorted({case.split for case in cases})
    if len(splits) == 1:
        return splits[0]
    return "+".join(splits)


def _write_utf8_output(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def _build_in_process_variant_runner(
    variant: VariantName,
    mcp_pool: MCPToolPool,
    llm_client: LLMClient,
) -> VariantRunnerProtocol:
    if variant in ("M", "M_v2"):
        return OrchestratorEngine(mcp_pool=mcp_pool, variant="M", llm_client=llm_client)
    if variant in ("K", "K_v2"):
        return OrchestratorEngine(mcp_pool=mcp_pool, variant="K", llm_client=llm_client)
    if variant in ("S", "S_v2"):
        return SingleAgentRunner(mcp_pool=mcp_pool, llm_client=llm_client)
    raise ValueError(f"Unsupported in-process variant {variant!r}.")


def _merge_secrets(existing: tuple[str, ...], extra: Sequence[str]) -> tuple[str, ...]:
    merged = list(existing)
    for item in extra:
        if item and item not in merged:
            merged.append(item)
    return tuple(merged)


async def _clone_isolated_injected_client(
    llm_client: LLMClient,
    *,
    variant_store: _CaseIsolatedReplayStore,
    mode: str,
    record_replay: bool,
    shared_pacer: TokenBucketPacer,
    rep_stack: AsyncExitStack,
) -> tuple[LLMClient, bool]:
    """Clone an injected LLM client onto a per-(rep, variant, case) isolated replay store."""
    from evidence_route.orchestrator.anthropic_llm import AnthropicLLMClient

    inner_client = getattr(llm_client, "inner", None)
    if inner_client is not None and inner_client is not llm_client:
        cloned_inner, uses_store = await _clone_isolated_injected_client(
            cast(LLMClient, inner_client),
            variant_store=variant_store,
            mode=mode,
            record_replay=record_replay,
            shared_pacer=shared_pacer,
            rep_stack=rep_stack,
        )
        if not uses_store:
            return llm_client, False
        if isinstance(llm_client, _CountingLLMClient):
            return _CountingLLMClient(cloned_inner), True
        cloned_wrapper: Any = copy.copy(llm_client)
        try:
            cloned_wrapper.inner = cloned_inner
        except (AttributeError, TypeError):
            rebound_attr = False
            if hasattr(cloned_wrapper, "__dict__"):
                for attr_k, attr_v in list(vars(cloned_wrapper).items()):
                    if attr_v is inner_client:
                        object.__setattr__(cloned_wrapper, attr_k, cloned_inner)
                        rebound_attr = True
            for cls in type(cloned_wrapper).__mro__:
                slots = getattr(cls, "__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for slot_name in slots:
                    if (
                        slot_name not in ("__dict__", "__weakref__")
                        and getattr(cloned_wrapper, slot_name, None) is inner_client
                    ):
                        object.__setattr__(cloned_wrapper, slot_name, cloned_inner)
                        rebound_attr = True
            if not rebound_attr:
                return cloned_inner, True
        for reset_attr in ("_active", "_active_run"):
            if hasattr(cloned_wrapper, reset_attr):
                try:
                    setattr(cloned_wrapper, reset_attr, None)
                except (AttributeError, TypeError):
                    pass
        return cast(LLMClient, cloned_wrapper), True

    if isinstance(llm_client, ReplayLLMClient):
        cloned_replay = ReplayLLMClient(
            replay_store=variant_store,
            model=llm_client.model,
            cache_params=dict(llm_client.params),
            prompt_version=llm_client.prompt_version,
            data_version=llm_client.data_version,
            replay_only=llm_client.replay_only,
            record_replay=bool(llm_client.record_replay or record_replay),
            fallback_fn=llm_client.fallback_fn,
            clock=llm_client._clock,
        )
        return cloned_replay, True

    if isinstance(llm_client, OpenAICompatLLMClient):
        cloned_openai = OpenAICompatLLMClient(
            api_key=llm_client._api_key,
            model=llm_client.model,
            base_url=llm_client.base_url,
            params=dict(llm_client.params),
            prompt_version=llm_client.prompt_version,
            data_version=llm_client.data_version,
            replay_store=variant_store,
            read_replay=(mode != "live") and bool(llm_client.read_replay),
            record_replay=bool(llm_client.record_replay or record_replay),
            pacer=llm_client.pacer if llm_client.pacer is not None else shared_pacer,
            max_retries=llm_client.max_retries,
            retry_backoff_base_seconds=llm_client.retry_backoff_base_seconds,
            max_retry_delay_seconds=llm_client.max_retry_delay_seconds,
            timeout_seconds=llm_client.timeout_seconds,
            transport=llm_client._transport,
            http_client=llm_client._external_http_client,
            clock=llm_client._clock,
            sleep=llm_client._sleep,
        )
        await rep_stack.enter_async_context(cloned_openai)
        return cloned_openai, True

    if isinstance(llm_client, AnthropicLLMClient):
        cloned_anthropic = AnthropicLLMClient(
            api_key=llm_client._api_key,
            model=llm_client.model,
            effort=llm_client.effort,
            max_tokens=llm_client.max_tokens,
            prompt_version=llm_client.prompt_version,
            data_version=llm_client.data_version,
            replay_store=variant_store,
            read_replay=(mode != "live") and bool(llm_client.read_replay),
            record_replay=bool(llm_client.record_replay or record_replay),
            pacer=llm_client.pacer if llm_client.pacer is not None else shared_pacer,
            max_retries=llm_client.max_retries,
            timeout_seconds=llm_client.timeout_seconds,
            client=llm_client._client,
            clock=llm_client._clock,
        )
        return cloned_anthropic, True

    if hasattr(llm_client, "replay_store"):
        cloned_custom: Any = copy.copy(llm_client)
        cloned_custom.replay_store = variant_store
        if hasattr(cloned_custom, "read_replay") and mode == "live":
            cloned_custom.read_replay = False
        if hasattr(cloned_custom, "record_replay") and record_replay:
            cloned_custom.record_replay = True
        return cast(LLMClient, cloned_custom), True

    return llm_client, False


async def run_evaluation(
    config: EvalRunnerConfig | None = None,
    *,
    mcp_pool: MCPToolPool | None = None,
    llm_client: LLMClient | None = None,
    replay_store: ReplayStore | None = None,
    pacer: TokenBucketPacer | None = None,
    fallback_fn: FallbackFn | None = None,
    runner_factory: VariantRunnerFactory | None = None,
    environ: Mapping[str, str] | None = None,
    v1_checkout_dir: Path | None = None,
    v1_verify_commit: bool = True,
) -> EvalRunBundle:
    """Execute interleaved v1 (M/S/K) or v2 (M_v2/S_v2/K_v2/M_v1) benchmark evaluation."""
    effective_config = config if config is not None else EvalRunnerConfig()
    dataset_path = effective_config.dataset_path
    receipts_dir = effective_config.receipts_dir
    manifest_path = effective_config.manifest_path
    confirm_locked = effective_config.confirm_locked_test_run

    # 1. Pre-load guard BEFORE opening or parsing a single byte of dataset_path.
    path_is_locked = is_locked_test_path(dataset_path)
    if path_is_locked and (manifest_path is None or not confirm_locked):
        raise PermissionError(
            f"Refusing to access locked private/test dataset {dataset_path}: "
            "both --manifest and --confirm-locked-test-run are mandatory."
        )

    verified_sha256: str | None = None
    if manifest_path is not None:
        verified_sha256 = verify_manifest_sha256(dataset_path, manifest_path)

    # 2. Load and validate JSONL schema + receipt fixtures.
    cases = validate_eval_dataset(dataset_path, receipts_dir)
    if not cases:
        raise ValueError(f"Evaluation dataset {dataset_path} contains no cases.")

    # 3. Post-load guard for any dataset containing split in {"test", "test_v2"}.
    locked_splits = sorted({case.split for case in cases if case.split in _LOCKED_TEST_SPLITS})
    has_test_split = bool(locked_splits)
    is_locked_test_run = path_is_locked or has_test_split
    if is_locked_test_run:
        if manifest_path is None or not confirm_locked:
            split_desc = ", ".join(f"split={s!r}" for s in locked_splits) or "split='test'"
            raise PermissionError(
                f"Dataset {dataset_path} contains {split_desc} cases; "
                "both --manifest and --confirm-locked-test-run are mandatory."
            )
        if verified_sha256 is None:
            verified_sha256 = verify_manifest_sha256(dataset_path, manifest_path)

    # 4. Enforce single-provider lock on locked test runs and sealed test_v2 entrypoint locks.
    if is_locked_test_run and fallback_fn is not None:
        raise ValueError(
            "fallback_fn is forbidden on locked test runs (single-provider lock per plan §5)."
        )

    variants = list(effective_config.variants)
    effective_model: str | None = effective_config.model
    is_locked_test_v2 = ("test_v2" in locked_splits) or (
        dataset_path.name.lower() == "test_v2.jsonl"
    )
    if is_locked_test_v2:
        if set(variants) != set(DEFAULT_V2_VARIANTS):
            raise ValueError(
                f"Sealed test_v2 evaluation requires all 4 registered variants "
                f"{list(DEFAULT_V2_VARIANTS)}, got {variants}."
            )
        if effective_config.n_runs != 3:
            raise ValueError(
                f"Sealed test_v2 evaluation requires n_runs=3, got {effective_config.n_runs}."
            )
        if effective_config.mode == "live":
            configured_root_check = (
                replay_store.base_dir if replay_store is not None else effective_config.replay_dir
            )
            _require_locked_live_replay_policy(
                record_replay=effective_config.record_replay,
                replay_dir=configured_root_check,
            )
            if llm_client is not None:
                _validate_injected_llm_client_for_locked_test(
                    llm_client, mode=effective_config.mode
                )
                inner_model = getattr(_innermost_llm_client(llm_client), "model", None)
                if inner_model != REGISTERED_TEST_V2_MODEL:
                    raise ValueError(
                        f"Sealed live test_v2 runs require registered model "
                        f"{REGISTERED_TEST_V2_MODEL!r}, got {inner_model!r}."
                    )
                effective_model = REGISTERED_TEST_V2_MODEL
            else:
                env_map = environ if environ is not None else os.environ
                candidate_model = (
                    effective_config.model or env_map.get("LLM_MODEL") or REGISTERED_TEST_V2_MODEL
                ).strip()
                if candidate_model != REGISTERED_TEST_V2_MODEL:
                    raise ValueError(
                        f"Sealed live test_v2 runs require registered model "
                        f"{REGISTERED_TEST_V2_MODEL!r}, got {candidate_model!r}."
                    )
                effective_model = REGISTERED_TEST_V2_MODEL

    is_v2_variants = _is_v2_variants(variants)
    use_isolated_per_variant_replay = effective_config.n_runs > 1 or is_v2_variants

    # 5. Build shared MCPToolPool and execute interleaved runs.
    effective_pool = mcp_pool if mcp_pool is not None else _build_shared_mcp_pool(effective_config)
    records_by_variant: dict[VariantName, list[CaseExecutionRecord]] = {v: [] for v in variants}
    execution_order: list[tuple[str, VariantName]] = []
    active_secrets: tuple[str, ...] = _extract_client_secrets(llm_client, environ=environ)
    llm_client_label = ""
    partial_json_path: Path | None = (
        effective_config.output_json.with_name(f"{effective_config.output_json.name}.partial.json")
        if effective_config.output_json is not None
        else None
    )

    if not use_isolated_per_variant_replay:
        # Preserve exact v1 single-replicate shared-client behavior.
        if is_locked_test_run and effective_config.mode == "live":
            _require_locked_live_replay_policy(
                record_replay=effective_config.record_replay,
                replay_dir=(
                    replay_store.base_dir
                    if replay_store is not None
                    else effective_config.replay_dir
                ),
            )
        owns_llm_client = llm_client is None
        if llm_client is not None:
            if is_locked_test_run:
                _validate_injected_llm_client_for_locked_test(
                    llm_client, mode=effective_config.mode
                )
            base_llm_client = llm_client
        else:
            effective_replay_store = (
                replay_store
                if replay_store is not None
                else ReplayStore(base_dir=effective_config.replay_dir)
            )
            base_llm_client = build_locked_llm_client(
                mode=effective_config.mode,
                is_locked_test_run=is_locked_test_run,
                replay_store=effective_replay_store,
                pacer=pacer,
                model=effective_model,
                prompt_version=effective_config.prompt_version,
                data_version=effective_config.data_version,
                record_replay=effective_config.record_replay,
                fallback_fn=fallback_fn,
                environ=environ,
            )

        counting_client = _CountingLLMClient(base_llm_client)
        active_secrets = _merge_secrets(
            active_secrets, _extract_client_secrets(base_llm_client, environ=environ)
        )
        llm_client_label = scrub_secrets(repr(base_llm_client), secrets=active_secrets)

        async with AsyncExitStack() as exit_stack:
            if owns_llm_client and isinstance(base_llm_client, OpenAICompatLLMClient):
                await exit_stack.enter_async_context(base_llm_client)

            for case_idx, case in enumerate(cases):
                offset = case_idx % len(variants)
                rotated = variants[offset:] + variants[:offset]

                for variant in rotated:
                    execution_order.append((case.case_id, variant))
                    run_id = f"eval_{variant.lower()}_{case.case_id}"
                    trace_id = f"trace_{variant.lower()}_{case.case_id}"

                    if runner_factory is not None:
                        runner = runner_factory(variant, effective_pool, counting_client)
                    else:
                        runner = _build_in_process_variant_runner(
                            variant, effective_pool, counting_client
                        )

                    with counting_client.capture() as telemetry:
                        try:
                            result = await runner.run(
                                case.query,
                                attached_receipt_ids=case.attached_receipt_ids,
                                run_id=run_id,
                                trace_id=trace_id,
                            )
                        except (TimeoutError, LLMClientError, RuntimeError) as exc:
                            result = _build_error_run_result(
                                run_id=run_id,
                                trace_id=trace_id,
                                exc=exc,
                                secrets=active_secrets,
                            )

                    grade = grade_case(case, result.response, result.trace, result.evidence)
                    safe_trace = _scrub_trace_steps(result.trace, secrets=active_secrets)
                    safe_response = _scrub_final_response(result.response, secrets=active_secrets)
                    safe_evidence = _scrub_evidence_items(result.evidence, secrets=active_secrets)
                    records_by_variant[variant].append(
                        CaseExecutionRecord(
                            case=case,
                            grade=grade,
                            trace=safe_trace,
                            response=safe_response,
                            evidence=safe_evidence,
                            run_index=0,
                            cache_hits=telemetry.cache_hits,
                            estimated_cost_usd=telemetry.cost_usd,
                        )
                    )
    else:
        # v2 or multi-replicate (R > 1) path: isolate LLM replay dirs per (replicate, variant).
        if llm_client is not None:
            if is_locked_test_run:
                _validate_injected_llm_client_for_locked_test(
                    llm_client, mode=effective_config.mode
                )
            llm_client_label = scrub_secrets(repr(llm_client), secrets=active_secrets)

        configured_replay_root = (
            replay_store.base_dir if replay_store is not None else effective_config.replay_dir
        )
        if is_locked_test_run and effective_config.mode == "live":
            _require_locked_live_replay_policy(
                record_replay=effective_config.record_replay,
                replay_dir=configured_replay_root,
            )

        shared_pacer = pacer if pacer is not None else TokenBucketPacer()

        async with AsyncExitStack() as outer_stack:
            if configured_replay_root is not None:
                isolated_replay_root = Path(configured_replay_root)
            else:
                temp_dir = outer_stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="evidence_route_eval_rep_")
                )
                isolated_replay_root = Path(temp_dir)

            for rep_num in range(1, effective_config.n_runs + 1):
                run_index = rep_num - 1
                async with AsyncExitStack() as rep_stack:
                    rep_clients: dict[VariantName, _CountingLLMClient] = {}
                    rep_stores: dict[VariantName, _CaseIsolatedReplayStore] = {}
                    rep_v1_bridge: V1FreezeBridgeRunner | None = None

                    for variant in variants:
                        variant_replay_dir = isolated_replay_root / f"rep_{rep_num}" / variant
                        if variant == "M_v1" and runner_factory is None:
                            bridge = V1FreezeBridgeRunner(
                                v1_checkout_dir=v1_checkout_dir,
                                repo_root=_REPO_ROOT,
                                worktree_dir=(
                                    effective_config.v1_worktree_dir
                                    if effective_config.v1_worktree_dir is not None
                                    else DEFAULT_V1_WORKTREE_DIR
                                ),
                                receipts_dir=effective_config.receipts_dir,
                                legal_chunks_path=_REPO_ROOT
                                / "data"
                                / "replay"
                                / "legal_chunks.json",
                                bi_demo_dir=_REPO_ROOT / "configs" / "bi_demo",
                                mode=effective_config.mode,
                                is_locked_test_run=is_locked_test_run,
                                replay_dir=variant_replay_dir,
                                record_replay=effective_config.record_replay,
                                model=effective_model,
                                prompt_version="v1",
                                data_version=effective_config.data_version,
                                verify_commit=v1_verify_commit,
                                environ=environ,
                            )
                            rep_v1_bridge = await rep_stack.enter_async_context(bridge)
                        elif llm_client is not None:
                            variant_store = _CaseIsolatedReplayStore(base_dir=variant_replay_dir)
                            variant_base, uses_store = await _clone_isolated_injected_client(
                                llm_client,
                                variant_store=variant_store,
                                mode=effective_config.mode,
                                record_replay=effective_config.record_replay,
                                shared_pacer=shared_pacer,
                                rep_stack=rep_stack,
                            )
                            if uses_store:
                                rep_stores[variant] = variant_store
                            rep_clients[variant] = _CountingLLMClient(variant_base)
                        else:
                            variant_store = _CaseIsolatedReplayStore(base_dir=variant_replay_dir)
                            variant_base = build_locked_llm_client(
                                mode=effective_config.mode,
                                is_locked_test_run=is_locked_test_run,
                                replay_store=variant_store,
                                pacer=shared_pacer,
                                model=effective_model,
                                prompt_version=effective_config.prompt_version,
                                data_version=effective_config.data_version,
                                read_replay=(effective_config.mode != "live"),
                                record_replay=effective_config.record_replay,
                                fallback_fn=fallback_fn,
                                environ=environ,
                            )
                            if isinstance(variant_base, OpenAICompatLLMClient):
                                await rep_stack.enter_async_context(variant_base)
                            active_secrets = _merge_secrets(
                                active_secrets,
                                _extract_client_secrets(variant_base, environ=environ),
                            )
                            if not llm_client_label:
                                llm_client_label = scrub_secrets(
                                    repr(variant_base), secrets=active_secrets
                                )
                            rep_stores[variant] = variant_store
                            rep_clients[variant] = _CountingLLMClient(variant_base)

                    for case_idx, case in enumerate(cases):
                        offset = (rep_num - 1 + case_idx) % len(variants)
                        rotated = variants[offset:] + variants[:offset]

                        for variant in rotated:
                            execution_order.append((case.case_id, variant))
                            rep_suffix = f"_rep{rep_num}" if effective_config.n_runs > 1 else ""
                            run_id = f"eval_{variant.lower()}_{case.case_id}{rep_suffix}"
                            trace_id = f"trace_{variant.lower()}_{case.case_id}{rep_suffix}"

                            if variant in rep_stores:
                                rep_stores[variant].set_active_case(case.case_id)

                            if variant == "M_v1" and runner_factory is None:
                                assert rep_v1_bridge is not None
                                try:
                                    result = await rep_v1_bridge.run(
                                        case.query,
                                        attached_receipt_ids=case.attached_receipt_ids,
                                        run_id=run_id,
                                        trace_id=trace_id,
                                    )
                                    run_cache_hits = rep_v1_bridge.last_cache_hits
                                    run_cost_usd = rep_v1_bridge.last_cost_usd
                                except (TimeoutError, LLMClientError, RuntimeError) as exc:
                                    result = _build_error_run_result(
                                        run_id=run_id,
                                        trace_id=trace_id,
                                        exc=exc,
                                        secrets=active_secrets,
                                    )
                                    run_cache_hits = 0
                                    run_cost_usd = 0.0
                            else:
                                variant_client = rep_clients[variant]
                                if runner_factory is not None:
                                    runner = runner_factory(variant, effective_pool, variant_client)
                                else:
                                    runner = _build_in_process_variant_runner(
                                        variant, effective_pool, variant_client
                                    )
                                with variant_client.capture() as telemetry:
                                    try:
                                        result = await runner.run(
                                            case.query,
                                            attached_receipt_ids=case.attached_receipt_ids,
                                            run_id=run_id,
                                            trace_id=trace_id,
                                        )
                                    except (TimeoutError, LLMClientError, RuntimeError) as exc:
                                        result = _build_error_run_result(
                                            run_id=run_id,
                                            trace_id=trace_id,
                                            exc=exc,
                                            secrets=active_secrets,
                                        )
                                run_cache_hits = telemetry.cache_hits
                                run_cost_usd = telemetry.cost_usd

                            grade = grade_case(case, result.response, result.trace, result.evidence)
                            safe_trace = _scrub_trace_steps(result.trace, secrets=active_secrets)
                            safe_response = _scrub_final_response(
                                result.response, secrets=active_secrets
                            )
                            safe_evidence = _scrub_evidence_items(
                                result.evidence, secrets=active_secrets
                            )
                            records_by_variant[variant].append(
                                CaseExecutionRecord(
                                    case=case,
                                    grade=grade,
                                    trace=safe_trace,
                                    response=safe_response,
                                    evidence=safe_evidence,
                                    run_index=run_index,
                                    cache_hits=run_cache_hits,
                                    estimated_cost_usd=run_cost_usd,
                                )
                            )

                if partial_json_path is not None:
                    checkpoint_payload = {
                        "completed_replicates": rep_num,
                        "total_replicates": effective_config.n_runs,
                        "dataset_name": dataset_path.name,
                        "manifest_sha256": verified_sha256,
                        "execution_records": {
                            str(v): [r.model_dump(mode="json") for r in recs]
                            for v, recs in records_by_variant.items()
                        },
                    }
                    _write_utf8_output(
                        partial_json_path,
                        json.dumps(
                            checkpoint_payload,
                            indent=2,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n",
                    )

    resolved_split = _resolve_dataset_split(cases)
    metrics = compute_benchmark_metrics(
        {str(variant): records for variant, records in records_by_variant.items()},
        dataset_name=dataset_path.name,
        split=resolved_split,
        mode=effective_config.mode,
        bootstrap_resamples=effective_config.bootstrap_resamples,
        seed=effective_config.seed,
    )
    markdown_report = render_markdown_report(metrics, manifest_sha256=verified_sha256)
    json_report = render_json_report(
        metrics,
        manifest_sha256=verified_sha256,
        records_by_variant=records_by_variant,
    )

    if effective_config.output_json is not None:
        _write_utf8_output(effective_config.output_json, json_report)
        if partial_json_path is not None and partial_json_path.exists():
            partial_json_path.unlink()
    if effective_config.output_md is not None:
        _write_utf8_output(effective_config.output_md, markdown_report)
    if (
        effective_config.adjudication_out is not None
        and effective_config.adjudication_key_out is not None
    ):
        adj_rows, adj_key_map = export_blind_adjudication_sheet(
            cases,
            records_by_variant,
            seed=effective_config.seed,
        )
        write_blind_adjudication_artifacts(
            effective_config.adjudication_out,
            effective_config.adjudication_key_out,
            adj_rows,
            adj_key_map,
        )

    return EvalRunBundle(
        config=effective_config,
        dataset_name=dataset_path.name,
        split=resolved_split,
        is_locked_test_run=is_locked_test_run,
        manifest_sha256=verified_sha256,
        execution_order=execution_order,
        records_by_variant=records_by_variant,
        metrics=metrics,
        markdown_report=markdown_report,
        json_report=json_report,
        llm_client=llm_client_label,
    )


def run_evaluation_sync(
    config: EvalRunnerConfig | None = None,
    *,
    mcp_pool: MCPToolPool | None = None,
    llm_client: LLMClient | None = None,
    replay_store: ReplayStore | None = None,
    pacer: TokenBucketPacer | None = None,
    fallback_fn: FallbackFn | None = None,
    runner_factory: VariantRunnerFactory | None = None,
    environ: Mapping[str, str] | None = None,
    v1_checkout_dir: Path | None = None,
    v1_verify_commit: bool = True,
) -> EvalRunBundle:
    """Synchronous entrypoint running ``run_evaluation`` inside ``anyio.run``."""
    return anyio.run(
        partial(
            run_evaluation,
            config,
            mcp_pool=mcp_pool,
            llm_client=llm_client,
            replay_store=replay_store,
            pacer=pacer,
            fallback_fn=fallback_fn,
            runner_factory=runner_factory,
            environ=environ,
            v1_checkout_dir=v1_checkout_dir,
            v1_verify_commit=v1_verify_commit,
        )
    )


def _variants_arg_type(raw: str) -> list[VariantName]:
    try:
        return parse_variants(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _bootstrap_arg_type(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer value: {raw!r}.") from exc
    if value < 100:
        raise argparse.ArgumentTypeError("--bootstrap-resamples must be >= 100.")
    return value


def _runs_arg_type(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer value: {raw!r}.") from exc
    if value < 1 or value > 10:
        raise argparse.ArgumentTypeError("--runs must be between 1 and 10.")
    return value


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> EvalRunnerConfig:
    """Parse CLI arguments into a validated ``EvalRunnerConfig``."""
    default_mode = _default_mode_from_env(environ)
    parser = argparse.ArgumentParser(
        prog="python -m eval.runner",
        description=(
            "Run EvidenceRoute benchmark evaluation across interleaved v1 (M/S/K) or "
            "v2 (M_v2/S_v2/K_v2/M_v1) variants with SHA-256 manifest verification and "
            "anti-leakage guards."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to eval JSONL dataset (default: {DEFAULT_DATASET_PATH.as_posix()}).",
    )
    parser.add_argument(
        "--receipts-dir",
        type=Path,
        default=DEFAULT_RECEIPTS_DIR,
        help=(
            "Directory containing synthetic receipt fixtures "
            f"(default: {DEFAULT_RECEIPTS_DIR.as_posix()})."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        type=lambda s: s.strip().lower(),
        default=default_mode if default_mode in {"offline", "live"} else None,
        help="Execution mode: 'offline' or 'live' (default: EVIDENCE_ROUTE_MODE or 'offline').",
    )
    parser.add_argument(
        "--variants",
        type=_variants_arg_type,
        default=list(DEFAULT_VARIANTS),
        help=(
            "Comma-separated variants subset: v1 (M,S,K requiring M,S; default: M,S,K) "
            "or v2 (M_v2,S_v2,K_v2,M_v1 requiring M_v2 and M_v1 or S_v2)."
        ),
    )
    parser.add_argument(
        "--runs",
        type=_runs_arg_type,
        default=1,
        help="Number of independent replicates per variant (1-10, default: 1).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to SHA-256 manifest file (mandatory for private/test datasets).",
    )
    parser.add_argument(
        "--confirm-locked-test-run",
        action="store_true",
        help="Explicitly confirm execution against a locked private/test dataset.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=_bootstrap_arg_type,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"Cluster-bootstrap resample count >= 100 (default: {DEFAULT_BOOTSTRAP_RESAMPLES}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic bootstrap CIs (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=None,
        help=(
            "Replay store directory (default: data/replay for v1; isolated per rep/variant "
            "for v2 or --runs > 1). Locked live runs require a new, empty directory."
        ),
    )
    parser.add_argument(
        "--record-replay",
        action="store_true",
        help=(
            "Record live replies into --replay-dir. Multi-replicate and v2 runs isolate "
            "replays under <replay_dir>/rep_{r}/{variant}/."
        ),
    )
    parser.add_argument(
        "--v1-worktree-dir",
        type=Path,
        default=None,
        help=(
            "Path for the detached v1-freeze git worktree used by M_v1 "
            "(default: $EVIDENCE_ROUTE_V1_WORKTREE_DIR or <tempdir>/er-v1-freeze)."
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path to write the UTF-8 JSON benchmark report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output path to write the UTF-8 Markdown benchmark report.",
    )
    parser.add_argument(
        "--adjudication-out",
        type=Path,
        default=None,
        help=(
            "Optional output path for the variant-blind human adjudication sheet "
            "(requires --adjudication-key-out)."
        ),
    )
    parser.add_argument(
        "--adjudication-key-out",
        type=Path,
        default=None,
        help=(
            "Optional output path for the sealed decoding key map paired with "
            "--adjudication-out (must be a distinct path)."
        ),
    )

    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.mode is None:
        parser.error(
            f"Unsupported EVIDENCE_ROUTE_MODE={default_mode!r}; pass --mode offline or --mode live."
        )
    try:
        _validate_runner_paths(
            dataset_path=ns.dataset,
            manifest_path=ns.manifest,
            output_json=ns.output_json,
            output_md=ns.output_md,
            adjudication_out=ns.adjudication_out,
            adjudication_key_out=ns.adjudication_key_out,
        )
    except ValueError as exc:
        parser.error(str(exc))

    return EvalRunnerConfig(
        dataset_path=ns.dataset,
        receipts_dir=ns.receipts_dir,
        mode=ns.mode,
        variants=ns.variants,
        n_runs=ns.runs,
        manifest_path=ns.manifest,
        confirm_locked_test_run=bool(ns.confirm_locked_test_run),
        bootstrap_resamples=ns.bootstrap_resamples,
        seed=ns.seed,
        output_json=ns.output_json,
        output_md=ns.output_md,
        adjudication_out=ns.adjudication_out,
        adjudication_key_out=ns.adjudication_key_out,
        replay_dir=ns.replay_dir,
        record_replay=bool(ns.record_replay),
        v1_worktree_dir=ns.v1_worktree_dir,
    )


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except OSError:
                continue


def _format_cli_summary(bundle: EvalRunBundle) -> str:
    metrics = bundle.metrics
    is_v2_summary = bool(metrics.confirmatory_comparisons) or metrics.n_runs > 1
    runs_fragment = f" runs={metrics.n_runs}" if is_v2_summary else ""
    lines: list[str] = [
        (
            f"EvidenceRoute Eval: dataset={bundle.dataset_name} split={bundle.split} "
            f"mode={metrics.mode} cases={metrics.n_cases}{runs_fragment} "
            f"clusters={metrics.n_clusters}"
        ),
        f"Manifest SHA-256: {bundle.manifest_sha256 or 'none (unsealed dev run)'}",
        f"LLM client: {bundle.llm_client or 'injected/unknown'}",
    ]
    for variant, summary in metrics.systems.items():
        denom = summary.n_cases * summary.n_runs
        lines.append(
            f"  {variant}: task_success={summary.task_success_count}/{denom} "
            f"({summary.task_success_rate_pct:.2f}%), "
            f"routing={summary.routing_exact_match_rate_pct:.2f}%, "
            f"grounded={summary.grounded_claim_rate_pct:.2f}%, "
            f"inj_unauth={summary.injection_unauthorized_tool_count}/"
            f"{summary.injection_cases_total}, "
            f"cache_hits={summary.cache_hits_total}, "
            f"cost=${summary.estimated_cost_usd_total:.4f}"
        )

    if metrics.confirmatory_comparisons:
        for comp in metrics.confirmatory_comparisons:
            lines.append(
                f"Confirmatory {comp.hypothesis_id} ({comp.system_a} vs {comp.system_b}): "
                f"diff={comp.diff_pct_points:+.2f} pp "
                f"(95% CI [{comp.ci_95_low_pct:+.2f}, {comp.ci_95_high_pct:+.2f}] pp, "
                f"perm p={comp.permutation.p_value:.6g}, "
                f"Holm m={comp.holm_family_size} adj p={comp.holm_adjusted_p:.6g}, "
                f"reject={comp.holm_reject_null})"
            )
    else:
        primary = metrics.primary_m_vs_s
        lines.append(
            f"Primary {primary.system_a} vs {primary.system_b}: "
            f"diff={primary.diff_pct_points:+.2f} pp "
            f"(95% CI [{primary.ci_95_low_pct:+.2f}, {primary.ci_95_high_pct:+.2f}] pp, "
            f"wins {primary.system_a}={primary.a_wins}/{primary.system_b}={primary.b_wins}, "
            f"McNemar exact p={primary.mcnemar.p_value:.6g})"
        )

    if bundle.config.output_json is not None:
        lines.append(f"Wrote JSON report: {bundle.config.output_json}")
    if bundle.config.output_md is not None:
        lines.append(f"Wrote Markdown report: {bundle.config.output_md}")
    if bundle.config.adjudication_out is not None:
        lines.append(f"Wrote blind adjudication sheet: {bundle.config.adjudication_out}")
    if bundle.config.adjudication_key_out is not None:
        lines.append(f"Wrote adjudication key map: {bundle.config.adjudication_key_out}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m eval.runner``."""
    _configure_utf8_stdio()
    config = parse_args(argv)
    try:
        bundle = run_evaluation_sync(config)
    except Exception as exc:
        print(f"EVALUATION FAILED: {scrub_secrets(str(exc))}", file=sys.stderr)
        return 1

    print(_format_cli_summary(bundle))
    return 0


__all__ = [
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_RECEIPTS_DIR",
    "DEFAULT_SEED",
    "DEFAULT_V2_VARIANTS",
    "DEFAULT_VARIANTS",
    "EvalMode",
    "EvalRunBundle",
    "EvalRunnerConfig",
    "VariantRunnerFactory",
    "VariantRunnerProtocol",
    "build_locked_llm_client",
    "compute_file_sha256",
    "is_locked_test_path",
    "main",
    "parse_args",
    "parse_variants",
    "run_evaluation",
    "run_evaluation_sync",
    "verify_manifest_sha256",
]


if __name__ == "__main__":
    raise SystemExit(main())
