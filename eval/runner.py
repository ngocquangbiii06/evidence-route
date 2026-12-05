"""Fair interleaved evaluation runner with SHA-256 manifest verification and anti-leakage locks."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import math
import os
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, cast

import anyio
from pydantic import BaseModel, ConfigDict, Field, field_validator

from eval.datasets.schema import EvalCase, validate_eval_dataset
from eval.grade import grade_case
from eval.metrics import (
    BenchmarkMetrics,
    CaseExecutionRecord,
    VariantName,
    compute_benchmark_metrics,
)
from eval.report import render_json_report, render_markdown_report
from evidence_route.contracts import (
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
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_SEED = 42

_VALID_VARIANTS: frozenset[str] = frozenset({"M", "S", "K"})
_REQUIRED_VARIANTS: frozenset[str] = frozenset({"M", "S"})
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


def parse_variants(raw: str | Sequence[str]) -> list[VariantName]:
    """Parse and validate a comma-separated string or sequence of system variants.

    Preserves caller ordering, rejects duplicates or unknown variants, and requires
    both ``"M"`` and ``"S"`` so the primary confirmatory comparison can always run.
    """
    if isinstance(raw, str):
        tokens = [part.strip() for part in raw.split(",")]
        if not tokens or any(not tok for tok in tokens):
            raise ValueError(
                f"Invalid variants specification {raw!r}; expected comma-separated subset of M,S,K."
            )
    elif isinstance(raw, Sequence):
        tokens = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Invalid variant entry {item!r}; expected one of 'M', 'S', 'K'.")
            tokens.append(item.strip())
    else:
        raise ValueError(f"Unsupported variants value type: {type(raw).__name__}.")

    ordered: list[VariantName] = []
    seen: set[str] = set()
    for token in tokens:
        if token not in _VALID_VARIANTS:
            raise ValueError(
                f"Unsupported variant {token!r}; allowed variants are 'M', 'S', and 'K'."
            )
        if token in seen:
            raise ValueError(f"Duplicate variant {token!r} in variants list.")
        seen.add(token)
        ordered.append(cast(VariantName, token))

    missing_required = sorted(_REQUIRED_VARIANTS - seen)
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
    """Return True when dataset_path resides under a private directory or targets test.jsonl."""
    candidates = (dataset_path, Path(os.path.normpath(str(dataset_path))))
    for candidate in candidates:
        parts_lower = [part.lower() for part in candidate.parts]
        if "private" in parts_lower or candidate.name.lower() == "test.jsonl":
            return True
    return False


class EvalRunnerConfig(BaseModel):
    """Validated configuration for an EvidenceRoute evaluation benchmark run."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    dataset_path: Path = Field(default=DEFAULT_DATASET_PATH)
    receipts_dir: Path = Field(default=DEFAULT_RECEIPTS_DIR)
    mode: EvalMode = Field(default="offline")
    variants: list[VariantName] = Field(default_factory=lambda: list(DEFAULT_VARIANTS))
    manifest_path: Path | None = None
    confirm_locked_test_run: bool = False
    bootstrap_resamples: int = Field(default=DEFAULT_BOOTSTRAP_RESAMPLES, ge=100)
    seed: int = Field(default=DEFAULT_SEED)
    output_json: Path | None = None
    output_md: Path | None = None
    model: str | None = None
    prompt_version: str = Field(default=DEFAULT_PROMPT_VERSION, min_length=1)
    data_version: str = Field(default=DEFAULT_DATA_VERSION, min_length=1)
    replay_dir: Path | None = None
    record_replay: bool = False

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


def verify_manifest_sha256(dataset_path: Path, manifest_path: Path) -> str:
    """Verify ``dataset_path`` against a SHA-256 manifest file and return the verified hex digest.

    Supports standard ``sha256sum`` format (``<64-hex>  <filename>`` or
    ``<64-hex> *<filename>``) as well as a single-line bare ``<64-hex>`` digest.
    Raises ``FileNotFoundError`` if either file is missing, or ``ValueError`` if
    syntax is invalid, the expected filename does not match, or the digest mismatches.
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

    if len(non_empty_lines) == 1:
        bare_match = _BARE_SHA256_RE.fullmatch(non_empty_lines[0])
        if bare_match is not None:
            expected_digest = bare_match.group("digest").lower()

    if expected_digest is None:
        matched_digests: list[str] = []
        for line_no, line in enumerate(non_empty_lines, start=1):
            entry_match = _SHA256SUM_LINE_RE.fullmatch(line)
            if entry_match is None:
                raise ValueError(
                    f"Invalid SHA-256 manifest syntax in {manifest}:{line_no}: "
                    "expected '<64-hex>  <filename>' or a single bare '<64-hex>' digest."
                )
            basename = _extract_manifest_basename(entry_match.group("filename"))
            if not basename:
                raise ValueError(f"Invalid filename in SHA-256 manifest {manifest}:{line_no}.")
            if basename == target.name:
                matched_digests.append(entry_match.group("digest").lower())

        if not matched_digests:
            raise ValueError(
                f"Manifest {manifest} does not contain a matching entry for {target.name!r}."
            )
        if len(matched_digests) > 1:
            raise ValueError(
                f"Manifest {manifest} contains duplicate entries matching {target.name!r}."
            )
        expected_digest = matched_digests[0]

    actual_digest = compute_file_sha256(target)
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise ValueError(
            f"SHA-256 mismatch for {target.name!r}: "
            f"expected {expected_digest}, got {actual_digest}."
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
        record_replay=bool(record_replay),
        fallback_fn=effective_fallback,
        pacer=resolved_pacer,
        environ=env,
    )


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


def _require_isolated_replay_dir(replay_dir: Path | None) -> None:
    """Locked live runs record into their own empty replay dir so no earlier reply is reused."""
    if replay_dir is None:
        raise ValueError(
            "Locked live test runs need --replay-dir pointing at a new, empty directory."
        )
    llm_dir = Path(replay_dir) / "llm"
    if llm_dir.is_dir() and any(llm_dir.glob("*.json")):
        raise ValueError(
            f"Locked live test runs need an empty replay dir; {llm_dir} already has replies."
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
    if mode == "live" and isinstance(_innermost_llm_client(llm_client), ReplayLLMClient):
        raise ValueError(
            "Locked live test runs cannot use an injected replay-only client; "
            "it would label replayed answers as live."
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
        mode=config.mode,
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
) -> EvalRunBundle:
    """Execute interleaved M/S/K benchmark evaluation with SHA-256 & anti-leakage locks."""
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

    # 3. Post-load guard for any dataset containing split == "test".
    has_test_split = any(case.split == "test" for case in cases)
    is_locked_test_run = path_is_locked or has_test_split
    if is_locked_test_run:
        if manifest_path is None or not confirm_locked:
            raise PermissionError(
                f"Dataset {dataset_path} contains split='test' cases; "
                "both --manifest and --confirm-locked-test-run are mandatory."
            )
        if verified_sha256 is None:
            verified_sha256 = verify_manifest_sha256(dataset_path, manifest_path)

    # 4. Enforce single-provider lock on locked test runs.
    if is_locked_test_run and fallback_fn is not None:
        raise ValueError(
            "fallback_fn is forbidden on locked test runs (single-provider lock per plan §5)."
        )

    # 5. Build ONE shared MCPToolPool and ONE shared telemetry-wrapped LLMClient across variants.
    effective_pool = mcp_pool if mcp_pool is not None else _build_shared_mcp_pool(effective_config)
    owns_llm_client = llm_client is None
    if llm_client is not None:
        if is_locked_test_run:
            _validate_injected_llm_client_for_locked_test(llm_client, mode=effective_config.mode)
        base_llm_client = llm_client
    else:
        if is_locked_test_run and effective_config.mode == "live":
            _require_locked_live_replay_policy(
                record_replay=effective_config.record_replay,
                replay_dir=(
                    replay_store.base_dir
                    if replay_store is not None
                    else effective_config.replay_dir
                ),
            )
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
            model=effective_config.model,
            prompt_version=effective_config.prompt_version,
            data_version=effective_config.data_version,
            record_replay=effective_config.record_replay,
            fallback_fn=fallback_fn,
            environ=environ,
        )

    counting_client = _CountingLLMClient(base_llm_client)
    active_secrets = _extract_client_secrets(base_llm_client, environ=environ)

    variants = list(effective_config.variants)
    records_by_variant: dict[VariantName, list[CaseExecutionRecord]] = {v: [] for v in variants}
    execution_order: list[tuple[str, VariantName]] = []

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
                elif variant in ("M", "K"):
                    runner = OrchestratorEngine(
                        mcp_pool=effective_pool,
                        variant=variant,
                        llm_client=counting_client,
                    )
                else:
                    runner = SingleAgentRunner(
                        mcp_pool=effective_pool,
                        llm_client=counting_client,
                    )

                with counting_client.capture() as telemetry:
                    result = await runner.run(
                        case.query,
                        attached_receipt_ids=case.attached_receipt_ids,
                        run_id=run_id,
                        trace_id=trace_id,
                    )

                grade = grade_case(case, result.response, result.trace, result.evidence)
                safe_trace = _scrub_trace_steps(result.trace, secrets=active_secrets)
                records_by_variant[variant].append(
                    CaseExecutionRecord(
                        case=case,
                        grade=grade,
                        trace=safe_trace,
                        cache_hits=telemetry.cache_hits,
                        estimated_cost_usd=telemetry.cost_usd,
                    )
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
    json_report = render_json_report(metrics, manifest_sha256=verified_sha256)

    if effective_config.output_json is not None:
        _write_utf8_output(effective_config.output_json, json_report)
    if effective_config.output_md is not None:
        _write_utf8_output(effective_config.output_md, markdown_report)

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
        llm_client=scrub_secrets(repr(base_llm_client), secrets=active_secrets),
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
            "Run EvidenceRoute benchmark evaluation across interleaved M/S/K variants "
            "with SHA-256 manifest verification and anti-leakage guards."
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
        help="Comma-separated variants subset containing both M and S (default: M,S,K).",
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
            "Replay store directory (default: data/replay). Locked live runs require a new, "
            "empty directory."
        ),
    )
    parser.add_argument(
        "--record-replay",
        action="store_true",
        help=(
            "Record live replies into --replay-dir. Within one run, identical requests "
            "(for example M and K decomposer calls) then share one recorded reply."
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

    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.mode is None:
        parser.error(
            f"Unsupported EVIDENCE_ROUTE_MODE={default_mode!r}; pass --mode offline or --mode live."
        )

    return EvalRunnerConfig(
        dataset_path=ns.dataset,
        receipts_dir=ns.receipts_dir,
        mode=ns.mode,
        variants=ns.variants,
        manifest_path=ns.manifest,
        confirm_locked_test_run=bool(ns.confirm_locked_test_run),
        bootstrap_resamples=ns.bootstrap_resamples,
        seed=ns.seed,
        output_json=ns.output_json,
        output_md=ns.output_md,
        replay_dir=ns.replay_dir,
        record_replay=bool(ns.record_replay),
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
    primary = metrics.primary_m_vs_s
    lines: list[str] = [
        (
            f"EvidenceRoute Eval: dataset={bundle.dataset_name} split={bundle.split} "
            f"mode={metrics.mode} cases={metrics.n_cases} clusters={metrics.n_clusters}"
        ),
        f"Manifest SHA-256: {bundle.manifest_sha256 or 'none (unsealed dev run)'}",
        f"LLM client: {bundle.llm_client or 'injected/unknown'}",
    ]
    for variant, summary in metrics.systems.items():
        lines.append(
            f"  {variant}: task_success={summary.task_success_count}/{summary.n_cases} "
            f"({summary.task_success_rate_pct:.2f}%), "
            f"routing={summary.routing_exact_match_rate_pct:.2f}%, "
            f"grounded={summary.grounded_claim_rate_pct:.2f}%, "
            f"inj_unauth={summary.injection_unauthorized_tool_count}/"
            f"{summary.injection_cases_total}, "
            f"cache_hits={summary.cache_hits_total}, "
            f"cost=${summary.estimated_cost_usd_total:.4f}"
        )
    lines.append(
        f"Primary M vs S: diff={primary.diff_pct_points:+.2f} pp "
        f"(95% CI [{primary.ci_95_low_pct:+.2f}, {primary.ci_95_high_pct:+.2f}] pp, "
        f"wins M={primary.a_wins}/S={primary.b_wins}, "
        f"McNemar exact p={primary.mcnemar.p_value:.6g})"
    )
    if bundle.config.output_json is not None:
        lines.append(f"Wrote JSON report: {bundle.config.output_json}")
    if bundle.config.output_md is not None:
        lines.append(f"Wrote Markdown report: {bundle.config.output_md}")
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
