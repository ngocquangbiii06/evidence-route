"""Single-case execution, telemetry capture, grading, and v1 single-replicate loop."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from pathlib import Path

from eval._runner_parts.client_clone import _build_error_run_result
from eval._runner_parts.config import EvalRunnerConfig, VariantRunnerFactory
from eval._runner_parts.isolation import (
    _build_in_process_variant_runner,
    _require_locked_live_replay_policy,
    _validate_injected_llm_client_for_locked_test,
    build_locked_llm_client,
)
from eval.common.telemetry import (
    CountingLLMClient as _CountingLLMClient,
)
from eval.common.telemetry import (
    extract_client_secrets as _extract_client_secrets,
)
from eval.common.telemetry import (
    merge_secrets as _merge_secrets,
)
from eval.common.telemetry import (
    scrub_evidence_items as _scrub_evidence_items,
)
from eval.common.telemetry import (
    scrub_final_response as _scrub_final_response,
)
from eval.common.telemetry import (
    scrub_trace_steps as _scrub_trace_steps,
)
from eval.datasets.schema import EvalCase
from eval.grade import grade_case
from eval.metrics import CaseExecutionRecord, VariantName
from eval.v1_bridge import V1FreezeBridgeRunner
from evidence_route.contracts import LLMClient
from evidence_route.llm import (
    FallbackFn,
    LLMClientError,
    OpenAICompatLLMClient,
    TokenBucketPacer,
    scrub_secrets,
)
from evidence_route.llm.replay import ReplayStore
from evidence_route.orchestrator.engine import EngineRunResult
from evidence_route.orchestrator.mcp_pool import MCPToolPool


def _resolve_dataset_split(cases: Sequence[EvalCase]) -> str:
    splits = sorted({case.split for case in cases})
    return splits[0] if len(splits) == 1 else "+".join(splits)


def _write_utf8_output(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def _record_case_result(
    records_by_variant: dict[VariantName, list[CaseExecutionRecord]],
    variant: VariantName,
    case: EvalCase,
    result: EngineRunResult,
    *,
    run_index: int,
    cache_hits: int,
    cost_usd: float,
    active_secrets: Sequence[str],
) -> None:
    grade = grade_case(case, result.response, result.trace, result.evidence)
    records_by_variant[variant].append(
        CaseExecutionRecord(
            case=case,
            grade=grade,
            trace=_scrub_trace_steps(result.trace, secrets=active_secrets),
            response=_scrub_final_response(result.response, secrets=active_secrets),
            evidence=_scrub_evidence_items(result.evidence, secrets=active_secrets),
            run_index=run_index,
            cache_hits=cache_hits,
            estimated_cost_usd=cost_usd,
        )
    )


async def _execute_in_process_case(
    variant: VariantName,
    case: EvalCase,
    *,
    effective_pool: MCPToolPool,
    counting_client: _CountingLLMClient,
    runner_factory: VariantRunnerFactory | None,
    run_id: str,
    trace_id: str,
    active_secrets: Sequence[str],
) -> tuple[EngineRunResult, int, float]:
    runner = (
        runner_factory(variant, effective_pool, counting_client)
        if runner_factory is not None
        else _build_in_process_variant_runner(variant, effective_pool, counting_client)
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
    return result, telemetry.cache_hits, telemetry.cost_usd


async def _execute_v1_bridge_case(
    rep_v1_bridge: V1FreezeBridgeRunner,
    case: EvalCase,
    *,
    run_id: str,
    trace_id: str,
    active_secrets: Sequence[str],
) -> tuple[EngineRunResult, int, float]:
    try:
        result = await rep_v1_bridge.run(
            case.query,
            attached_receipt_ids=case.attached_receipt_ids,
            run_id=run_id,
            trace_id=trace_id,
        )
        return result, rep_v1_bridge.last_cache_hits, rep_v1_bridge.last_cost_usd
    except (TimeoutError, LLMClientError, RuntimeError) as exc:
        result = _build_error_run_result(
            run_id=run_id,
            trace_id=trace_id,
            exc=exc,
            secrets=active_secrets,
        )
        return result, 0, 0.0


def _resolve_v1_base_llm_client(
    effective_config: EvalRunnerConfig,
    *,
    effective_model: str | None,
    is_locked_test_run: bool,
    llm_client: LLMClient | None,
    replay_store: ReplayStore | None,
    pacer: TokenBucketPacer | None,
    fallback_fn: FallbackFn | None,
    environ: Mapping[str, str] | None,
) -> LLMClient:
    if llm_client is not None:
        if is_locked_test_run:
            _validate_injected_llm_client_for_locked_test(llm_client, mode=effective_config.mode)
        return llm_client
    effective_replay_store = (
        replay_store
        if replay_store is not None
        else ReplayStore(base_dir=effective_config.replay_dir)
    )
    return build_locked_llm_client(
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


async def _run_single_replicate_v1(
    effective_config: EvalRunnerConfig,
    cases: Sequence[EvalCase],
    variants: Sequence[VariantName],
    *,
    effective_pool: MCPToolPool,
    effective_model: str | None,
    is_locked_test_run: bool,
    llm_client: LLMClient | None,
    replay_store: ReplayStore | None,
    pacer: TokenBucketPacer | None,
    fallback_fn: FallbackFn | None,
    runner_factory: VariantRunnerFactory | None,
    environ: Mapping[str, str] | None,
    active_secrets: tuple[str, ...],
    records_by_variant: dict[VariantName, list[CaseExecutionRecord]],
    execution_order: list[tuple[str, VariantName]],
) -> str:
    """Preserve exact v1 single-replicate shared-client behavior."""
    if is_locked_test_run and effective_config.mode == "live":
        _require_locked_live_replay_policy(
            record_replay=effective_config.record_replay,
            replay_dir=(
                replay_store.base_dir if replay_store is not None else effective_config.replay_dir
            ),
        )
    base_llm_client = _resolve_v1_base_llm_client(
        effective_config,
        effective_model=effective_model,
        is_locked_test_run=is_locked_test_run,
        llm_client=llm_client,
        replay_store=replay_store,
        pacer=pacer,
        fallback_fn=fallback_fn,
        environ=environ,
    )
    counting_client = _CountingLLMClient(base_llm_client)
    merged_secrets = _merge_secrets(
        active_secrets, _extract_client_secrets(base_llm_client, environ=environ)
    )
    llm_client_label = scrub_secrets(repr(base_llm_client), secrets=merged_secrets)

    async with AsyncExitStack() as exit_stack:
        if llm_client is None and isinstance(base_llm_client, OpenAICompatLLMClient):
            await exit_stack.enter_async_context(base_llm_client)

        for case_idx, case in enumerate(cases):
            offset = case_idx % len(variants)
            for variant in list(variants[offset:]) + list(variants[:offset]):
                execution_order.append((case.case_id, variant))
                run_id = f"eval_{variant.lower()}_{case.case_id}"
                trace_id = f"trace_{variant.lower()}_{case.case_id}"
                result, cache_hits, cost_usd = await _execute_in_process_case(
                    variant,
                    case,
                    effective_pool=effective_pool,
                    counting_client=counting_client,
                    runner_factory=runner_factory,
                    run_id=run_id,
                    trace_id=trace_id,
                    active_secrets=merged_secrets,
                )
                _record_case_result(
                    records_by_variant,
                    variant,
                    case,
                    result,
                    run_index=0,
                    cache_hits=cache_hits,
                    cost_usd=cost_usd,
                    active_secrets=merged_secrets,
                )
    return llm_client_label
