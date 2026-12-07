"""Isolated multi-replicate and v2 evaluation execution with per-rep checkpoints."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from eval._runner_parts.case_exec import (
    _execute_in_process_case,
    _execute_v1_bridge_case,
    _record_case_result,
    _write_utf8_output,
)
from eval._runner_parts.client_clone import _clone_isolated_injected_client
from eval._runner_parts.config import _REPO_ROOT, EvalRunnerConfig, VariantRunnerFactory
from eval._runner_parts.isolation import (
    _require_locked_live_replay_policy,
    _validate_injected_llm_client_for_locked_test,
    build_locked_llm_client,
)
from eval.common.telemetry import (
    CaseIsolatedReplayStore,
    CountingLLMClient,
    extract_client_secrets,
    merge_secrets,
)
from eval.datasets.schema import EvalCase
from eval.metrics import CaseExecutionRecord, VariantName
from eval.v1_bridge import DEFAULT_V1_WORKTREE_DIR, V1FreezeBridgeRunner
from evidence_route.contracts import LLMClient
from evidence_route.llm import (
    FallbackFn,
    OpenAICompatLLMClient,
    TokenBucketPacer,
    scrub_secrets,
)
from evidence_route.llm.replay import ReplayStore
from evidence_route.orchestrator.mcp_pool import MCPToolPool


@dataclass
class _ReplicateRunState:
    config: EvalRunnerConfig
    cases: Sequence[EvalCase]
    variants: Sequence[VariantName]
    effective_pool: MCPToolPool
    effective_model: str | None
    is_locked_test_run: bool
    llm_client: LLMClient | None
    shared_pacer: TokenBucketPacer
    fallback_fn: FallbackFn | None
    runner_factory: VariantRunnerFactory | None
    environ: Mapping[str, str] | None
    v1_checkout_dir: Path | None
    v1_verify_commit: bool
    active_secrets: tuple[str, ...]
    records_by_variant: dict[VariantName, list[CaseExecutionRecord]]
    execution_order: list[tuple[str, VariantName]]
    llm_client_label: str = ""


def _write_replicate_checkpoint(
    partial_json_path: Path,
    *,
    rep_num: int,
    total_replicates: int,
    dataset_name: str,
    manifest_sha256: str | None,
    records_by_variant: Mapping[VariantName, Sequence[CaseExecutionRecord]],
) -> None:
    payload = {
        "completed_replicates": rep_num,
        "total_replicates": total_replicates,
        "dataset_name": dataset_name,
        "manifest_sha256": manifest_sha256,
        "execution_records": {
            str(v): [r.model_dump(mode="json") for r in recs]
            for v, recs in records_by_variant.items()
        },
    }
    _write_utf8_output(
        partial_json_path,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def _build_v1_bridge(state: _ReplicateRunState, variant_replay_dir: Path) -> V1FreezeBridgeRunner:
    cfg = state.config
    return V1FreezeBridgeRunner(
        v1_checkout_dir=state.v1_checkout_dir,
        repo_root=_REPO_ROOT,
        worktree_dir=(
            cfg.v1_worktree_dir if cfg.v1_worktree_dir is not None else DEFAULT_V1_WORKTREE_DIR
        ),
        receipts_dir=cfg.receipts_dir,
        legal_chunks_path=_REPO_ROOT / "data" / "replay" / "legal_chunks.json",
        bi_demo_dir=_REPO_ROOT / "configs" / "bi_demo",
        mode=cfg.mode,
        is_locked_test_run=state.is_locked_test_run,
        replay_dir=variant_replay_dir,
        record_replay=cfg.record_replay,
        model=state.effective_model,
        prompt_version="v1",
        data_version=cfg.data_version,
        verify_commit=state.v1_verify_commit,
        environ=state.environ,
    )


async def _prepare_replicate_clients(
    state: _ReplicateRunState,
    isolated_replay_root: Path,
    rep_num: int,
    rep_stack: AsyncExitStack,
) -> tuple[
    dict[VariantName, CountingLLMClient],
    dict[VariantName, CaseIsolatedReplayStore],
    V1FreezeBridgeRunner | None,
]:
    cfg = state.config
    rep_clients: dict[VariantName, CountingLLMClient] = {}
    rep_stores: dict[VariantName, CaseIsolatedReplayStore] = {}
    rep_v1_bridge: V1FreezeBridgeRunner | None = None

    for variant in state.variants:
        variant_replay_dir = isolated_replay_root / f"rep_{rep_num}" / variant
        if variant == "M_v1" and state.runner_factory is None:
            rep_v1_bridge = await rep_stack.enter_async_context(
                _build_v1_bridge(state, variant_replay_dir)
            )
            continue

        variant_store = CaseIsolatedReplayStore(base_dir=variant_replay_dir)
        if state.llm_client is not None:
            variant_base, uses_store = await _clone_isolated_injected_client(
                state.llm_client,
                variant_store=variant_store,
                mode=cfg.mode,
                record_replay=cfg.record_replay,
                shared_pacer=state.shared_pacer,
                rep_stack=rep_stack,
            )
            if uses_store:
                rep_stores[variant] = variant_store
            rep_clients[variant] = CountingLLMClient(variant_base)
            continue

        variant_base = build_locked_llm_client(
            mode=cfg.mode,
            is_locked_test_run=state.is_locked_test_run,
            replay_store=variant_store,
            pacer=state.shared_pacer,
            model=state.effective_model,
            prompt_version=cfg.prompt_version,
            data_version=cfg.data_version,
            read_replay=(cfg.mode != "live"),
            record_replay=cfg.record_replay,
            fallback_fn=state.fallback_fn,
            environ=state.environ,
        )
        if isinstance(variant_base, OpenAICompatLLMClient):
            await rep_stack.enter_async_context(variant_base)
        state.active_secrets = merge_secrets(
            state.active_secrets, extract_client_secrets(variant_base, environ=state.environ)
        )
        if not state.llm_client_label:
            state.llm_client_label = scrub_secrets(repr(variant_base), secrets=state.active_secrets)
        rep_stores[variant] = variant_store
        rep_clients[variant] = CountingLLMClient(variant_base)

    return rep_clients, rep_stores, rep_v1_bridge


async def _run_replicate_cases(
    state: _ReplicateRunState,
    rep_num: int,
    rep_clients: Mapping[VariantName, CountingLLMClient],
    rep_stores: Mapping[VariantName, CaseIsolatedReplayStore],
    rep_v1_bridge: V1FreezeBridgeRunner | None,
) -> None:
    run_index = rep_num - 1
    rep_suffix = f"_rep{rep_num}" if state.config.n_runs > 1 else ""
    for case_idx, case in enumerate(state.cases):
        offset = (rep_num - 1 + case_idx) % len(state.variants)
        rotated = list(state.variants[offset:]) + list(state.variants[:offset])
        for variant in rotated:
            state.execution_order.append((case.case_id, variant))
            run_id = f"eval_{variant.lower()}_{case.case_id}{rep_suffix}"
            trace_id = f"trace_{variant.lower()}_{case.case_id}{rep_suffix}"
            if variant in rep_stores:
                rep_stores[variant].set_active_case(case.case_id)
            if variant == "M_v1" and state.runner_factory is None:
                assert rep_v1_bridge is not None
                result, hits, cost = await _execute_v1_bridge_case(
                    rep_v1_bridge,
                    case,
                    run_id=run_id,
                    trace_id=trace_id,
                    active_secrets=state.active_secrets,
                )
            else:
                result, hits, cost = await _execute_in_process_case(
                    variant,
                    case,
                    effective_pool=state.effective_pool,
                    counting_client=rep_clients[variant],
                    runner_factory=state.runner_factory,
                    run_id=run_id,
                    trace_id=trace_id,
                    active_secrets=state.active_secrets,
                )
            _record_case_result(
                state.records_by_variant,
                variant,
                case,
                result,
                run_index=run_index,
                cache_hits=hits,
                cost_usd=cost,
                active_secrets=state.active_secrets,
            )


async def _run_isolated_replicates(
    state: _ReplicateRunState,
    *,
    replay_store: ReplayStore | None,
    verified_sha256: str | None,
    partial_json_path: Path | None,
) -> str:
    """Execute v2 or multi-replicate runs with per-(replicate, variant) isolated replay dirs."""
    cfg = state.config
    if state.llm_client is not None:
        if state.is_locked_test_run:
            _validate_injected_llm_client_for_locked_test(state.llm_client, mode=cfg.mode)
        state.llm_client_label = scrub_secrets(repr(state.llm_client), secrets=state.active_secrets)

    configured_root = replay_store.base_dir if replay_store is not None else cfg.replay_dir
    if state.is_locked_test_run and cfg.mode == "live":
        _require_locked_live_replay_policy(
            record_replay=cfg.record_replay, replay_dir=configured_root
        )

    async with AsyncExitStack() as outer_stack:
        if configured_root is not None:
            isolated_root = Path(configured_root)
        else:
            isolated_root = Path(
                outer_stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="evidence_route_eval_rep_")
                )
            )
        for rep_num in range(1, cfg.n_runs + 1):
            async with AsyncExitStack() as rep_stack:
                rep_clients, rep_stores, rep_v1_bridge = await _prepare_replicate_clients(
                    state, isolated_root, rep_num, rep_stack
                )
                await _run_replicate_cases(state, rep_num, rep_clients, rep_stores, rep_v1_bridge)
            if partial_json_path is not None:
                _write_replicate_checkpoint(
                    partial_json_path,
                    rep_num=rep_num,
                    total_replicates=cfg.n_runs,
                    dataset_name=cfg.dataset_path.name,
                    manifest_sha256=verified_sha256,
                    records_by_variant=state.records_by_variant,
                )
    return state.llm_client_label
