"""Top-level evaluation orchestration: guards, dispatch, metrics, reports, and sync wrapper."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TypedDict, Unpack

import anyio

from eval._runner_parts.case_exec import (
    _resolve_dataset_split,
    _run_single_replicate_v1,
    _write_utf8_output,
)
from eval._runner_parts.config import (
    _LOCKED_TEST_SPLITS,
    DEFAULT_V2_VARIANTS,
    REGISTERED_TEST_V2_MODEL,
    EvalRunBundle,
    EvalRunnerConfig,
    VariantRunnerFactory,
    _is_v2_variants,
)
from eval._runner_parts.isolation import (
    _build_shared_mcp_pool,
    _innermost_llm_client,
    _require_locked_live_replay_policy,
    _validate_injected_llm_client_for_locked_test,
    is_locked_test_path,
)
from eval._runner_parts.manifest import verify_manifest_sha256
from eval._runner_parts.replicates import _ReplicateRunState, _run_isolated_replicates
from eval.common.telemetry import extract_client_secrets
from eval.datasets.schema import EvalCase, validate_eval_dataset
from eval.metrics import VariantName, compute_benchmark_metrics
from eval.report import (
    export_blind_adjudication_sheet,
    render_json_report,
    render_markdown_report,
    write_blind_adjudication_artifacts,
)
from evidence_route.contracts import LLMClient
from evidence_route.llm import FallbackFn, TokenBucketPacer
from evidence_route.llm.replay import ReplayStore
from evidence_route.orchestrator.mcp_pool import MCPToolPool


class RunEvaluationKwargs(TypedDict, total=False):
    mcp_pool: MCPToolPool | None
    llm_client: LLMClient | None
    replay_store: ReplayStore | None
    pacer: TokenBucketPacer | None
    fallback_fn: FallbackFn | None
    runner_factory: VariantRunnerFactory | None
    environ: Mapping[str, str] | None
    v1_checkout_dir: Path | None
    v1_verify_commit: bool


def _load_and_guard_cases(
    cfg: EvalRunnerConfig,
) -> tuple[list[EvalCase], list[str], bool, str | None]:
    dataset_path, manifest_path, confirm_locked = (
        cfg.dataset_path,
        cfg.manifest_path,
        cfg.confirm_locked_test_run,
    )
    path_is_locked = is_locked_test_path(dataset_path)
    if path_is_locked and (manifest_path is None or not confirm_locked):
        raise PermissionError(
            f"Refusing to access locked private/test dataset {dataset_path}: "
            "both --manifest and --confirm-locked-test-run are mandatory."
        )

    verified_sha256 = (
        verify_manifest_sha256(dataset_path, manifest_path) if manifest_path is not None else None
    )
    cases = validate_eval_dataset(dataset_path, cfg.receipts_dir)
    if not cases:
        raise ValueError(f"Evaluation dataset {dataset_path} contains no cases.")

    locked_splits = sorted({case.split for case in cases if case.split in _LOCKED_TEST_SPLITS})
    is_locked_test_run = path_is_locked or bool(locked_splits)
    if is_locked_test_run:
        if manifest_path is None or not confirm_locked:
            split_desc = ", ".join(f"split={s!r}" for s in locked_splits) or "split='test'"
            raise PermissionError(
                f"Dataset {dataset_path} contains {split_desc} cases; "
                "both --manifest and --confirm-locked-test-run are mandatory."
            )
        if verified_sha256 is None:
            verified_sha256 = verify_manifest_sha256(dataset_path, manifest_path)
    return cases, locked_splits, is_locked_test_run, verified_sha256


def _enforce_sealed_test_v2_locks(
    cfg: EvalRunnerConfig,
    variants: Sequence[VariantName],
    locked_splits: Sequence[str],
    *,
    replay_store: ReplayStore | None,
    llm_client: LLMClient | None,
    environ: Mapping[str, str] | None,
) -> str | None:
    if "test_v2" not in locked_splits and cfg.dataset_path.name.lower() != "test_v2.jsonl":
        return cfg.model
    if set(variants) != set(DEFAULT_V2_VARIANTS):
        raise ValueError(
            f"Sealed test_v2 evaluation requires all 4 registered variants "
            f"{list(DEFAULT_V2_VARIANTS)}, got {list(variants)}."
        )
    if cfg.n_runs != 3:
        raise ValueError(f"Sealed test_v2 evaluation requires n_runs=3, got {cfg.n_runs}.")
    if cfg.mode != "live":
        return cfg.model

    configured_root = replay_store.base_dir if replay_store is not None else cfg.replay_dir
    _require_locked_live_replay_policy(record_replay=cfg.record_replay, replay_dir=configured_root)
    if llm_client is not None:
        _validate_injected_llm_client_for_locked_test(llm_client, mode=cfg.mode)
        candidate = getattr(_innermost_llm_client(llm_client), "model", None)
    else:
        env_map = environ if environ is not None else os.environ
        candidate = (cfg.model or env_map.get("LLM_MODEL") or REGISTERED_TEST_V2_MODEL).strip()
    if candidate != REGISTERED_TEST_V2_MODEL:
        raise ValueError(
            f"Sealed live test_v2 runs require registered model "
            f"{REGISTERED_TEST_V2_MODEL!r}, got {candidate!r}."
        )
    return REGISTERED_TEST_V2_MODEL


async def _dispatch_evaluation_runs(
    state: _ReplicateRunState,
    *,
    replay_store: ReplayStore | None,
    pacer: TokenBucketPacer | None,
    verified_sha256: str | None,
    partial_json_path: Path | None,
) -> str:
    if state.config.n_runs <= 1 and not _is_v2_variants(state.variants):
        return await _run_single_replicate_v1(
            state.config,
            state.cases,
            state.variants,
            effective_pool=state.effective_pool,
            effective_model=state.effective_model,
            is_locked_test_run=state.is_locked_test_run,
            llm_client=state.llm_client,
            replay_store=replay_store,
            pacer=pacer,
            fallback_fn=state.fallback_fn,
            runner_factory=state.runner_factory,
            environ=state.environ,
            active_secrets=state.active_secrets,
            records_by_variant=state.records_by_variant,
            execution_order=state.execution_order,
        )
    return await _run_isolated_replicates(
        state,
        replay_store=replay_store,
        verified_sha256=verified_sha256,
        partial_json_path=partial_json_path,
    )


def _finalize_run_bundle(
    state: _ReplicateRunState,
    *,
    verified_sha256: str | None,
    partial_json_path: Path | None,
    llm_client_label: str,
) -> EvalRunBundle:
    cfg = state.config
    resolved_split = _resolve_dataset_split(state.cases)
    metrics = compute_benchmark_metrics(
        {str(v): recs for v, recs in state.records_by_variant.items()},
        dataset_name=cfg.dataset_path.name,
        split=resolved_split,
        mode=cfg.mode,
        bootstrap_resamples=cfg.bootstrap_resamples,
        seed=cfg.seed,
    )
    markdown_report = render_markdown_report(metrics, manifest_sha256=verified_sha256)
    json_report = render_json_report(
        metrics, manifest_sha256=verified_sha256, records_by_variant=state.records_by_variant
    )
    if cfg.output_json is not None:
        _write_utf8_output(cfg.output_json, json_report)
        if partial_json_path is not None and partial_json_path.exists():
            partial_json_path.unlink()
    if cfg.output_md is not None:
        _write_utf8_output(cfg.output_md, markdown_report)
    if cfg.adjudication_out is not None and cfg.adjudication_key_out is not None:
        adj_rows, adj_key_map = export_blind_adjudication_sheet(
            state.cases, state.records_by_variant, seed=cfg.seed
        )
        write_blind_adjudication_artifacts(
            cfg.adjudication_out, cfg.adjudication_key_out, adj_rows, adj_key_map
        )
    return EvalRunBundle(
        config=cfg,
        dataset_name=cfg.dataset_path.name,
        split=resolved_split,
        is_locked_test_run=state.is_locked_test_run,
        manifest_sha256=verified_sha256,
        execution_order=state.execution_order,
        records_by_variant=state.records_by_variant,
        metrics=metrics,
        markdown_report=markdown_report,
        json_report=json_report,
        llm_client=llm_client_label,
    )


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
    cfg = config if config is not None else EvalRunnerConfig()
    cases, locked_splits, is_locked_test_run, verified_sha256 = _load_and_guard_cases(cfg)
    if is_locked_test_run and fallback_fn is not None:
        raise ValueError(
            "fallback_fn is forbidden on locked test runs (single-provider lock per plan §5)."
        )

    variants = list(cfg.variants)
    effective_model = _enforce_sealed_test_v2_locks(
        cfg,
        variants,
        locked_splits,
        replay_store=replay_store,
        llm_client=llm_client,
        environ=environ,
    )
    partial_json_path = (
        cfg.output_json.with_name(f"{cfg.output_json.name}.partial.json")
        if cfg.output_json is not None
        else None
    )
    run_state = _ReplicateRunState(
        config=cfg,
        cases=cases,
        variants=variants,
        effective_pool=mcp_pool if mcp_pool is not None else _build_shared_mcp_pool(cfg),
        effective_model=effective_model,
        is_locked_test_run=is_locked_test_run,
        llm_client=llm_client,
        shared_pacer=pacer if pacer is not None else TokenBucketPacer(),
        fallback_fn=fallback_fn,
        runner_factory=runner_factory,
        environ=environ,
        v1_checkout_dir=v1_checkout_dir,
        v1_verify_commit=v1_verify_commit,
        active_secrets=extract_client_secrets(llm_client, environ=environ),
        records_by_variant={v: [] for v in variants},
        execution_order=[],
    )
    llm_client_label = await _dispatch_evaluation_runs(
        run_state,
        replay_store=replay_store,
        pacer=pacer,
        verified_sha256=verified_sha256,
        partial_json_path=partial_json_path,
    )
    return _finalize_run_bundle(
        run_state,
        verified_sha256=verified_sha256,
        partial_json_path=partial_json_path,
        llm_client_label=llm_client_label,
    )


def run_evaluation_sync(
    config: EvalRunnerConfig | None = None,
    **kwargs: Unpack[RunEvaluationKwargs],
) -> EvalRunBundle:
    """Synchronous entrypoint running ``run_evaluation`` inside ``anyio.run``."""
    return anyio.run(partial(run_evaluation, config, **kwargs))
