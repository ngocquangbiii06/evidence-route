"""Evaluation guards, run dispatch, and artifact output helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from eval._runner_parts.case_exec import (
    _run_single_replicate_v1,
    _write_utf8_output,
)
from eval._runner_parts.config import (
    _LOCKED_TEST_SPLITS,
    DEFAULT_V2_VARIANTS,
    REGISTERED_TEST_V2_MODEL,
    EvalRunnerConfig,
    _is_v2_variants,
)
from eval._runner_parts.isolation import (
    _innermost_llm_client,
    _require_locked_live_replay_policy,
    _validate_injected_llm_client_for_locked_test,
    is_locked_test_path,
)
from eval._runner_parts.manifest import verify_manifest_sha256
from eval._runner_parts.replicates import _ReplicateRunState, _run_isolated_replicates
from eval.datasets.schema import EvalCase, validate_eval_dataset
from eval.metrics import CaseExecutionRecord, VariantName
from eval.report import (
    export_blind_adjudication_sheet,
    write_blind_adjudication_artifacts,
)
from evidence_route.contracts import LLMClient
from evidence_route.llm import TokenBucketPacer
from evidence_route.llm.replay import ReplayStore


def _load_and_guard_cases(
    cfg: EvalRunnerConfig,
) -> tuple[list[EvalCase], list[str], bool, str | None]:
    dataset_path = cfg.dataset_path
    manifest_path = cfg.manifest_path
    confirm_locked = cfg.confirm_locked_test_run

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


def _write_run_outputs(
    cfg: EvalRunnerConfig,
    cases: Sequence[EvalCase],
    records_by_variant: Mapping[VariantName, list[CaseExecutionRecord]],
    *,
    json_report: str,
    markdown_report: str,
    partial_json_path: Path | None,
) -> None:
    if cfg.output_json is not None:
        _write_utf8_output(cfg.output_json, json_report)
        if partial_json_path is not None and partial_json_path.exists():
            partial_json_path.unlink()
    if cfg.output_md is not None:
        _write_utf8_output(cfg.output_md, markdown_report)
    if cfg.adjudication_out is not None and cfg.adjudication_key_out is not None:
        adj_rows, adj_key_map = export_blind_adjudication_sheet(
            cases, records_by_variant, seed=cfg.seed
        )
        write_blind_adjudication_artifacts(
            cfg.adjudication_out, cfg.adjudication_key_out, adj_rows, adj_key_map
        )
