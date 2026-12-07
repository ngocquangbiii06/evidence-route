"""Fair interleaved evaluation runner with SHA-256 manifest verification and anti-leakage locks."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import anyio

from eval._runner_parts.case_exec import (
    _resolve_dataset_split,
    _run_single_replicate_v1,
    _write_utf8_output,
)
from eval._runner_parts.config import (
    _LOCKED_TEST_SPLITS,
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_DATASET_PATH,
    DEFAULT_RECEIPTS_DIR,
    DEFAULT_SEED,
    DEFAULT_V2_VARIANTS,
    DEFAULT_VARIANTS,
    REGISTERED_TEST_V2_MODEL,
    EvalMode,
    EvalRunBundle,
    EvalRunnerConfig,
    VariantRunnerFactory,
    VariantRunnerProtocol,
    _is_v2_variants,
    _validate_runner_paths,
    parse_variants,
)
from eval._runner_parts.isolation import (
    _build_shared_mcp_pool,
    _innermost_llm_client,
    _require_locked_live_replay_policy,
    _validate_injected_llm_client_for_locked_test,
    build_locked_llm_client,
    is_locked_test_path,
)
from eval._runner_parts.isolation import (
    _require_isolated_replay_dir as _require_isolated_replay_dir,
)
from eval._runner_parts.manifest import compute_file_sha256, verify_manifest_sha256
from eval._runner_parts.replicates import _ReplicateRunState, _run_isolated_replicates
from eval.common.telemetry import (
    CaseIsolatedReplayStore,
    CountingLLMClient,
)
from eval.common.telemetry import (
    extract_client_secrets as _extract_client_secrets,
)
from eval.datasets.schema import validate_eval_dataset
from eval.metrics import (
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
from evidence_route.contracts import LLMClient
from evidence_route.llm import (
    FallbackFn,
    TokenBucketPacer,
    scrub_secrets,
)
from evidence_route.llm.replay import ReplayStore
from evidence_route.orchestrator.mcp_pool import MCPToolPool
from evidence_route.shared.stdio import configure_utf8_stdio

_CaseIsolatedReplayStore = CaseIsolatedReplayStore
_CountingLLMClient = CountingLLMClient


def _default_mode_from_env(environ: Mapping[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ
    raw = env.get("EVIDENCE_ROUTE_MODE", "offline")
    cleaned = raw.strip().lower()
    return cleaned or "offline"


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
        llm_client_label = await _run_single_replicate_v1(
            effective_config,
            cases,
            variants,
            effective_pool=effective_pool,
            effective_model=effective_model,
            is_locked_test_run=is_locked_test_run,
            llm_client=llm_client,
            replay_store=replay_store,
            pacer=pacer,
            fallback_fn=fallback_fn,
            runner_factory=runner_factory,
            environ=environ,
            active_secrets=active_secrets,
            records_by_variant=records_by_variant,
            execution_order=execution_order,
        )
    else:
        rep_state = _ReplicateRunState(
            config=effective_config,
            cases=cases,
            variants=variants,
            effective_pool=effective_pool,
            effective_model=effective_model,
            is_locked_test_run=is_locked_test_run,
            llm_client=llm_client,
            shared_pacer=pacer if pacer is not None else TokenBucketPacer(),
            fallback_fn=fallback_fn,
            runner_factory=runner_factory,
            environ=environ,
            v1_checkout_dir=v1_checkout_dir,
            v1_verify_commit=v1_verify_commit,
            active_secrets=active_secrets,
            records_by_variant=records_by_variant,
            execution_order=execution_order,
        )
        llm_client_label = await _run_isolated_replicates(
            rep_state,
            replay_store=replay_store,
            verified_sha256=verified_sha256,
            partial_json_path=partial_json_path,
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
    configure_utf8_stdio(errors=None)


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
