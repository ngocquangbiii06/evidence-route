"""Fair interleaved evaluation runner with SHA-256 manifest verification and anti-leakage locks."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from eval._runner_parts.config import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_DATASET_PATH,
    DEFAULT_RECEIPTS_DIR,
    DEFAULT_SEED,
    DEFAULT_V2_VARIANTS,
    DEFAULT_VARIANTS,
    EvalMode,
    EvalRunBundle,
    EvalRunnerConfig,
    VariantRunnerFactory,
    VariantRunnerProtocol,
    _validate_runner_paths,
    parse_variants,
)
from eval._runner_parts.execute import run_evaluation, run_evaluation_sync
from eval._runner_parts.isolation import (
    _build_shared_mcp_pool as _build_shared_mcp_pool,
)
from eval._runner_parts.isolation import (
    _require_isolated_replay_dir as _require_isolated_replay_dir,
)
from eval._runner_parts.isolation import (
    _require_locked_live_replay_policy as _require_locked_live_replay_policy,
)
from eval._runner_parts.isolation import (
    _validate_injected_llm_client_for_locked_test as _validate_injected_llm_client_for_locked_test,
)
from eval._runner_parts.isolation import (
    build_locked_llm_client,
    is_locked_test_path,
)
from eval._runner_parts.manifest import compute_file_sha256, verify_manifest_sha256
from eval.common.telemetry import CaseIsolatedReplayStore, CountingLLMClient
from eval.metrics import VariantName
from evidence_route.llm import scrub_secrets
from evidence_route.shared.stdio import configure_utf8_stdio

_CaseIsolatedReplayStore = CaseIsolatedReplayStore
_CountingLLMClient = CountingLLMClient


def _default_mode_from_env(environ: Mapping[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ
    raw = env.get("EVIDENCE_ROUTE_MODE", "offline")
    cleaned = raw.strip().lower()
    return cleaned or "offline"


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


def _add_eval_core_args(parser: argparse.ArgumentParser, default_mode: str) -> None:
    add = parser.add_argument
    add(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Path to eval JSONL dataset (default: {DEFAULT_DATASET_PATH.as_posix()}).",
    )
    add(
        "--receipts-dir",
        type=Path,
        default=DEFAULT_RECEIPTS_DIR,
        help=(
            "Directory containing synthetic receipt fixtures "
            f"(default: {DEFAULT_RECEIPTS_DIR.as_posix()})."
        ),
    )
    add(
        "--mode",
        choices=("offline", "live"),
        type=lambda s: s.strip().lower(),
        default=default_mode if default_mode in {"offline", "live"} else None,
        help="Execution mode: 'offline' or 'live' (default: EVIDENCE_ROUTE_MODE or 'offline').",
    )
    add(
        "--variants",
        type=_variants_arg_type,
        default=list(DEFAULT_VARIANTS),
        help=(
            "Comma-separated variants subset: v1 (M,S,K requiring M,S; default: M,S,K) "
            "or v2 (M_v2,S_v2,K_v2,M_v1 requiring M_v2 and M_v1 or S_v2)."
        ),
    )
    add(
        "--runs",
        type=_runs_arg_type,
        default=1,
        help="Number of independent replicates per variant (1-10, default: 1).",
    )
    add(
        "--manifest",
        type=Path,
        default=None,
        help="Path to SHA-256 manifest file (mandatory for private/test datasets).",
    )
    add(
        "--confirm-locked-test-run",
        action="store_true",
        help="Explicitly confirm execution against a locked private/test dataset.",
    )
    add(
        "--bootstrap-resamples",
        type=_bootstrap_arg_type,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"Cluster-bootstrap resample count >= 100 (default: {DEFAULT_BOOTSTRAP_RESAMPLES}).",
    )
    add(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic bootstrap CIs (default: {DEFAULT_SEED}).",
    )


def _add_eval_io_args(parser: argparse.ArgumentParser) -> None:
    add = parser.add_argument
    add(
        "--replay-dir",
        type=Path,
        default=None,
        help=(
            "Replay store directory (default: data/replay for v1; isolated per rep/variant "
            "for v2 or --runs > 1). Locked live runs require a new, empty directory."
        ),
    )
    add(
        "--record-replay",
        action="store_true",
        help=(
            "Record live replies into --replay-dir. Multi-replicate and v2 runs isolate "
            "replays under <replay_dir>/rep_{r}/{variant}/."
        ),
    )
    add(
        "--v1-worktree-dir",
        type=Path,
        default=None,
        help=(
            "Path for the detached v1-freeze git worktree used by M_v1 "
            "(default: $EVIDENCE_ROUTE_V1_WORKTREE_DIR or <tempdir>/er-v1-freeze)."
        ),
    )
    add(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path to write the UTF-8 JSON benchmark report.",
    )
    add(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output path to write the UTF-8 Markdown benchmark report.",
    )
    add(
        "--adjudication-out",
        type=Path,
        default=None,
        help=(
            "Optional output path for the variant-blind human adjudication sheet "
            "(requires --adjudication-key-out)."
        ),
    )
    add(
        "--adjudication-key-out",
        type=Path,
        default=None,
        help=(
            "Optional output path for the sealed decoding key map paired with "
            "--adjudication-out (must be a distinct path)."
        ),
    )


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
    _add_eval_core_args(parser, default_mode)
    _add_eval_io_args(parser)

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
