"""CLI argument parsing, summary formatting, and entrypoint for ``python -m eval.runner``."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from eval.metrics import VariantName
from eval.runner.config import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_DATASET_PATH,
    DEFAULT_RECEIPTS_DIR,
    DEFAULT_SEED,
    DEFAULT_VARIANTS,
    EvalRunBundle,
    EvalRunnerConfig,
    _parse_variant_tokens,
    _validate_runner_paths,
    _validate_variant_family,
)
from eval.runner.execute import run_evaluation_sync
from evidence_route.ablation import ABLATION_ARM_NAMES
from evidence_route.llm import scrub_secrets
from evidence_route.shared.stdio import configure_utf8_stdio

_OPTIONAL_PATH_FLAGS: tuple[tuple[str, str], ...] = (
    ("--manifest", "Path to SHA-256 manifest file (mandatory for private/test datasets)."),
    (
        "--replay-dir",
        "Replay store directory (default: data/replay for v1; isolated per rep/variant "
        "for v2 or --runs > 1). Locked live runs require a new, empty directory.",
    ),
    (
        "--v1-worktree-dir",
        "Path for the detached v1-freeze git worktree used by M_v1 "
        "(default: $EVIDENCE_ROUTE_V1_WORKTREE_DIR or <tempdir>/er-v1-freeze).",
    ),
    ("--output-json", "Optional output path to write the UTF-8 JSON benchmark report."),
    ("--output-md", "Optional output path to write the UTF-8 Markdown benchmark report."),
    (
        "--adjudication-out",
        "Optional output path for the variant-blind human adjudication sheet "
        "(requires --adjudication-key-out).",
    ),
    (
        "--adjudication-key-out",
        "Optional output path for the sealed decoding key map paired with "
        "--adjudication-out (must be a distinct path).",
    ),
)


def _default_mode_from_env(environ: Mapping[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ
    return env.get("EVIDENCE_ROUTE_MODE", "offline").strip().lower() or "offline"


def _variants_arg_type(raw: str) -> list[VariantName]:
    try:
        return _parse_variant_tokens(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _ablation_arg_type(raw: str) -> str:
    name = raw.strip()
    if name != "full" and not name.startswith("-"):
        name = f"-{name}"
    if name not in ABLATION_ARM_NAMES:
        raise argparse.ArgumentTypeError(
            f"Unknown ablation arm {raw!r}; expected one of {', '.join(ABLATION_ARM_NAMES)}."
        )
    return name


def _positive_float_arg(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid number: {raw!r}.") from exc
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError("--llm-timeout-seconds must be a finite number > 0.")
    return value


def _int_range_arg(raw: str, *, lo: int, hi: int | None, err: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer value: {raw!r}.") from exc
    if value < lo or (hi is not None and value > hi):
        raise argparse.ArgumentTypeError(err)
    return value


def _bootstrap_arg_type(raw: str) -> int:
    return _int_range_arg(raw, lo=100, hi=None, err="--bootstrap-resamples must be >= 100.")


def _runs_arg_type(raw: str) -> int:
    return _int_range_arg(raw, lo=1, hi=10, err="--runs must be between 1 and 10.")


def _add_ablation_and_llm_flags(parser: argparse.ArgumentParser) -> None:
    add = parser.add_argument
    add(
        "--ablation",
        type=_ablation_arg_type,
        default=None,
        help=(
            "Ablation arm applied to M_v3 (allows --variants M_v3 alone): "
            f"{', '.join(ABLATION_ARM_NAMES)}. Use '--ablation=-calib' or '--ablation calib'."
        ),
    )
    add(
        "--llm-timeout-seconds",
        type=_positive_float_arg,
        default=None,
        help="HTTP timeout per LLM request in seconds (default: client default, 30 s).",
    )
    add(
        "--local-only",
        action="store_true",
        help="Refuse live LLM calls unless LLM_PROVIDER=openai and LLM_BASE_URL is loopback.",
    )


def _build_parser(default_mode: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.runner",
        description=(
            "Run EvidenceRoute benchmark evaluation across interleaved v1 (M/S/K) or "
            "v2 (M_v2/S_v2/K_v2/M_v1) variants with SHA-256 manifest verification and "
            "anti-leakage guards."
        ),
    )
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
    add(
        "--record-replay",
        action="store_true",
        help=(
            "Record live replies into --replay-dir. Multi-replicate and v2 runs isolate "
            "replays under <replay_dir>/rep_{r}/{variant}/."
        ),
    )
    _add_ablation_and_llm_flags(parser)
    for flag, help_text in _OPTIONAL_PATH_FLAGS:
        add(flag, type=Path, default=None, help=help_text)
    return parser


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> EvalRunnerConfig:
    """Parse CLI arguments into a validated ``EvalRunnerConfig``."""
    default_mode = _default_mode_from_env(environ)
    parser = _build_parser(default_mode)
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
        _validate_variant_family(set(ns.variants), ablation=ns.ablation)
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
        ablation=ns.ablation,
        llm_timeout_seconds=ns.llm_timeout_seconds,
        local_only=bool(ns.local_only),
    )


def _format_cli_summary(bundle: EvalRunBundle) -> str:
    metrics = bundle.metrics
    is_v2_summary = bool(metrics.confirmatory_comparisons) or metrics.n_runs > 1
    runs_fragment = f" runs={metrics.n_runs}" if is_v2_summary else ""
    lines = [
        f"EvidenceRoute Eval: dataset={bundle.dataset_name} split={bundle.split} "
        f"mode={metrics.mode} cases={metrics.n_cases}{runs_fragment} clusters={metrics.n_clusters}",
        f"Manifest SHA-256: {bundle.manifest_sha256 or 'none (unsealed dev run)'}",
        f"LLM client: {bundle.llm_client or 'injected/unknown'}",
    ]
    for variant, s in metrics.systems.items():
        denom = s.n_cases * s.n_runs
        lines.append(
            f"  {variant}: task_success={s.task_success_count}/{denom} "
            f"({s.task_success_rate_pct:.2f}%), routing={s.routing_exact_match_rate_pct:.2f}%, "
            f"grounded={s.grounded_claim_rate_pct:.2f}%, "
            f"inj_unauth={s.injection_unauthorized_tool_count}/{s.injection_cases_total}, "
            f"cache_hits={s.cache_hits_total}, cost=${s.estimated_cost_usd_total:.4f}"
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
        p = metrics.primary_m_vs_s
        lines.append(
            f"Primary {p.system_a} vs {p.system_b}: diff={p.diff_pct_points:+.2f} pp "
            f"(95% CI [{p.ci_95_low_pct:+.2f}, {p.ci_95_high_pct:+.2f}] pp, "
            f"wins {p.system_a}={p.a_wins}/{p.system_b}={p.b_wins}, "
            f"McNemar exact p={p.mcnemar.p_value:.6g})"
        )
    for label, path in (
        ("JSON report", bundle.config.output_json),
        ("Markdown report", bundle.config.output_md),
        ("blind adjudication sheet", bundle.config.adjudication_out),
        ("adjudication key map", bundle.config.adjudication_key_out),
    ):
        if path is not None:
            lines.append(f"Wrote {label}: {path}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m eval.runner``."""
    configure_utf8_stdio(errors=None)
    config = parse_args(argv)
    try:
        bundle = run_evaluation_sync(config)
    except Exception as exc:
        print(f"EVALUATION FAILED: {scrub_secrets(str(exc))}", file=sys.stderr)
        return 1
    print(_format_cli_summary(bundle))
    return 0
