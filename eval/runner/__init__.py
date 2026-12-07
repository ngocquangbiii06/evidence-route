"""Fair interleaved evaluation runner with SHA-256 manifest verification and anti-leakage locks."""

from __future__ import annotations

from eval.common.telemetry import CaseIsolatedReplayStore, CountingLLMClient
from eval.runner.cli import _format_cli_summary as _format_cli_summary
from eval.runner.cli import main, parse_args
from eval.runner.config import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_DATASET_PATH,
    DEFAULT_RECEIPTS_DIR,
    DEFAULT_SEED,
    DEFAULT_V2_VARIANTS,
    DEFAULT_V3_VARIANTS,
    DEFAULT_VARIANTS,
    REGISTERED_TEST_V2_MODEL,
    REGISTERED_TEST_V3_MODEL,
    EvalMode,
    EvalRunBundle,
    EvalRunnerConfig,
    VariantRunnerFactory,
    VariantRunnerProtocol,
    parse_variants,
)
from eval.runner.execute import run_evaluation, run_evaluation_sync
from eval.runner.isolation import (
    _build_shared_mcp_pool as _build_shared_mcp_pool,
)
from eval.runner.isolation import (
    _require_isolated_replay_dir as _require_isolated_replay_dir,
)
from eval.runner.isolation import (
    _require_locked_live_replay_policy as _require_locked_live_replay_policy,
)
from eval.runner.isolation import (
    _validate_injected_llm_client_for_locked_test as _validate_injected_llm_client_for_locked_test,
)
from eval.runner.isolation import (
    build_locked_llm_client,
    is_locked_test_path,
)
from eval.runner.manifest import compute_file_sha256, verify_manifest_sha256

_CaseIsolatedReplayStore = CaseIsolatedReplayStore
_CountingLLMClient = CountingLLMClient

__all__ = [
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_RECEIPTS_DIR",
    "DEFAULT_SEED",
    "DEFAULT_V2_VARIANTS",
    "DEFAULT_V3_VARIANTS",
    "DEFAULT_VARIANTS",
    "REGISTERED_TEST_V2_MODEL",
    "REGISTERED_TEST_V3_MODEL",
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
