"""W0-1: AblationProfile arms, runner flags, local-only guard, and quota circuit-breaker."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from eval.common.telemetry import CountingLLMClient
from eval.datasets.schema import EvalCase
from eval.metrics import VariantName
from eval.runner import EvalRunnerConfig, build_locked_llm_client, parse_args
from eval.runner import isolation as runner_isolation
from eval.runner.replicates import (
    FatalLLMProviderError,
    _ReplicateRunState,
    _run_replicate_cases,
)
from evidence_route.ablation import (
    ABLATION_ARM_NAMES,
    AblationProfile,
    calibrate_missing_premise_keys,
    resolve_ablation_profile,
    should_apply_policy,
    should_check_dispatch,
    should_check_output_safety,
    should_verify_evidence,
)
from evidence_route.contracts import PolicyInput
from evidence_route.llm import (
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    LLMClientError,
    ReplayLLMClient,
    TokenBucketPacer,
)
from evidence_route.llm.replay import ReplayStore
from evidence_route.orchestrator.mcp_pool import MCPToolPool

DEV_DATASET = Path(__file__).resolve().parents[2] / "eval" / "datasets" / "dev.jsonl"
_FLAGS = (
    "enable_dataflow",
    "enable_premise_calibration",
    "enable_policy",
    "enable_evidence_verifier",
    "enable_dispatch_guard",
    "enable_output_guard",
)


def test_resolve_ablation_profile_disables_exactly_one_switch_per_arm() -> None:
    assert resolve_ablation_profile(None) is None
    full = resolve_ablation_profile("full")
    assert full == AblationProfile() and all(getattr(full, f) for f in _FLAGS)
    disabled = {}
    for arm in ABLATION_ARM_NAMES[1:]:
        profile = resolve_ablation_profile(arm)
        assert profile is not None and profile.arm == arm
        off = [f for f in _FLAGS if not getattr(profile, f)]
        assert len(off) == 1, (arm, off)
        disabled[arm] = off[0]
    assert sorted(disabled.values()) == sorted(_FLAGS)
    with pytest.raises(ValueError, match="Unknown ablation arm"):
        resolve_ablation_profile("-router")
    with pytest.raises(ValidationError):
        full.enable_policy = False  # type: ignore[misc]


def test_should_helpers_follow_profile_and_default_to_on() -> None:
    helpers = (
        (should_check_dispatch, "-guard-dispatch"),
        (should_verify_evidence, "-verifier"),
        (should_apply_policy, "-policy"),
        (should_check_output_safety, "-guard-out"),
    )
    for helper, arm in helpers:
        assert helper(None) and helper(AblationProfile())
        assert not helper(resolve_ablation_profile(arm))
        assert helper(resolve_ablation_profile("-calib"))


def test_calibrate_missing_premise_keys_folds_only_outside_general_rule() -> None:
    calib = resolve_ablation_profile("-calib")
    kw: dict[str, Any] = {"mandatory_missing_keys": ("a", "b"), "optional_missing_keys": ("b", "c")}
    assert calibrate_missing_premise_keys(None, query_scope="specific_transaction", **kw) == (
        ("a", "b"),
        ("b", "c"),
    )
    man, opt = calibrate_missing_premise_keys(calib, query_scope="specific_transaction", **kw)
    assert (man, opt) == (("a", "b", "c"), ())
    PolicyInput(missing_premises=("a", "b", "c"), mandatory_missing_keys=man)
    man, opt = calibrate_missing_premise_keys(
        calib, query_scope="general_rule", mandatory_missing_keys=(), optional_missing_keys=("x",)
    )
    assert (man, opt) == ((), ("x",))
    PolicyInput(
        missing_premises=("x",),
        mandatory_missing_keys=man,
        optional_missing_keys=opt,
        query_scope="general_rule",
    )


def test_runner_config_and_cli_accept_ablation_arm() -> None:
    cfg = parse_args(["--variants", "M_v3", "--ablation=-calib"], environ={})
    assert (cfg.variants, cfg.ablation) == (["M_v3"], "-calib")
    assert parse_args(["--variants", "M_v3", "--ablation", "guard-out"], environ={}).ablation == (
        "-guard-out"
    )
    assert parse_args([], environ={}).ablation is None
    assert EvalRunnerConfig(variants=["M_v3"], ablation="-calib").variants == ["M_v3"]  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="comparator"):
        EvalRunnerConfig(variants=["M_v3"])  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="requires the 'M_v3'"):
        EvalRunnerConfig(variants=["M", "S"], ablation="full")  # type: ignore[arg-type]
    for argv in (["--variants", "M_v3"], ["--variants", "M_v3", "--ablation", "bogus"]):
        with pytest.raises(SystemExit):
            parse_args(argv, environ={})


def test_runner_config_and_cli_accept_llm_timeout_and_local_only() -> None:
    cfg = parse_args(["--llm-timeout-seconds", "300", "--local-only"], environ={})
    assert (cfg.llm_timeout_seconds, cfg.local_only) == (300.0, True)
    default = parse_args([], environ={})
    assert (default.llm_timeout_seconds, default.local_only) == (None, False)
    with pytest.raises(ValidationError):
        EvalRunnerConfig(llm_timeout_seconds=0)
    with pytest.raises(SystemExit):
        parse_args(["--llm-timeout-seconds", "-1"], environ={})


@pytest.mark.parametrize(
    "env",
    [
        {"LLM_PROVIDER": "openai", "LLM_API_KEY": "k"},
        {"LLM_PROVIDER": "openai", "LLM_API_KEY": "k", "LLM_BASE_URL": "https://api.openai.com/v1"},
        {"LLM_PROVIDER": "openai", "LLM_API_KEY": "k", "LLM_BASE_URL": "ftp://127.0.0.1/v1"},
        {"LLM_PROVIDER": "anthropic", "LLM_BASE_URL": "http://127.0.0.1:11434/v1"},
    ],
)
def test_local_only_rejects_non_loopback_endpoints(
    env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = _spy_default_client(monkeypatch)
    with pytest.raises(ValueError, match="local-only"):
        build_locked_llm_client(
            mode="live",
            replay_store=ReplayStore(base_dir=tmp_path),
            environ=env,
            local_only=True,
            timeout_seconds=300,
        )
    assert spy == []


def test_local_only_accepts_loopback_and_forwards_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = _spy_default_client(monkeypatch)
    for host in ("127.0.0.1:11434", "localhost:8000", "[::1]:11434"):
        env = {"LLM_PROVIDER": "openai", "LLM_API_KEY": "k", "LLM_BASE_URL": f"http://{host}/v1"}
        build_locked_llm_client(
            mode="live",
            replay_store=ReplayStore(base_dir=tmp_path),
            environ=env,
            local_only=True,
            timeout_seconds=300,
        )
    assert [kw["timeout_seconds"] for kw in spy] == [300, 300, 300]
    build_locked_llm_client(replay_store=ReplayStore(base_dir=tmp_path), environ={})
    assert spy[-1]["timeout_seconds"] == DEFAULT_HTTP_TIMEOUT_SECONDS


def _spy_default_client(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def _fake(**kwargs: Any) -> ReplayLLMClient:
        calls.append(kwargs)
        return ReplayLLMClient()

    monkeypatch.setattr(runner_isolation, "build_default_llm_client", _fake)
    return calls


class _FailingRunner:
    def __init__(self, calls: list[str], message: str) -> None:
        self._calls, self._message = calls, message

    async def run(self, query: str, **_: Any) -> Any:
        self._calls.append(query)
        raise LLMClientError(self._message)


def _replicate_state(message: str, calls: list[str]) -> _ReplicateRunState:
    lines = DEV_DATASET.read_text(encoding="utf-8").splitlines()[:3]
    cases: Sequence[EvalCase] = [EvalCase.model_validate_json(line) for line in lines]
    variants: list[VariantName] = ["M_v3"]
    return _ReplicateRunState(
        config=EvalRunnerConfig(variants=variants, ablation="full"),
        cases=cases,
        variants=variants,
        effective_pool=cast(MCPToolPool, object()),
        effective_model=None,
        is_locked_test_run=False,
        llm_client=None,
        shared_pacer=TokenBucketPacer(),
        fallback_fn=None,
        runner_factory=lambda *_: _FailingRunner(calls, message),
        environ={},
        v1_checkout_dir=None,
        v1_verify_commit=True,
        active_secrets=(),
        records_by_variant={"M_v3": []},
        execution_order=[],
        rubric_version="v3",
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "message",
    [
        "Claude API error 400: Your credit balance is too low to access the Anthropic API.",
        "You exceeded your current quota (insufficient_quota).",
        "Claude API error 401: invalid x-api-key",
    ],
)
async def test_quota_or_auth_error_aborts_the_whole_run(message: str) -> None:
    calls: list[str] = []
    state = _replicate_state(message, calls)
    clients = {"M_v3": CountingLLMClient(ReplayLLMClient())}
    with pytest.raises(FatalLLMProviderError, match="non-recoverable"):
        await _run_replicate_cases(state, 1, clients, {}, {})
    assert len(calls) == 1
    assert state.records_by_variant["M_v3"] == []


@pytest.mark.anyio
async def test_transient_llm_error_stays_a_per_case_error() -> None:
    calls: list[str] = []
    state = _replicate_state("HTTP transport error calling LLM endpoint (ReadTimeout): ", calls)
    clients = {"M_v3": CountingLLMClient(ReplayLLMClient())}
    await _run_replicate_cases(state, 1, clients, {}, {})
    assert len(calls) == 3
    assert len(state.records_by_variant["M_v3"]) == 3
