"""W0-1: AblationProfile arms, runner flags, local-only guard, and quota circuit-breaker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from eval.runner import EvalRunnerConfig, parse_args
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
