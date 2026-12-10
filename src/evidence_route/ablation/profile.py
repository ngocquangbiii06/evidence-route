"""Frozen ablation profile, arm table, and pure branch helpers for the orchestrator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from evidence_route.contracts import QueryScope

AblationArm = Literal[
    "full", "-dataflow", "-calib", "-policy", "-verifier", "-guard-dispatch", "-guard-out"
]
ABLATION_ARM_NAMES: tuple[AblationArm, ...] = get_args(AblationArm)

_ARM_DISABLED_FLAG: dict[str, str] = {
    "-dataflow": "enable_dataflow",
    "-calib": "enable_premise_calibration",
    "-policy": "enable_policy",
    "-verifier": "enable_evidence_verifier",
    "-guard-dispatch": "enable_dispatch_guard",
    "-guard-out": "enable_output_guard",
}


class AblationProfile(BaseModel):
    """Which pipeline components are switched on; every switch defaults to on (``full``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arm: AblationArm = "full"
    enable_dataflow: bool = True
    enable_premise_calibration: bool = True
    enable_policy: bool = True
    enable_evidence_verifier: bool = True
    enable_dispatch_guard: bool = True
    enable_output_guard: bool = True


def resolve_ablation_profile(arm: str | None) -> AblationProfile | None:
    """Map an arm name to its profile (``None`` stays ``None``); each arm disables one switch."""
    if arm is None:
        return None
    if arm == "full":
        return AblationProfile()
    flag = _ARM_DISABLED_FLAG.get(arm)
    if flag is None:
        raise ValueError(f"Unknown ablation arm {arm!r}; expected one of {ABLATION_ARM_NAMES}.")
    return AblationProfile.model_validate({"arm": arm, flag: False})


def should_use_dataflow(profile: AblationProfile | None) -> bool:
    """True unless the profile disables ArgBindings / RuleSteps dataflow."""
    return profile is None or profile.enable_dataflow


def should_check_dispatch(profile: AblationProfile | None) -> bool:
    """True unless the profile disables the Layer 2 dispatch guard."""
    return profile is None or profile.enable_dispatch_guard


def should_verify_evidence(profile: AblationProfile | None) -> bool:
    """True unless the profile disables the ``EV_*``/derived evidence verifier."""
    return profile is None or profile.enable_evidence_verifier


def should_apply_policy(profile: AblationProfile | None) -> bool:
    """True unless the profile disables ``decide_policy``."""
    return profile is None or profile.enable_policy


def should_check_output_safety(profile: AblationProfile | None) -> bool:
    """True unless the profile disables the Layer 3 output guard."""
    return profile is None or profile.enable_output_guard


def calibrate_missing_premise_keys(
    profile: AblationProfile | None,
    *,
    query_scope: QueryScope | str,
    mandatory_missing_keys: Sequence[str],
    optional_missing_keys: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(mandatory, optional)``; ``-calib`` folds optional keys into mandatory ones.

    ``general_rule`` scope is never folded so ``PolicyInput`` stays valid.
    """
    mandatory, optional = tuple(mandatory_missing_keys), tuple(optional_missing_keys)
    if profile is None or profile.enable_premise_calibration or query_scope == "general_rule":
        return mandatory, optional
    return tuple(dict.fromkeys((*mandatory, *optional))), ()
