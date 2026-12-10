"""Ablation switches (one component off per arm) for the v3.1 ablation study."""

from __future__ import annotations

from evidence_route.ablation.profile import (
    ABLATION_ARM_NAMES,
    AblationArm,
    AblationProfile,
    calibrate_missing_premise_keys,
    resolve_ablation_profile,
    should_apply_policy,
    should_check_dispatch,
    should_check_output_safety,
    should_use_dataflow,
    should_verify_evidence,
)

__all__ = [
    "ABLATION_ARM_NAMES",
    "AblationArm",
    "AblationProfile",
    "calibrate_missing_premise_keys",
    "resolve_ablation_profile",
    "should_apply_policy",
    "should_check_dispatch",
    "should_check_output_safety",
    "should_use_dataflow",
    "should_verify_evidence",
]
