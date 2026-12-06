"""Leaf shared utilities for EvidenceRoute (depends only on stdlib and contracts)."""

from __future__ import annotations

from evidence_route.shared.stdio import configure_utf8_stdio
from evidence_route.shared.text_norm import (
    fold_ascii,
    fold_keep_d_bar,
    normalize_whitespace,
    strip_diacritics_preserve_case,
)

__all__ = [
    "configure_utf8_stdio",
    "fold_ascii",
    "fold_keep_d_bar",
    "normalize_whitespace",
    "strip_diacritics_preserve_case",
]
