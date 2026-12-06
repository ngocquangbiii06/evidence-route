"""Unicode diacritic-folding and whitespace normalization utilities."""

from __future__ import annotations

import unicodedata


def fold_ascii(text: str) -> str:
    """Normalize to NFC, lowercase, fold 'đ' to 'd', and strip combining diacritics."""
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def strip_diacritics_preserve_case(text: str) -> str:
    """Strip combining diacritics and fold 'đ'/'Đ' to 'd'/'D' while preserving letter case."""
    normalized = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def fold_keep_d_bar(text: str, *, lower: bool = True) -> str:
    """Strip combining marks while keeping Vietnamese 'đ' distinct from 'd'."""
    if not lower:
        normalized = unicodedata.normalize("NFD", text)
        return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    lowered = unicodedata.normalize("NFC", text).lower()
    protected = lowered.replace("đ", "\x00")
    decomposed = unicodedata.normalize("NFD", protected)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("\x00", "đ")


def normalize_whitespace(text: str) -> str:
    """Collapse all runs of whitespace into single ASCII spaces and trim ends."""
    return " ".join(text.split())
