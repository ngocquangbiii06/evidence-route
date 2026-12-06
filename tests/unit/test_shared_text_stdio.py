"""Unit tests for evidence_route.shared.text_norm and evidence_route.shared.stdio."""

from __future__ import annotations

import sys
import unicodedata
from typing import Any

import pytest

from evidence_route.shared.stdio import configure_utf8_stdio
from evidence_route.shared.text_norm import (
    fold_ascii,
    fold_keep_d_bar,
    normalize_whitespace,
    strip_diacritics_preserve_case,
)

_TRICKY_SAMPLES: tuple[str, ...] = (
    "ĐIỆN",
    "điều",
    "Điều 26 khoản 2 điểm đ",
    "D\u0300",
    "d\u0309",
    "Đ\u0323",
    "E\u0302\u0323",
    "A\u0306\u0301",
    "O\u031b\u0300",
    "I\u0307",
    "  ĐIỆN   nước\t\nViễn thông ",
    unicodedata.normalize("NFD", "ĐIỆN lực Điều 5 điểm đ"),
    unicodedata.normalize("NFC", "ĐIỆN lực Điều 5 điểm đ"),
)


def _legacy_fold_ascii(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _legacy_taxonomy_strip(text: str) -> str:
    normalized = unicodedata.normalize("NFD", unicodedata.normalize("NFC", text).lower())
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d")


def _legacy_legal_strip(text: str) -> str:
    lowered = text.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _legacy_grade_strip(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def _legacy_grade_keep_d_bar(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _legacy_lower_keep_d_bar(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower()
    protected = lowered.replace("đ", "\x00")
    decomposed = unicodedata.normalize("NFD", protected)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("\x00", "đ")


@pytest.mark.parametrize("sample", _TRICKY_SAMPLES)
def test_fold_ascii_matches_legacy_implementations(sample: str) -> None:
    actual = fold_ascii(sample)
    assert actual == _legacy_fold_ascii(sample)
    assert actual == _legacy_taxonomy_strip(sample)
    assert actual == _legacy_legal_strip(sample)


@pytest.mark.parametrize("sample", _TRICKY_SAMPLES)
def test_strip_diacritics_preserve_case_matches_grade(sample: str) -> None:
    assert strip_diacritics_preserve_case(sample) == _legacy_grade_strip(sample)


def test_strip_diacritics_preserve_case_keeps_uppercase() -> None:
    assert strip_diacritics_preserve_case("ĐIỆN") == "DIEN"
    assert fold_ascii("ĐIỆN") == "dien"


@pytest.mark.parametrize("sample", _TRICKY_SAMPLES)
def test_fold_keep_d_bar_matches_both_modes(sample: str) -> None:
    assert fold_keep_d_bar(sample, lower=True) == _legacy_lower_keep_d_bar(sample)
    assert fold_keep_d_bar(sample, lower=False) == _legacy_grade_keep_d_bar(sample)


def test_fold_keep_d_bar_distinguishes_d_and_d_bar() -> None:
    assert fold_keep_d_bar("điểm đ và điểm d", lower=True) == "điem đ va điem d"
    assert fold_keep_d_bar("Điểm Đ và Điểm D", lower=False) == "Điem Đ va Điem D"


def test_normalize_whitespace_collapses_runs() -> None:
    assert normalize_whitespace("  a\t\nb   c \r\n ") == "a b c"
    assert normalize_whitespace("") == ""


class _DummyStream:
    def __init__(self, *, raise_os_error: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self._raise_os_error = raise_os_error

    def reconfigure(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)
        if self._raise_os_error:
            raise OSError("not reconfigurable")


def test_configure_utf8_stdio_passes_errors_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    out, err = _DummyStream(), _DummyStream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    configure_utf8_stdio()
    assert out.calls == [{"encoding": "utf-8", "errors": "replace"}]
    assert err.calls == [{"encoding": "utf-8", "errors": "replace"}]


def test_configure_utf8_stdio_omits_errors_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    out, err = _DummyStream(), _DummyStream()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    configure_utf8_stdio(errors=None)
    assert out.calls == [{"encoding": "utf-8"}]
    assert err.calls == [{"encoding": "utf-8"}]


def test_configure_utf8_stdio_ignores_os_error_and_missing_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _DummyStream(raise_os_error=True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", object())

    configure_utf8_stdio(errors="strict")
    assert out.calls == [{"encoding": "utf-8", "errors": "strict"}]
