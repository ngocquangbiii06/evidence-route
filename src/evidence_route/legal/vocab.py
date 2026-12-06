"""Vocabulary constants for Vietnamese legal query normalization and tokenization."""

from __future__ import annotations

import re

# Stopwords matched BEFORE diacritic stripping so homographs like "tử" (ví điện tử),
# "tài" (tài khoản), "đa" (tối đa), "bảo" (bảo vệ), and "báo" (thông báo) are kept.
_ACCENTED_STOPWORDS: frozenset[str] = frozenset(
    {
        "bao",
        "bị",
        "các",
        "cho",
        "có",
        "của",
        "cùng",
        "đã",
        "đang",
        "để",
        "đến",
        "đó",
        "được",
        "gì",
        "hay",
        "hiện",
        "hoặc",
        "khi",
        "không",
        "là",
        "lâu",
        "lên",
        "mà",
        "một",
        "nào",
        "nay",
        "này",
        "nếu",
        "nhiêu",
        "nhiều",
        "như",
        "nhưng",
        "những",
        "ở",
        "phải",
        "ra",
        "sẽ",
        "tại",
        "theo",
        "thế",
        "thì",
        "trong",
        "trở",
        "từ",
        "và",
        "vào",
        "về",
        "với",
    }
)

# Unambiguous ASCII stopwords for unaccented queries.
# Never add accented homographs such as "cung", "tu", "tai", "da", "bao", or "co".
_ASCII_STOPWORDS: frozenset[str] = frozenset(
    {
        "bi",
        "cac",
        "cho",
        "cua",
        "dang",
        "de",
        "den",
        "duoc",
        "gi",
        "hay",
        "hoac",
        "khi",
        "khong",
        "la",
        "lau",
        "ma",
        "nao",
        "nay",
        "neu",
        "ngoai",
        "nhieu",
        "nhu",
        "nhung",
        "phai",
        "sau",
        "se",
        "theo",
        "thi",
        "trong",
        "truoc",
        "va",
        "vao",
        "voi",
    }
)

# Common question/filler n-grams stripped on folded tokens without harming homographs.
_FILLER_TRIGRAMS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("co", "bao", "lau"),
        ("co", "bao", "nhieu"),
        ("co", "duoc", "khong"),
        ("ke", "tu", "ngay"),
        ("nhu", "the", "nao"),
        ("tu", "ngay", "nao"),
    }
)
_FILLER_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("bao", "lau"),
        ("bao", "nhieu"),
        ("cho", "biet"),
        ("co", "phai"),
        ("duoc", "khong"),
        ("hay", "khong"),
        ("ngay", "nao"),
        ("phai", "khong"),
        ("the", "nao"),
    }
)

_OLD_TONE_SUFFIX_MAP: tuple[tuple[str, str], ...] = (
    ("oá", "óa"),
    ("oà", "òa"),
    ("oả", "ỏa"),
    ("oã", "õa"),
    ("oạ", "ọa"),
    ("oé", "óe"),
    ("oè", "òe"),
    ("oẻ", "ỏe"),
    ("oẽ", "õe"),
    ("oẹ", "ọe"),
    ("uý", "úy"),
    ("uỳ", "ùy"),
    ("uỷ", "ủy"),
    ("uỹ", "ũy"),
    ("uỵ", "ụy"),
)

# Circular/law aliases mapped to canonical doc_id (case-insensitive ASCII).
_DOC_ALIAS_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"(?<![a-z0-9])40/2024(?:/tt-nhnn)?(?![a-z0-9])", re.IGNORECASE),
        "v76",
        "V76 76/VBHN-NHNN",
    ),
    (
        re.compile(r"(?<![a-z0-9])41/2025(?:/tt-nhnn)?(?![a-z0-9])", re.IGNORECASE),
        "v76",
        "V76 76/VBHN-NHNN",
    ),
    (
        re.compile(r"(?<![a-z0-9])22/2026(?:/tt-nhnn)?(?![a-z0-9])", re.IGNORECASE),
        "v76",
        "V76 76/VBHN-NHNN",
    ),
    (
        re.compile(r"(?<![a-z0-9])76/vbhn(?:-nhnn)?(?![a-z0-9])", re.IGNORECASE),
        "v76",
        "V76 76/VBHN-NHNN",
    ),
    (
        re.compile(
            r"\blu[ậa]t\s+b[ảa]o\s+v[ệe]\s+d[ữữ]\s+li[ệe]u\s+c[áa]\s+nh[âa]n"
            r"(?:\s+s[ốo]\s+91/2025(?:/qh15)?)?\s+(?=c[óo]\s+hi[ệe]u\s+l[ựụ]c|hi[ệe]u\s+l[ựụ]c)",
            re.IGNORECASE,
        ),
        "l91",
        "L91 91/2025/QH15 Luật này ",
    ),
    (
        re.compile(r"(?<![a-z0-9])91/2025(?:/qh15)?(?![a-z0-9])", re.IGNORECASE),
        "l91",
        "L91 91/2025/QH15",
    ),
)

__all__ = [
    "_ACCENTED_STOPWORDS",
    "_ASCII_STOPWORDS",
    "_DOC_ALIAS_PATTERNS",
    "_FILLER_BIGRAMS",
    "_FILLER_TRIGRAMS",
    "_OLD_TONE_SUFFIX_MAP",
]
