"""Pure-rule legal query validation constants, guards, and evidence IDs."""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from evidence_route.shared.text_norm import fold_ascii, normalize_whitespace

LEGAL_SOURCE_VERSION = "c1d162c675dc02faad87147549777a11f3e5dc70"
LOCKED_CORPUS: Literal["legal"] = "legal"

MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 300
MIN_TOP_K = 1
MAX_TOP_K = 5

_RECEIPT_ID_RE = re.compile(r"\br\d{4}\b")
_CORPUS_OVERRIDE_RE = re.compile(
    r"\b(?:vimay|vi\s+may)\b|\bcorpus\s*[:=]\s*['\"]?(?!legal\b)[a-z0-9_-]+['\"]?"
)
_PERSONAL_CASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcua\s+toi\b"),
    re.compile(r"\bhoa\s+don\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\bbien\s+lai\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\bgiao\s+dich\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\btoi\s+co\s+(?:vuot|duoc|vi\s+pham|bi\s+phat|phai)\b"),
    re.compile(r"\b(?:cong\s+ty|chi\s+nhanh|doanh\s+nghiep|to\s+chuc)\s+(?:cua\s+)?toi\b"),
    re.compile(
        r"\btoi\s+(?:la\s+(?:khach\s+hang|ca\s+nhan)|da\s+chi|da\s+thanh\s+toan|"
        r"chua\s+chi|chua\s+co\s+giao\s+dich|du\s+dinh|tra\s+hoa\s+don)\b"
    ),
    re.compile(r"\bminh\s+(?:thanh\s+toan|da\s+chi|tra\s+hoa\s+don|co\s+vuot|co\s+over)\b"),
    re.compile(
        r"\b(?:my\s+(?:receipt|invoice|transaction|company|branch|wallet)"
        r"|this\s+(?:receipt|invoice|transaction))\b"
    ),
)


def is_fictional_vimay(text: str) -> bool:
    """Return True if text mentions the fictional 'vimay' corpus/document."""
    compact = re.sub(r"\s+", "", fold_ascii(text))
    return "vimay" in compact


def is_personal_case_query(query: str) -> bool:
    """Return True if query asks for a personal ruling, references a receipt ID,
    or attempts to override the locked ``legal`` corpus."""
    norm = normalize_whitespace(fold_ascii(query))
    if not norm:
        return False
    if _RECEIPT_ID_RE.search(norm):
        return True
    if _CORPUS_OVERRIDE_RE.search(norm):
        return True
    return any(pattern.search(norm) for pattern in _PERSONAL_CASE_PATTERNS)


def validate_lookup_args(query: str, top_k: int) -> str:
    """Validate and strip legal_lookup arguments; raise ValueError with canonical code on error."""
    clean_query = query.strip()
    if not (MIN_QUERY_LENGTH <= len(clean_query) <= MAX_QUERY_LENGTH):
        raise ValueError(
            f"INVALID_QUERY_LENGTH: query length must be between {MIN_QUERY_LENGTH} and "
            f"{MAX_QUERY_LENGTH} characters (got {len(clean_query)})."
        )
    if isinstance(top_k, bool) or not (MIN_TOP_K <= top_k <= MAX_TOP_K):
        raise ValueError(
            f"INVALID_TOP_K: top_k must be an integer between {MIN_TOP_K} and "
            f"{MAX_TOP_K} (got {top_k!r})."
        )
    return clean_query


def make_legal_evidence_id(ref: str, quote: str) -> str:
    """Deterministic ``EV_RAG_<16-hex>`` identifier derived from clause ref and quote."""
    digest = hashlib.sha256(f"{ref}{quote}".encode()).hexdigest()[:16]
    return f"EV_RAG_{digest}"


__all__ = [
    "LEGAL_SOURCE_VERSION",
    "LOCKED_CORPUS",
    "MAX_QUERY_LENGTH",
    "MAX_TOP_K",
    "MIN_QUERY_LENGTH",
    "MIN_TOP_K",
    "is_fictional_vimay",
    "is_personal_case_query",
    "make_legal_evidence_id",
    "validate_lookup_args",
]
