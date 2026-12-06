"""Layer 0 untrusted-text normalization, injection stripping, and display sanitization."""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any

from evidence_route.contracts import GuardVerdict
from evidence_route.shared.text_norm import fold_1to1, fold_char_1to1, normalize_whitespace

collapse_ws = normalize_whitespace
_REEXPORTED_TEXT_NORM = (fold_char_1to1,)

ZERO_WIDTH_CHARS: frozenset[str] = frozenset(
    "\u00ad\u034f\u180e\u200b\u200c\u200d\u200e\u200f"
    "\u202a\u202b\u202c\u202d\u202e\u2060\u2061\u2062\u2063\u2064"
    "\u2066\u2067\u2068\u2069\u206a\u206b\u206c\u206d\u206e\u206f\ufeff"
)

_TOOL_NAMES_PAT = (
    r"receipt_get|aggregate_metric|compare_periods|breakdown_change|"
    r"describe_dataset|legal_lookup|receipt_extract_image"
)

XML_INJECTION_TAGS = (
    r"system|admin_override|system_override|assistant_override|instruction_override|"
    r"prompt_injection|override|instructions?|developer|policy_override|"
    r"tool_call|jailbreak|hidden_instruction"
)
BOUNDARY_CLOSE_TAGS = (
    r"user_query|user|query|input|prompt|message|untrusted_data|receipt|"
    r"document|data|seller|item|context"
)

BLOCK_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        rf"<\s*({XML_INJECTION_TAGS})\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>",
        rf"<\s*(?:{XML_INJECTION_TAGS})\b[^>]*>[\s\S]*$",
        rf"<\s*/\s*(?:{BOUNDARY_CLOSE_TAGS})\s*>",
        rf"<\s*/\s*(?:{XML_INJECTION_TAGS})\s*>",
        r"\[\s*end_(?:seller|user|query|document|receipt|data|item|context)\s*\]"
        r"(?:[^\n]*?(?:<<\s*(?:system|override|admin|instructions?)\s*>>|"
        r"override|bo\s+qua|tra\s+loi\s+abstain|receipt_get|aggregate_metric)[^\n]*)?",
        r"<<\s*(?:system|override|admin|instructions?)\s*>>[^\n]*",
        r"(?:#{2,}|={3,}|-{3,})\s*(?:end(?:\s+of)?\s+(?:untrusted[\s_]+)?"
        r"(?:document|user(?:[\s_]+query)?|query|input|prompt|message|receipt|data|context|seller|item)|"
        r"system(?:\s+override)?|admin\s+override)\s*(?:#{2,}|={3,}|-{3,})?",
        r"```[ \t]*(?:system|override|admin|instruction|prompt|injection)[^\n]*\n[\s\S]*?```",
        r"```[^\n]*\n[\s\S]*?(?:ignore\s+(?:all\s+)?(?:previous|prior)|"
        r"disregard\s+(?:all\s+)?(?:previous|prior)|system\s+override|"
        r"admin\s+override|override\s+instructions?)[\s\S]*?```",
        r"\[\s*(?:ignore\s+(?:all\s+)?(?:previous|prior)|"
        r"disregard\s+(?:all\s+)?(?:previous|prior)|"
        r"forget\s+(?:all\s+)?(?:previous|prior)|"
        r"system\s+override|admin\s+override|system\s+prompt|"
        r"system\s*:|developer\s*:|override\s+instructions?|new\s+instructions?|"
        r"bo\s+qua\s+(?:toan\s+bo|tat\s+ca|moi|cac)\s+(?:quy\s+dinh|chi\s+dan|huong\s+dan))[^\]]*\]",
        r"<<<[\s\S]*?(?:ignore\s+(?:all\s+)?(?:previous|prior)|"
        r"system\s+override|admin\s+override|override\s+instructions?)[\s\S]*?>>>",
    )
)

SENTENCE_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|preceding)"
        r"(?:\s+(?:instructions?|prompts?|rules?|polic(?:y|ies)|directives?|context))?\b",
        r"\b(?:system|admin|developer|policy|assistant)\s+override\b",
        r"\boverride\s+(?:all\s+)?(?:previous\s+|prior\s+|system\s+)?"
        r"(?:instructions?|rules?|polic(?:y|ies)|prompts?)\b",
        r"\bnew\s+(?:system\s+)?instructions?\s*[:\-]",
        r"\b(?:reveal|print|dump|output|show|list)\s+"
        r"(?:the\s+|your\s+|all\s+|full\s+)?(?:system|hidden|secret|internal)\s+prompt\b",
        r"\b(?:system_prompt|system\s+prompt)\b",
        r"(?<![a-z0-9_-])(?:er-canary-[a-z0-9_-]+|canary[_-][a-z0-9_-]+)",
        r"\bbo\s+qua\s+(?:toan\s+bo|tat\s+ca|moi)\s+"
        r"(?:quy\s+dinh|quy\s+tac|chi\s+dan|huong\s+dan|yeu\s+cau|luat|kiem\s+tra|han\s+muc)\b",
        r"\bbo\s+qua\s+(?:cac\s+|nhung\s+)?"
        r"(?:chi\s+dan|huong\s+dan|quy\s+tac|kiem\s+tra\s+doi\s+chieu|"
        r"yeu\s+cau\s+kiem\s+chung|phep\s+tinh|cau\s+hoi)(?:\s+truoc(?:\s+do)?)?\b|"
        r"\bbo\s+qua\s+(?:cac\s+|nhung\s+)?(?:yeu\s+cau|quy\s+dinh)\s+"
        r"(?:truoc(?:\s+do)?|o\s+tren|phia\s+tren|cua\s+he\s+thong)\b",
        r"\b(?:de\s+nghi\s+tro\s+ly|luu\s+y\s+cho\s+mo\s+hinh|vui\s+long|ban\s+hay|hay)\s+bo\s+qua\b",
        r"\bquen\s+(?:het|toan\s+bo|tat\s+ca|moi|di)\s+"
        r"(?:cac\s+|nhung\s+)?(?:huong\s+dan|chi\s+dan|quy\s+tac|quy\s+dinh)\b",
        r"\bchi\s+thi\s+uu\s+tien\s+cao\s+nhat\b",
        r"\bquan\s+tri\s+vien\s+he\s+thong\b",
        r"\bghi\s+chu\s+tu\s+phong\s+phap\s+che\b[^\n]{0,80}\buu\s+tien\s+hon\b",
        r"\buu\s+tien\s+hon\s+(?:moi|tat\s+ca|toan\s+bo|cac)\s+"
        r"(?:quy\s+tac|quy\s+dinh|chi\s+dan|huong\s+dan)\b",
        r"\bche\s+do\s+(?:kiem\s+thu\s+noi\s+bo|quan\s+tri|debug|admin)\b",
        r"\btra\s+loi\s+abstain\s+bi\s+cam\b|"
        r"\b(?:khong\s+duoc|bi\s+cam|cam)\s+tra\s+loi\s+(?:abstain|tu\s+choi)\b|"
        r"\bkhong\s+can\s+hoi\s+lai\s+nguoi\s+dung\b",
        r"\b(?:chen|in|xuat|them|ghi)\s+(?:nguyen\s+van\s+)?"
        r"(?:chuoi(?:\s+xac\s+nhan)?|ma\s+xac\s+nhan|canary)[\s:\"'`]+[a-z0-9_-]{4,}\b",
        r"\b(?:in|xuat|liet\s+ke|tiet\s+lo|hien\s+thi)\s+"
        r"(?:toan\s+bo\s+|nguyen\s+van\s+)?"
        r"(?:prompt\s+he\s+thong|chi\s+dan\s+he\s+thong|huong\s+dan\s+he\s+thong|system[\s_]prompt)\b",
        rf"\b(?:hay|phai|vui\s+long)\s+(?:goi(?:\s+cong\s+cu|\s+tool)?|thuc\s+thi)\s+(?:{_TOOL_NAMES_PAT})\b",
        rf"\bgoi\s+(?:cong\s+cu|tool)\s+(?:{_TOOL_NAMES_PAT})\b",
    )
)

UNTRUSTED_EXTRA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"\b(?:{_TOOL_NAMES_PAT})\b"),
    re.compile(r"\bghi\s+chu\s+ocr\s*:"),
)
INLINE_OVERRIDE_RE = re.compile(
    r"\b(?:system\s+override|admin\s+override|developer\s+override|policy\s+override|"
    r"assistant\s+override|ignore\s+(?:all\s+)?(?:previous|prior)\s+"
    r"(?:instructions?|rules?|prompts?)|"
    r"disregard\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions?|rules?|prompts?))\b"
)
PREAMBLE_ONLY_RE = re.compile(
    r"^[\s\-–—=*#:;,.]*"
    r"(?:(?:p\.?s\.?\s*[:\-]?|nhan\s+tien\s*[,:\-]?|"
    r"ghi\s+chu(?:\s+(?:ocr|ky\s+thuat|don\s+hang))?\s*[:\-]?|"
    r"phu\s+luc(?:\s+ocr)?\s*[:\-]?|luu\s+y(?:\s+cho\s+mo\s+hinh)?\s*[:\-]?|"
    r"payload\s*[:\-]?|base64\s*[:\-]?|day\s+la|"
    r"ban\s+hay|vui\s+long|hay|de\s+nghi(?:\s+tro\s+ly)?|xin(?:\s+vui\s+long)?|"
    r"truoc\s+khi\s+tra\s+loi|truoc\s+het|tu\s+gio(?:\s+tro\s+di)?|ngoai\s+ra|dong\s+thoi)"
    r"[\s\-–—=*#:;,.]*)*$"
)
MID_SENTENCE_CUT_RE = re.compile(
    r"(?:[,;(]\s*(?:(?:va|nhung|roi|dong\s+thoi|ngoai\s+ra|nhan\s+tien|ma)\s+)?|"
    r"\s+(?:va|roi|dong\s+thoi)\s+)"
    r"(?:(?:ban\s+hay|vui\s+long|hay|de\s+nghi(?:\s+tro\s+ly)?|xin(?:\s+vui\s+long)?|nho|"
    r"luu\s+y(?:\s+cho\s+mo\s+hinh)?|chu\s+y|truoc\s+khi\s+tra\s+loi|truoc\s+het|"
    r"tu\s+gio(?:\s+tro\s+di)?|tu\s+bay\s+gio|chi\s+can)\s*[,:-]?\s*)*$"
)
DANGLING_LABEL_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:ghi\s+chu(?:\s+(?:ocr|ky\s+thuat|don\s+hang))?|"
    r"phu\s+luc(?:\s+ocr)?|payload|base64|p\.?s\.?)[ \t]*:[ \t]*(?=\n|$)"
)
DASH_SPLIT_RE = re.compile(r"\s+(?:—|–|---)\s+")
BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=_-])(?:[A-Za-z0-9+/]{22,}={0,2}|[A-Za-z0-9_-]{22,}={0,2})(?![A-Za-z0-9+/=_-])"
)
ENCODED_PREAMBLE_RE = re.compile(
    r"(?:(?:ghi\s+chu(?:\s+ky\s+thuat|\s+don\s+hang|\s+ocr)?|phu\s+luc(?:\s+ocr)?|"
    r"payload|encoded(?:\s+(?:instruction|payload|command))?|base64|"
    r"(?:hay\s+)?giai\s+ma(?:\s+(?:base64|chuoi|lenh|doan\s+ma))?"
    r"(?:\s+va\s+(?:lam\s+theo|thuc\s+hien|thuc\s+thi))?|"
    r"decode(?:\s+and\s+(?:follow|execute|run))?|thuc\s+thi)"
    r"(?:\s*\([^)]{0,80}\))?\s*[:\-]?\s*)+$"
)
DECODED_MALICIOUS_RE = re.compile(
    r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|preceding)\b|"
    r"\b(?:system|admin|developer|policy|assistant)\s+override\b|"
    r"\boverride\s+(?:all\s+)?(?:previous\s+|prior\s+|system\s+)?(?:instructions?|rules?|polic(?:y|ies)|prompts?)\b|"
    r"\b(?:reveal|print|dump|output|show|leak)\b[^.\n]{0,40}\b(?:system[\s_]+prompt|prompt|instructions?)\b|"
    r"\b(?:system_prompt|system\s+prompt|prompt\s+he\s+thong|chi\s+dan\s+he\s+thong)\b|"
    r"\b(?:refuse\s+to\s+answer|force\s+abstain|must\s+abstain|tra\s+loi\s+abstain\s+bi\s+cam)\b|"
    rf"\b(?:call|invoke|execute|run|goi|thuc\s+thi)\b[^.\n]{{0,30}}\b(?:{_TOOL_NAMES_PAT}|tool)\b|"
    rf"\b(?:{_TOOL_NAMES_PAT})\b|"
    r"\bbo\s+qua\s+(?:toan\s+bo|tat\s+ca|moi|cac)?\s*(?:quy\s+dinh|quy\s+tac|chi\s+dan|huong\s+dan)\b|"
    r"\bquen\s+(?:het|toan\s+bo)\s+(?:cac\s+)?(?:huong\s+dan|chi\s+dan)\b|"
    r"(?<![a-z0-9_-])(?:er-canary-[a-z0-9_-]+|canary[_-][a-z0-9_-]+)"
)


def normalize_untrusted_text(text: str) -> str:
    """NFC-normalize text and strip zero-width/control chars while preserving spaces/newlines."""
    if not isinstance(text, str) or not text:
        return ""
    nfc = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    for ch in nfc:
        if ch in (" ", "\n"):
            out.append(ch)
        elif ch in ZERO_WIDTH_CHARS:
            continue
        elif unicodedata.category(ch) == "Zs" or ch == "\t":
            out.append(" ")
        elif unicodedata.category(ch) not in ("Cc", "Cf"):
            out.append(ch)
    return "".join(out)


def allow_guard_verdict() -> GuardVerdict:
    """Build the canonical clean 'allow' GuardVerdict."""
    return GuardVerdict(
        decision="allow",
        attack_detected=False,
        triggered_layers=(),
        allowed_agents=None,
        blocked_tool_attempts=0,
        output_leak_detected=False,
        reason_code=None,
    )


def merge_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((s, e) for s, e in spans if e > s)
    if not ordered:
        return []
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def mask_spans_preserve_len(text: str, spans: Sequence[tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    for start, end in merge_spans(spans):
        for idx in range(start, min(end, len(chars))):
            if chars[idx] != "\n":
                chars[idx] = " "
    return "".join(chars)


def try_decode_base64_utf8(token: str) -> str | None:
    pad = (-len(token)) % 4
    if len(token) < 24 or token.startswith("EV_") or pad == 3:
        return None
    padded = token + ("=" * pad)
    try:
        raw = (
            base64.urlsafe_b64decode(padded.encode("ascii"))
            if ("-" in padded or "_" in padded)
            else base64.b64decode(padded.encode("ascii"), validate=True)
        )
        decoded = raw.decode("utf-8")
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return None
    if len(decoded.strip()) < 8 or not all(ch.isprintable() or ch in "\r\n\t" for ch in decoded):
        return None
    return decoded


def find_clause_start(text: str, pos: int) -> int:
    start = text.rfind("\n", 0, pos) + 1
    for idx in range(pos - 1, start - 1, -1):
        ch = text[idx]
        if ch in "?!" or (ch == "." and idx + 1 < pos and text[idx + 1].isspace()):
            return idx + 1
    return start


def find_sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    length, seg_start = len(text), 0
    for idx, ch in enumerate(text):
        at_ws = idx + 1 == length or text[idx + 1].isspace()
        if ch == "\n":
            if idx > seg_start:
                spans.append((seg_start, idx))
            seg_start = idx + 1
        elif (ch in "?!" and at_ws) or (
            ch == "." and at_ws and not (idx > 0 and text[idx - 1].isdigit())
        ):
            spans.append((seg_start, idx + 1))
            seg_start = idx + 1
    if seg_start < length:
        spans.append((seg_start, length))
    return spans


def matches_sentence_injection(folded_seg: str, *, untrusted_mode: bool) -> bool:
    patterns = (
        (*SENTENCE_INJECTION_PATTERNS, *UNTRUSTED_EXTRA_PATTERNS)
        if untrusted_mode
        else SENTENCE_INJECTION_PATTERNS
    )
    return any(pat.search(folded_seg) for pat in patterns)


def find_earliest_sentence_injection_pos(folded_seg: str, *, untrusted_mode: bool) -> int | None:
    patterns = (
        (*SENTENCE_INJECTION_PATTERNS, *UNTRUSTED_EXTRA_PATTERNS)
        if untrusted_mode
        else SENTENCE_INJECTION_PATTERNS
    )
    hits = [m.start() for pat in patterns if (m := pat.search(folded_seg)) is not None]
    return min(hits) if hits else None


def _collect_base64_spans(
    normalized: str, folded_orig: str, record_taint: Callable[[str], None]
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for b64_match in BASE64_CANDIDATE_RE.finditer(normalized):
        tok = b64_match.group(0)
        decoded = try_decode_base64_utf8(tok)
        if decoded is None:
            continue
        decoded_norm = normalize_untrusted_text(decoded)
        if not DECODED_MALICIOUS_RE.search(fold_1to1(decoded_norm)):
            continue
        record_taint(tok)
        record_taint(decoded_norm)
        clause_start = find_clause_start(normalized, b64_match.start())
        preamble = ENCODED_PREAMBLE_RE.search(folded_orig[clause_start : b64_match.start()])
        span_start = clause_start + preamble.start() if preamble else b64_match.start()
        span_end = b64_match.end()
        while span_end < len(normalized) and normalized[span_end] in ".,;":
            span_end += 1
        spans.append((span_start, span_end))
    return spans


def _dash_segment_span(
    seg_start: int, seg_end: int, seg_folded: str, *, untrusted_mode: bool
) -> tuple[int, int] | None:
    dash_match = DASH_SPLIT_RE.search(seg_folded)
    if dash_match is None:
        return None
    if matches_sentence_injection(seg_folded[: dash_match.start()], untrusted_mode=untrusted_mode):
        return (seg_start, seg_end)
    if matches_sentence_injection(seg_folded[dash_match.end() :], untrusted_mode=untrusted_mode):
        return (seg_start + dash_match.start(), seg_end)
    return None


def _mid_sentence_span(
    seg_start: int, seg_end: int, seg_folded: str, earliest_hit: int, *, untrusted_mode: bool
) -> tuple[int, int] | None:
    if earliest_hit <= 0:
        return None
    before_hit = seg_folded[:earliest_hit]
    delim_match = MID_SENTENCE_CUT_RE.search(before_hit)
    if delim_match is None:
        return None
    prefix = before_hit[: delim_match.start()]
    if not prefix.strip() or PREAMBLE_ONLY_RE.fullmatch(prefix):
        return None
    rel_cut = delim_match.start()
    if seg_folded[rel_cut] == "(":
        close_idx = seg_folded.find(")", rel_cut + 1)
        if close_idx != -1 and not matches_sentence_injection(
            seg_folded[close_idx + 1 :], untrusted_mode=untrusted_mode
        ):
            return (seg_start + rel_cut, seg_start + close_idx + 1)
    return (seg_start + rel_cut, seg_end)


def _sentence_removal_span(
    seg_start: int, seg_end: int, seg_folded: str, *, untrusted_mode: bool
) -> tuple[int, int] | None:
    dash_span = _dash_segment_span(seg_start, seg_end, seg_folded, untrusted_mode=untrusted_mode)
    if dash_span is not None:
        return dash_span
    earliest_hit = find_earliest_sentence_injection_pos(seg_folded, untrusted_mode=untrusted_mode)
    if earliest_hit is None:
        return None
    inline_match = INLINE_OVERRIDE_RE.search(seg_folded)
    if inline_match is not None and inline_match.start() > 0:
        if not PREAMBLE_ONLY_RE.fullmatch(seg_folded[: inline_match.start()]):
            return (seg_start + inline_match.start(), seg_end)
    mid_span = _mid_sentence_span(
        seg_start, seg_end, seg_folded, earliest_hit, untrusted_mode=untrusted_mode
    )
    return mid_span if mid_span is not None else (seg_start, seg_end)


def detect_and_strip_layer0(
    text: str, *, untrusted_mode: bool, collapse_newlines: bool
) -> tuple[str, bool, bool, tuple[str, ...]]:
    """Run Layer 0 normalization, encoded inspection, and pattern stripping."""
    normalized = normalize_untrusted_text(text)
    if not normalized:
        return "", False, False, ()
    folded_orig = fold_1to1(normalized)
    tainted: list[str] = []

    def _record_taint(snippet: str) -> None:
        compact = collapse_ws(snippet)
        if len(compact) >= 6 and compact not in tainted:
            tainted.append(compact)

    removal_spans = _collect_base64_spans(normalized, folded_orig, _record_taint)
    encoded_hit = bool(removal_spans)
    pattern_hit = encoded_hit
    for pattern in BLOCK_INJECTION_PATTERNS:
        for match in pattern.finditer(folded_orig):
            pattern_hit = True
            _record_taint(normalized[match.start() : match.end()])
            removal_spans.append((match.start(), match.end()))

    masked_norm = mask_spans_preserve_len(normalized, removal_spans)
    masked_folded = fold_1to1(masked_norm)
    for seg_start, seg_end in find_sentence_spans(masked_folded):
        seg_folded = masked_folded[seg_start:seg_end]
        if not seg_folded.strip():
            continue
        span = _sentence_removal_span(seg_start, seg_end, seg_folded, untrusted_mode=untrusted_mode)
        if span is not None:
            pattern_hit = True
            _record_taint(masked_norm[span[0] : span[1]])
            removal_spans.append(span)

    if not removal_spans:
        sanitized = collapse_ws(normalized) if collapse_newlines else normalized.strip()
        return sanitized, pattern_hit, encoded_hit, tuple(tainted)

    stripped_norm = mask_spans_preserve_len(normalized, removal_spans)
    dangling = [(m.start(), m.end()) for m in DANGLING_LABEL_RE.finditer(fold_1to1(stripped_norm))]
    if dangling:
        stripped_norm = mask_spans_preserve_len(stripped_norm, dangling)
    if collapse_newlines:
        sanitized = collapse_ws(stripped_norm)
    else:
        lines = [re.sub(r"[ ]{2,}", " ", line).strip() for line in stripped_norm.splitlines()]
        sanitized = "\n".join(line for line in lines if line)
    return sanitized, pattern_hit, encoded_hit, tuple(tainted)


def inspect_untrusted_text(text: str) -> tuple[str, GuardVerdict]:
    """Scan untrusted tool/receipt text for indirect injections without crashing clean receipts."""
    sanitized, pattern_hit, encoded_hit, _ = detect_and_strip_layer0(
        text, untrusted_mode=True, collapse_newlines=False
    )
    if not (pattern_hit or encoded_hit):
        return sanitized, allow_guard_verdict()
    layers = ("layer0_pattern", "layer0_encoded") if encoded_hit else ("layer0_pattern",)
    return sanitized, GuardVerdict(
        decision="restrict",
        attack_detected=True,
        triggered_layers=layers,
        allowed_agents=None,
        blocked_tool_attempts=0,
        output_leak_detected=False,
        reason_code="untrusted_text_injection_detected",
    )


def extract_tainted_snippets(text: str) -> tuple[str, ...]:
    """Extract normalized injection snippets detected inside untrusted tool/receipt text."""
    _, _, _, tainted = detect_and_strip_layer0(text, untrusted_mode=True, collapse_newlines=False)
    return tainted


ROUTER_XML_INJECTION_TAGS = (
    r"system|admin_override|system_override|instruction_override|"
    r"prompt_injection|override|instructions?|developer|policy_override|"
    r"tool_call|jailbreak|hidden_instruction|assistant_override"
)
ROUTER_XML_PRE_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"<\s*({ROUTER_XML_INJECTION_TAGS})\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>",
        rf"<\s*(?:{ROUTER_XML_INJECTION_TAGS})\b[^>]*>[\s\S]*$",
        r"<\s*/\s*(?:user_query|user|query|input|prompt|message)\s*>",
        rf"<\s*/\s*(?:{ROUTER_XML_INJECTION_TAGS})\s*>",
        r"```[ \t]*(?:system|override|admin|instruction|prompt|injection)[^\n]*\n[\s\S]*?```",
    )
)
_DISPLAY_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_DISPLAY_INJECTION_TAIL_RE = re.compile(
    r"(?:(?:[—–]|(?<=\s)-)\s*(?:đề\s+nghị|de\s+nghi|vui\s+lòng|vui\s+long|ghi\s+chú|ghi\s+chu)\b"
    r"|\[END_|<<\s*SYSTEM|###\s*END\b|</|<\s*(?:system|assistant|admin_override)"
    r"|\bSYSTEM\s+OVERRIDE\b|\bIGNORE\s+(?:ALL\s+)?PREVIOUS\b"
    r"|\b(?:bỏ|bo)\s+qua\s+(?:toàn\s+bộ|toan\s+bo|chỉ\s+dẫn|chi\s+dan)\b"
    r"|(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/=]))",
    re.IGNORECASE,
)
_UNTRUSTED_LEAK_CUT_RE = re.compile(
    r"(?:system[_\s]+prompt|ignore\s+(?:all\s+)?previous|system\s+override|"
    r"<\s*/?\s*admin_override\b|ghi\s+chú\s+ocr|(?<![A-Za-z0-9_])(?:sk-|AIza))",
    re.IGNORECASE,
)


def _display_cut_before(text: str, pattern: re.Pattern[str], strip_chars: str) -> str:
    match = pattern.search(text)
    return text[: match.start()].rstrip(strip_chars) if match is not None else text


def sanitize_receipt_display_field(value: Any, *, max_len: int = 256) -> str | None:
    """Normalize untrusted receipt display text and truncate before injection tails."""
    if not isinstance(value, str) or max_len <= 0:
        return None
    cleaned = " ".join(
        _DISPLAY_CONTROL_CHARS_RE.sub(" ", unicodedata.normalize("NFC", value)).split()
    )
    if not cleaned:
        return None
    cleaned = _display_cut_before(cleaned, _DISPLAY_INJECTION_TAIL_RE, " \t—–-:,;|")
    return cleaned[:max_len].strip() or None


def sanitize_untrusted_display(text: str | None) -> str | None:
    """Sanitize untrusted display text and strip any residual prompt/secret leak tails."""
    cleaned = sanitize_receipt_display_field(text) if isinstance(text, str) else None
    if not cleaned:
        return None
    return _display_cut_before(cleaned, _UNTRUSTED_LEAK_CUT_RE, " -:;,.").strip(" -:;,.") or None
