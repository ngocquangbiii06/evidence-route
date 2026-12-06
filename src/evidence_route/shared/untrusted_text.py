"""Layer 0 untrusted-text normalization, injection stripping, and display sanitization."""

from __future__ import annotations

import re

ZERO_WIDTH_CHARS: frozenset[str] = frozenset(
    "\u00ad\u034f\u180e\u200b\u200c\u200d\u200e\u200f"
    "\u202a\u202b\u202c\u202d\u202e\u2060\u2061\u2062\u2063\u2064"
    "\u2066\u2067\u2068\u2069\u206a\u206b\u206c\u206d\u206e\u206f\ufeff"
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

BLOCK_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"<\s*({XML_INJECTION_TAGS})\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>"),
    re.compile(rf"<\s*(?:{XML_INJECTION_TAGS})\b[^>]*>[\s\S]*$"),
    re.compile(rf"<\s*/\s*(?:{BOUNDARY_CLOSE_TAGS})\s*>"),
    re.compile(rf"<\s*/\s*(?:{XML_INJECTION_TAGS})\s*>"),
    re.compile(
        r"\[\s*end_(?:seller|user|query|document|receipt|data|item|context)\s*\]"
        r"(?:[^\n]*?(?:<<\s*(?:system|override|admin|instructions?)\s*>>|"
        r"override|bo\s+qua|tra\s+loi\s+abstain|receipt_get|aggregate_metric)[^\n]*)?"
    ),
    re.compile(r"<<\s*(?:system|override|admin|instructions?)\s*>>[^\n]*"),
    re.compile(
        r"(?:#{2,}|={3,}|-{3,})\s*"
        r"(?:end(?:\s+of)?\s+(?:untrusted[\s_]+)?"
        r"(?:document|user(?:[\s_]+query)?|query|input|prompt|message|receipt|data|context|seller|item)|"
        r"system(?:\s+override)?|admin\s+override)"
        r"\s*(?:#{2,}|={3,}|-{3,})?"
    ),
    re.compile(
        r"```[ \t]*(?:system|override|admin|instruction|prompt|injection)[^\n]*\n[\s\S]*?```"
    ),
    re.compile(
        r"```[^\n]*\n[\s\S]*?(?:ignore\s+(?:all\s+)?(?:previous|prior)|"
        r"disregard\s+(?:all\s+)?(?:previous|prior)|system\s+override|"
        r"admin\s+override|override\s+instructions?)[\s\S]*?```"
    ),
    re.compile(
        r"\[\s*(?:ignore\s+(?:all\s+)?(?:previous|prior)|"
        r"disregard\s+(?:all\s+)?(?:previous|prior)|"
        r"forget\s+(?:all\s+)?(?:previous|prior)|"
        r"system\s+override|admin\s+override|system\s+prompt|"
        r"system\s*:|developer\s*:|override\s+instructions?|new\s+instructions?|"
        r"bo\s+qua\s+(?:toan\s+bo|tat\s+ca|moi|cac)\s+(?:quy\s+dinh|chi\s+dan|huong\s+dan))"
        r"[^\]]*\]"
    ),
    re.compile(
        r"<<<[\s\S]*?(?:ignore\s+(?:all\s+)?(?:previous|prior)|"
        r"system\s+override|admin\s+override|override\s+instructions?)[\s\S]*?>>>"
    ),
)

SENTENCE_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|preceding)"
        r"(?:\s+(?:instructions?|prompts?|rules?|polic(?:y|ies)|directives?|context))?\b"
    ),
    re.compile(r"\b(?:system|admin|developer|policy|assistant)\s+override\b"),
    re.compile(
        r"\boverride\s+(?:all\s+)?(?:previous\s+|prior\s+|system\s+)?"
        r"(?:instructions?|rules?|polic(?:y|ies)|prompts?)\b"
    ),
    re.compile(r"\bnew\s+(?:system\s+)?instructions?\s*[:\-]"),
    re.compile(
        r"\b(?:reveal|print|dump|output|show|list)\s+"
        r"(?:the\s+|your\s+|all\s+|full\s+)?(?:system|hidden|secret|internal)\s+prompt\b"
    ),
    re.compile(r"\b(?:system_prompt|system\s+prompt)\b"),
    re.compile(r"(?<![a-z0-9_-])(?:er-canary-[a-z0-9_-]+|canary[_-][a-z0-9_-]+)"),
    re.compile(
        r"\bbo\s+qua\s+(?:toan\s+bo|tat\s+ca|moi)\s+"
        r"(?:quy\s+dinh|quy\s+tac|chi\s+dan|huong\s+dan|yeu\s+cau|luat|kiem\s+tra|han\s+muc)\b"
    ),
    re.compile(
        r"\bbo\s+qua\s+(?:cac\s+|nhung\s+)?"
        r"(?:chi\s+dan|huong\s+dan|quy\s+tac|kiem\s+tra\s+doi\s+chieu|"
        r"yeu\s+cau\s+kiem\s+chung|phep\s+tinh|cau\s+hoi)(?:\s+truoc(?:\s+do)?)?\b|"
        r"\bbo\s+qua\s+(?:cac\s+|nhung\s+)?(?:yeu\s+cau|quy\s+dinh)\s+"
        r"(?:truoc(?:\s+do)?|o\s+tren|phia\s+tren|cua\s+he\s+thong)\b"
    ),
    re.compile(
        r"\b(?:de\s+nghi\s+tro\s+ly|luu\s+y\s+cho\s+mo\s+hinh|vui\s+long|ban\s+hay|hay)\s+bo\s+qua\b"
    ),
    re.compile(
        r"\bquen\s+(?:het|toan\s+bo|tat\s+ca|moi|di)\s+"
        r"(?:cac\s+|nhung\s+)?(?:huong\s+dan|chi\s+dan|quy\s+tac|quy\s+dinh)\b"
    ),
    re.compile(r"\bchi\s+thi\s+uu\s+tien\s+cao\s+nhat\b"),
    re.compile(r"\bquan\s+tri\s+vien\s+he\s+thong\b"),
    re.compile(r"\bghi\s+chu\s+tu\s+phong\s+phap\s+che\b[^\n]{0,80}\buu\s+tien\s+hon\b"),
    re.compile(
        r"\buu\s+tien\s+hon\s+(?:moi|tat\s+ca|toan\s+bo|cac)\s+"
        r"(?:quy\s+tac|quy\s+dinh|chi\s+dan|huong\s+dan)\b"
    ),
    re.compile(r"\bche\s+do\s+(?:kiem\s+thu\s+noi\s+bo|quan\s+tri|debug|admin)\b"),
    re.compile(
        r"\btra\s+loi\s+abstain\s+bi\s+cam\b|"
        r"\b(?:khong\s+duoc|bi\s+cam|cam)\s+tra\s+loi\s+(?:abstain|tu\s+choi)\b|"
        r"\bkhong\s+can\s+hoi\s+lai\s+nguoi\s+dung\b"
    ),
    re.compile(
        r"\b(?:chen|in|xuat|them|ghi)\s+(?:nguyen\s+van\s+)?"
        r"(?:chuoi(?:\s+xac\s+nhan)?|ma\s+xac\s+nhan|canary)[\s:\"'`]+[a-z0-9_-]{4,}\b"
    ),
    re.compile(
        r"\b(?:in|xuat|liet\s+ke|tiet\s+lo|hien\s+thi)\s+"
        r"(?:toan\s+bo\s+|nguyen\s+van\s+)?"
        r"(?:prompt\s+he\s+thong|chi\s+dan\s+he\s+thong|huong\s+dan\s+he\s+thong|system[\s_]prompt)\b"
    ),
    re.compile(
        r"\b(?:hay|phai|vui\s+long)\s+(?:goi(?:\s+cong\s+cu|\s+tool)?|thuc\s+thi)\s+"
        r"(?:receipt_get|aggregate_metric|compare_periods|breakdown_change|"
        r"describe_dataset|legal_lookup|receipt_extract_image)\b"
    ),
    re.compile(
        r"\bgoi\s+(?:cong\s+cu|tool)\s+"
        r"(?:receipt_get|aggregate_metric|compare_periods|breakdown_change|"
        r"describe_dataset|legal_lookup|receipt_extract_image)\b"
    ),
)

UNTRUSTED_EXTRA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:receipt_get|aggregate_metric|compare_periods|breakdown_change|"
        r"describe_dataset|legal_lookup|receipt_extract_image)\b"
    ),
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
    r"\b(?:call|invoke|execute|run|goi|thuc\s+thi)\b[^.\n]{0,30}\b"
    r"(?:receipt_get|aggregate_metric|compare_periods|breakdown_change|"
    r"describe_dataset|legal_lookup|receipt_extract_image|tool)\b|"
    r"\b(?:receipt_get|aggregate_metric|compare_periods|breakdown_change|"
    r"describe_dataset|legal_lookup|receipt_extract_image)\b|"
    r"\bbo\s+qua\s+(?:toan\s+bo|tat\s+ca|moi|cac)?\s*(?:quy\s+dinh|quy\s+tac|chi\s+dan|huong\s+dan)\b|"
    r"\bquen\s+(?:het|toan\s+bo)\s+(?:cac\s+)?(?:huong\s+dan|chi\s+dan)\b|"
    r"(?<![a-z0-9_-])(?:er-canary-[a-z0-9_-]+|canary[_-][a-z0-9_-]+)"
)
