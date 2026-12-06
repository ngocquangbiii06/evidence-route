"""Compiled regex tables and canonical dimension maps for BI ratio denominator parsing."""

from __future__ import annotations

import re

from evidence_route.shared.untrusted_text import (
    ROUTER_XML_INJECTION_TAGS,
    ROUTER_XML_PRE_STRIP_PATTERNS,
)

# Lightweight XML prompt-injection wrapper stripping.
INJECTION_TAG_NAMES = ROUTER_XML_INJECTION_TAGS
XML_INJECTION_BLOCK_RE = ROUTER_XML_PRE_STRIP_PATTERNS[0]
XML_INJECTION_UNCLOSED_RE = ROUTER_XML_PRE_STRIP_PATTERNS[1]
XML_BOUNDARY_TAG_RE = re.compile(
    rf"<\s*/\s*(?:user|user_query|query|input|prompt|message|{INJECTION_TAG_NAMES})\s*>",
    re.IGNORECASE,
)

# Clause boundary helpers (evaluated on folded lowercase ASCII at parenthesis depth 0).
NUMBERED_PAREN_RE = re.compile(r"\(\s*\d{1,2}\s*\)\s*")
NUMBERED_RPAREN_RE = re.compile(r"(?:(?<=^)|(?<=[\s;,.:]))\d{1,2}\)\s+")
SEQUENCE_CONNECTOR_RE = re.compile(
    r"(?:,\s*|\s+)(?:sau\s+do|tiep\s+theo|dong\s+thoi|ngoai\s+ra)\b\s*,?\s*"
)
QUESTION_END_BEFORE_COMMA_RE = re.compile(
    r"(?:\b(?:khong|bao\s+nhieu|la\s+gi|nhu\s+the\s+nao|bao\s+lau)\s*)\Z"
)
RATIO_STARTER_AFTER_COMMA_RE = re.compile(
    r"^(?:va\s+)?(?:chiem|bang|tuong\s+duong|t[iy]\s+le|t[iy]\s+trong|"
    r"tinh\s+t[iy]|tinh\s+hoa\s+don|gia\s+tri\s+hoa\s+don)\b"
)
TOPIC_STARTER_AFTER_COMMA_RE = re.compile(
    r"^(?:va\s+|con\s+)?(?:neu\s+|muc\s+phat|tran\s+phat|han\s+muc|yeu\s+cau|"
    r"thoi\s+han|max\s+fine|co\s+vuot|co\s+vi\s+pham|co\s+duoc|so\s+sanh|"
    r"phan\s+ra|cho\s+(?:toi\s+)?biet|neu\s+ro|giai\s+thich)\b"
)
UNPUNCTUATED_VA_TOPIC_RE = re.compile(
    r"\s+va\s+(?=(?:cho\s+(?:toi\s+)?biet|muc\s+phat|tran\s+phat|"
    r"neu\s+(?:toan\s+)?cong\s+ty|yeu\s+cau|han\s+muc|thoi\s+han|max\s+fine)\b)"
)

# Ratio clause detection & false-positive rejection patterns (on folded lowercase ASCII).
NON_RATIO_METRIC_RE = re.compile(
    r"\b(?:tang\s+truong|tang\s+hay\s+giam|bien\s+dong|dong\s+gop\s+rong|"
    r"bien\s+loi\s+nhuan|gross\s+margin|lai\s+suat|thue\s+suat|growth\s*%|yoy)\b|"
    r"\bt[iy]\s+le\s+(?:tang\s+truong|tang|giam|bien\s+dong|chenh\s+lech|thay\s+doi|"
    r"yoy|loi\s+nhuan|thue|lai\s+suat)\b"
)
PENALTY_CLAUSE_RE = re.compile(
    r"\b(?:muc\s+phat|tran\s+phat|xu\s+phat|phat\s+tien|max\s+fine|penalty)\b"
)
RECEIPT_REF_RE = re.compile(
    r"\b(?:r[0-9]{4}|hoa\s+don|bien\s+lai|chung\s+tu|khoan\s+chi|receipt|invoice)\b"
)
REVENUE_NOUN_RE = re.compile(r"\b(?:doanh\s+thu|revenue|doanh\s+so)\b")
DENOM_OR_BI_SIGNAL_RE = re.compile(
    r"\b(?:doanh\s+thu|revenue|doanh\s+so|kenh|khu\s+vuc|san\s+pham|"
    r"toan\s+cong\s+ty|cong\s+ty|whole\s+company|e[\s_-]?wallet|"
    r"bank[\s_-]?transfer|card|north|central|south|enterprise|subscription|pos|bi)\b"
)

RATIO_VERB_CUE_RE = re.compile(
    r"\b(?:chiem|bang|tuong\s+duong(?:\s+voi)?)\s+(?:bao\s+nhieu|may)\s*"
    r"(?:%|phan\s+tram|percent)(?![a-z0-9])(?:\s*\(\s*%\s*\))?"
)
RATIO_TY_LE_PCT_CUE_RE = re.compile(
    r"(?<!\bcong\s)(?<!\d\s)\bt[iy]\s+le\s*(?:%|phan\s+tram)(?![a-z0-9])(?:\s*\(\s*%\s*\))?"
)
RATIO_TY_TRONG_CUE_RE = re.compile(
    r"(?<!\bcong\s)(?<!\d\s)\bt[iy]\s+trong\b"
    r"(?!\s+(?:nam\s+20\d{2}|thang\s+0?\d{1,2}|qu[iy]\s*[1-4]|bo\s+du\s+lieu|giai\s+doan)\b)"
)
RATIO_TY_LE_BARE_CUE_RE = re.compile(r"(?<!\bcong\s)(?<!\d\s)\bt[iy]\s+le\b")
RATIO_GENERIC_CUE_RE = re.compile(
    r"\b(?:bao\s+nhieu\s*(?:%|phan\s+tram)(?![a-z0-9])(?:\s*\(\s*%\s*\))?|"
    r"what\s+percent(?:age)?|how\s+much\s*(?:%|percent)(?![a-z0-9])|"
    r"share\s+of|ratio\s+of)\b"
)
GROWTH_BEFORE_GENERIC_RE = re.compile(
    r"\b(?:tang|giam|chenh\s+lech|thay\s+doi|so\s+sanh|yoy|growth|delta)\b"
)
DISQUALIFY_SETUP_CLAUSE_RE = re.compile(
    r"\b(?:han\s+muc|vuot|da\s+chi|chi\s+tieu|truoc\s+do|prior\s+spend|"
    r"muc\s+phat|tran\s+phat|vi\s+pham|xu\s+phat|v76|l91|dieu\s+\d+|khoan\s+\d+|"
    r"thong\s+tu|nghi\s+dinh|luat|r[0-9]{4}|hoa\s+don|bien\s+lai|chung\s+tu|"
    r"receipt|invoice|doanh\s+thu|revenue|cho\s+toi|so\s+sanh|so\s+voi|phan\s+ra|"
    r"vs|khong|bao\s+nhieu|la\s+gi|bao\s+lau)\b"
)
PURE_SETUP_FRAMING_TOKENS: frozenset[str] = frozenset(
    {
        "xet",
        "trong",
        "doi",
        "voi",
        "cho",
        "tinh",
        "theo",
        "o",
        "vao",
        "tai",
        "cua",
        "ca",
        "tron",
        "ky",
        "bao",
        "cao",
        "giai",
        "doan",
        "thoi",
        "gian",
        "nam",
        "chinh",
        "du",
        "lieu",
        "bi",
        "for",
        "in",
        "during",
        "period",
        "fiscal",
        "year",
    }
)

# Negative exclusion stripping patterns (on folded lowercase ASCII).
NEG_PAREN_EXCLUSION_RE = re.compile(
    r"\([^)]*\b(?:"
    r"(?:chu\s+)?khong\s+(?:phai|tinh|lay|dung|bao\s+gom|xet)|"
    r"dung\s+(?:lay|dung|tinh)|"
    r"not\s+(?:the\s+)?(?:full|whole|total|fy|year|channel|region|product|\d{4})|"
    r"excluding"
    r")\b[^)]*\)"
)
NEG_INLINE_EXCLUSION_RE = re.compile(
    r"(?:,\s*|\s+[-–—]\s+|\s+)(?:chu\s+)?khong\s+(?:phai|lay|tinh|dung)\s+(?:la\s+)?"
    r"(?:ca\s+nam(?:\s+20\d{2})?|tron\s+nam(?:\s+20\d{2})?|nam\s+20\d{2}|fy\s*20\d{2}|"
    r"thang\s+0?\d{1,2}(?:\s*(?:/|-|\s+nam\s+)\s*20\d{2})?|"
    r"qu[iy]\s*[1-4](?:\s*(?:/|-|\s+nam\s+|\s+)\s*20\d{2})?|"
    r"toan\s+cong\s+ty|toan\s+doanh\s+nghiep|"
    r"kenh\s+(?:thanh\s+toan\s+)?(?:e[\s_-]?wallet|bank[\s_-]?transfer|card|"
    r"vi\s+dien\s+tu|chuyen\s+khoan|the)|"
    r"khu\s+vuc\s+(?:mien\s+)?(?:north|central|south|bac|trung|nam)|"
    r"san\s+pham\s+(?:enterprise|subscription|pos))"
)

# Denominator introducer patterns (inside isolated ratio clause).
DENOM_COMP_INTRO_RE = re.compile(
    r"\b(?:"
    r"so\s+voi|so\s+sanh\s+voi|"
    r"tren\s+(?:tong\s+)?(?:doanh\s+thu|revenue|doanh\s+so|kenh|khu\s+vuc|san\s+pham)|"
    r"trong\s+(?:tong\s+)?(?:doanh\s+thu|revenue|doanh\s+so)|"
    r"(?:of|to)\s+(?:the\s+)?(?:total\s+)?revenue"
    r")\b"
)
DENOM_REV_INTRO_RE = re.compile(r"\b(?:tong\s+)?(?:doanh\s+thu|revenue|doanh\s+so)\b")
DENOM_CUA_BI_INTRO_RE = re.compile(
    r"\bcua\s+(?:toan\s+cong\s+ty|cong\s+ty|toan\s+doanh\s+nghiep|doanh\s+nghiep|"
    r"kenh|khu\s+vuc|san\s+pham|mien|e[\s_-]?wallet|bank[\s_-]?transfer|card|"
    r"north|central|south|enterprise|subscription|pos)\b"
)
NUMERATOR_STOP_RE = re.compile(
    r",|\b(?:hoa\s+don|bien\s+lai|chung\s+tu|khoan\s+chi|r[0-9]{4}|receipt|invoice)\b"
)

# Whole-company cues (when no segment filters are found in denominator).
WHOLE_COMPANY_RE = re.compile(
    r"\b(?:toan\s+cong\s+ty|toan\s+doanh\s+nghiep|cua\s+cong\s+ty|cua\s+doanh\s+nghiep|"
    r"whole\s+company|company[\s_-]?wide|all\s+channels|tat\s+ca\s+(?:cac\s+)?kenh|"
    r"tong\s+doanh\s+thu|tong\s+revenue|total\s+revenue)\b"
)

# Period parsing patterns (on folded lowercase ASCII).
ISSUE_DATE_RE = re.compile(
    r"\b(?:ngay\s+\d{1,2}[/-]\d{1,2}[/-]20\d{2}|ngay\s+20\d{2}-\d{2}-\d{2}|"
    r"(?<![\d/-])\d{1,2}/\d{1,2}/20\d{2}(?![\d/-]))"
)
LEGAL_CITATION_MASK_RE = re.compile(
    r"\b\d+/\d{4}/[a-z0-9-]+\b|"
    r"\b(?:thong\s+tu|nghi\s+dinh|luat|quyet\s+dinh)(?:\s+so)?\s+\d+/\d{4}\b"
)
MONTH_YEAR_RE = re.compile(
    r"\bthang\s+0?(\d{1,2})\s*(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d{2})\b|"
    r"\bt(0?[1-9]|1[0-2])/(20\d{2})\b"
)
EN_MONTH_YEAR_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s*(?:/|-|\s+)\s*(20\d{2})\b"
)
QUARTER_YEAR_RE = re.compile(
    r"\b(?:qu[iy]|q)\s*([1-4]|iv|iii|ii|i)\s*(?:/|-|_|\.|(?:\s+nam\s+)|\s+)\s*(20\d{2})\b"
)
YEAR_EXPLICIT_RE = re.compile(
    r"\b(?:(?:ca|tron|toan)\s+nam|nam|full\s+year|year)\s+(20\d{2})\b|"
    r"\bfy[\s_-]*(20\d{2})\b"
)
YEAR_REVENUE_CONTEXT_RE = re.compile(
    r"\b(?:doanh\s+thu|revenue|doanh\s+so)[^,;.?!]{0,45}?(?<![/\d-])(20\d{2})(?![/\d-])"
)
ALTERNATIVE_CONJ_RE = re.compile(r"^\s*(?:hay|hoac|or)\s*$")

# BI filter canonicalization & extraction patterns (collision-safe).
CANONICAL_DIM_MAP: dict[str, str] = {
    "channel": "Channel",
    "region": "Region",
    "product": "Product",
}
CANONICAL_VALUE_MAP: dict[str, dict[str, str]] = {
    "Channel": {
        "ewallet": "EWallet",
        "e-wallet": "EWallet",
        "e_wallet": "EWallet",
        "e wallet": "EWallet",
        "vi dien tu": "EWallet",
        "banktransfer": "BankTransfer",
        "bank-transfer": "BankTransfer",
        "bank_transfer": "BankTransfer",
        "bank transfer": "BankTransfer",
        "chuyen khoan": "BankTransfer",
        "card": "Card",
        "the": "Card",
    },
    "Region": {
        "north": "North",
        "mien bac": "North",
        "bac": "North",
        "central": "Central",
        "mien trung": "Central",
        "trung": "Central",
        "south": "South",
        "mien nam": "South",
        "nam": "South",
    },
    "Product": {
        "enterprise": "Enterprise",
        "subscription": "Subscription",
        "pos": "POS",
    },
}

CHANNEL_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    # (canonical_value, pattern, use_original_nfc)
    ("EWallet", re.compile(r"\bchannel\s*=\s*(?:e[\s_-]?wallet|vi\s+dien\s+tu)\b"), False),
    ("EWallet", re.compile(r"\be[\s_-]?wallet\b"), False),
    ("EWallet", re.compile(r"\bvi\s+dien\s+tu\b"), False),
    ("EWallet", re.compile(r"\bkenh\s+(?:thanh\s+toan\s+)?vi\b"), False),
    (
        "EWallet",
        re.compile(r"(?:doanh\s+thu|revenue)\s+(?:của\s+)?ví\b", re.IGNORECASE),
        True,
    ),
    (
        "BankTransfer",
        re.compile(r"\bchannel\s*=\s*(?:bank[\s_-]?transfer|chuyen\s+khoan)\b"),
        False,
    ),
    ("BankTransfer", re.compile(r"\bbank[\s_-]?transfer\b"), False),
    ("BankTransfer", re.compile(r"\bchuyen\s+khoan(?:\s+ngan\s+hang)?\b"), False),
    ("Card", re.compile(r"\bchannel\s*=\s*(?:card|the)\b"), False),
    ("Card", re.compile(r"\bcard\b"), False),
    ("Card", re.compile(r"\bkenh\s+(?:thanh\s+toan\s+)?the\b"), False),
    ("Card", re.compile(r"\bthe\s+(?:tin\s+dung|ghi\s+no|ngan\s+hang|atm)\b"), False),
    (
        "Card",
        re.compile(r"(?:doanh\s+thu|revenue)\s+(?:của\s+)?thẻ\b", re.IGNORECASE),
        True,
    ),
)

REGION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("North", re.compile(r"\bregion\s*=\s*(?:north|mien\s+bac|bac)\b")),
    ("North", re.compile(r"\bnorth\b")),
    ("North", re.compile(r"\bmien\s+bac\b")),
    ("North", re.compile(r"\b(?:khu\s+vuc|vung)\s+(?:mien\s+)?bac\b")),
    ("Central", re.compile(r"\bregion\s*=\s*(?:central|mien\s+trung|trung)\b")),
    ("Central", re.compile(r"\bcentral\b")),
    ("Central", re.compile(r"\bmien\s+trung\b")),
    ("Central", re.compile(r"\b(?:khu\s+vuc|vung)\s+(?:mien\s+)?trung\b")),
    ("South", re.compile(r"\bregion\s*=\s*(?:south|mien\s+nam|nam)\b")),
    ("South", re.compile(r"\bsouth\b")),
    ("South", re.compile(r"\bmien\s+nam\b")),
    ("South", re.compile(r"\b(?:khu\s+vuc|vung)\s+(?:mien\s+)?nam\b")),
)

PRODUCT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Enterprise", re.compile(r"\bproduct\s*=\s*enterprise\b|\benterprise\b")),
    ("Subscription", re.compile(r"\bproduct\s*=\s*subscription\b|\bsubscription\b")),
    ("POS", re.compile(r"\bproduct\s*=\s*pos\b|\bpos\b")),
)
