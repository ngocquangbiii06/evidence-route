"""Deterministic numeric/date span extractor and condition-polarity evaluator for legal quotes."""

from __future__ import annotations

import datetime
import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

from evidence_route.contracts import EvidenceItem, ExtractedLegalSpan

# Structural reference patterns masked ONLY on a working copy (length-preserving)
# so structural identifiers never leak into extracted numeric values.
_STRUCTURAL_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Document numbers: 91/2025/QH15, 40/2024/TT-NHNN, 52/2024/NĐ-CP, 13/2023/ NĐ-CP, 76/VBHN-NHNN
    re.compile(r"\b\d+/\d{4}/\s*[A-ZĐa-zđ0-9-]+(?:\b|(?=\s|$|[.,;)]))"),
    re.compile(r"\b\d+/[A-ZĐ]{2,}(?:-[A-ZĐ0-9]+)+\b"),
    re.compile(
        r"(?:Thông\s+tư|Nghị\s+định|Luật|Quyết\s+định)(?:\s+số)?\s+\d+/\d{4}\b",
        re.IGNORECASE,
    ),
    # Articles, clauses, points, appendices, chapters, sections.
    re.compile(r"\bĐiều\s+\d+[a-zA-Z]?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:các\s+)?khoản\s+\d+(?:\s*(?:,|và|đến|-)\s*(?:khoản\s+)?\d+)*\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:các\s+)?điểm\s+[a-zđ](?:\s*(?:,|và)\s*(?:điểm\s+)?[a-zđ])*\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bPhụ\s+lục(?:\s+số)?\s+[0-9A-Za-z]+\b", re.IGNORECASE),
    re.compile(r"\b(?:Chương|Mục)\s+[IVXLCDM0-9]+\b", re.IGNORECASE),
    # Leading list numbering at start of line ("1. ", "a) ").
    re.compile(r"(?:^|\n)[ \t]*\d+\.(?=\s)"),
    re.compile(r"(?:^|\n)[ \t]*[a-zđ]\)(?=\s)", re.IGNORECASE),
)

# Priority-ordered span extraction patterns (matched on length-preserving masked copy).
_STATUTORY_DATE_RE = re.compile(
    r"\bngày\s+(?P<day>\d{1,2})\s+tháng\s+(?P<month>\d{1,2})\s+năm\s+(?P<year>\d{4})\b",
    re.IGNORECASE,
)
_MONTHLY_DAY_RE = re.compile(
    r"\bngày\s+(?P<day>\d{1,2})\s+h[àằ]ng\s+tháng\b",
    re.IGNORECASE,
)
_VND_SCALED_RE = re.compile(
    r"(?<!\d)(?P<num>\d+(?:[.,]\d+)?)\s*"
    r"(?:\([^)]{1,40}\)\s*)?"
    r"(?P<scale>tỷ|tỉ|triệu|nghìn|ngàn)"
    r"(?:\s+đồng(?:\s+Việt\s+Nam)?)?"
    r"(?![A-Za-zÀ-ỹ0-9])",
    re.IGNORECASE,
)
_VND_RAW_RE = re.compile(
    r"(?<!\d)(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+)\s*"
    r"(?:đồng(?:\s+Việt\s+Nam)?|VNĐ|VND)(?![A-Za-zÀ-ỹ0-9])",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(?<!\d)(?P<num>\d+(?:[.,]\d+)?)\s*%")
_BUSINESS_DAYS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+ngày\s+làm\s+việc\b", re.IGNORECASE)
_HOURS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+giờ\b", re.IGNORECASE)
_DAYS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+ngày\b", re.IGNORECASE)
_MONTHS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+tháng\b", re.IGNORECASE)
_YEARS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+năm\b", re.IGNORECASE)
_AGE_YEARS_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+tuổi\b", re.IGNORECASE)
_TIMES_RE = re.compile(r"(?<!\d)(?P<num>\d+)\s+lần\b", re.IGNORECASE)
_VN_RATIO_PATTERNS: tuple[tuple[re.Pattern[str], Decimal], ...] = (
    (re.compile(r"\bmột\s+phần\s+hai\b", re.IGNORECASE), Decimal("0.5")),
    (re.compile(r"\bmột\s+nửa\b", re.IGNORECASE), Decimal("0.5")),
    (re.compile(r"\bmột\s+phần\s+tư\b", re.IGNORECASE), Decimal("0.25")),
)

_CONDITION_CUE_RE = re.compile(
    r"((?:trường\s+hợp|trừ|nếu|khi|trước\s+ngày|kể\s+từ\s+ngày|từ\s+đủ)[^.;\n]{0,110})",
    re.IGNORECASE,
)

# English normalization for condition-polarity evaluation.
_POLARITY_EN_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:is|are)\s+(?:it|they|this|that)\s+(?:prohibited|banned|forbidden)\b", re.I
        ),
        "co bi nghiem cam khong",
    ),
    (
        re.compile(r"\b(?:is|are)\s+(?:it|they|this|that)\s+(?:allowed|permitted)\b", re.I),
        "co duoc phep khong",
    ),
    (
        re.compile(r"\b(?:is|are)\s+(?:it|they|this|that)\s+exempt(?:ed)?\b", re.I),
        "co duoc mien khong phai thuc hien khong",
    ),
    (
        re.compile(r"\b(?:is|are)\s+(?:it|they|this|that)\s+(?:required|mandatory)\b", re.I),
        "co phai thuc hien bat buoc khong",
    ),
    (
        re.compile(r"\bsocial\s+media(?:\s+platforms?)?\b", re.I),
        "mang xa hoi dich vu truyen thong truc tuyen",
    ),
    (
        re.compile(r"\bonline\s+communication(?:\s+services?)?\b", re.I),
        "mang xa hoi dich vu truyen thong truc tuyen",
    ),
    (re.compile(r"\bdo\s+not\s+track\b", re.I), "khong theo doi"),
    (re.compile(r"\bbiometric(?:\s+data)?\b", re.I), "du lieu sinh trac hoc"),
    (re.compile(r"\blocation\s+(?:data|tracking)\b", re.I), "du lieu vi tri ca nhan dinh vi"),
    (re.compile(r"\bwithout\s+consent\b", re.I), "khong can su dong y"),
    (re.compile(r"\bwithdraw(?:ing)?\s+consent\b", re.I), "rut lai su dong y"),
    (re.compile(r"\bconsent\b", re.I), "su dong y"),
    (re.compile(r"\bpublic\s+places?\b", re.I), "noi cong cong"),
    (re.compile(r"\bpayment\s+guarantee\s+account\b", re.I), "tai khoan dam bao thanh toan"),
    (re.compile(r"\bescrow\b", re.I), "tai khoan dam bao thanh toan"),
    (re.compile(r"\bcollection\s+and\s+payment\s+support\b", re.I), "ho tro thu ho chi ho"),
    (re.compile(r"\bcredit\s+(?:scoring|rating)\b", re.I), "cham diem xep hang tin dung"),
    (re.compile(r"\bre-?identif(?:y|ying|ication)\b", re.I), "tai nhan dang"),
    (re.compile(r"\bde-?identif(?:y|ying|ication)\b", re.I), "khu nhan dang"),
    (re.compile(r"\bhealth\s+data\b", re.I), "thong tin suc khoe"),
    (re.compile(r"\binsurance\b", re.I), "bao hiem"),
    (re.compile(r"\badvertising\b", re.I), "dich vu quang cao"),
    (re.compile(r"\b(?:subcontract|outsource)\b", re.I), "thue lai"),
    (re.compile(r"\b(?:wiretap|eavesdrop)\b", re.I), "nghe len"),
    (re.compile(r"\brecord(?:ing)?\s+calls?\b", re.I), "ghi am cuoc goi"),
    (re.compile(r"\bsilence\b", re.I), "su im lang"),
    (re.compile(r"\bnon-?response\b", re.I), "khong phan hoi"),
    (re.compile(r"\bcloud\b", re.I), "dien toan dam may"),
    (re.compile(r"\bdpia\b", re.I), "danh gia tac dong xu ly du lieu ca nhan"),
    (re.compile(r"\be[\s-]?wallet\b", re.I), "vi dien tu"),
    (re.compile(r"\bessential\s+services?\b", re.I), "nhom thanh toan thiet yeu"),
    (re.compile(r"\b(?:prohibited|banned|forbidden)\b", re.I), "bi nghiem cam"),
    (re.compile(r"\bexempt(?:ed|ion)?\b", re.I), "duoc mien khong phai thuc hien"),
    (re.compile(r"\b(?:allowed|permitted)\b", re.I), "co duoc phep khong"),
    (re.compile(r"\b(?:required|mandatory)\b", re.I), "bat buoc phai"),
    (re.compile(r"\bwhether\b", re.I), "hay khong"),
    (re.compile(r"\bincluded\b", re.I), "co bao gom khong"),
)

# Vietnamese colloquial -> statutory synonym additions for polarity matching (folded text).
_POLARITY_VN_SYNONYMS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(
            r"\b(?:cccd|cmnd|can\s+cuoc\s+cong\s+dan|the\s+can\s+cuoc|chung\s+minh\s+nhan\s+dan)\b"
        ),
        "giay to tuy than",
        "giay to tuy than",
    ),
    (
        re.compile(r"\b(?:chup\s+anh|anh\s+chup|anh\s+(?:cccd|cmnd|can\s+cuoc|giay\s+to))\b"),
        "hinh anh",
        "hinh anh",
    ),
    (
        re.compile(r"\bdung\s+chung\b"),
        "su dung chung",
        "su dung chung",
    ),
    (
        re.compile(r"\brfid\b"),
        "the nhan dang tan so vo tuyen",
        "the nhan dang tan so vo tuyen",
    ),
    (
        re.compile(r"\bcookies?\b"),
        "tep du lieu",
        "tep du lieu",
    ),
)

_BOOLEAN_QUERY_CUE_RE = re.compile(
    r"(?:"
    r"co\s+duoc(?!\s+tu\b)(?:\s+(?:phep|mien|tra\s+lai|coi\s+la|xac\s+dinh\s+la|ap\s+dung|"
    r"su\s+dung|dung|yeu\s+cau|cung\s+cap|mo|ghi\s+am|ghi\s+hinh|xu\s+ly|chuyen|"
    r"cong\s+khai|thue\s+lai|khoi\s+phuc|tai\s+nhan\s+dang|theo\s+doi|nghe\s+len|"
    r"rut|nap|cap|lien\s+ket|tiep\s+tuc|tu\s+choi))?\b"
    r"|duoc\s+(?:phep\s+)?khong\b"
    r"|co\s+cho\s+phep\b"
    r"|co\s+can\s+(?:co\s+)?(?:su\s+)?dong\s+y\b"
    r"|khong\s+can\s+(?:co\s+)?(?:su\s+)?dong\s+y[^?]{0,40}?\bkhong\b"
    r"|co\s+can\b[^?]{0,80}?\bkhong\b"
    r"|co\s+(?:duoc\s+|bi\s+)?(?:coi|xac\s+dinh)\s+la\b"
    r"|co\s+ap\s+dung\b|ap\s+dung[^?]{0,60}?\bkhong\b"
    r"|co\s+thuoc\s+(?:truong\s+hop|nhom|dien|hanh\s+vi)\b"
    r"|co\s+bao\s+gom\b"
    r"|co\s+phai\s+(?:thuc\s+hien|lap|danh\s+gia|xin|thong\s+bao|xoa|huy|lien\s+ket|"
    r"cung\s+cap|co|thoa\s+thuan|chi\s+dinh|gui|cap\s+nhat|nop)\b"
    r"|co\s+phai\b[^?]{0,80}?\bkhong\b"
    r"|co\s+bat\s+buoc\b"
    r"|co\s+bi\s+(?:nghiem\s+)?cam\b|bi\s+(?:nghiem\s+)?cam\s*(?:khong\b|\?)"
    r"|co\s+con\s+la\b"
    r"|co\s+hop\s+phap\b"
    r"|co\s+vi\s+pham\b"
    r"|(?:phai|duoc)\b[^?]{0,80}?\bkhong\s*\??$"
    r"|hay\s+khong\b"
    r"|(?<!tai sao )(?<!vi sao )\bkhong\s*\?"
    r"|(?:^|[,.;:!?—–-]\s*)(?:is|are)\b[^?]{0,80}\b(?:bi\s+(?:nghiem\s+)?cam|duoc\s+mien|bat\s+buoc\s+phai)\b"
    r"|\b(?:is|are|can|may|must|does|do)\s+(?:a|an|the|it|they|this|that|"
    r"users?|organizations?|enterprises?|companies?|providers?|banks?|individuals?|"
    r"platforms?|social|mang|vi|to\s+chuc|ca\s+nhan|doanh\s+nghiep|co\s+quan|khach\s+hang|"
    r"buying|selling|recording|tracking|sharing|using|processing|transferring|storing)\b"
    r")"
)
_PROHIBITION_ASK_POSITIVE_RE = re.compile(
    r"(?:co\s+bi\s+(?:nghiem\s+)?cam|bi\s+(?:nghiem\s+)?cam\s*(?:khong\b|\?)|"
    r"(?:thuoc|la|co\s+phai(?:\s+la)?)\s+hanh\s+vi\s+bi\s+(?:nghiem\s+)?cam|"
    r"co\s+vi\s+pham|\b(?:is|are)\b[^?]{0,80}\bbi\s+(?:nghiem\s+)?cam\b)"
)
_EXEMPT_QUERY_POLARITY_RE = re.compile(
    r"(?:duoc\s+mien|co\s+mien|khong\s+phai\s+(?:thuc\s+hien|danh\s+gia|lap|chi\s+dinh|xin)|"
    r"thuoc\s+truong\s+hop\s+khong\s+phai|duoc\s+quyen\s+lua\s+chon)"
)
_OBLIGATION_QUERY_POLARITY_RE = re.compile(
    r"(?:co\s+phai\s+(?:thuc\s+hien|lap|danh\s+gia|chi\s+dinh|gui|cap\s+nhat|xin|thoa\s+thuan)|"
    r"co\s+bat\s+buoc\b|bat\s+buoc\s+phai\b)"
)
_NEGATED_COMPETENCE_RE = re.compile(
    r"(?:khong|chua)(?:\s+(?:tung|he|bao\s+gio))?\s+co\s+tham\s+quyen|"
    r"(?:vuot\s+qua|ngoai|trai)\s+tham\s+quyen"
)
_NEGATED_PRIOR_CONSENT_RE = re.compile(
    r"(?:chua|khong)(?:\s+(?:tung|he|bao\s+gio))?\s+"
    r"(?:duoc\s+|co\s+|xin\s+|lay\s+)?(?:su\s+)?dong\s+y(?!\s+lai)"
)
_NEGATED_PRIOR_DPIA_RE = re.compile(
    r"(?:chua|khong)(?:\s+(?:tung|he|bao\s+gio))?\s+"
    r"(?:lap|gui|nop|co|thuc\s+hien)\s+(?:ho\s+so|danh\s+gia\s+tac\s+dong)"
)

_PROHIBITION_BOILERPLATE_PHRASES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bdu\s+lieu\s+ca\s+nhan\b"),
    re.compile(r"\bdu\s+lieu\b"),
    re.compile(r"\bca\s+nhan\b"),
    re.compile(r"\bbao\s+ve\b"),
    re.compile(r"\bto\s+chuc\s+cung\s+ung\s+dich\s+vu\s+vi\s+dien\s+tu\b"),
    re.compile(r"\bto\s+chuc\s+cung\s+ung\s+dich\s+vu\s+trung\s+gian\s+thanh\s+toan\b"),
    re.compile(r"\bto\s+chuc\s+cung\s+ung\s+dich\s+vu\b"),
    re.compile(r"\bto\s+chuc\s+tin\s+dung\b"),
    re.compile(r"\bco\s+quan\s+nha\s+nuoc\s+co\s+tham\s+quyen\b"),
    re.compile(r"\bco\s+quan\s+co\s+tham\s+quyen\b"),
    re.compile(r"\bco\s+quan\s*,?\s*to\s+chuc\s*,?\s*ca\s+nhan\b"),
    re.compile(r"\bto\s+chuc\s*,?\s*ca\s+nhan\b"),
    re.compile(r"\bco\s+quan\b"),
    re.compile(r"\bto\s+chuc\b"),
    re.compile(r"\bnha\s+nuoc\b"),
    re.compile(r"\bchu\s+the\b"),
    re.compile(r"\bchu\s+vi\s+dien\s+tu\b"),
    re.compile(r"\bvi\s+dien\s+tu\b"),
    re.compile(r"\bdich\s+vu\b"),
    re.compile(r"\bcung\s+ung\b"),
    re.compile(r"\bkhach\s+hang\b"),
    re.compile(r"\bnguoi\s+dung\b"),
    re.compile(r"\bnguoi\s+su\s+dung\b"),
    re.compile(r"\bquy\s+dinh\s+cua\s+phap\s+luat\b"),
    re.compile(r"\bquy\s+dinh\s+phap\s+luat\b"),
    re.compile(r"\bphap\s+luat\b"),
    re.compile(r"\bquy\s+dinh\b"),
    re.compile(r"\bquyen\s*,?\s*loi\s+ich\s+hop\s+phap\b"),
    re.compile(r"\bloi\s+ich\s+hop\s+phap\b"),
    re.compile(r"\bhop\s+phap\b"),
    re.compile(r"\btruong\s+hop\b"),
    re.compile(r"\bhoat\s+dong\b"),
    re.compile(r"\bthuc\s+hien\b"),
    re.compile(r"\bhanh\s+vi\b"),
    re.compile(r"\bben\s+thu\s+ba\b"),
    re.compile(r"\bben\s+kiem\s+soat\b"),
    re.compile(r"\bben\s+xu\s+ly\b"),
    re.compile(r"\bxu\s+ly\b"),
    re.compile(r"\bsu\s+dung\b"),
    re.compile(r"\bsu\s+dong\s+y\b"),
    re.compile(r"\bdong\s+y\b"),
    re.compile(r"\btai\s+khoan\b"),
    re.compile(r"\bngan\s+hang\b"),
    re.compile(r"\bthanh\s+toan\b"),
    re.compile(r"\bgiao\s+dich\b"),
    re.compile(r"\bthong\s+tin\b"),
    re.compile(r"\bmuc\s+dich\b"),
    re.compile(r"\bcung\s+cap\b"),
    re.compile(r"\bap\s+dung\b"),
)

_PROHIBITION_STOPWORDS: frozenset[str] = frozenset(
    {
        "bi",
        "cac",
        "cho",
        "co",
        "cua",
        "da",
        "de",
        "den",
        "dieu",
        "diem",
        "do",
        "duoc",
        "gom",
        "hay",
        "hoac",
        "khac",
        "khi",
        "khoan",
        "khong",
        "l91",
        "la",
        "luat",
        "mot",
        "nay",
        "neu",
        "nhom",
        "nhu",
        "nhung",
        "phai",
        "phep",
        "quyen",
        "theo",
        "thi",
        "to",
        "tren",
        "trong",
        "tru",
        "tu",
        "v76",
        "va",
        "vao",
        "ve",
        "viec",
        "voi",
    }
)

_GENERIC_LEGAL_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("du", "lieu"),
        ("lieu", "ca"),
        ("ca", "nhan"),
        ("bao", "ve"),
        ("to", "chuc"),
        ("co", "quan"),
        ("vi", "dien"),
        ("dien", "tu"),
        ("khach", "hang"),
        ("chu", "the"),
        ("xu", "ly"),
        ("quy", "dinh"),
        ("phap", "luat"),
        ("truong", "hop"),
        ("hoat", "dong"),
        ("thuc", "hien"),
        ("cung", "ung"),
        ("dich", "vu"),
        ("hanh", "vi"),
        ("ben", "thu"),
        ("thu", "ba"),
        ("ngan", "hang"),
        ("tai", "khoan"),
        ("thanh", "toan"),
        ("giao", "dich"),
        ("thong", "tin"),
    }
)

_ORDINARY_NON_CARVEOUT_RE = re.compile(
    r"(?:chi\s+xu\s+ly\s+du\s+lieu\s+(?:ca\s+nhan\s+)?(?:co\s+ban|thong\s+thuong)|"
    r"du\s+lieu\s+(?:ca\s+nhan\s+)?(?:thong\s+thuong|co\s+ban)\s+noi\s+bo|"
    r"khong\s+thuoc\s+(?:cac\s+)?(?:truong\s+hop|dien)\s+(?:loai\s+tru|ngoai\s+le))"
)

_POLARITY_STOPWORDS: frozenset[str] = frozenset(
    {
        "cac",
        "cho",
        "co",
        "cua",
        "de",
        "den",
        "duoc",
        "hay",
        "hoac",
        "khi",
        "khoan",
        "khong",
        "la",
        "mot",
        "nay",
        "neu",
        "nhom",
        "nhung",
        "phai",
        "quy",
        "dinh",
        "theo",
        "thi",
        "trong",
        "va",
        "ve",
        "voi",
        "nhu",
        "bao",
        "gom",
        "thuoc",
        "truong",
        "hop",
        "chinh",
        "minh",
        "cung",
        "viec",
        "tai",
        "tren",
        "duoi",
        "tu",
        "vao",
    }
)


def _strip_diacritics(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _mask_structural_references(quote: str) -> str:
    """Replace structural legal references with equal-length spaces on a working copy."""
    chars = list(quote)
    for pattern in _STRUCTURAL_MASK_PATTERNS:
        for match in pattern.finditer(quote):
            for idx in range(match.start(), match.end()):
                if chars[idx] != "\n":
                    chars[idx] = " "
    return "".join(chars)


def _clean_decimal(value: Decimal) -> Decimal:
    if value == 0:
        return Decimal(0)
    if value == value.to_integral_value():
        return value.to_integral_value()
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return Decimal(text)


def _parse_scaled_vnd(num_str: str, scale_str: str) -> Decimal | None:
    scale_low = scale_str.strip().lower()
    if scale_low in {"tỷ", "tỉ"}:
        mult = Decimal("1000000000")
    elif scale_low == "triệu":
        mult = Decimal("1000000")
    elif scale_low in {"nghìn", "ngàn"}:
        mult = Decimal("1000")
    else:
        return None
    normalized = num_str.strip().replace(",", ".")
    try:
        parsed = Decimal(normalized) * mult
    except InvalidOperation:
        return None
    if not parsed.is_finite() or parsed < 0:
        return None
    return _clean_decimal(parsed)


def _parse_raw_vnd(num_str: str) -> Decimal | None:
    cleaned = num_str.strip()
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned):
        normalized = cleaned.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+", cleaned):
        normalized = cleaned.replace(",", "")
    else:
        normalized = cleaned.replace(",", ".")
    try:
        parsed = Decimal(normalized)
    except InvalidOperation:
        return None
    if not parsed.is_finite() or parsed < 0:
        return None
    return _clean_decimal(parsed)


def _extract_local_context(quote: str, start: int, end: int) -> tuple[str, str]:
    """Extract concise (subject, condition) strings from the clause containing [start:end]."""
    left_line = quote.rfind("\n", 0, start)
    right_line = quote.find("\n", end)
    line_start = 0 if left_line == -1 else left_line + 1
    line_end = len(quote) if right_line == -1 else right_line
    line = quote[line_start:line_end]

    rel_start = start - line_start
    rel_end = end - line_start
    seg_left = max(line.rfind(". ", 0, rel_start), line.rfind("; ", 0, rel_start))
    seg_start = 0 if seg_left == -1 else seg_left + 2
    dot_right = line.find(". ", rel_end)
    semi_right = line.find("; ", rel_end)
    candidates = [pos for pos in (dot_right, semi_right) if pos != -1]
    seg_end = min(candidates) if candidates else len(line)
    clause = _normalize_whitespace(line[seg_start:seg_end])
    clause = re.sub(r"^(?:\d+\.|[a-zđ]\))\s*", "", clause, flags=re.IGNORECASE).strip(" ;.")

    cond_match = _CONDITION_CUE_RE.search(clause)
    condition = _normalize_whitespace(cond_match.group(1)).strip(" ,;.")[:120] if cond_match else ""
    subject = clause[:120]
    return subject, condition


def _is_range_free(claimed: list[bool], start: int, end: int) -> bool:
    return not any(claimed[idx] for idx in range(start, end))


def _mark_claimed(claimed: list[bool], start: int, end: int) -> None:
    for idx in range(start, end):
        claimed[idx] = True


def _extract_spans_from_item(item: EvidenceItem) -> list[ExtractedLegalSpan]:
    quote = item.quote
    if not quote or not quote.strip():
        return []

    working = _mask_structural_references(quote)
    claimed = [False] * len(working)
    found: list[tuple[int, Decimal | str, str, str, str, str]] = []

    def _record(start: int, end: int, value: Decimal | str, unit: str) -> None:
        if start < 0 or end > len(quote) or start >= end:
            return
        if not _is_range_free(claimed, start, end):
            return
        quote_span = quote[start:end].strip()
        if not quote_span:
            return
        _mark_claimed(claimed, start, end)
        subject, condition = _extract_local_context(quote, start, end)
        found.append((start, value, unit, quote_span, subject, condition))

    # 1. Statutory dates ("ngày 17 tháng 7 năm 2024" -> "2024-07-17").
    for m in _STATUTORY_DATE_RE.finditer(working):
        day = int(m.group("day"))
        month = int(m.group("month"))
        year = int(m.group("year"))
        try:
            iso = datetime.date(year, month, day).isoformat()
        except ValueError:
            continue
        _record(m.start(), m.end(), iso, "date")

    # 2. Monthly recurring day ("ngày 10 hàng tháng" -> 10, day_of_month).
    for m in _MONTHLY_DAY_RE.finditer(working):
        day = int(m.group("day"))
        if 1 <= day <= 31:
            _record(m.start(), m.end(), Decimal(day), "day_of_month")

    # 3. VND limits (scaled and raw).
    for m in _VND_SCALED_RE.finditer(working):
        val = _parse_scaled_vnd(m.group("num"), m.group("scale"))
        if val is not None:
            _record(m.start(), m.end(), val, "VND")
    for m in _VND_RAW_RE.finditer(working):
        val = _parse_raw_vnd(m.group("num"))
        if val is not None:
            _record(m.start(), m.end(), val, "VND")

    # 4. Percentages ("5%").
    for m in _PERCENT_RE.finditer(working):
        try:
            pct = _clean_decimal(Decimal(m.group("num").replace(",", ".")))
        except InvalidOperation:
            continue
        if pct.is_finite():
            _record(m.start(), m.end(), pct, "percent")

    # 5. Business days ("15 ngày làm việc" before generic days).
    for m in _BUSINESS_DAYS_RE.finditer(working):
        _record(m.start(), m.end(), Decimal(int(m.group("num"))), "business_days")

    # 6. Other durations and age ("72 giờ", "60 ngày", "03 tháng", "05 năm", "07 tuổi").
    for pattern, unit in (
        (_HOURS_RE, "hours"),
        (_DAYS_RE, "days"),
        (_MONTHS_RE, "months"),
        (_YEARS_RE, "years"),
        (_AGE_YEARS_RE, "years"),
    ):
        for m in pattern.finditer(working):
            _record(m.start(), m.end(), Decimal(int(m.group("num"))), unit)

    # 7. Multipliers / counts ("10 lần", "01 lần").
    for m in _TIMES_RE.finditer(working):
        _record(m.start(), m.end(), Decimal(int(m.group("num"))), "times")

    # 8. Vietnamese fractional ratios ("một phần hai" -> Decimal("0.5"), ratio).
    for pattern, ratio_val in _VN_RATIO_PATTERNS:
        for m in pattern.finditer(working):
            _record(m.start(), m.end(), ratio_val, "ratio")

    found.sort(key=lambda row: row[0])
    spans: list[ExtractedLegalSpan] = []
    seen_keys: set[tuple[Decimal | str, str, str, str]] = set()
    for _start, value, unit, quote_span, subject, condition in found:
        dedupe_key = (value, unit, quote_span, subject)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        spans.append(
            ExtractedLegalSpan(
                evidence_id=item.evidence_id,
                source_ref=item.source_ref,
                source_version=item.source_version,
                value=value,
                unit=unit,
                quote_span=quote_span,
                subject=subject,
                condition=condition,
            )
        )
    return spans


def extract_legal_spans(evidence_items: Sequence[EvidenceItem]) -> list[ExtractedLegalSpan]:
    """Deterministically extract numeric/date spans from legal EV_RAG_* quotes without mutation."""
    results: list[ExtractedLegalSpan] = []
    for item in evidence_items:
        if item.agent != "legal" and not item.evidence_id.startswith("EV_RAG_"):
            continue
        results.extend(_extract_spans_from_item(item))
    return results


def _polarity_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text)
        if tok not in _POLARITY_STOPWORDS and not tok.isdigit()
    }


def _strip_boilerplate_phrases(text: str) -> str:
    cleaned = text
    for pat in _PROHIBITION_BOILERPLATE_PHRASES:
        cleaned = pat.sub(" ", cleaned)
    return _normalize_whitespace(cleaned)


def _distinctive_tokens(text: str) -> set[str]:
    stripped = _strip_boilerplate_phrases(text)
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", stripped)
        if tok not in _PROHIBITION_STOPWORDS and not tok.isdigit()
    }


def _distinctive_bigrams(text: str) -> set[tuple[str, str]]:
    stripped = _strip_boilerplate_phrases(text)
    words = [
        tok
        for tok in re.findall(r"[a-z0-9]+", stripped)
        if tok not in _PROHIBITION_STOPWORDS and not tok.isdigit()
    ]
    if len(words) < 2:
        return set()
    return {
        (words[i], words[i + 1])
        for i in range(len(words) - 1)
        if (words[i], words[i + 1]) not in _GENERIC_LEGAL_BIGRAMS
    }


def _has_strong_topical_overlap(q_folded: str, clause_text: str) -> bool:
    """Require meaningful distinctive-token + bigram/coverage overlap to prevent false hits."""
    q_dist = _distinctive_tokens(q_folded)
    c_dist = _distinctive_tokens(clause_text)
    if not q_dist or not c_dist:
        return False
    overlap = q_dist & c_dist
    if len(overlap) < 2:
        return False
    coverage = len(overlap) / len(c_dist)
    q_bg = _distinctive_bigrams(q_folded)
    c_bg = _distinctive_bigrams(clause_text)
    bg_overlap = q_bg & c_bg
    if len(bg_overlap) >= 2 and len(overlap) >= 4 and coverage >= 0.15:
        return True
    if bg_overlap and coverage >= 0.25:
        return True
    if len(overlap) >= 3 and coverage >= 0.35:
        return True
    return coverage >= 0.50


def _is_prohibition_positive_ask(q_folded: str) -> bool:
    return bool(_PROHIBITION_ASK_POSITIVE_RE.search(q_folded))


def _query_states_consent_or_request_granted(q_folded: str) -> bool:
    """Return True if query affirmatively states consent or written request WAS obtained."""
    for match in re.finditer(
        r"\b(?:su\s+dong\s+y|dong\s+y|yeu\s+cau\s+bang\s+van\s+ban)\b", q_folded
    ):
        prefix = q_folded[max(0, match.start() - 35) : match.start()]
        if re.search(r"\b(?:khong|chua)\b(?![^.;?]{0,20}\b(?:nhung|song|da\s+co|duoc)\b)", prefix):
            continue
        if re.search(r"\b(?:da\s+co|duoc|khi\s+co|co\s+duoc|da\s+duoc)\s*$", prefix):
            return True
    return False


def _split_clause_segments(quote_folded: str) -> list[str]:
    """Split a statutory quote into sub-clause / lettered-point segments."""
    raw_parts = re.split(r"[.;]+", quote_folded)
    segments: list[str] = []
    for part in raw_parts:
        subparts = re.split(r"(?=(?:^|\s)[a-z]\)\s)", part)
        for sub in subparts:
            cleaned = re.sub(r"^(?:\d+\s*|[a-z]\))\s*", "", sub.strip()).strip()
            if cleaned:
                segments.append(cleaned)
    return segments


def _evaluate_article_prohibited_acts(
    q_folded: str,
    ref_folded: str,
    quote_folded: str,
) -> bool | None:
    """Evaluate article-level prohibited acts (e.g. L91:Điều 7 'Các hành vi bị nghiêm cấm')."""
    if not re.search(r"\bl91\b.*\bdieu\s+7\b", ref_folded):
        return None
    # Do not confuse L91 Điều 7 khoản 6 (mua bán) with L91 Điều 17 khoản 2 (chuyển giao có thu phí).
    if "mua, ban" in quote_folded or "mua ban" in quote_folded:
        if "chuyen giao" in q_folded and ("thu phi" in q_folded or "dieu 17" in q_folded):
            return None
    # L91 Điều 7 khoản 4 ("Xử lý dữ liệu cá nhân trái quy định...") requires explicit cue.
    if re.fullmatch(
        r"(?:\d+\.\s*)?xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+trai\s+quy\s+dinh\s+cua\s+phap\s+luat\.?",
        quote_folded,
    ):
        if not re.search(r"\btrai\s+(?:quy\s+dinh|phap\s+luat)\b", q_folded):
            return None
        return True if _is_prohibition_positive_ask(q_folded) else False

    body = re.sub(r"^\d+\.\s*", "", quote_folded)
    body = re.split(r",\s*tru\s+truong\s+hop\b", body, maxsplit=1)[0]
    if not _has_strong_topical_overlap(q_folded, body):
        return None
    return True if _is_prohibition_positive_ask(q_folded) else False


def _evaluate_prohibition_clause(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate statutory prohibition, non-equivalence, and non-application clauses."""
    # Fast-path explicit action pairs for V76:Điều 25 khoản 5 (exact backward compatibility).
    if re.search(r"khong\s+(?:duoc(?:\s+phep)?|cho\s+phep)", quote_folded):
        prohibited_segments: list[str] = []
        for seg in re.split(r"[.;]", quote_folded):
            seg_clean = seg.strip()
            if re.search(r"khong\s+(?:duoc(?:\s+phep)?|cho\s+phep)", seg_clean):
                prohibited_segments.append(seg_clean)
        if prohibited_segments:
            prohibited_text = " ; ".join(prohibited_segments)
            action_pairs: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
                (
                    re.compile(r"(?:nhan\s+tien\s+mat|nap\s+tien\s+mat|nap\s+tien\s+vao\s+vi)"),
                    re.compile(r"(?:nhan\s+tien\s+mat[^;]{0,60}nap\s+tien|nap\s+tien\s+mat)"),
                ),
                (re.compile(r"rut\s+tien\s+mat"), re.compile(r"rut\s+tien\s+mat")),
                (re.compile(r"cap\s+tin\s+dung"), re.compile(r"cap\s+tin\s+dung")),
                (re.compile(r"tra\s+lai"), re.compile(r"tra\s+lai")),
            )
            if any(
                q_pat.search(q_folded) and quote_pat.search(prohibited_text)
                for q_pat, quote_pat in action_pairs
            ):
                return True if _is_prohibition_positive_ask(q_folded) else False

    segments = _split_clause_segments(quote_folded)
    for seg in segments:
        # A. Non-equivalence ("không được coi là", "không được xác định là", "không còn là").
        non_equiv = re.search(
            r"^(?P<lhs>.+?)\s+khong\s+(?:duoc\s+(?:coi|xac\s+dinh)|con)\s+la\s+(?P<rhs>.+)$",
            seg,
        )
        if non_equiv is not None:
            asks_equiv = bool(
                re.search(
                    r"(?:co\s+(?:duoc\s+|bi\s+)?(?:coi|xac\s+dinh)\s+la|"
                    r"co\s+con\s+la|la\s+su\s+dong\s+y\s+khong|"
                    r"la\s+mua\s*,?\s*ban[^?]{0,30}khong|"
                    r"la\s+du\s+lieu\s+ca\s+nhan\s+khong)",
                    q_folded,
                )
            )
            if asks_equiv:
                lhs = non_equiv.group("lhs")
                rhs = non_equiv.group("rhs")
                rhs_tokens = {
                    t
                    for t in re.findall(r"[a-z0-9]+", rhs)
                    if t not in _PROHIBITION_STOPWORDS and not t.isdigit()
                }
                q_all_tokens = set(re.findall(r"[a-z0-9]+", q_folded))
                if _has_strong_topical_overlap(q_folded, lhs) and (rhs_tokens & q_all_tokens):
                    return False
            continue

        # B. Non-application ("không áp dụng đối với ...").
        non_app = re.search(r"khong\s+ap\s+dung\s+doi\s+voi\s+(?P<target>.+)$", seg)
        if non_app is not None:
            asks_apply = bool(
                re.search(r"(?:co\s+ap\s+dung|ap\s+dung[^?]{0,60}?\bkhong)", q_folded)
            )
            asks_exempt_apply = bool(re.search(r"co\s+duoc\s+mien\s+ap\s+dung", q_folded))
            if (asks_apply or asks_exempt_apply) and _has_strong_topical_overlap(
                q_folded, non_app.group("target")
            ):
                return True if asks_exempt_apply else False
            continue

        # C. General statutory prohibition clauses (excluding numeric caps and exemptions).
        if re.search(
            r"khong\s+(?:duoc\s+(?:vuot\s+qua|lon\s+hon|thap\s+hon|nho\s+hon)|"
            r"phai\s+thuc\s+hien|can\s+(?:co\s+)?su\s+dong\s+y)",
            seg,
        ):
            continue

        prohib_match = re.search(
            r"(?:\b(?:khong\s+duoc(?:\s+phep)?|khong\s+cho\s+phep)\b"
            r"|^khong\s+(?:nghe\s+len|su\s+dung|cung\s+cap|ap\s+dung\s+viec\s+theo\s+doi)\b"
            r"|^(?:co\s+quan|to\s+chuc|ca\s+nhan)[^.;]{0,85}\bkhong\s+cung\s+cap\b)",
            seg,
        )
        if prohib_match is None:
            continue

        matched_verb = prohib_match.group(0)
        # Ensure we anchor `tail` at the "khong ..." verb rather than a leading subject prefix.
        khong_idx = matched_verb.rfind("khong ")
        verb_start = prohib_match.start() + max(khong_idx, 0)
        tail = seg[verb_start:]
        body_and_exc = re.split(r",\s*tru\s+(?:truong\s+hop\s+)?", tail, maxsplit=1)
        prohibited_body = body_and_exc[0]
        exception_tail = body_and_exc[1] if len(body_and_exc) > 1 else ""

        # Respect consent / written-request preconditions.
        consent_conditioned = bool(
            re.search(r"khi\s+(?:khong|chua)\s+co\s+su\s+dong\s+y", prohibited_body)
            or re.search(
                r"(?:co\s+su\s+dong\s+y|co\s+yeu\s+cau\s+bang\s+van\s+ban)", exception_tail
            )
        )
        if consent_conditioned and _query_states_consent_or_request_granted(q_folded):
            continue

        # Respect unlinked-wallet precondition (V76:Điều 24 khoản 3).
        if "khong lien ket" in prohibited_body:
            if not re.search(r"(?:chua|khong(?:\s+con)?)\s+lien\s+ket", q_folded):
                continue

        # Prevent RFID ("thẻ nhận dạng...") from colliding with L91:14 k6b ("tái nhận dạng").
        if (
            "tai nhan dang" in prohibited_body
            and "tai nhan dang" not in q_folded
            and "khu nhan dang" not in q_folded
        ):
            continue

        # Include subject context when the verb starts with "không cung cấp" / "không sử dụng".
        verb_only = matched_verb[max(khong_idx, 0) :]
        action_for_overlap = (
            seg.split(", tru ", 1)[0]
            if verb_only.startswith(("khong cung cap", "khong su dung"))
            else prohibited_body[len(verb_only) :].strip()
        )
        if not action_for_overlap:
            continue
        if _has_strong_topical_overlap(q_folded, action_for_overlap):
            return True if _is_prohibition_positive_ask(q_folded) else False

    return None


def _evaluate_direct_exemption(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate direct non-list exemptions (L91:Điều 21 k6, Điều 39 k1-k2, Điều 5 k4)."""
    if ", tru " in quote_folded or "bao gom:" in quote_folded:
        return None

    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt

    # L91:Điều 21 khoản 6 — competent state agencies exempt from processing DPIA.
    if (
        "co quan nha nuoc" in quote_folded
        and "khong phai thuc hien" in quote_folded
        and "danh gia tac dong" in quote_folded
    ):
        if "co quan nha nuoc" in q_folded and (
            "danh gia tac dong" in q_folded or "dieu 21" in q_folded
        ):
            if _NEGATED_COMPETENCE_RE.search(q_folded):
                return True if asks_obligation else False
            if asks_exempt:
                return True
            if asks_obligation:
                return False

    # L91:Điều 39 khoản 1 — Decree 13/2023 transition: no need to re-obtain consent/agreement.
    if "13/2023" in quote_folded and "khong phai xin dong y lai" in quote_folded:
        if ("13/2023" in q_folded or "nghi dinh 13" in q_folded) and re.search(
            r"(?:dong\s+y\s+lai|thoa\s+thuan\s+lai|tiep\s+tuc\s+thuc\s+hien)", q_folded
        ):
            negated_prior_consent = bool(_NEGATED_PRIOR_CONSENT_RE.search(q_folded))
            asks_continue = bool(re.search(r"tiep\s+tuc\s+thuc\s+hien", q_folded))
            if asks_exempt or (asks_continue and not asks_obligation):
                return False if negated_prior_consent else True
            if asks_obligation or re.search(r"co\s+can\s+xin", q_folded):
                return True if negated_prior_consent else False

    # L91:Điều 39 khoản 2 — Decree 13/2023 DPIA filings continue to be used without re-filing.
    if (
        "13/2023" in quote_folded
        and "tiep tuc duoc su dung va khong phai lap ho so" in quote_folded
    ):
        if (
            ("13/2023" in q_folded or "nghi dinh 13" in q_folded)
            and ("danh gia tac dong" in q_folded or "ho so" in q_folded)
            and "cap nhat" not in q_folded
        ):
            negated_prior_dpia = bool(_NEGATED_PRIOR_DPIA_RE.search(q_folded))
            asks_continue = bool(re.search(r"tiep\s+tuc(?:\s+duoc)?\s+su\s+dung", q_folded))
            if asks_exempt or (asks_continue and not asks_obligation):
                return False if negated_prior_dpia else True
            if asks_obligation or re.search(r"co\s+can\s+lap", q_folded):
                return True if negated_prior_dpia else False

    # L91:Điều 5 khoản 4 — no duplicate risk assessment under Data Law.
    if "khong phai thuc hien danh gia rui ro" in quote_folded:
        if "danh gia rui ro" in q_folded or "phap luat ve du lieu" in q_folded:
            if asks_exempt:
                return True
            if asks_obligation:
                return False

    return None


def _evaluate_without_consent_list(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate without-consent enumerated lists (L91:Điều 19 khoản 1, L91:Điều 32 khoản 1)."""
    if not re.search(r"(?:su\s+)?dong\s+y", q_folded):
        return None

    header_match = re.search(
        r"^(?P<head>.+?khong\s+can\s+(?:co\s+)?su\s+dong\s+y[^:]{0,120}?)"
        r"(?:bao\s+gom|trong\s+cac\s+truong\s+hop\s+sau\s+day)\s*:",
        quote_folded,
    )
    if header_match is None:
        return None

    asks_without_consent_allowed = bool(
        re.search(
            r"(?:khong\s+can\s+(?:co\s+)?(?:su\s+)?dong\s+y|"
            r"ma\s+khong\s+(?:can|co)\s+(?:su\s+)?dong\s+y|"
            r"duoc\s+mien\s+(?:xin\s+)?(?:su\s+)?dong\s+y)",
            q_folded,
        )
    )
    asks_consent_required = (not asks_without_consent_allowed) and bool(
        re.search(
            r"(?:co\s+can|can\s+phai|co\s+phai\s+(?:co|xin|duoc)|"
            r"co\s+bat\s+buoc\s+(?:phai\s+)?(?:co|xin))\s+(?:co\s+)?(?:su\s+)?dong\s+y",
            q_folded,
        )
    )
    if not asks_without_consent_allowed and not asks_consent_required:
        return None

    head = header_match.group("head")
    is_public_recording = "ghi am" in head or "ghi hinh" in head
    if is_public_recording:
        if not re.search(
            r"(?:ghi\s+am|ghi\s+hinh|noi\s+cong\s+cong|hoat\s+dong\s+cong\s+cong)", q_folded
        ):
            return None
        # Guard against harming honor/dignity/reputation (violates point b condition).
        harm_match = re.search(r"(?:lam\s+)?ton\s+hai\s+(?:den\s+)?danh\s+du", q_folded)
        if harm_match is not None:
            harm_prefix = q_folded[max(0, harm_match.start() - 20) : harm_match.start()]
            if not re.search(r"\bkhong\b", harm_prefix):
                return None

    body = quote_folded[header_match.end() :]
    point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
    if not point_matches:
        return None

    for idx, pm in enumerate(point_matches):
        start = pm.end()
        end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
        point_text = body[start:end].strip(" ;.")
        if re.fullmatch(
            r"(?:cac\s+)?truong\s+hop\s+khac\s+theo\s+quy\s+dinh\s+cua\s+phap\s+luat", point_text
        ):
            continue
        if _has_strong_topical_overlap(q_folded, point_text):
            return True if asks_without_consent_allowed else False

    return None


def _evaluate_permitted_list_or_option(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate permitted-use lists (V76:25 k2, 27 k3, L91:16 k2) and user-choice clauses."""
    # A. Enumerated permitted-use lists ("được sử dụng ... để:", "chỉ được sử dụng vào việc:",
    #    "chỉ được công khai trong các trường hợp sau đây:").
    header_match = re.search(
        r"^(?P<head>.+?)(?P<verb>(?:chi\s+)?duoc\s+"
        r"(?:su\s+dung[^:]{0,50}?(?:de|vao\s+viec)|cong\s+khai\s+trong\s+cac\s+truong\s+hop\s+sau\s+day))\s*:",
        quote_folded,
    )
    if header_match is not None:
        head = header_match.group("head")
        verb = header_match.group("verb")
        subject_ok = False
        if "tai khoan dam bao thanh toan" in head:
            subject_ok = "dam bao thanh toan" in q_folded or "tai khoan dam bao" in q_folded
        elif "cong khai" in verb:
            subject_ok = "cong khai" in q_folded
        elif "vi dien tu" in head:
            subject_ok = "vi dien tu" in q_folded and "tien mat" not in q_folded
        if subject_ok:
            body = quote_folded[header_match.end() :]
            point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
            for idx, pm in enumerate(point_matches):
                start = pm.end()
                end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
                point_text = body[start:end].strip(" ;.")
                if "khi co su dong y" in point_text and re.search(
                    r"(?:chua|khong)\s+co\s+(?:su\s+)?dong\s+y", q_folded
                ):
                    continue
                compare_text = point_text
                if "tai khoan dam bao thanh toan" in head:
                    compare_text = re.sub(r"\bdam\s+bao\b", " ", compare_text)
                if _has_strong_topical_overlap(q_folded, compare_text):
                    return False if _is_prohibition_positive_ask(q_folded) else True

    # B. Social media user-choice clauses (L91:Điều 29 khoản 3-4).
    if "cung cap lua chon" in quote_folded:
        if "cookies" in quote_folded and ("cookies" in q_folded or "tep du lieu" in q_folded):
            return False if _is_prohibition_positive_ask(q_folded) else True
        if "khong theo doi" in quote_folded:
            if "khong theo doi" in q_folded or "tu choi theo doi" in q_folded:
                return False if _is_prohibition_positive_ask(q_folded) else True
            if (
                "theo doi" in q_folded
                and re.search(
                    r"(?:mang\s+xa\s+hoi|truyen\s+thong\s+truc\s+tuyen|dieu\s+29)", q_folded
                )
                and re.search(r"(?:chua|khong)\s+co\s+(?:su\s+)?dong\s+y", q_folded)
            ):
                return True if _is_prohibition_positive_ask(q_folded) else False

    # C. Explicit affirmative linking / encrypted-data status rules (V76:24 k6, L91:12 k1).
    if "duoc lien ket vi dien tu voi mot hoac nhieu tai khoan" in quote_folded:
        if (
            "lien ket" in q_folded
            and "nhieu" in q_folded
            and ("tai khoan" in q_folded or "the ghi no" in q_folded)
        ):
            return False if _is_prohibition_positive_ask(q_folded) else True

    if "du lieu ca nhan sau khi duoc ma hoa van la du lieu ca nhan" in quote_folded:
        if "ma hoa" in q_folded and re.search(
            r"(?:co\s+con\s+la|van\s+la|co\s+la)\s+du\s+lieu", q_folded
        ):
            return True

    return None


def _evaluate_enumerated_inclusion(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate whether a queried item appears in a statutory 'gồm: ...' inclusion list."""
    if re.search(r"khong\s+phai\s+thuc\s+hien", quote_folded):
        return None
    list_match = re.search(
        r"(?:giao\s+dich\s+thanh\s+toan|bao)\s*gom\s*:\s*([^.]+?)(?:;\s*nhung\b|$)",
        quote_folded,
    )
    if list_match is None:
        return None

    query_item_match = re.search(
        r"(?:bao\s+gom|thuoc\s+nhom(?:\s+(?:giao\s+dich|thanh\s+toan))?)\s+([^?.,;]+)",
        q_folded,
    )
    if query_item_match is None:
        return None

    item_phrase = re.sub(r"\b(?:hay\s+khong|khong)\s*$", "", query_item_match.group(1)).strip()
    q_item_tokens = _polarity_tokens(item_phrase)
    if not q_item_tokens:
        return None

    entries = [part.strip() for part in list_match.group(1).split(";") if part.strip()]
    for entry in entries:
        entry_tokens = _polarity_tokens(entry)
        overlap = q_item_tokens & entry_tokens
        if not overlap:
            continue
        if len(q_item_tokens) == 1 and overlap == q_item_tokens:
            return True
        if len(overlap) >= 2 and (len(overlap) / len(q_item_tokens)) >= 0.6:
            return True

    if len(q_item_tokens) >= 2:
        return False
    return None


def _evaluate_exemption_list(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate enumerated exemption lists ('Các trường hợp không phải thực hiện ... bao gồm:')."""
    header_match = re.search(
        r"(?:cac\s+truong\s+hop\s+)?khong\s+phai\s+thuc\s+hien\s+([^:]{1,120}?)\s+bao\s+gom\s*:",
        quote_folded,
    )
    if header_match is None:
        return None

    header_text = header_match.group(1)
    if "xuyen bien gioi" in header_text and not re.search(
        r"(?:xuyen\s+bien\s+gioi|ra\s+nuoc\s+ngoai|dien\s+toan\s+dam\s+may|tu\s+chuyen|dieu\s+20)",
        q_folded,
    ):
        return None

    header_tokens = _polarity_tokens(header_text)
    body = quote_folded[header_match.end() :]
    point_matches = list(re.finditer(r"(?:^|\s)[a-z]\)\s*", body))
    if not point_matches:
        return None

    q_tokens = _polarity_tokens(q_folded)
    matched_point_text: str | None = None
    for idx, pm in enumerate(point_matches):
        start = pm.end()
        end = point_matches[idx + 1].start() if idx + 1 < len(point_matches) else len(body)
        point_text = body[start:end].strip(" ;.")
        if "cac truong hop khac theo quy dinh cua chinh phu" in point_text:
            continue
        point_tokens = _polarity_tokens(point_text)
        distinctive = point_tokens - header_tokens
        if not distinctive:
            distinctive = point_tokens
        overlap = distinctive & q_tokens
        if len(overlap) >= 3 and (len(overlap) / len(distinctive)) >= 0.55:
            matched_point_text = point_text
            break

    if matched_point_text is None:
        return None

    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt

    if "co tham quyen" in matched_point_text and _NEGATED_COMPETENCE_RE.search(q_folded):
        return True if asks_obligation else False

    if asks_exempt:
        return True
    if asks_obligation:
        return False
    return True


def _evaluate_exemption_with_carveout(q_folded: str, quote_folded: str) -> bool | None:
    """Evaluate exemption rules with ', trừ ...' carve-outs (e.g. L91 Điều 38 khoản 2-3)."""
    carve_match = re.search(
        r"^(?P<base>.+?),\s*tru\s+(?P<carveout>.+)$",
        quote_folded,
    )
    if carve_match is None:
        return None

    base = carve_match.group("base")
    carveout = carve_match.group("carveout")
    if not re.search(r"(?:khong\s+phai\s+thuc\s+hien|duoc\s+quyen\s+lua\s+chon)", base):
        return None

    # Require a specific entity class covered by the base rule (not generic "doanh nghiệp").
    entity_classes = (
        "doanh nghiep sieu nho",
        "ho kinh doanh",
        "doanh nghiep nho",
        "doanh nghiep khoi nghiep",
    )
    covered_entities = [ent for ent in entity_classes if ent in base]
    if not covered_entities or not any(ent in q_folded for ent in covered_entities):
        return None

    carveout_checks: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
        (
            re.compile(r"kinh\s+doanh\s+dich\s+vu\s+xu\s+ly\s+du\s+lieu"),
            re.compile(r"kinh\s+doanh\s+dich\s+vu\s+xu\s+ly\s+du\s+lieu"),
        ),
        (
            re.compile(r"truc\s+tiep\s+xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+nhay\s+cam"),
            re.compile(
                r"(?:(?:truc\s+tiep\s+)?xu\s+ly\s+)?du\s+lieu\s+(?:ca\s+nhan\s+)?nhay\s+cam"
            ),
        ),
        (
            re.compile(r"xu\s+ly\s+du\s+lieu\s+ca\s+nhan\s+cua\s+so\s+luong\s+lon"),
            re.compile(r"(?:xu\s+ly\s+du\s+lieu[^?.,;]{0,35})?so\s+luong\s+lon"),
        ),
    )

    active_carveouts = [
        (c_pat, q_pat) for c_pat, q_pat in carveout_checks if c_pat.search(carveout)
    ]
    if not active_carveouts:
        return None

    carveout_triggered = False
    negated_count = 0
    for _c_pat, q_pat in active_carveouts:
        match = q_pat.search(q_folded)
        if match is not None:
            # Inspect the same clause immediately before the match to detect local or shared
            # negation (e.g. "không thuộc diện ...", "không xử lý ... hay số lượng lớn"),
            # while resetting negation after contrastive pivots ("nhưng", "song", "vẫn").
            clause_start = max(
                q_folded.rfind(".", 0, match.start()),
                q_folded.rfind(";", 0, match.start()),
                q_folded.rfind("?", 0, match.start()),
            )
            window_start = max(clause_start + 1, match.start() - 75)
            prefix = q_folded[window_start : match.start()]
            pivot = None
            for piv_match in re.finditer(r"\b(?:nhung|song|tuy\s+nhien|van|ma\s+lai)\b", prefix):
                pivot = piv_match
            effective_prefix = prefix[pivot.end() :] if pivot is not None else prefix
            if re.search(r"\b(?:khong|chua)\b", effective_prefix):
                negated_count += 1
            else:
                carveout_triggered = True
                break

    asks_exempt = bool(_EXEMPT_QUERY_POLARITY_RE.search(q_folded))
    asks_obligation = bool(_OBLIGATION_QUERY_POLARITY_RE.search(q_folded)) and not asks_exempt

    if carveout_triggered:
        return True if asks_obligation else False
    if negated_count == len(active_carveouts):
        return False if asks_obligation else True
    if _ORDINARY_NON_CARVEOUT_RE.search(q_folded):
        return False if asks_obligation else True
    return None


def normalize_polarity_query(query: str) -> str:
    """Normalize Vietnamese and mixed-language polarity queries onto ASCII-folded text."""
    expanded_q = unicodedata.normalize("NFC", query)
    for pattern, repl in _POLARITY_EN_EXPANSIONS:
        expanded_q = pattern.sub(repl, expanded_q)
    q_folded = _normalize_whitespace(_strip_diacritics(expanded_q))
    syn_additions: list[str] = []
    for trig_re, guard, extra in _POLARITY_VN_SYNONYMS:
        if trig_re.search(q_folded) and guard not in q_folded:
            syn_additions.append(extra)
    if syn_additions:
        q_folded = f"{q_folded} {' '.join(syn_additions)}"
    return q_folded


def evaluate_legal_condition_polarity(
    query: str,
    passage_ref: str,
    quote: str,
) -> bool | None:
    """Deterministically evaluate boolean inclusion vs carve-out polarity from a legal quote.

    Returns ``True``/``False`` only when the quote explicitly grounds a boolean statutory rule
    for the queried condition, and ``None`` when non-boolean or premises are missing.
    """
    if not query.strip() or not quote.strip():
        return None

    q_folded = normalize_polarity_query(query)
    ref_folded = _normalize_whitespace(_strip_diacritics(passage_ref))
    quote_folded = _normalize_whitespace(_strip_diacritics(quote))

    if not _BOOLEAN_QUERY_CUE_RE.search(q_folded):
        return None

    # 1. Article-level prohibited acts (e.g. L91:Điều 7).
    art_prohibited = _evaluate_article_prohibited_acts(q_folded, ref_folded, quote_folded)
    if art_prohibited is not None:
        return art_prohibited

    # 2. Explicit statutory prohibition / non-equivalence / non-application clauses.
    prohibition = _evaluate_prohibition_clause(q_folded, quote_folded)
    if prohibition is not None:
        return prohibition

    # 3. Direct non-list exemptions (e.g. L91:Điều 21 khoản 6, Điều 39, Điều 5 khoản 4).
    direct_exemption = _evaluate_direct_exemption(q_folded, quote_folded)
    if direct_exemption is not None:
        return direct_exemption

    # 4. Without-consent enumerated lists (L91:Điều 19 khoản 1, L91:Điều 32 khoản 1).
    without_consent = _evaluate_without_consent_list(q_folded, quote_folded)
    if without_consent is not None:
        return without_consent

    # 5. Enumerated exemption list (e.g. L91:Điều 20 khoản 6).
    exemption_list = _evaluate_exemption_list(q_folded, quote_folded)
    if exemption_list is not None:
        return exemption_list

    # 6. Base exemption with explicit ', trừ ...' carve-out (e.g. L91:Điều 38 khoản 2-3).
    carveout = _evaluate_exemption_with_carveout(q_folded, quote_folded)
    if carveout is not None:
        return carveout

    # 7. Enumerated inclusion list (e.g. V76:Điều 26 khoản 3).
    inclusion = _evaluate_enumerated_inclusion(q_folded, quote_folded)
    if inclusion is not None:
        return inclusion

    # 8. Permitted-use lists and user-choice / affirmative status rules.
    permitted = _evaluate_permitted_list_or_option(q_folded, quote_folded)
    if permitted is not None:
        return permitted

    return None


__all__ = [
    "evaluate_legal_condition_polarity",
    "extract_legal_spans",
    "normalize_polarity_query",
]
