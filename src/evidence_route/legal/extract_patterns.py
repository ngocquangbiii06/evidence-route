"""Regex patterns and lexicons for legal span extraction and condition polarity."""

from __future__ import annotations

import re
from decimal import Decimal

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
