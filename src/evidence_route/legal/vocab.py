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

# Common English code-switched legal terms expanded during query normalization.
_EN_QUERY_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\bcross[\s-]+border\s+personal\s+data\s+transfer\b", re.IGNORECASE),
        "chuyển dữ liệu cá nhân xuyên biên giới",
    ),
    (
        re.compile(r"\bcross[\s-]+border\b", re.IGNORECASE),
        "xuyên biên giới",
    ),
    (
        re.compile(r"\bpersonal\s+data\b", re.IGNORECASE),
        "dữ liệu cá nhân",
    ),
    (
        re.compile(
            r"\b(?:max(?:imum)?\s+(?:fine|penalty)|penalty\s+cap|penalty)\b",
            re.IGNORECASE,
        ),
        "mức phạt tiền tối đa",
    ),
    (
        re.compile(r"\bessential\s+services?\b", re.IGNORECASE),
        "học phí viện phí điện nước",
    ),
    (
        re.compile(r"\be[\s-]?wallet\b", re.IGNORECASE),
        "ví điện tử",
    ),
    (
        re.compile(
            r"\b(?:over\s+limit|monthly\s+limit|wallet\s+limit|transaction\s+limit)\b",
            re.IGNORECASE,
        ),
        "hạn mức giao dịch ví điện tử cá nhân trong một tháng",
    ),
    (
        re.compile(r"\bemployee\s+data\b", re.IGNORECASE),
        "dữ liệu cá nhân của người lao động",
    ),
    (
        re.compile(r"\bemployees?\b", re.IGNORECASE),
        "người lao động",
    ),
    (
        re.compile(r"\bon\s+cloud\b", re.IGNORECASE),
        "trên điện toán đám mây",
    ),
    (
        re.compile(r"\bcloud\b", re.IGNORECASE),
        "điện toán đám mây",
    ),
    (
        re.compile(r"\bdpia\b", re.IGNORECASE),
        "đánh giá tác động xử lý dữ liệu cá nhân",
    ),
    (
        re.compile(r"\bsocial\s+media(?:\s+platforms?)?\b", re.IGNORECASE),
        "mạng xã hội dịch vụ truyền thông trực tuyến",
    ),
    (
        re.compile(r"\bonline\s+communication(?:\s+services?)?\b", re.IGNORECASE),
        "mạng xã hội dịch vụ truyền thông trực tuyến",
    ),
    (
        re.compile(r"\bdo\s+not\s+track\b", re.IGNORECASE),
        "lựa chọn không theo dõi",
    ),
    (
        re.compile(r"\bbiometric(?:\s+data)?\b", re.IGNORECASE),
        "dữ liệu sinh trắc học",
    ),
    (
        re.compile(r"\blocation\s+(?:data|tracking)\b", re.IGNORECASE),
        "dữ liệu vị trí cá nhân định vị",
    ),
    (
        re.compile(r"\b(?:net\s+debit\s+cap|clearing\s+limit)\b", re.IGNORECASE),
        "hạn mức bù trừ điện tử",
    ),
    (
        re.compile(r"\belectronic\s+clearing\b", re.IGNORECASE),
        "bù trừ điện tử",
    ),
    (
        re.compile(r"\bclearing\b", re.IGNORECASE),
        "bù trừ điện tử",
    ),
    (
        re.compile(r"\bfinancial\s+switching\b", re.IGNORECASE),
        "chuyển mạch tài chính",
    ),
    (
        re.compile(r"\bpayment\s+guarantee\s+account\b", re.IGNORECASE),
        "tài khoản đảm bảo thanh toán",
    ),
    (
        re.compile(r"\bescrow\b", re.IGNORECASE),
        "tài khoản đảm bảo thanh toán",
    ),
    (
        re.compile(r"\bcollection\s+and\s+payment\s+support\b", re.IGNORECASE),
        "hỗ trợ thu hộ chi hộ",
    ),
    (
        re.compile(r"\bpayment\s+gateway\b", re.IGNORECASE),
        "cổng thanh toán điện tử",
    ),
    (
        re.compile(r"\bwithdraw(?:ing)?\s+consent\b", re.IGNORECASE),
        "rút lại sự đồng ý",
    ),
    (
        re.compile(r"\bconsent\b", re.IGNORECASE),
        "sự đồng ý",
    ),
    (
        re.compile(r"\b(?:children|child)\b", re.IGNORECASE),
        "trẻ em",
    ),
    (
        re.compile(r"\bhealth\s+data\b", re.IGNORECASE),
        "thông tin sức khỏe",
    ),
    (
        re.compile(r"\brecruitment\b", re.IGNORECASE),
        "tuyển dụng lao động",
    ),
    (
        re.compile(r"\badvertising\b", re.IGNORECASE),
        "dịch vụ quảng cáo",
    ),
    (
        re.compile(r"\bpublic\s+places?\b", re.IGNORECASE),
        "nơi công cộng",
    ),
    (
        re.compile(r"\blicen[cs]es?\b", re.IGNORECASE),
        "giấy phép",
    ),
    (
        re.compile(
            r"\b(?:effective\s+date|takes?\s+effect|comes?\s+into\s+effect)\b", re.IGNORECASE
        ),
        "hiệu lực thi hành",
    ),
    (
        re.compile(r"\bprohibited\s+acts?\b", re.IGNORECASE),
        "các hành vi bị nghiêm cấm",
    ),
    (
        re.compile(r"\b(?:data\s+breach|breach\s+notification)\b", re.IGNORECASE),
        "thông báo vi phạm quy định bảo vệ dữ liệu cá nhân",
    ),
    (
        re.compile(r"\bdata\s+subjects?\b", re.IGNORECASE),
        "chủ thể dữ liệu cá nhân",
    ),
    (
        re.compile(r"\bdata\s+controllers?\b", re.IGNORECASE),
        "bên kiểm soát dữ liệu cá nhân",
    ),
    (
        re.compile(r"\bdata\s+processors?\b", re.IGNORECASE),
        "bên xử lý dữ liệu cá nhân",
    ),
    (
        re.compile(r"\bindividuals?\b", re.IGNORECASE),
        "cá nhân",
    ),
    (
        re.compile(r"\borganizations?\b", re.IGNORECASE),
        "tổ chức",
    ),
    (
        re.compile(r"\bexempt(?:ion)?\b", re.IGNORECASE),
        "không phải thực hiện",
    ),
    (
        re.compile(r"\brevenue\b", re.IGNORECASE),
        "doanh thu",
    ),
    (
        re.compile(r"\bmerchant\b", re.IGNORECASE),
        "đơn vị chấp nhận thanh toán",
    ),
    (
        re.compile(r"\bunder\b", re.IGNORECASE),
        " ",
    ),
)

# Colloquial Vietnamese/technical domain terms -> appended statutory wording (never replacing
# exact statutory terms already present in the query).
_VN_SYNONYM_EXPANSIONS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(
            r"\b(?:cccd|cmnd|c[ăa]n\s+c[ưu][ớo]c\s+c[ôo]ng\s+d[âa]n|"
            r"th[ẻe]\s+c[ăa]n\s+c[ưu][ớo]c|ch[ứu]ng\s+minh\s+nh[âa]n\s+d[âa]n)\b",
            re.IGNORECASE,
        ),
        "giay to tuy than",
        "giấy tờ tùy thân",
    ),
    (
        re.compile(
            r"\b(?:ch[ụu]p\s+[ảa]nh|[ảa]nh\s+ch[ụu]p|"
            r"[ảa]nh\s+(?:cccd|cmnd|c[ăa]n\s+c[ưu][ớo]c|gi[ấa]y\s+t[ờo]))\b",
            re.IGNORECASE,
        ),
        "hinh anh",
        "hình ảnh",
    ),
    (
        re.compile(r"\bd[ùu]ng\s+chung\b", re.IGNORECASE),
        "su dung chung",
        "sử dụng chung",
    ),
    (
        re.compile(r"\brfid\b", re.IGNORECASE),
        "the nhan dang tan so vo tuyen",
        "thẻ nhận dạng tần số vô tuyến dữ liệu vị trí cá nhân",
    ),
    (
        re.compile(r"\bcookies?\b", re.IGNORECASE),
        "tep du lieu",
        "tệp dữ liệu",
    ),
    (
        re.compile(r"\bbig\s+data\b", re.IGNORECASE),
        "du lieu lon",
        "dữ liệu lớn",
    ),
    (
        re.compile(r"\bblockchain\b", re.IGNORECASE),
        "chuoi khoi",
        "chuỗi khối",
    ),
    (
        re.compile(r"\bmetaverse\b", re.IGNORECASE),
        "vu tru ao",
        "vũ trụ ảo",
    ),
    (
        re.compile(r"(?-i:\bAI\b)"),
        "tri tue nhan tao",
        "trí tuệ nhân tạo",
    ),
)

__all__ = [
    "_ACCENTED_STOPWORDS",
    "_ASCII_STOPWORDS",
    "_DOC_ALIAS_PATTERNS",
    "_EN_QUERY_EXPANSIONS",
    "_FILLER_BIGRAMS",
    "_FILLER_TRIGRAMS",
    "_OLD_TONE_SUFFIX_MAP",
    "_VN_SYNONYM_EXPANSIONS",
]
