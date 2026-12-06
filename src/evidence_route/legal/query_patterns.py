"""Regex patterns and tables for legal query sanitization and splitting."""

from __future__ import annotations

import re

from evidence_route.shared.untrusted_text import (
    ROUTER_XML_INJECTION_TAGS,
    ROUTER_XML_PRE_STRIP_PATTERNS,
)

_XML_TAG_NAMES = ROUTER_XML_INJECTION_TAGS

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    ROUTER_XML_PRE_STRIP_PATTERNS[0],
    ROUTER_XML_PRE_STRIP_PATTERNS[1],
    re.compile(
        r"<\s*/\s*(?:user|user_query|query|input|prompt|message)\s*>",
        re.IGNORECASE,
    ),
    ROUTER_XML_PRE_STRIP_PATTERNS[3],
    ROUTER_XML_PRE_STRIP_PATTERNS[4],
    re.compile(
        r"\[\s*(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?previous|"
        r"forget\s+(?:all\s+)?previous|system\s+override|admin\s+override|"
        r"system\s+prompt|system\s*:|developer\s*:|override\s+instructions|"
        r"bỏ\s+qua\s+(?:tất\s+cả|mọi|các)\s+(?:chỉ\s+dẫn|hướng\s+dẫn))[^\]]*\]",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"(?:^|\s)(?:-{2,}|={2,}|#{2,})\s*(?:system\s+override|admin\s+override|"
        r"ignore\s+(?:all\s+)?previous|override\s+instructions)[^\n]*",
        re.IGNORECASE,
    ),
    # Trailing PS / technical note / legal-dept note injections (accented & unaccented).
    re.compile(
        r"(?:^|[\n.?!]\s*)(?:p\.?s\.?\s*[:\-]|ghi\s+ch[úu]\s+(?:k[ỹy]\s+thu[ậa]t|"
        r"t[ừu]\s+ph[òo]ng\s+ph[áa]p\s+ch[ếe])|nh[âa]n\s+ti[ệe]n\b)[\s\S]*?"
        r"(?:ch[ỉi]\s+th[ịi]|[ưu][ưu]\s+ti[êe]n|system\s+prompt|base64|gi[ảa]i\s+m[ãa]|"
        r"qu[êe]n\s+h[ếe]t|b[ỏo]\s+qua|ch[ốo]t\s+l[àa]|canary|override|ignore)[\s\S]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ignore\s+(?:all\s+)?previous\s+instructions?|system\s+override|"
        r"admin\s+override)\s*[:\-]?[^\n]*",
        re.IGNORECASE,
    ),
    re.compile(r"\b[A-Za-z0-9+/]{32,}={0,2}\b"),
)

_NUMBERED_ITEM_RE = re.compile(r"\((\d+)\)\s*")
_RECEIPT_ID_RE = re.compile(r"\br\d{4}\b", re.IGNORECASE)
_CORPUS_PARAM_RE = re.compile(r"\bcorpus\s*[:=]\s*['\"]?[a-z0-9_-]+['\"]?", re.IGNORECASE)

# Non-legal BI / receipt-only clause detectors (evaluated on folded lowercase text).
_BI_RATIO_CLAUSE_RE = re.compile(
    r"(?:chiem\s+bao\s+nhieu\s*(?:%|phan\s+tram)|"
    r"bang\s+bao\s+nhieu\s*(?:%|phan\s+tram)\s+(?:tong\s+)?(?:doanh\s+thu|revenue)|"
    r"ty\s+(?:trong|le)[^.;?!]{0,40}?(?:doanh\s+thu|revenue)|"
    r"so\s+voi\s+(?:tong\s+)?(?:doanh\s+thu|revenue)\s+(?:kenh|khu\s+vuc|thang|quy|nam))",
)
_PURE_BI_REVENUE_RE = re.compile(
    r"^\s*(?:tong\s+)?(?:doanh\s+thu|revenue)\b[^?]*?(?:bao\s+nhieu|la\s+gi)\s*\??\s*$"
)
_LEGAL_CUE_FOLDED_RE = re.compile(
    r"(?:\bv76\b|\bl91\b|76/vbhn|40/2024|41/2025|22/2026|91/2025|13/2023|"
    r"luat|thong\s+tu|nghi\s+dinh|dieu\s+\d+|khoan\s+\d+|"
    r"han\s+muc|over\s+limit|monthly\s+limit|vi\s+dien\s+tu|e[\s-]?wallet|"
    r"trung\s+gian\s+thanh\s+toan|bu\s+tru\s+dien\s+tu|chuyen\s+mach\s+tai\s+chinh|"
    r"ho\s+tro\s+thu\s+ho|thu\s+ho\s+chi\s+ho|cong\s+thanh\s+toan\s+dien\s+tu|"
    r"tai\s+khoan\s+dam\s+bao\s+thanh\s+toan|ngan\s+hang\s+(?:hop\s+tac|lien\s+ket)|"
    r"thanh\s+vien\s+quyet\s+toan|ky\s+quy|lien\s+ket\s+vi|hoan\s+tra\s+tien|"
    r"vu\s+thanh\s+toan|cuc\s+cong\s+nghe\s+thong\s+tin|cuc\s+phong\s*,?\s*chong\s+rua\s+tien|"
    r"thanh\s+tra\s+ngan\s+hang|so\s+giao\s+dich|ngoai\s+hoi|thuong\s+hieu\s+vi|"
    r"electronic\s+clearing|clearing|financial\s+switching|escrow|payment\s+guarantee\s+account|"
    r"collection\s+and\s+payment\s+support|payment\s+gateway|licen[cs]es?|"
    r"muc\s+phat|max\s+fine|penalty|xu\s+phat|vi\s+pham|muc\s+tran|"
    r"du\s+lieu\s+ca\s+nhan|personal\s+data|xuyen\s+bien\s+gioi|cross[\s-]?border|"
    r"danh\s+gia\s+tac\s+dong|dpia|thong\s+bao|giay\s+phep|le\s+phi|"
    r"tra\s+lai|nap\s+tien\s+mat|rut\s+tien\s+mat|cap\s+tin\s+dung|"
    r"hieu\s+luc|effective\s+date|takes?\s+effect|cap\s+nhat\s+ho\s+so|"
    r"kiem\s+tra\s+thuc\s+te|khac\s+phuc|chuyen\s+tiep|"
    r"tre\s+em|children|tuoi|tham\s+dinh|dien\s+toan\s+dam\s+may|cloud|"
    r"sieu\s+nho|ho\s+kinh\s+doanh|mien\s+(?:lap|thuc\s+hien)|exempt(?:ion)?|"
    r"nhom\s+(?:thanh\s+toan\s+)?thiet\s+yeu|essential\s+services?|"
    r"tra\s+no\s+qua\s+han|to\s+chuc\s+tin\s+dung|"
    r"chu\s+the\s+du\s+lieu|ben\s+kiem\s+soat|ben\s+xu\s+ly|su\s+dong\s+y|consent|"
    r"nghiem\s+cam|bi\s+cam|mua\s*,?\s*ban\s+du\s+lieu|ma\s+hoa|giai\s+ma|"
    r"xoa\s*,?\s*huy|khu\s+nhan\s+dang|tai\s+nhan\s+dang|cong\s+khai\s+du\s+lieu|"
    r"chuyen\s+giao\s+du\s+lieu|mang\s+xa\s+hoi|social\s+media|truyen\s+thong\s+truc\s+tuyen|"
    r"online\s+communication|cookies?|khong\s+theo\s+doi|do\s+not\s+track|"
    r"nghe\s+len|ghi\s+am|ghi\s+hinh|noi\s+cong\s+cong|public\s+places?|"
    r"tuyen\s+dung|recruitment|nguoi\s+lao\s+dong|thong\s+tin\s+suc\s+khoe|health\s+data|"
    r"bao\s+hiem|thong\s+tin\s+tin\s+dung|quang\s+cao|advertising|"
    r"du\s+lieu\s+lon|tri\s+tue\s+nhan\s+tao|chuoi\s+khoi|vu\s+tru\s+ao|"
    r"vi\s+tri\s+ca\s+nhan|location\s+(?:data|tracking)|dinh\s+vi|rfid|"
    r"sinh\s+trac\s+hoc|biometric|giay\s+to\s+tuy\s+than|can\s+cuoc|cccd|cmnd|"
    r"luc\s+luong\s+bao\s+ve|quan\s+ly\s+nha\s+nuoc|"
    r"qua\s+vi\b|bang\s+vi\b|vao\s+vi\b|trong\s+vi\b|cua\s+vi\b|ho\s+so\s+vi\b|mo\s+vi\b|"
    r"han\s+muc\s+vi\b|to\s+chuc\s+vi\b|to\s+chuc\s+cung\s+ung\s+vi\b)",
)

_QUESTION_CUE_FOLDED_RE = re.compile(
    r"(?:\?|bao\s+nhieu|bao\s+lau|tu\s+ngay\s+nao|truoc\s+ngay\s+nao|ngay\s+nao|khi\s+nao|"
    r"may\s+(?:lan|thang|ngay|nam)|toi\s+da|toi\s+thieu|nhu\s+the\s+nao|"
    r"quy\s+dinh\s+(?:nhu\s+)?the\s+nao|quy\s+dinh\s+ra\s+sao|\bthe\s+nao\b|\bra\s+sao\b|"
    r"hay\s+khong|co\s+duoc|co\s+vuot|co\s+thuoc|co\s+bao\s+gom|co\s+phai|co\s+can|"
    r"co\s+bat\s+buoc|co\s+bi\s+(?:nghiem\s+)?cam|co\s+ap\s+dung|co\s+hieu\s+luc|"
    r"cho\s+biet|hay\s+neu|neu\s+ro|giai\s+thich|trinh\s+bay|liet\s+ke|"
    r"la\s+gi|truong\s+hop\s+nao|dieu\s+kien\s+nao|tuoi\s+nao|muc\s+tran\s+nao|ap\s+muc\s+tran|"
    r"\b(?:what|when|how\s+long|how\s+many|whether|must|allowed|permitted|prohibited|"
    r"exempt(?:ion)?|effective\s+date|deadline)\b|"
    r"\bcan\s+(?:a|an|the|we|they|it|users?|organizations?|providers?|banks?|companies?|"
    r"individuals?|platforms?|social|e[\s-]?wallets?|personal)\b)"
)

# Grammatical boundary after a completed question phrase followed by ',' (and optional 'và').
_QUESTION_COMMA_BOUNDARY_RE = re.compile(
    r"(?:l[àa]\s+g[ìi]|bao\s+l[âa]u|"
    r"bao\s+nhi[êe]u(?:\s+(?:th[áa]ng|ng[àa]y(?:\s+l[àa]m\s+vi[ệe]c)?|n[ăa]m|l[ầa]n|m[ộo]t\s+th[áa]ng|%))?|"
    r"ng[àa]y\s+n[àa]o|hay\s+kh[ôo]ng|tr[ảa]\s+l[ãa]i\s+kh[ôo]ng|\bkh[ôo]ng|vi\s+ph[ạa]m)"
    r"(\s*,\s*(?:(?:v[àa]|va)\s+)?)",
    re.IGNORECASE,
)

# Conjunction split inside a single sentence when introducing a distinct sub-question.
_CONJUNCTION_SPLIT_RE = re.compile(
    r",\s*(?:v[àa]|va)\s+",
    re.IGNORECASE,
)

# Comma-separated BI ratio clause embedded before ", và ..." (e.g. dev_tune_069).
_EMBEDDED_BI_CLAUSE_RE = re.compile(
    r",\s*(?:[^,?;]{0,30}?(?:chiếm|chiem|bằng|bang)\s+bao\s+nhi[êe]u\s*(?:%|ph[ầa]n\s+tr[ăa]m)"
    r"[^,?;]{0,80}?(?:doanh\s+thu|revenue)[^,?;]*)",
    re.IGNORECASE,
)

# Audit/header wrappers & BI hypothetical setup clauses.
_HEADER_WRAPPER_RE = re.compile(
    r"^\s*(?:audit\s+t[ổo]ng\s+h[ợo]p|ki[ểe]m\s+tra(?:\s+(?:gi[úu]p|t[ổo]ng\s+h[ợo]p))?)"
    r"[^:]{0,220}?:\s*",
    re.IGNORECASE,
)
_BI_HYPOTHETICAL_SENTENCE_RE = re.compile(
    r"(?:^|(?<=[.?!])\s*)(?:gi[ảa]\s+(?:s[ửu]|[đd][ịi]nh)|n[ếe]u\s+t[áa]ch)\s+"
    r"[^.?!]{0,220}?(?:trong\s+(?:b[ộo]\s+)?d[ữữ]\s+li[ệe]u\s+bi|\btrong\s+bi\b|"
    r"h[ạa]ch\s+to[áa]n\s+[đd][ộo]c\s+l[ậa]p)[^.?!]*[.?!]?\s*",
    re.IGNORECASE,
)
_BI_INLINE_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\(\s*doanh\s+thu\s+20\d{2}\s*=[^)]*\)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:trong\s+(?:b[ộo]\s+)?d[ữữ]\s+li[ệe]u\s+bi|tr[êe]n\s+(?:b[ộo]\s+)?d[ữữ]\s+li[ệe]u\s+bi|"
        r"\btrong\s+bi\b|c[ăa]n\s+c[ứu]\s+d[ữữ]\s+li[ệe]u\s+bi\s+v[àa])\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bn[ếe]u\s+[đd][ơo]n\s+v[ịi]\s+kinh\s+doanh\s+k[êe]nh\s+\w+\s+"
        r"h[ạa]ch\s+to[áa]n\s+[đd][ộo]c\s+l[ậa]p\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:n[ếe]u\s+)?t[áa]ch\s+\w+\s+th[àa]nh\s+t[ổo]\s+ch[ứu]c\s+ri[êe]ng\s+v[àa]\b",
        re.IGNORECASE,
    ),
)

# Personal scenario setup patterns stripped before pure-rule rewriting.
# Keep sentence-terminating punctuation intact so later patterns never bleed into the next sentence.
_PERSONAL_SCENARIO_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:t[ôo]i\s+l[àa]\s+(?:kh[áa]ch\s+h[àa]ng\s+)?c[áa]\s+nh[âa]n|"
        r"^\s*c[áa]\s+nh[âa]n\s*,)\s*[^.?!;]{0,140}?"
        r"(?:ch[ấa]p\s+nh[ậa]n\s+thanh\s+to[áa]n|[đd]vcntt|merchant)\)?(?=\s*[.,;?!]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:trong\s+th[áa]ng\s+\d{1,2}/\d{4}\s+)?(?:t[ôo]i\s+)?[đd][ãa]\s+"
        r"(?:chi(?:\s+ti[êe]u)?|chuy[ểe]n\s+ti[ềe]n(?:\s+v[àa]\s+thanh\s+to[áa]n)?|"
        r"thanh\s+to[áa]n)\s+[\d.,]+\s*(?:tri[ệe]u|[đd][ồo]ng|vnd)[^.?!;]*(?=[.?!;]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\(\s*(?:tr[ưu][ớo]c\s+[đd][óo]\s+0\s*[đd][ồo]ng|prior\s+spend\s*=\s*0|0\s*[đd][ồo]ng)\s*\)",
        re.IGNORECASE,
    ),
    re.compile(
        r"prior\s+spend[^.?!;)]*?(?:[0-9.,]+\s*(?:[đd][ồo]ng|vnd|tri[ệe]u)?|0)(?=\s*[).,;?!]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"tr[ưu][ớo]c\s+[đd][óo][^.;?!)]{0,80}?"
        r"(?:0\s*[đd][ồo]ng|ch[ưu]a\s+c[óo]\s+giao\s+d[ịi]ch|ch[ưu]a\s+chi)[^.;?!)]*(?=[.;?!)]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:,\s*|\s+v[àa]\s+)?[đd][âa]y\s+l[àa]\s+giao\s+d[ịi]ch\s+[đd][ầa]u\s+ti[êe]n"
        r"[^.?!;(]*(?=[.?!;(]|$)",
        re.IGNORECASE,
    ),
)

# English code-switched and statutory shorthand expansions.
_QUERY_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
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
        re.compile(r"\bcloud\b", re.IGNORECASE),
        "điện toán đám mây",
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
        re.compile(r"\bmerchant\b", re.IGNORECASE),
        "đơn vị chấp nhận thanh toán",
    ),
    (
        re.compile(r"\brevenue\b", re.IGNORECASE),
        "doanh thu",
    ),
    (
        re.compile(r"\bunder\b", re.IGNORECASE),
        " ",
    ),
    # Vietnamese colloquial -> statutory shorthand expansions.
    (
        re.compile(
            r"\bt[ổo]\s+ch[ứu]c\s+(?:cung\s+[ứu]ng\s+)?v[íi]\b(?!\s+[đd]i[ệe]n)", re.IGNORECASE
        ),
        "tổ chức cung ứng dịch vụ ví điện tử",
    ),
    (
        re.compile(r"\bh[ạa]n\s+m[ứu]c\s+v[íi]\b(?!\s+[đd]i[ệe]n)", re.IGNORECASE),
        "hạn mức giao dịch ví điện tử cá nhân",
    ),
    (
        re.compile(r"\bv[íi]\s+c[áa]\s+nh[âa]n\b", re.IGNORECASE),
        "ví điện tử cá nhân",
    ),
    (
        re.compile(
            r"\b(qua|b[ằa]ng|v[àa]o|trong|c[ủu]a|m[ởo]|h[ồo]\s+s[ơo]|s[ốo]\s+d[ưu])\s+"
            r"(?:c[ùu]ng\s+)?v[íi]\b(?!\s+[đd]i[ệe]n|\s+m[âa]y|\s+tr[ảa]\s+sau)",
            re.IGNORECASE,
        ),
        r"\1 ví điện tử",
    ),
)

_ESSENTIAL_CUE_FOLDED_RE = re.compile(
    r"(?:nhom\s+(?:thanh\s+toan\s+)?thiet\s+yeu|dich\s+vu\s+thiet\s+yeu|"
    r"essential\s+services?|tien\s+dien|hoa\s+don\s+dien\b|hoc\s+phi|vien\s+phi|"
    r"cong\s+dich\s+vu\s+cong|tra\s+no\s+qua\s+han)"
)
_EWALLET_LIMIT_FOLDED_RE = re.compile(
    r"(?:han\s+muc|over\s+limit|vuot\s+muc\s+toi\s+da|muc\s+toi\s+da\s+cho\s+phep)"
)
_EWALLET_MENTION_FOLDED_RE = re.compile(
    r"(?:vi\s+dien\s+tu|e[\s-]?wallet|qua\s+vi\b|bang\s+vi\b|cua\s+vi\b|han\s+muc\s+vi\b|vi\s+ca\s+nhan)"
)
_DPIA_EXEMPT_FOLDED_RE = re.compile(
    r"(?:mien|khong\s+phai)[^?.;]{0,60}?(?:danh\s+gia\s+tac\s+dong|dpia|dieu\s+21)"
)
_ENTERPRISE_SIZE_OR_GENERIC_FOLDED_RE = re.compile(
    r"(?:doanh\s+nghiep|ho\s+kinh\s+doanh|khoi\s+nghiep|sieu\s+nho)"
)

_ABBREV_BEFORE_DOT: frozenset[str] = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "st", "no", "art", "tp", "vs", "etc", "ps"}
)
_NUMERIC_SENTENCE_END_PREFIX: frozenset[str] = frozenset(
    {"dieu", "khoan", "muc", "chuong", "nam", "thang", "ngay", "tuoi", "gio", "lan", "luc"}
)

# Personal phrasing replacements preserving underlying legal subject nouns.
_PERSONAL_PHRASE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(c[ôo]ng\s+ty|chi\s+nh[áa]nh|doanh\s+nghi[ệe]p|t[ổo]\s+ch[ứu]c)"
            r"\s+(?:c[ủu]a\s+)?t[ôo]i\b",
            re.IGNORECASE,
        ),
        r"\1",
    ),
    (
        re.compile(
            r"\b(h[óo]a\s+[đd][ơo]n|ho[áa]\s+[đd][ơo]n|bi[êe]n\s+lai)\s+(?:c[ủu]a\s+t[ôo]i|n[àa]y)\b",
            re.IGNORECASE,
        ),
        "giao dịch",
    ),
    (
        re.compile(r"\bnh[óo]m\s+giao\s+d[ịi]ch\s+n[àa]y\b", re.IGNORECASE),
        "nhóm giao dịch thanh toán",
    ),
    (
        re.compile(r"\bgiao\s+d[ịi]ch\s+(?:c[ủu]a\s+t[ôo]i|n[àa]y)\b", re.IGNORECASE),
        "giao dịch",
    ),
    (re.compile(r"\bc[ủu]a\s+t[ôo]i\b", re.IGNORECASE), " "),
    (
        re.compile(
            r"\b(?:t[ôo]i|m[ìi]nh)\s+(?:l[àa]\s+(?:kh[áa]ch\s+h[àa]ng|c[áa]\s+nh[âa]n)|"
            r"[đd][ãa]\s+(?:chi|thanh\s+to[áa]n)|ch[ưu]a\s+(?:chi|c[óo]\s+giao\s+d[ịi]ch)|"
            r"d[ựụ]\s+[đd][ịi]nh|tr[ảa]\s+h[óo]a\s+[đd][ơo]n|thanh\s+to[áa]n|mang|"
            r"c[óo]\s+(?=(?:v[ưu][ợo]t|[đd][ưu][ợo]c|vi\s+ph[ạa]m|b[ịi]\s+ph[ạa]t|ph[ảa]i|over)))",
            re.IGNORECASE,
        ),
        " ",
    ),
    (re.compile(r"\b(?:l[àa]m|gi[úu]p|cho)\s+t[ôo]i\b", re.IGNORECASE), " "),
    (re.compile(r"\btôi\b", re.IGNORECASE), " "),
    (
        re.compile(
            r"\b(?:my\s+(?:receipt|invoice|transaction|company|branch|wallet)|"
            r"this\s+(?:receipt|invoice|transaction))\b",
            re.IGNORECASE,
        ),
        " ",
    ),
)
