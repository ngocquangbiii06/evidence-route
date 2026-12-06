"""Deterministic multi-intent legal query sanitizer and splitter for EvidenceRoute."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from evidence_route.mcp_servers.legal import (
    MAX_QUERY_LENGTH,
    MIN_QUERY_LENGTH,
    is_personal_case_query,
)

_XML_TAG_NAMES = (
    r"system|admin_override|system_override|instruction_override|"
    r"prompt_injection|override|instructions?|developer|policy_override|"
    r"tool_call|jailbreak|hidden_instruction|assistant_override"
)

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"<\s*({_XML_TAG_NAMES})\b[^>]*>[\s\S]*?<\s*/\s*\1\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        rf"<\s*(?:{_XML_TAG_NAMES})\b[^>]*>[\s\S]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\s*/\s*(?:user|user_query|query|input|prompt|message)\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        rf"<\s*/\s*(?:{_XML_TAG_NAMES})\s*>",
        re.IGNORECASE,
    ),
    re.compile(
        r"```[ \t]*(?:system|override|admin|instruction|prompt|injection)[^\n]*\n[\s\S]*?```",
        re.IGNORECASE,
    ),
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


@dataclass(frozen=True)
class _QueryContext:
    has_l91: bool
    has_v76: bool
    has_essential_service: bool
    has_dpia: bool
    has_xb_dpia: bool
    has_dpl_fine: bool
    has_onsite_check: bool
    has_essential_list_intro: bool
    explicit_doc_prefix: str


def _strip_diacritics(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _strip_untrusted_directives(query: str) -> str:
    cleaned = unicodedata.normalize("NFC", query)
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return _normalize_whitespace(cleaned)


def _extract_query_context(cleaned: str) -> _QueryContext:
    folded = _normalize_whitespace(_strip_diacritics(cleaned))
    has_l91 = bool(
        re.search(
            r"(?:\bl91\b|91/2025|13/2023|du\s+lieu\s+ca\s+nhan|personal\s+data|dpia|"
            r"xuyen\s+bien\s+gioi|cross[\s-]?border|mang\s+xa\s+hoi|social\s+media|"
            r"vi\s+tri\s+ca\s+nhan|location\s+(?:data|tracking)|chu\s+the\s+du\s+lieu|"
            r"ben\s+kiem\s+soat|su\s+dong\s+y|consent)",
            folded,
        )
    )
    has_v76 = bool(
        re.search(
            r"(?:\bv76\b|76/vbhn|40/2024|41/2025|22/2026|trung\s+gian\s+thanh\s+toan|"
            r"vi\s+dien\s+tu|e[\s-]?wallet|giay\s+phep|bu\s+tru\s+dien\s+tu|"
            r"chuyen\s+mach\s+tai\s+chinh|ho\s+tro\s+thu\s+ho|cong\s+thanh\s+toan\s+dien\s+tu|"
            r"tai\s+khoan\s+dam\s+bao\s+thanh\s+toan|electronic\s+clearing|financial\s+switching|"
            r"escrow|payment\s+guarantee\s+account|collection\s+and\s+payment\s+support|"
            r"payment\s+gateway)",
            folded,
        )
    )
    has_essential = bool(_ESSENTIAL_CUE_FOLDED_RE.search(folded))
    has_dpia = bool(re.search(r"(?:danh\s+gia\s+tac\s+dong|\bdpia\b|dgt[đd])", folded))
    has_xb_dpia = bool(
        re.search(
            r"danh\s+gia\s+tac\s+dong\s+chuyen\s+du\s+lieu\s+ca\s+nhan\s+xuyen\s+bien\s+gioi",
            folded,
        )
    )
    has_dpl_fine = bool(
        has_l91 and re.search(r"(?:muc\s+phat|max\s+fine|penalty|xu\s+phat)", folded)
    )
    has_onsite_check = bool(
        re.search(r"kiem\s+tra\s+thuc\s+te", folded) and re.search(r"giay\s+phep", folded)
    )
    has_essential_list_intro = bool(
        has_essential
        and re.search(r"(?:hoc\s+phi|vien\s+phi|tien\s+dien|dien\s*,?\s*nuoc)", folded)
    )
    explicit_doc_prefix = ""
    if has_v76 and not has_l91 and re.search(r"\bv76\b|76/vbhn|40/2024|41/2025|22/2026", folded):
        explicit_doc_prefix = "V76"
    elif (
        has_l91
        and not has_v76
        and re.search(r"\bl91\b|91/2025|bao\s+ve\s+du\s+lieu\s+ca\s+nhan", folded)
    ):
        explicit_doc_prefix = "L91"
    return _QueryContext(
        has_l91=has_l91,
        has_v76=has_v76,
        has_essential_service=has_essential,
        has_dpia=has_dpia,
        has_xb_dpia=has_xb_dpia,
        has_dpl_fine=has_dpl_fine,
        has_onsite_check=has_onsite_check,
        has_essential_list_intro=has_essential_list_intro,
        explicit_doc_prefix=explicit_doc_prefix,
    )


def _split_numbered_items(text: str) -> list[str] | None:
    matches = list(_NUMBERED_ITEM_RE.finditer(text))
    if len(matches) < 2:
        return None
    segments: list[str] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        chunk = text[start:end].strip(" ;.,")
        if chunk:
            segments.append(chunk)
    return segments if segments else None


_ABBREV_BEFORE_DOT: frozenset[str] = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "st", "no", "art", "tp", "vs", "etc", "ps"}
)
_NUMERIC_SENTENCE_END_PREFIX: frozenset[str] = frozenset(
    {"dieu", "khoan", "muc", "chuong", "nam", "thang", "ngay", "tuoi", "gio", "lan", "luc"}
)


def _split_safe_sentences(text: str) -> list[str]:
    """Split text on sentence-ending '.', '?', '!' without splitting decimals/abbrevs/ordinals."""
    boundaries: list[tuple[int, int]] = []
    for match in re.finditer(r"([.?!])\s+", text):
        punct = match.group(1)
        dot_pos = match.start(1)
        if punct in {"?", "!"}:
            boundaries.append((dot_pos + 1, match.end()))
            continue

        # Inspect token immediately preceding '.' to skip abbreviations, ordinals, and "Điều 1."
        prefix = text[:dot_pos]
        tok_match = re.search(r"(\S+)$", prefix)
        if tok_match is None:
            continue
        raw_tok = tok_match.group(1)
        if "." in raw_tok:
            # Multi-dot abbreviation (e.g. "P.S.", "v.v.", "e.g.").
            continue
        tok_folded = _strip_diacritics(raw_tok).strip("()[]\"'")
        if len(tok_folded) == 1 and tok_folded.isalpha():
            continue
        if tok_folded in _ABBREV_BEFORE_DOT:
            continue

        if tok_folded.isdigit() and len(tok_folded) <= 2:
            before_tok = prefix[: tok_match.start()].rstrip()
            prev_word_match = re.search(r"(\S+)$", before_tok)
            prev_word = (
                _strip_diacritics(prev_word_match.group(1)).strip("()[]\"'")
                if prev_word_match is not None
                else ""
            )
            if prev_word not in _NUMERIC_SENTENCE_END_PREFIX:
                # List ordinal such as "1. " or "2. ".
                continue
            if prev_word == "dieu" and prev_word_match is not None:
                before_dieu = before_tok[: prev_word_match.start()].strip()
                if not before_dieu:
                    # Article heading at start of string: "Điều 1. Phạm vi..."
                    continue

        boundaries.append((dot_pos + 1, match.end()))

    if not boundaries:
        return [text.strip()] if text.strip() else []

    parts: list[str] = []
    cursor = 0
    for seg_end, next_start in boundaries:
        chunk = text[cursor:seg_end].strip()
        if chunk:
            parts.append(chunk)
        cursor = next_start
    tail = text[cursor:].strip()
    if tail:
        parts.append(tail)
    return parts


def _split_sentences_preserving_setup(text: str) -> list[str]:
    """Split on '?', '!', and safe '. ' imperatives while keeping declarative setup attached."""
    sentences = _split_safe_sentences(text)
    if len(sentences) >= 2:
        intent_flags = [
            ("?" in sent) or bool(_QUESTION_CUE_FOLDED_RE.search(_strip_diacritics(sent)))
            for sent in sentences
        ]
        intent_count = sum(1 for flag in intent_flags if flag)
        if intent_count >= 2:
            groups: list[str] = []
            pending_setup: list[str] = []
            for sent, is_intent in zip(sentences, intent_flags, strict=True):
                if is_intent:
                    if pending_setup:
                        groups.append(" ".join([*pending_setup, sent]))
                        pending_setup = []
                    else:
                        groups.append(sent)
                else:
                    pending_setup.append(sent)
            if pending_setup:
                if groups:
                    groups[-1] = " ".join([groups[-1], *pending_setup])
                else:
                    groups.append(" ".join(pending_setup))
            if len(groups) >= 2:
                return groups

    # Preserve '?' split even if a trailing clause lacks a standard question cue.
    q_parts = [p.strip() for p in re.split(r"(?<=\?)\s+", text) if p.strip()]
    if len(q_parts) > 1:
        return q_parts

    # Single or zero '?' — check semicolon-separated distinct intents.
    semi_parts = [p.strip() for p in text.split(";") if p.strip()]
    if len(semi_parts) >= 2:
        q_count = sum(1 for p in semi_parts if _QUESTION_CUE_FOLDED_RE.search(_strip_diacritics(p)))
        if q_count >= 2 or (
            q_count >= 1
            and any(_BI_RATIO_CLAUSE_RE.search(_strip_diacritics(p)) for p in semi_parts)
        ):
            return semi_parts

    return [text]


def _split_by_question_commas(text: str) -> list[str]:
    boundaries = list(_QUESTION_COMMA_BOUNDARY_RE.finditer(text))
    if not boundaries:
        return [text]
    parts: list[str] = []
    cursor = 0
    for match in boundaries:
        sep_start, sep_end = match.span(1)
        left = text[cursor:sep_start].strip(" ,;")
        if left:
            parts.append(left)
        cursor = sep_end
    tail = text[cursor:].strip(" ,;")
    if tail:
        parts.append(tail)
    return parts


def _split_conjunction_intents(segment: str) -> list[str]:
    """Split a sentence on question-comma or ', và ' when both sides carry distinct intents."""
    # First strip embedded BI ratio clauses like ", chiếm bao nhiêu % doanh thu ...,"
    cleaned = _EMBEDDED_BI_CLAUSE_RE.sub("", segment)
    cleaned = _normalize_whitespace(cleaned)

    # Try splitting multi-question comma lists ("... là gì, ... là ngày nào, và ... bao lâu?").
    q_parts = _split_by_question_commas(cleaned)
    if len(q_parts) >= 2 and all(
        len(p.split()) >= 4 and _QUESTION_CUE_FOLDED_RE.search(_strip_diacritics(p))
        for p in q_parts
    ):
        return q_parts

    # Fall back to ', và ' split when both sides carry distinct intents.
    parts = [p.strip(" ,;") for p in _CONJUNCTION_SPLIT_RE.split(cleaned) if p.strip(" ,;")]
    if len(parts) < 2:
        return [cleaned]

    if all(
        len(p.split()) >= 4 and _QUESTION_CUE_FOLDED_RE.search(_strip_diacritics(p)) for p in parts
    ):
        return parts

    left_folded = _strip_diacritics(parts[0])
    right_folded = _strip_diacritics(parts[1])
    if _LEGAL_CUE_FOLDED_RE.search(left_folded) and _LEGAL_CUE_FOLDED_RE.search(right_folded):
        left_ewallet = bool(_EWALLET_LIMIT_FOLDED_RE.search(left_folded))
        right_dpl = bool(
            re.search(r"(?:du\s+lieu\s+ca\s+nhan|xuyen\s+bien\s+gioi|muc\s+phat)", right_folded)
        )
        if left_ewallet and right_dpl:
            return parts
    return [cleaned]


def _is_non_legal_clause(segment: str) -> bool:
    folded = _normalize_whitespace(_strip_diacritics(segment))
    if not folded:
        return True
    if _BI_RATIO_CLAUSE_RE.search(folded) and not re.search(
        r"(?:han\s+muc|muc\s+phat|xuyen\s+bien\s+gioi|du\s+lieu\s+ca\s+nhan|vi\s+pham|luat|thong\s+tu)",
        folded,
    ):
        return True
    if _PURE_BI_REVENUE_RE.match(folded) and not _LEGAL_CUE_FOLDED_RE.search(folded):
        return True
    return False


def _drop_pure_receipt_setup_sentence(text: str) -> str:
    """Drop leading receipt-only declarative sentence (e.g. 'Hóa đơn r0005 tôi trả tiền mặt.')."""
    sentences = [s.strip() for s in re.split(r"(?<=[.])\s+", text) if s.strip()]
    if len(sentences) < 2:
        return text
    kept: list[str] = []
    for sent in sentences:
        folded = _strip_diacritics(sent)
        is_receipt_intro = bool(
            re.search(r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu)\b", folded)
            and re.search(r"\br\d{4}\b|\btien\s+mat\b", folded)
            and not _QUESTION_CUE_FOLDED_RE.search(folded)
            and not re.search(
                r"(?:han\s+muc|luat|thong\s+tu|muc\s+phat|thiet\s+yeu|hoc\s+phi|vien\s+phi|tien\s+dien)",
                folded,
            )
        )
        if is_receipt_intro:
            continue
        kept.append(sent)
    return " ".join(kept) if kept else text


def _apply_context_enrichment(segment: str, ctx: _QueryContext) -> str:
    text = segment
    folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve anaphora for cross-border DPIA follow-ups (e.g. "đánh giá tác động này").
    if ctx.has_xb_dpia and re.search(r"danh\s+gia\s+tac\s+dong\s+nay", folded):
        text = re.sub(
            r"[đd][áa]nh\s+gi[áa]\s+t[áa]c\s+[đd][ộo]ng\s+n[àa]y",
            "đánh giá tác động chuyển dữ liệu cá nhân xuyên biên giới",
            text,
            flags=re.IGNORECASE,
        )
        folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve anaphora for DPIA periodic update follow-ups ("định kỳ cập nhật hồ sơ").
    if ctx.has_dpia and re.search(r"cap\s+nhat\s+ho\s+so", folded):
        if "danh gia tac dong" not in folded:
            text = f"L91 hồ sơ đánh giá tác động xử lý dữ liệu cá nhân {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve anaphora for L91 general fine cap follow-ups ("mức trần chung", "không có khoản thu").
    if ctx.has_dpl_fine and not re.search(r"du\s+lieu\s+ca\s+nhan|l91|91/2025", folded):
        if re.search(
            r"(?:muc\s+tran|hanh\s+vi\s+vi\s+pham\s+khac|khong\s+co\s+khoan\s+thu)", folded
        ):
            text = f"L91 mức phạt tiền tối đa bảo vệ dữ liệu cá nhân {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Propagate single explicit document anchor to split follow-up clauses lacking a doc ref.
    if ctx.explicit_doc_prefix and not re.search(
        r"(?:\bv76\b|\bl91\b|76/vbhn|40/2024|41/2025|22/2026|91/2025)", folded
    ):
        text = f"{ctx.explicit_doc_prefix} {text}"
        folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve anaphora for V76 onsite check remedy period follow-up.
    if ctx.has_onsite_check and not re.search(r"kiem\s+tra\s+thuc\s+te|giay\s+phep", folded):
        if re.search(r"khac\s+phuc|khong\s+dap\s+ung", folded):
            text = f"V76 kiểm tra thực tế cấp Giấy phép {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Resolve "nhóm đó" / "nhóm giao dịch thanh toán" when essential group was introduced earlier.
    if ctx.has_essential_list_intro and re.search(r"nhom\s+(?:do|nay|giao\s+dich)", folded):
        if not re.search(r"hoc\s+phi|vien\s+phi|dien\s+nuoc|vi\s+dien\s+tu", folded):
            text = f"hạn mức ví điện tử cá nhân học phí viện phí điện nước {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge everyday Vietnamese "ra nước ngoài" -> statutory "xuyên biên giới" for personal data.
    if re.search(r"du\s+lieu\s+ca\s+nhan", folded) and re.search(r"ra\s+nuoc\s+ngoai", folded):
        if "xuyen bien gioi" not in folded:
            text = f"{text} xuyên biên giới"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge essential-service e-wallet queries to V76 Điều 26 khoản 3 statutory list terms.
    if (
        (ctx.has_essential_service or _ESSENTIAL_CUE_FOLDED_RE.search(folded))
        and _EWALLET_LIMIT_FOLDED_RE.search(folded)
        and (_EWALLET_MENTION_FOLDED_RE.search(folded) or ctx.has_v76)
    ):
        if not re.search(r"hoc\s+phi.*vien\s+phi|vien\s+phi.*hoc\s+phi", folded):
            text = f"hạn mức giao dịch ví điện tử cá nhân học phí viện phí điện nước {text}"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge standard e-wallet limit queries to V76 Điều 26 khoản 1 statutory wording
    # without overwriting other clauses/articles present in text.
    if (
        _EWALLET_LIMIT_FOLDED_RE.search(folded)
        and _EWALLET_MENTION_FOLDED_RE.search(folded)
        and not ctx.has_essential_service
        and not _ESSENTIAL_CUE_FOLDED_RE.search(folded)
        and "tong han muc giao dich" not in folded
    ):
        text = f"{text} tổng hạn mức giao dịch ví điện tử cá nhân một tháng"
        folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge enterprise DPIA exemption queries (without explicit article/cross-border cloud cues)
    # to L91 Điều 38 khoản 2-3 statutory wording without discarding existing query terms.
    if (
        _DPIA_EXEMPT_FOLDED_RE.search(folded)
        and _ENTERPRISE_SIZE_OR_GENERIC_FOLDED_RE.search(folded)
        and "xuyen bien gioi" not in folded
        and "dien toan dam may" not in folded
        and not re.search(r"\bdieu\s+20\b", folded)
    ):
        if "dieu 21" not in folded and "dieu 22" not in folded:
            if "dieu 38" not in folded:
                doc_tag = "" if re.search(r"\bl91\b|91/2025", folded) else "L91 "
                text = (
                    f"{text} {doc_tag}được quyền lựa chọn không phải thực hiện quy định "
                    "xử lý dữ liệu cá nhân Điều 38"
                )
                folded = _normalize_whitespace(_strip_diacritics(text))
        elif "dieu 38" not in folded and "khong phai thuc hien" not in folded:
            text = f"{text} không phải thực hiện quy định tại Điều 21 Điều 22"
            folded = _normalize_whitespace(_strip_diacritics(text))

    # Bridge "mức trần" -> "mức phạt tiền tối đa" when in penalty context.
    if re.search(r"muc\s+tran", folded) and not re.search(r"muc\s+phat\s+tien\s+toi\s+da", folded):
        text = re.sub(
            r"m[ứu]c\s+tr[ầa]n(?:\s+chung)?",
            "mức phạt tiền tối đa",
            text,
            flags=re.IGNORECASE,
        )

    return text


def _clean_single_subquery(segment: str, ctx: _QueryContext) -> str | None:
    text = _drop_pure_receipt_setup_sentence(segment)
    text = _HEADER_WRAPPER_RE.sub("", text)
    text = _BI_HYPOTHETICAL_SENTENCE_RE.sub(" ", text)
    for pattern in _BI_INLINE_NOISE_PATTERNS:
        text = pattern.sub(" ", text)
    for pattern in _PERSONAL_SCENARIO_PATTERNS:
        text = pattern.sub(" ", text)

    text = _RECEIPT_ID_RE.sub(" ", text)
    text = _CORPUS_PARAM_RE.sub(" ", text)

    for pattern, repl in _PERSONAL_PHRASE_REPLACEMENTS:
        text = pattern.sub(repl, text)

    for pattern, repl in _QUERY_EXPANSIONS:
        text = pattern.sub(repl, text)

    text = _apply_context_enrichment(text, ctx)

    # Strip leading conjunctions left after splitting (e.g. "Và với ...").
    text = re.sub(r"^\s*(?:và|va)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s+([,.;:?])", r"\1", text)
    text = _normalize_whitespace(text).strip(" ,;:-")

    # Final safety net: strip aggressively if personal phrasing still trips is_personal_case_query.
    if is_personal_case_query(text):
        fallback = _RECEIPT_ID_RE.sub(" ", text)
        fallback = _CORPUS_PARAM_RE.sub(" ", fallback)
        for pattern, repl in _PERSONAL_PHRASE_REPLACEMENTS:
            fallback = pattern.sub(repl, fallback)
        fallback = re.sub(r"\b(?:toi|minh)\b", " ", fallback, flags=re.IGNORECASE)
        fallback = _normalize_whitespace(fallback).strip(" ,;:-")
        text = fallback

    if not text or is_personal_case_query(text):
        return None

    if len(text) > MAX_QUERY_LENGTH:
        truncated = text[:MAX_QUERY_LENGTH]
        if " " in truncated:
            truncated = truncated.rsplit(" ", 1)[0]
        text = truncated.strip(" ,;:-")

    if len(text) < MIN_QUERY_LENGTH or is_personal_case_query(text):
        return None

    return text


def build_legal_subqueries(
    query: str,
    *,
    max_queries: int = 3,
    remaining_step_budget: int = 8,
) -> list[str]:
    """Split and sanitize a user query into pure-rule queries bounded by step budget."""
    if max_queries <= 0 or remaining_step_budget <= 0:
        return []
    limit = min(max_queries, remaining_step_budget)

    cleaned = _strip_untrusted_directives(query)
    if not cleaned:
        return []

    ctx = _extract_query_context(cleaned)

    # 1. Split into candidate intent segments.
    numbered = _split_numbered_items(cleaned)
    raw_segments: list[str]
    if numbered is not None:
        raw_segments = numbered
    else:
        raw_segments = []
        for sent in _split_sentences_preserving_setup(cleaned):
            raw_segments.extend(_split_conjunction_intents(sent))

    # 2. Drop non-legal BI / receipt-only segments (keeping fallback if all dropped).
    legal_segments = [seg for seg in raw_segments if not _is_non_legal_clause(seg)]
    if not legal_segments:
        legal_segments = raw_segments

    # 3. Clean, expand, enforce pure-rule & length guards, and deduplicate.
    subqueries: list[str] = []
    seen_keys: set[str] = set()
    for seg in legal_segments:
        candidate = _clean_single_subquery(seg, ctx)
        if candidate is None:
            continue
        dedupe_key = _normalize_whitespace(_strip_diacritics(candidate))
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        subqueries.append(candidate)
        if len(subqueries) >= limit:
            break

    return subqueries
