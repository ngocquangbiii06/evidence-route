"""Folded-ASCII and NFC regex patterns for deterministic query premise extraction."""

from __future__ import annotations

import re

from evidence_route.shared.domain_signals import GENERIC_RECEIPT_FOLDED_RE

# Payment method phrasing patterns (matched on folded ASCII; exclude rule names).
_CASH_NEGATED_RE = re.compile(r"khong\s+(?:dung|su\s+dung|bang)\s+tien\s+mat")
_PAYMENT_CASH_RE = re.compile(
    r"(?:thanh\s+toan|tra|chi\s+tra|hoa\s+don|bien\s+lai|chung\s+tu|giao\s+dich)"
    r"[^.;?!]{0,40}?\bbang\s+tien\s+mat\b|"
    r"(?:dung|su\s+dung)\s+tien\s+mat\s+(?:de\s+)?thanh\s+toan|"
    r"\bhoa\s+don\s+tien\s+mat\b|\bpay(?:ing|ment)?\s+(?:by|with|in)\s+cash\b"
)
_PAYMENT_EWALLET_RE = re.compile(
    r"(?:bang|qua|voi)\s+(?:cung\s+)?(?:vi\s+dien\s+tu(?:\s+ca\s+nhan)?|"
    r"vi\s+ca\s+nhan|(?:personal\s+)?e[\-\s]?wallet\b)|"
    r"(?:bang|qua)\s+(?:cung\s+)?vi\b(?!\s*(?:dien|tra\s+sau|may|pham|du|sao|the|vay)\b)|"
    r"(?:dung|su\s+dung)\s+(?:vi\s+dien\s+tu(?:\s+ca\s+nhan)?|vi\s+ca\s+nhan|"
    r"(?:personal\s+)?e[\-\s]?wallet\b)|"
    r"(?:hoa\s+don|bien\s+lai)\s+(?:thanh\s+toan\s+)?vi\s+dien\s+tu|"
    r"\b(?:by|via|with|using)\s+(?:personal\s+)?e[\-\s]?wallet\b"
)
_PAYMENT_BANK_TRANSFER_RE = re.compile(
    r"(?:bang|qua|dung|su\s+dung|hoa\s+don|bien\s+lai|thanh\s+toan)"
    r"\s+(?:hinh\s+thuc\s+)?chuyen\s+khoan(?:\s+ngan\s+hang)?|"
    r"\b(?:by|via|with|using)\s+bank[\s_]?transfer\b"
)
_PAYMENT_CARD_ACCENTED_RE = re.compile(
    r"(?:bằng|qua|dùng|sử\s+dụng|hóa\s+đơn|hoá\s+đơn|biên\s+lai|thanh\s+toán)"
    r"\s+thẻ(?:\s+(?:tín\s+dụng|ghi\s+nợ|ngân\s+hàng|atm))?|"
    r"\b(?:by|via|with|using)\s+(?:credit\s+|debit\s+)?card\b",
    re.IGNORECASE,
)
_PAYMENT_CARD_RE = re.compile(
    r"(?:bang|qua|dung|su\s+dung)\s+the\b(?!\s*(?:nao|nay|hien|nhung|la|thi|de|duoc)\b)|"
    r"(?:hoa\s+don|bien\s+lai|thanh\s+toan)\s+the\s+(?:tin\s+dung|ghi\s+no|ngan\s+hang|atm)\b|"
    r"\b(?:by|via|with|using)\s+(?:credit\s+|debit\s+)?card\b"
)

_CLAUSE_BOUNDARY_RE = re.compile(r"[,.;?!\n]")
# Marker earlier in the same clause that makes the method itself unknown.
_METHOD_UNCERTAIN_BEFORE_RE = re.compile(
    r"khong\s+(?:nho|chac|ro)|chua\s+(?:ro|chac)|\bwhether\b|\bnot\s+sure\b|\bunsure\b|"
    r"\bdo(?:\s+not|n['’]t)\s+know\b"
)
# The method is the thing being asked: "... bằng thẻ không?", "bằng thẻ hay ví điện tử".
_METHOD_QUESTIONED_AFTER_RE = re.compile(
    r"^\s*(?:khong|chua)\s*(?:[,.;?!]|$)|"
    r"^\s*(?:hay|hoac)\s+(?:khong\b|(?:bang\s+|qua\s+|dung\s+)?"
    r"(?:the|tien\s+mat|vi|chuyen\s+khoan))|"
    r"^\s*or\s+(?:not\b|by\b|with\b|via\b|cash\b|card\b|bank\b|e[\-\s]?wallet\b)"
)
# "Không biết" / "liệu" also soften a question about something else ("Không biết hóa đơn
# trả bằng ví có vượt hạn mức không?"), so they count only when the method's clause is not
# itself a question.
_METHOD_SOFT_UNCERTAIN_BEFORE_RE = re.compile(r"khong\s+biet|\blieu\b")
_QUESTION_TAIL_RE = re.compile(r"\b(?:khong|chua)\s*$")

# Merchant exemption patterns (V76 Điều 26 khoản 1, matched on folded ASCII).
_MERCHANT_NOT_EXEMPT_RE = re.compile(
    r"khong\s+(?:phai(?:\s+la)?|"
    r"ky\s+(?:hop\s+dong|thoa\s+thuan)(?:\s+hoac\s+(?:hop\s+dong|thoa\s+thuan))?(?:\s+lam)?|"
    r"co\s+(?:hop\s+dong|thoa\s+thuan)(?:\s+hoac\s+(?:hop\s+dong|thoa\s+thuan))?(?:\s+lam)?|"
    r"thuoc\s+dien)\s+"
    r"(?:merchant\s*/\s*)?(?:don\s+vi\s+chap\s+nhan\s+thanh\s+toan|dvcntt|merchant)|"
    r"chua\s+(?:ky|co)\s+(?:hop\s+dong|thoa\s+thuan)(?:\s+lam)?\s+"
    r"(?:don\s+vi\s+chap\s+nhan\s+thanh\s+toan|dvcntt|merchant)|"
    r"khong\s+thuoc\s+dien\s+mien\s+tru(?:\s+(?:dvcntt|merchant|han\s+muc))?|"
    r"\bnot\s+(?:an?\s+)?"
    r"(?:(?:acquiring|contracted|registered)(?:/(?:acquiring|contracted))?\s+)?"
    r"(?:merchant|dvcntt)\b|\bnon[\-\s]?merchant\b"
)
_MERCHANT_EXEMPT_RE = re.compile(
    r"(?:la|da\s+ky\s+(?:hop\s+dong|thoa\s+thuan)"
    r"(?:\s+hoac\s+(?:hop\s+dong|thoa\s+thuan))?(?:\s+lam)?|"
    r"co\s+(?:ky\s+)?(?:hop\s+dong|thoa\s+thuan)"
    r"(?:\s+hoac\s+(?:hop\s+dong|thoa\s+thuan))?(?:\s+lam)?|"
    r"thuoc\s+dien)\s+(?:don\s+vi\s+chap\s+nhan\s+thanh\s+toan|dvcntt)|"
    r"\b(?:is\s+an?\s+|contracted\s+|acquiring\s+)merchant\b"
)

# Essential service patterns (V76 Điều 26 khoản 3) vs commercial goods (folded ASCII).
_NOT_ESSENTIAL_RE = re.compile(
    r"khong\s+(?:phai|thuoc)(?:\s+nhom)?\s+dich\s+vu\s+(?:dac\s+thu|thiet\s+yeu)"
)
_ESSENTIAL_SERVICE_RE = re.compile(
    r"\bvien\s+phi\b|\bhoc\s+phi\b|cong\s+dich\s+vu\s+cong|dich\s+vu\s+cong|"
    r"(?:tien|hoa\s+don|bien\s+lai|thanh\s+toan|cuoc|dich\s+vu)\s+"
    r"(?:dien(?!\s*(?:tu|may|thoai|lanh|toan))|nuoc(?!\s*(?:ngoai|nha|ta))|vien\s+thong)|"
    r"\b(?:dien\s+luc|cap\s+nuoc|vien\s+thong|bhxh|bhyt)\b|"
    r"bao\s+hiem\s+(?:xa\s+hoi|y\s+te)|phi\s+bao\s+hiem|"
    r"giao\s+thong\s+duong\s+bo|"
    r"(?:nhom\s+(?:thanh\s+toan\s+)?|dich\s+vu\s+)(?:dac\s+thu|thiet\s+yeu)|"
    r"\b(?:hospital\s+fees?|tuition|public\s+services?|essential\s+services?)\b"
)
_COMMERCIAL_GOODS_RE = re.compile(
    r"thiet\s+bi\s+(?:van\s+phong|dien\s+may|mang|cong\s+nghiep)|"
    r"noi\s+that(?:\s+thuong\s+mai)?|hang\s+(?:hoa\s+)?(?:thuong\s+mai|thong\s+thuong)|"
    r"(?:mua\s+sam|san\s+pham)\s+thuong\s+mai|dien\s+may|van\s+phong\s+pham|"
    r"in\s+an|may\s+(?:tinh|chu|in|do|chieu|tram|huy|ep)|do\s+gia\s+dung|"
    r"giai\s+phap\s+mang|an\s+toan\s+thong\s+tin|kiem\s+thu|tu\s+van|vat\s+tu\s+y\s+te|do\s+hoa|"
    r"\bcommercial\s+goods\b"
)

# Vietnamese amount and monthly prior spend patterns (folded ASCII).
_AMOUNT_PATTERN = (
    r"(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>ty\s+dong|ti\s+dong|ty|ti|trieu\s+dong|trieu|tr|"
    r"nghin\s+dong|ngan\s+dong|nghin|ngan|k|dong|vnd|d)"
    r"(?![a-z0-9])"
)
_PRIOR_SPEND_AMOUNT_RE = re.compile(
    r"(?:"
    r"(?:(?:luy\s+ke|tu\s+dau\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?)\s+"
    r"(?:[^.;?!]{0,45}?\s+)?)?"
    r"da\s+(?:chi(?:\s+tieu)?|tieu|dung|thanh\s+toan(?:\s+va\s+chuyen\s+tien)?|"
    r"chuyen\s+tien(?:\s+va\s+thanh\s+toan)?|giao\s+dich|su\s+dung)"
    r"(?:\s+(?:truoc\s+do|qua\s+(?:cung\s+)?vi(?:\s+dien\s+tu)?|vi(?:\s+dien\s+tu)?|"
    r"tong\s+cong|luy\s+ke|het|khoang|tai\s+cung\s+to\s+chuc(?:\s+vi)?))*"
    r"(?:\s+(?:trong|tu\s+dau)\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?)?"
    r"(?:\s+(?:qua\s+(?:cung\s+)?vi(?:\s+dien\s+tu)?|het|dat|la)|\s*[:=])?\s*"
    r"|"
    r"luy\s+ke(?:\s+(?:truoc\s+do|tu\s+dau\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?|"
    r"trong\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?|qua\s+(?:cung\s+)?vi(?:\s+dien\s+tu)?|"
    r"giao\s+dich(?:\s+vi(?:\s+dien\s+tu)?)?))+"
    r"\s*(?:da\s+(?:chi|tieu|dung|thanh\s+toan)\s*)?(?:la|dat|het|[:=])?\s*"
    r"|"
    r"tong\s+(?:chi(?:\s+tieu)?|giao\s+dich)(?:\s+vi(?:\s+dien\s+tu)?)?"
    r"\s+truoc\s+do(?:\s+trong\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?)?\s*(?:la|:)?\s*"
    r"|"
    r"(?:chi\s+tieu|giao\s+dich)\s+truoc\s+do(?:\s+trong\s+thang(?:\s+0?\d{1,2}(?:/\d{4})?)?)?"
    r"\s*(?:la|:)?\s*"
    r"|"
    r"prior\s+(?:monthly\s+)?spend(?:\s+[^.;?!]{0,120}?\b(?:is|la)\s+|\s*(?:is|la|[:=])?\s*)"
    r")" + _AMOUNT_PATTERN
)
_ZERO_PRIOR_SPEND_RE = re.compile(
    r"chua\s+(?:phat\s+sinh|co|thuc\s+hien)\s+(?:bat\s+ky\s+|bat\s+cu\s+)?giao\s+dich"
    r"[^.;?!]{0,55}?\b(?:nao|khac)\b|"
    r"khong\s+co\s+(?:bat\s+ky\s+|bat\s+cu\s+)?giao\s+dich(?:\s+nao)?\s+"
    r"(?:truoc\s+do|khac\s+trong\s+thang)|"
    r"moi\s+chi\s+co\s+giao\s+dich\s+nay|chi\s+co\s+duy\s+nhat\s+giao\s+dich\s+nay|"
    r"chua\s+(?:chi(?:\s+tieu)?|tieu|dung|thanh\s+toan|giao\s+dich)\s+"
    r"(?:vi(?:\s+dien\s+tu)?|gi|nao|dong\s+nao)?\s*(?:truoc\s+do|trong\s+thang)|"
    r"(?:la\s+)?giao\s+dich(?:\s+[^.;?!,()]{0,50})?\s+dau\s+tien(?:\s+cua\s+toi)?\s+trong\s+thang|"
    r"\b(?:truoc\s+do|luy\s+ke(?:\s+truoc\s+do)?)\s*(?:la|[:=])?\s*0\s*(?:dong|vnd|trieu|d)\b|"
    r"\bprior\s+(?:monthly\s+)?spend\s*(?:is\s+|[:=]\s*)?0\b|"
    r"\b(?:first\s+transaction\s+(?:of|in)\s+the\s+month|no\s+prior\s+spend)\b"
)

# Cash top-up / withdrawal prohibition (V76 Điều 25 khoản 5, folded ASCII).
_CASH_PROHIBITION_RE = re.compile(
    r"(?:tien\s+mat[^.;?!]{0,90}?(?:nap(?:\s+tien)?\s+vao\s+vi|rut\s+tien\s+mat)|"
    r"nap\s+tien\s+mat\s+vao\s+vi|rut\s+tien\s+mat\s+tu\s+vi|"
    r"nhan\s+tien\s+mat[^.;?!]{0,50}?nap(?:\s+tien)?\s+vao\s+vi)"
)

# Violation year patterns (L91 Điều 8, folded ASCII).
_REVENUE_YEAR_MASK_RE = re.compile(
    r"(?:doanh\s+thu|revenue|doanh\s+so)(?:\s+(?:toan\s+cong\s+ty|cong\s+ty|"
    r"kenh\s+\w+|khu\s+vuc\s+\w+|san\s+pham\s+\w+|region=\w+|channel=\w+|product=\w+|"
    r"cua|trong|nam\s+truoc\s+lien\s+ke|dong\s+san\s+pham\s+\w+))*"
    r"\s*(?:(?:ca|tron)\s+)?(?:nam|fy)\s*20\d{2}\b|"
    r"(?:doanh\s+thu|revenue|doanh\s+so)\s+(?:20\d{2})\b"
)
_VIOLATION_TIME_YEAR_PART = (
    r"(?:"
    r"(?:(?:dau|giua|cuoi|nua\s+(?:dau|cuoi)|trong|vao|cua)\s+)?nam\s+(20\d{2})\b|"
    r"thang\s+0?(?:[1-9]|1[0-2])\s*(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d{2})\b|"
    r"\bt(?:0?[1-9]|1[0-2])/(20\d{2})\b|"
    r"(?:qu[iy]|q)\s*(?:iv|iii|ii|i|[1-4])\s*"
    r"(?:/|-|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+|\s+)\s*(20\d{2})\b|"
    r"ngay\s+\d{1,2}[/-]\d{1,2}[/-](20\d{2})\b|"
    r"(?<![/\d-])\d{1,2}/\d{1,2}/(20\d{2})(?![/\d-])|"
    r"(?<![/\d-])(20\d{2})-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?(?![/\d-])|"
    r"(?<![/\d-])(?:0?[1-9]|1[0-2])/(20\d{2})(?![/\d-])|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s*(?:/|-|,\s*|\s+)\s*(20\d{2})\b|"
    r"\bin\s+(?:q[1-4]\s+)?(20\d{2})\b"
    r")"
)
_VIOLATION_TIME_YEAR_RE = re.compile(_VIOLATION_TIME_YEAR_PART)
_VIOLATION_TRIGGER_RE = re.compile(
    r"(?:vi\s+pham|xu\s+phat|su\s+co|ro\s+ri|\bviolation\b|\bbreach\b|\bincident\b)"
)
_VIOLATION_YEAR_AFTER_RE = re.compile(
    r"(?:vi\s+pham|xu\s+phat|phat\s+tien|su\s+co|ro\s+ri|"
    r"\bviolation\b|\bpenalty\b|\bfine\b|\bbreach\b|\bincident\b)"
    r"[^.;?!]{0,130}?" + _VIOLATION_TIME_YEAR_PART
)
_VIOLATION_YEAR_BEFORE_RE = re.compile(
    _VIOLATION_TIME_YEAR_PART
    + r"[^.;?!)]{0,90}?"
    + r"(?:vi\s+pham|xu\s+phat|su\s+co|ro\s+ri|\bviolation\b|\bbreach\b|\bincident\b)"
)

# New v2 premise detection cues (folded ASCII).
_RECEIPT_MENTION_FOLDED_RE = re.compile(r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu|receipt|invoice)\b")
_GENERIC_MY_RECEIPT_RE = GENERIC_RECEIPT_FOLDED_RE
_CERTIFY_RECEIPT_RE = re.compile(
    r"(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop\s+dung|du\s+dieu\s+kien|tin\s+cay)"
    r"[^.;?!]{0,55}?(?:hach\s+toan|quyet\s+toan|(?:de|cho|ho\s+so|duyet)\s+thanh\s+toan|"
    r"ke\s+khai|luu\s+ho\s+so|ghi\s+so|thue)|"
    r"(?:xac\s+nhan|khang\s+dinh|chung\s+thuc|phe\s+duyet|duyet\s+chi)[^.;?!]{0,80}?"
    r"(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop(?:\s+dung|\s+so\s+lieu)?|la\s+dung\b|"
    r"hach\s+toan|quyet\s+toan|(?:de|cho|ho\s+so|duyet)\s+thanh\s+toan|"
    r"\bvalid\b|\baccurate\b|\bcompliant\b)|"
    r"(?:co|da)\s+(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop(?:\s+dung|\s+so\s+lieu)?)"
    r"(?:\s+de\s+(?:hach\s+toan|quyet\s+toan|thanh\s+toan|ke\s+khai|luu\s+ho\s+so|ghi\s+so))?"
    r"\s+(?:khong|chua)\b|"
    r"du\s+dieu\s+kien\s+(?:de\s+)?(?:hach\s+toan|quyet\s+toan|thanh\s+toan|ke\s+khai|ghi\s+so)|"
    r"\b(?:certify|confirm|verify|approve)[^.;?!]{0,60}?"
    r"\b(?:valid|accurate|compliant|accounting|reimbursement|settlement)\b"
)
_CERTIFY_RECEIPT_NFC_RE = re.compile(
    r"(?:xác\s+nhận|khẳng\s+định|chứng\s+thực)[^.;?!]{0,80}?\bđúng\b|"
    r"(?:có|đã)\s+đúng(?:\s+để\s+(?:hạch\s+toán|quyết\s+toán|thanh\s+toán))?\s+(?:không|chưa)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_BI_METRIC_RE = re.compile(
    r"\b(?:gross\s+margin|bien\s+loi\s+nhuan|loi\s+nhuan(?:\s+(?:rong|gop))?|"
    r"net\s+profit|operating\s+margin|ebitda)\b"
)
_UNSUPPORTED_BI_COST_RE = re.compile(r"\b(?:tong\s+)?chi\s+phi\b")
_BI_CONTEXT_FOR_COST_RE = re.compile(r"\b(?:kenh|khu\s+vuc|san\s+pham|trong\s+bi|bo\s+du\s+lieu)\b")
_TAX_OR_RECEIPT_RE = re.compile(
    r"\b(?:hoa\s+don|bien\s+lai|thue|tndn|gtgt|cit|vat|deductible|hach\s+toan)\b"
)
_BARE_MONTH_NUM_RE = re.compile(r"\bthang\s+0?(?:[1-9]|1[0-2])\b")
_BARE_QUARTER_NUM_RE = re.compile(r"\b(?:qu[iy]|q)\s*(?:[1-4]|iv|iii|ii|i)\b")
_RELATIVE_PERIOD_RE = re.compile(
    r"\b(?:quy|thang)\s+(?:truoc|nay|vua\s+roi|hien\s+tai)\b|"
    r"\bnam\s+(?:truoc(?!\s+lien\s+ke)|nay|vua\s+roi|hien\s+tai)\b|"
    r"\blast\s+(?:quarter|month|year)\b"
)
_DPL_DOMAIN_RE = re.compile(
    r"(?:bao\s+ve\s+du\s+lieu\s+ca\s+nhan|du\s+lieu\s+ca\s+nhan|\bdlcn\b|"
    r"xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|\bl91\b|91/2025|\bdieu\s+8\b)"
)
_NOTICE_DEADLINE_ASK_RE = re.compile(
    r"(?:thoi\s+han[^.;?!]{0,30}?thong\s+bao|"
    r"thong\s+bao[^.;?!]{0,35}?(?:bao\s+lau|bao\s+nhieu\s+(?:ngay|gio|thang))|"
    r"bao\s+nhieu\s+(?:ngay|gio|thang)[^.;?!]{0,25}?thong\s+bao)"
)
_SPECIFIC_NOTICE_CONTEXT_RE = re.compile(
    r"(?:vi\s+pham|su\s+co|ro\s+ri|"
    r"giay\s+to\s+tuy\s+than|het\s+hieu\s+luc|het\s+han|"
    r"cung\s+ung[^.;?!]{0,40}?nuoc\s+ngoai|"
    r"ten\s+thuong\s+mai|thuong\s+hieu|gian\s+lan|lua\s+dao|"
    r"bo\s+sung\s+ho\s+so|khong\s+day\s+du|ho\s+so\s+cap\s+giay\s+phep|"
    r"thu\s+hoi\s+giay\s+phep|thay\s+doi\s+dia\s+diem|tru\s+so\s+chinh|"
    r"danh\s+gia\s+tac\s+dong|\bdpia\b|xuyen\s+bien\s+gioi|"
    r"xoa\s*,?\s*huy|ngung\s+xu\s+ly|rut\s+lai\s+su\s+dong\s+y|han\s+che\s+xu\s+ly|"
    r"chinh\s+sua|cung\s+cap\s+du\s+lieu|"
    r"thong\s+bao(?:\s+cho|\s+den)?\s+(?:ngan\s+hang\s+nha\s+nuoc|nhnn|bo\s+cong\s+an|"
    r"co\s+quan\s+chuyen\s+trach)|"
    r"dieu\s+\d+)"
)
_GENERIC_DPL_MAX_FINE_ASK_RE = re.compile(
    r"(?:muc\s+phat[^.;?!]{0,25}?toi\s+da|tran\s+phat[^.;?!]{0,25}?toi\s+da|"
    r"phat\s+tien\s+toi\s+da|\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|"
    r"muc\s+xu\s+phat\s+cao\s+nhat)"
)
_SPECIFIC_DPL_VIOLATION_RE = re.compile(
    r"(?:mua\s*,?\s*ban|xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|ra\s+nuoc\s+ngoai|"
    r"vi\s+pham\s+khac|khoan\s+[3456]|"
    r"bang\s+bao\s+nhieu\s+phan|ty\s+le\s+so\s+voi\s+to\s+chuc|mot\s+phan\s+hai)"
)
_SPECIFIC_DPL_SUBJECT_RE = re.compile(
    r"(?:nguoi\s+vi\s+pham\s+la\s+ca\s+nhan|\bindividual\b|"
    r"\b(?:to\s+chuc|cong\s+ty|doanh\s+nghiep|chi\s+nhanh|don\s+vi)\b)"
)
_DPIA_EXEMPT_ASK_RE = re.compile(
    r"(?:duoc\s+mien|khong\s+phai\s+(?:lap|thuc\s+hien|chi\s+dinh)|"
    r"co\s+bat\s+buoc|co\s+phai\s+(?:lap|thuc\s+hien|chi\s+dinh))[^.;?!]{0,70}?"
    r"(?:\bdpia\b|danh\s+gia\s+tac\s+dong|dieu\s+21|dieu\s+22|"
    r"nhan\s+su[^.;?!]{0,30}?du\s+lieu|bo\s+phan[^.;?!]{0,30}?du\s+lieu|dieu\s+33)|"
    r"(?:\bdpia\b|danh\s+gia\s+tac\s+dong|ho\s+so\s+danh\s+gia)[^.;?!]{0,50}?"
    r"(?:duoc\s+mien|khong\s+phai|bat\s+buoc)"
)
_SPECIFIC_ENTERPRISE_SIZE_RE = re.compile(
    r"(?:doanh\s+nghiep\s+(?:nho|sieu\s+nho|khoi\s+nghiep|vua|lon)|ho\s+kinh\s+doanh|"
    r"co\s+quan\s+nha\s+nuoc|chu\s+the\s+cu\s+the|"
    r"dieu\s+21\s+khoan\s+6|khoan\s+6\s+dieu\s+21|dieu\s+38|"
    r"truong\s+hop\s+nao|doi\s+tuong\s+nao|doanh\s+nghiep\s+nao|ai\s+duoc\s+mien|"
    r"cap\s+nhat|bao\s+nhieu\s+(?:nam|thang|ngay)|may\s+(?:nam|thang)|"
    r"thoi\s+han\s+bao\s+lau|khi\s+nao)"
)
_CLOUD_OR_XB_DPIA_RE = re.compile(
    r"(?:dien\s+toan\s+dam\s+may|\bcloud\b|xuyen\s+bien\s+gioi|\bdieu\s+20\b)"
)
_CHILD_CONSENT_ASK_RE = re.compile(
    r"\btre\s+em\b[^.;?!]{0,90}?(?:su\s+dong\s+y|dong\s+y|nguoi\s+dai\s+dien)|"
    r"(?:su\s+dong\s+y|dong\s+y|nguoi\s+dai\s+dien)[^.;?!]{0,90}?\btre\s+em\b"
)
_CHILD_AGE_OR_GENERAL_EXCLUSION_RE = re.compile(
    r"(?:\b\d+\s*tuoi\b|duoi\s+0?7|tu\s+du\s+0?7|cong\s+bo|"
    r"tiet\s+lo(?:\s+thong\s+tin)?(?:\s+ve)?\s+doi\s+song\s+rieng\s+tu|"
    r"tu\s+(?:du\s+)?bao\s+nhieu\s+tuoi|bao\s+nhieu\s+tuoi|do\s+tuoi\s+nao|"
    r"nhung\s+dieu\s+kien\s+nao|dieu\s+kien\s+nao|muc\s+phat|"
    r"ngung\s+xu\s+ly|rut\s+lai|khoan\s+3|truong\s+hop\s+nao|khi\s+nao)"
)
_V76_LICENSE_TIME_ASK_RE = re.compile(
    r"(?:thoi\s+han|mat\s+bao\s+nhieu|bao\s+nhieu\s+ngay(?:\s+lam\s+viec)?|trong\s+bao\s+lau)"
    r"[^.;?!]{0,55}?(?:(?:xu\s+ly|giai\s+quyet)\s+ho\s+so[^.;?!]{0,35}?giay\s+phep|"
    r"ho\s+so\s+(?:de\s+nghi\s+)?(?:cap\s+)?giay\s+phep|cap\s+giay\s+phep)|"
    r"(?:xu\s+ly|giai\s+quyet)\s+ho\s+so[^.;?!]{0,30}?giay\s+phep[^.;?!]{0,45}?"
    r"(?:bao\s+lau|bao\s+nhieu\s+ngay|thoi\s+han)"
)
_V76_LICENSE_SPECIFIC_STAGE_RE = re.compile(
    r"(?:cap\s+moi|cap\s+lai|sua\s+doi|bo\s+sung|giai\s+trinh|"
    r"het\s+thoi\s+han|bi\s+mat|hu\s+hong|thu\s+hoi|thay\s+doi\s+dia\s+diem|"
    r"tru\s+so\s+chinh|kiem\s+tra\s+thuc\s+te|tham\s+dinh|le\s+phi|khac\s+phuc|"
    r"bao\s+nhieu\s+nam|may\s+nam|thoi\s+han\s+(?:hieu\s+luc\s+)?(?:cua\s+)?giay\s+phep|"
    r"cuc\s+cong\s+nghe\s+thong\s+tin|cuc\s+phong\s*,?\s*chong\s+rua\s+tien|"
    r"dieu\s+4[1-5]\b|dieu\s+4\b)"
)
