"""Folded-ASCII and NFC regex patterns for deterministic query premise extraction."""

from __future__ import annotations

import re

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
