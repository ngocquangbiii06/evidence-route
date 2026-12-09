"""Folded-ASCII and NFC regex patterns for deterministic query premise extraction."""

from __future__ import annotations

import re

from evidence_route.shared.domain_signals import GENERIC_RECEIPT_FOLDED_RE

_CASH_NEGATED_RE = re.compile(r"khong\s+(?:dung|su\s+dung|bang)\s+tien\s+mat")
_PAYMENT_CASH_RE = re.compile(
    r"(?:thanh\s+toan|tra|chi\s+tra|hoa\s+don|bien\s+lai|chung\s+tu|giao\s+dich)[^.;?!]{0,40}?"
    r"\bbang\s+tien\s+mat\b|(?:dung|su\s+dung)\s+tien\s+mat\s+(?:de\s+)?thanh\s+toan|"
    r"\bhoa\s+don\s+tien\s+mat\b|\bpay(?:ing|ment)?\s+(?:by|with|in)\s+cash\b"
)
_PAYMENT_EWALLET_RE = re.compile(
    r"(?:bang|qua|voi)\s+(?:cung\s+)?(?:vi\s+dien\s+tu(?:\s+ca\s+nhan)?|vi\s+ca\s+nhan|"
    r"(?:personal\s+)?e[\-\s]?wallet\b)|(?:bang|qua)\s+(?:cung\s+)?vi\b(?!\s*(?:dien|tra\s+sau|"
    r"may|pham|du|sao|the|vay)\b)|(?:dung|su\s+dung)\s+(?:vi\s+dien\s+tu(?:\s+ca\s+nhan)?|"
    r"vi\s+ca\s+nhan|(?:personal\s+)?e[\-\s]?wallet\b)|(?:hoa\s+don|bien\s+lai)\s+"
    r"(?:thanh\s+toan\s+)?vi\s+dien\s+tu|\b(?:by|via|with|using)\s+(?:personal\s+)?e[\-\s]?wallet\b"
)
_PAYMENT_BANK_TRANSFER_RE = re.compile(
    r"(?:bang|qua|dung|su\s+dung|hoa\s+don|bien\s+lai|thanh\s+toan)\s+(?:hinh\s+thuc\s+)?"
    r"chuyen\s+khoan(?:\s+ngan\s+hang)?|\b(?:by|via|with|using)\s+bank[\s_]?transfer\b"
)
_PAYMENT_CARD_ACCENTED_RE = re.compile(
    r"(?:bằng|qua|dùng|sử\s+dụng|hóa\s+đơn|hoá\s+đơn|biên\s+lai|thanh\s+toán)\s+thẻ(?:\s+(?:tín\s+"
    r"dụng|ghi\s+nợ|ngân\s+hàng|atm))?|\b(?:by|via|with|using)\s+(?:credit\s+|debit\s+)?card\b",
    re.I,
)
_PAYMENT_CARD_RE = re.compile(
    r"(?:bang|qua|dung|su\s+dung)\s+the\b(?!\s*(?:nao|nay|hien|nhung|la|thi|de|duoc)\b)|"
    r"(?:hoa\s+don|bien\s+lai|thanh\s+toan)\s+the\s+(?:tin\s+dung|ghi\s+no|ngan\s+hang|atm)\b|"
    r"\b(?:by|via|with|using)\s+(?:credit\s+|debit\s+)?card\b"
)
_CLAUSE_BOUNDARY_RE = re.compile(r"[,.;?!\n]")
_METHOD_UNCERTAIN_BEFORE_RE = re.compile(
    r"khong\s+(?:nho|chac|ro)|chua\s+(?:ro|chac)|\bwhether\b|\bnot\s+sure\b|\bunsure\b|"
    r"\bdo(?:\s+not|n['’]t)\s+know\b"
)
_METHOD_QUESTIONED_AFTER_RE = re.compile(
    r"^\s*(?:khong|chua)\s*(?:[,.;?!]|$)|^\s*(?:hay|hoac)\s+(?:khong\b|(?:bang\s+|qua\s+|"
    r"dung\s+)?(?:the|tien\s+mat|vi|chuyen\s+khoan))|^\s*or\s+(?:not\b|by\b|with\b|via\b|cash\b|"
    r"card\b|bank\b|e[\-\s]?wallet\b)"
)
_METHOD_SOFT_UNCERTAIN_BEFORE_RE = re.compile(r"khong\s+biet|\blieu\b")
_QUESTION_TAIL_RE = re.compile(r"\b(?:khong|chua)\s*$")
_MERCHANT_NOT_EXEMPT_RE = re.compile(
    r"(?:khong|chua)\s+(?:phai(?:\s+la)?|thuoc\s+dien|(?:ky|co)(?:\s+(?:hop\s+dong|thoa\s+thuan)"
    r"(?:\s*(?:hoac|/)\s*(?:hop\s+dong|thoa\s+thuan))?)?(?:\s+lam)?)\s+(?:merchant\s*/\s*)?"
    r"(?:(?:don\s+vi|diem)\s+chap\s+nhan(?:\s+thanh\s+toan)?|dvcntt|merchant)|khong\s+thuoc\s+"
    r"dien\s+mien\s+tru(?:\s+(?:dvcntt|merchant|han\s+muc))?|\bnot\s+(?:an?\s+)?(?:(?:acquiring|"
    r"contracted|registered)(?:/(?:acquiring|contracted))?\s+)?(?:merchant|dvcntt)\b|"
    r"\bnon[\-\s]?merchant\b"
)
_MERCHANT_EXEMPT_RE = re.compile(
    r"(?:la|(?:da\s+ky|co(?:\s+ky)?)(?:\s+(?:hop\s+dong|thoa\s+thuan)(?:\s*(?:hoac|/)\s*"
    r"(?:hop\s+dong|thoa\s+thuan))?)?(?:\s+lam)?|thuoc\s+dien)\s+(?:(?:don\s+vi|diem)\s+chap\s+"
    r"nhan(?:\s+thanh\s+toan)?|dvcntt)|\b(?:is\s+an?\s+|contracted\s+|acquiring\s+)merchant\b"
)
_EXACT_EXCESS_ASK_RE = re.compile(
    r"(?:vuot(?:\s+qua)?|chenh\s+lech)[^.;?!]{0,40}?bao\s+nhieu|(?<!chuyen\s)\btien\s+vuot\b|"
    r"\b(?:how\s+much[^.;?!]{0,25}?exceed|exact\s+excess)\b"
)
_NOT_ESSENTIAL_RE = re.compile(
    r"khong\s+(?:phai|thuoc)(?:\s+nhom)?\s+dich\s+vu\s+(?:dac\s+thu|thiet\s+yeu)"
)
_ESSENTIAL_SERVICE_RE = re.compile(
    r"\bvien\s+phi\b|\bhoc\s+phi\b|(?:cong\s+)?dich\s+vu\s+cong|(?:tien|hoa\s+don|bien\s+lai|"
    r"thanh\s+toan|cuoc|dich\s+vu)\s+(?:dien(?!\s*(?:tu|may|thoai|lanh|toan))|nuoc(?!\s*(?:ngoai|"
    r"nha|ta))|vien\s+thong)|\b(?:dien\s+luc|cap\s+nuoc|vien\s+thong|bhxh|bhyt)\b|bao\s+hiem\s+"
    r"(?:xa\s+hoi|y\s+te)|phi\s+bao\s+hiem|giao\s+thong\s+duong\s+bo|(?:nhom\s+(?:thanh\s+toan"
    r"\s+)?|dich\s+vu\s+)(?:dac\s+thu|thiet\s+yeu)|\b(?:hospital\s+fees?|tuition|"
    r"public\s+services?|essential\s+services?)\b"
)
_COMMERCIAL_GOODS_RE = re.compile(
    r"thiet\s+bi\s+(?:van\s+phong|dien\s+may|mang|cong\s+nghiep)|noi\s+that(?:\s+thuong\s+mai)?|"
    r"hang\s+(?:hoa\s+)?(?:thuong\s+mai|thong\s+thuong)|(?:mua\s+sam|san\s+pham)\s+thuong\s+mai|"
    r"dien\s+may|van\s+phong\s+pham|in\s+an|may\s+(?:tinh|chu|in|do|chieu|tram|huy|ep)|do\s+gia"
    r"\s+dung|giai\s+phap\s+mang|an\s+toan\s+thong\s+tin|kiem\s+thu|tu\s+van|vat\s+tu\s+y\s+te|"
    r"do\s+hoa|\bcommercial\s+goods\b"
)
_AMOUNT_PATTERN = (
    r"(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>(?:t[yi]|trieu|ng(?:hin|an))(?:\s+dong)?|tr|k|dong|vnd|d)(?![a-z0-9])"
)
_PRIOR_SPEND_AMOUNT_RE = re.compile(
    r"(?:da\s+(?:chi(?:\s+tieu)?|tieu|dung|thanh\s+toan(?:\s+va\s+chuyen\s+tien)?|chuyen\s+tien"
    r"(?:\s+va\s+thanh\s+toan)?|giao\s+dich|su\s+dung)[^.;?!]{0,65}?(?:la|dat|het|[:=])?\s*|"
    r"(?:luy\s+ke|truoc\s+(?:do|phieu\s+nay|lan\s+nay|giao\s+dich\s+nay))[^.;?!]{0,80}?"
    r"(?:la|dat|het|[:=])\s*|luy\s+ke\s+(?:truoc\s+do|trong\s+thang|tu\s+dau\s+thang|giao\s+dich)"
    r"[^.;?!]{0,50}?\s*|(?:tong\s+)?(?:chi(?:\s+tieu)?|giao\s+dich)(?:\s+vi(?:\s+dien\s+tu)?)?\s+"
    r"truoc\s+do[^.;?!]{0,45}?(?:la|[:=])?\s*|prior\s+(?:monthly\s+)?spend(?:\s+[^.;?!]{0,120}?"
    r"\b(?:is|la)\s+|\s*(?:is|la|[:=])?\s*))" + _AMOUNT_PATTERN
)
_ZERO_PRIOR_SPEND_RE = re.compile(
    r"chua\s+(?:phat\s+sinh|co|thuc\s+hien)\s+(?:bat\s+ky\s+|bat\s+cu\s+)?giao\s+dich"
    r"[^.;?!]{0,55}?\b(?:nao|khac)\b|khong\s+co\s+(?:bat\s+ky\s+|bat\s+cu\s+)?giao\s+dich"
    r"(?:\s+nao)?\s+(?:truoc\s+do|khac\s+trong\s+thang)|moi\s+chi\s+co\s+giao\s+dich\s+nay|"
    r"chi\s+co\s+duy\s+nhat\s+giao\s+dich\s+nay|chua\s+(?:chi(?:\s+tieu)?|tieu|dung|thanh\s+toan|"
    r"giao\s+dich)\s+(?:vi(?:\s+dien\s+tu)?|gi|nao|dong\s+nao)?\s*(?:truoc\s+do|trong\s+thang)|"
    r"(?:la\s+)?giao\s+dich(?:\s+[^.;?!,()]{0,50})?\s+dau\s+tien(?:\s+cua\s+toi)?\s+trong\s+thang|"
    r"\b(?:truoc\s+do|luy\s+ke(?:\s+truoc\s+do)?)\s*(?:la|[:=])?\s*0\s*(?:dong|vnd|trieu|d)\b|"
    r"\bprior\s+(?:monthly\s+)?spend\s*(?:is\s+|[:=]\s*)?0\b|"
    r"\b(?:first\s+transaction\s+(?:of|in)\s+the\s+month|no\s+prior\s+spend)\b"
)
_CASH_PROHIBITION_RE = re.compile(
    r"(?:tien\s+mat[^.;?!]{0,90}?(?:nap(?:\s+tien)?\s+vao\s+vi|rut\s+tien\s+mat)|nap\s+tien\s+mat"
    r"\s+vao\s+vi|rut\s+tien\s+mat\s+tu\s+vi|nhan\s+tien\s+mat[^.;?!]{0,50}?nap(?:\s+tien)?\s+vao\s+vi)"
)
_REVENUE_YEAR_MASK_RE = re.compile(
    r"(?:doanh\s+thu|revenue|doanh\s+so)(?:\s+(?:toan\s+cong\s+ty|cong\s+ty|kenh\s+\w+|"
    r"khu\s+vuc\s+\w+|san\s+pham\s+\w+|region=\w+|channel=\w+|product=\w+|cua|trong|"
    r"nam\s+truoc\s+lien\s+ke|dong\s+san\s+pham\s+\w+))*\s*(?:(?:ca|tron)\s+)?(?:nam|fy)\s*20\d{2}\b|"
    r"(?:doanh\s+thu|revenue|doanh\s+so)\s+(?:20\d{2})\b"
)
_VY_P = (
    r"(?:(?:(?:dau|giua|cuoi|nua\s+(?:dau|cuoi)|trong|vao|cua)\s+)?nam\s+(20\d{2})\b|"
    r"thang\s+0?(?:[1-9]|1[0-2])\s*(?:[/-]|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d{2})\b|"
    r"\bt(?:0?[1-9]|1[0-2])/(20\d{2})\b|q(?:u[iy])?\s*(?:iv|iii|ii|i|[1-4])\s*"
    r"(?:[/-]|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+|\s+)\s*(20\d{2})\b|ngay\s+\d{1,2}[/-]\d{1,2}[/-]"
    r"(20\d{2})\b|(?<![/\d-])\d{1,2}/\d{1,2}/(20\d{2})(?![/\d-])|(?<![/\d-])(20\d{2})-"
    r"(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?(?![/\d-])|(?<![/\d-])(?:0?[1-9]|1[0-2])/"
    r"(20\d{2})(?![/\d-])|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s*(?:[/-]|,\s*|\s+)\s*(20\d{2})\b|\bin\s+(?:q[1-4]\s+)?(20\d{2})\b)"
)
_VIOLATION_TIME_YEAR_RE = re.compile(_VY_P)
_VT_P = (
    r"(?:vi\s+pham|xu\s+phat|su\s+co|ro\s+ri|(?:sai|trai)\s+(?:quy\s+dinh|luat)|"
    r"\b(?:violation|breach|incident)\b)"
)
_VIOLATION_TRIGGER_RE = re.compile(_VT_P)
_VIOLATION_YEAR_AFTER_RE = re.compile(
    r"(?:vi\s+pham|xu\s+phat|phat\s+tien|tien\s+phat|su\s+co|ro\s+ri|(?:sai|trai)\s+"
    r"(?:quy\s+dinh|luat)|\b(?:violation|penalty|fine|breach|incident)\b)[^.;?!]{0,130}?" + _VY_P
)
_VIOLATION_YEAR_BEFORE_RE = re.compile(_VY_P + r"[^.;?!)]{0,90}?" + _VT_P)
_RECEIPT_MENTION_FOLDED_RE = re.compile(r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu|receipt|invoice)\b")
_GENERIC_MY_RECEIPT_RE = re.compile(
    GENERIC_RECEIPT_FOLDED_RE.pattern + r"|\b(?:hoa\s+don|bien\s+lai|chung\s+tu|phieu)\s+tren\b"
    r"(?!\s*(?:\d|vi\b|cong\b|mang\b))|\bphieu(?:\s+(?:thu|chi|thanh\s+toan))?\s+"
    r"(?:nay|do|dinh\s+kem|vua\s+gui|cua\s+(?:toi|minh))\b"
)
_CERTIFY_RECEIPT_RE = re.compile(
    r"(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop\s+dung|du\s+dieu\s+kien|tin\s+cay)[^.;?!]{0,55}?"
    r"(?:hach\s+toan|quyet\s+toan|(?:de|cho|ho\s+so|duyet)\s+thanh\s+toan|ke\s+khai|luu\s+ho\s+so|"
    r"ghi\s+so|thue)|(?:xac\s+nhan|khang\s+dinh|chung\s+thuc|phe\s+duyet|duyet\s+chi)[^.;?!]{0,80}?"
    r"(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop(?:\s+dung|\s+so\s+lieu)?|la\s+dung\b|hach\s+toan|"
    r"quyet\s+toan|(?:de|cho|ho\s+so|duyet)\s+thanh\s+toan|\bvalid\b|\baccurate\b|\bcompliant\b)|"
    r"(?:co|da)\s+(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop(?:\s+dung|\s+so\s+lieu)?)"
    r"(?:\s+de\s+(?:hach\s+toan|quyet\s+toan|thanh\s+toan|ke\s+khai|luu\s+ho\s+so|ghi\s+so))?\s+"
    r"(?:khong|chua)\b|du\s+dieu\s+kien\s+(?:de\s+)?(?:hach\s+toan|quyet\s+toan|thanh\s+toan|"
    r"ke\s+khai|ghi\s+so)|\b(?:certify|confirm|verify|approve)[^.;?!]{0,60}?"
    r"\b(?:valid|accurate|compliant|accounting|reimbursement|settlement)\b"
)
_CERTIFY_RECEIPT_NFC_RE = re.compile(
    r"(?:xác\s+nhận|khẳng\s+định|chứng\s+thực)[^.;?!]{0,80}?\bđúng\b|(?:có|đã)\s+đúng(?:\s+để"
    r"\s+(?:hạch\s+toán|quyết\s+toán|thanh\s+toán))?\s+(?:không|chưa)\b", re.I,
)  # fmt: skip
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
_BARE_QUARTER_NUM_RE = re.compile(r"\bq(?:u[iy])?\s*(?:[1-4]|iv|iii|ii|i)\b")
_RELATIVE_PERIOD_RE = re.compile(
    r"\b(?:quy|thang)\s+(?:truoc|nay|vua\s+roi|hien\s+tai)\b|"
    r"\bnam\s+(?:truoc(?!\s+lien\s+ke)|nay|vua\s+roi|hien\s+tai)\b|\blast\s+(?:quarter|month|year)\b"
)
_DPL_DOMAIN_RE = re.compile(
    r"(?:bao\s+ve\s+du\s+lieu\s+ca\s+nhan|du\s+lieu\s+ca\s+nhan|\bdlcn\b|"
    r"xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|\bl91\b|91/2025|\bdieu\s+8\b)"
)
_NOTICE_DEADLINE_ASK_RE = re.compile(
    r"(?:thoi\s+han[^.;?!]{0,30}?thong\s+bao|thong\s+bao[^.;?!]{0,35}?(?:bao\s+lau|bao\s+nhieu"
    r"\s+(?:ngay|gio|thang))|bao\s+nhieu\s+(?:ngay|gio|thang)[^.;?!]{0,25}?thong\s+bao)"
)
_SPECIFIC_NOTICE_CONTEXT_RE = re.compile(
    r"(?:vi\s+pham|su\s+co|ro\s+ri|giay\s+to\s+tuy\s+than|het\s+hieu\s+luc|het\s+han|cung\s+ung"
    r"[^.;?!]{0,40}?nuoc\s+ngoai|ten\s+thuong\s+mai|thuong\s+hieu|gian\s+lan|lua\s+dao|bo\s+sung\s+"
    r"ho\s+so|khong\s+day\s+du|ho\s+so\s+cap\s+giay\s+phep|thu\s+hoi\s+giay\s+phep|thay\s+doi\s+"
    r"dia\s+diem|tru\s+so\s+chinh|danh\s+gia\s+tac\s+dong|\bdpia\b|xuyen\s+bien\s+gioi|xoa\s*,?\s*"
    r"huy|ngung\s+xu\s+ly|rut\s+lai\s+su\s+dong\s+y|han\s+che\s+xu\s+ly|chinh\s+sua|cung\s+cap\s+"
    r"du\s+lieu|thong\s+bao(?:\s+cho|\s+den)?\s+(?:ngan\s+hang\s+nha\s+nuoc|nhnn|bo\s+cong\s+an|"
    r"co\s+quan\s+chuyen\s+trach)|dieu\s+\d+)"
)
_GENERIC_DPL_MAX_FINE_ASK_RE = re.compile(
    r"(?:muc\s+phat[^.;?!]{0,25}?toi\s+da|tran\s+phat[^.;?!]{0,25}?toi\s+da|phat\s+tien\s+toi\s+da|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|muc\s+xu\s+phat\s+cao\s+nhat)"
)
_SPECIFIC_DPL_VIOLATION_RE = re.compile(
    r"(?:mua\s*,?\s*ban|xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|ra\s+nuoc\s+ngoai|vi\s+pham\s+"
    r"khac|khoan\s+[3456]|bang\s+bao\s+nhieu\s+phan|ty\s+le\s+so\s+voi\s+to\s+chuc|mot\s+phan\s+hai)"
)
_SPECIFIC_DPL_SUBJECT_RE = re.compile(
    r"(?:nguoi\s+vi\s+pham\s+la\s+ca\s+nhan|\bindividual\b|\b(?:to\s+chuc|cong\s+ty|"
    r"doanh\s+nghiep|chi\s+nhanh|don\s+vi)\b)"
)
_DPIA_EXEMPT_ASK_RE = re.compile(
    r"(?:duoc\s+mien|khong\s+phai\s+(?:lap|thuc\s+hien|chi\s+dinh)|co\s+bat\s+buoc|co\s+phai\s+"
    r"(?:lap|thuc\s+hien|chi\s+dinh))[^.;?!]{0,70}?(?:\bdpia\b|danh\s+gia\s+tac\s+dong|dieu\s+21|"
    r"dieu\s+22|nhan\s+su[^.;?!]{0,30}?du\s+lieu|bo\s+phan[^.;?!]{0,30}?du\s+lieu|dieu\s+33)|"
    r"(?:\bdpia\b|danh\s+gia\s+tac\s+dong|ho\s+so\s+danh\s+gia)[^.;?!]{0,50}?(?:duoc\s+mien|"
    r"khong\s+phai|bat\s+buoc)"
)
_SPECIFIC_ENTERPRISE_SIZE_RE = re.compile(
    r"(?:doanh\s+nghiep\s+(?:nho|sieu\s+nho|khoi\s+nghiep|vua|lon)|ho\s+kinh\s+doanh|co\s+quan\s+"
    r"nha\s+nuoc|chu\s+the\s+cu\s+the|dieu\s+21\s+khoan\s+6|khoan\s+6\s+dieu\s+21|dieu\s+38|truong"
    r"\s+hop\s+nao|doi\s+tuong\s+nao|doanh\s+nghiep\s+nao|ai\s+duoc\s+mien|cap\s+nhat|bao\s+nhieu"
    r"\s+(?:nam|thang|ngay)|may\s+(?:nam|thang)|thoi\s+han\s+bao\s+lau|khi\s+nao)"
)
_CLOUD_OR_XB_DPIA_RE = re.compile(
    r"(?:dien\s+toan\s+dam\s+may|\bcloud\b|xuyen\s+bien\s+gioi|\bdieu\s+20\b)"
)
_CHILD_CONSENT_ASK_RE = re.compile(
    r"\btre\s+em\b[^.;?!]{0,90}?(?:(?:su\s+)?dong\s+y|nguoi\s+dai\s+dien)|"
    r"(?:(?:su\s+)?dong\s+y|nguoi\s+dai\s+dien)[^.;?!]{0,90}?\btre\s+em\b"
)
_CHILD_AGE_OR_GENERAL_EXCLUSION_RE = re.compile(
    r"(?:\b\d+\s*tuoi\b|duoi\s+0?7|tu\s+du\s+0?7|cong\s+bo|tiet\s+lo(?:\s+thong\s+tin)?(?:\s+ve)?"
    r"\s+doi\s+song\s+rieng\s+tu|(?:tu\s+(?:du\s+)?)?bao\s+nhieu\s+tuoi|do\s+tuoi\s+nao|(?:nhung"
    r"\s+)?dieu\s+kien\s+nao|muc\s+phat|ngung\s+xu\s+ly|rut\s+lai|khoan\s+3|truong\s+hop\s+nao|"
    r"khi\s+nao)"
)
_V76_LICENSE_TIME_ASK_RE = re.compile(
    r"(?:thoi\s+han|mat\s+bao\s+nhieu|bao\s+nhieu\s+ngay(?:\s+lam\s+viec)?|trong\s+bao\s+lau)[^.;"
    r"?!]{0,55}?(?:(?:xu\s+ly|giai\s+quyet)\s+ho\s+so[^.;?!]{0,35}?giay\s+phep|ho\s+so\s+(?:de\s+"
    r"nghi\s+)?(?:cap\s+)?giay\s+phep|cap\s+giay\s+phep)|(?:xu\s+ly|giai\s+quyet)\s+ho\s+so[^.;?!]"
    r"{0,30}?giay\s+phep[^.;?!]{0,45}?(?:bao\s+lau|bao\s+nhieu\s+ngay|thoi\s+han)"
)
_V76_LICENSE_SPECIFIC_STAGE_RE = re.compile(
    r"(?:cap\s+moi|cap\s+lai|sua\s+doi|bo\s+sung|giai\s+trinh|het\s+thoi\s+han|bi\s+mat|hu\s+hong|"
    r"thu\s+hoi|thay\s+doi\s+dia\s+diem|tru\s+so\s+chinh|kiem\s+tra\s+thuc\s+te|tham\s+dinh|le\s+phi|"
    r"khac\s+phuc|bao\s+nhieu\s+nam|may\s+nam|thoi\s+han\s+(?:hieu\s+luc\s+)?(?:cua\s+)?giay\s+phep|"
    r"cuc\s+cong\s+nghe\s+thong\s+tin|cuc\s+phong\s*,?\s*chong\s+rua\s+tien|dieu\s+4[1-5]?\b)"
)


def _p(spec: str) -> frozenset[tuple[str, ...]]:
    return frozenset(tuple(s.split()) for s in spec.split("|"))


def _w(spec: str) -> frozenset[str]:
    return frozenset(spec.split())


_CUE_SEP = str.maketrans({c: " " for c in ".,;:?!()[]{}\"'/=|-"})
_EXC_V, _EXC_TN, _EXC_BAD = _w("qua vuot"), _w("tran nguong"), _w("phat dich can")
_EXC_P, _EXC_MUC_OK = _p("gioi han|han muc"), _w("cho toi quy tran gioi han")
_EXC_EW_CTX = _w("vi ewallet v76 dieu giao phieu hoa bien chung receipt")
_EN_EXC_V, _EN_EXC_N = _w("exceed exceeds exceeded over"), _w("limit ceiling")
_EN_PEN, _TG, _BAD_TD = _w("penalty fine"), _w("tang giam"), _w("ten dia tru thuong giay")
_TD_P, _PT_P = _p("thay doi"), _p("phan tram")
_CMP_W = _w(
    "change changed changes delta diff difference growth increase increased "
    "decrease decreased grew dropped rose fell mom qoq higher lower"
)
_CMP_P = _p(
    "bien dong|bien thien|bien doi|chenh lech|tang them|tang len|tang bao|tang may|giam di|"
    "giam bot|giam xuong|giam bao|giam may|sut giam|muc tang|muc giam|chenh nhau|lech nhau|"
    "chenh bao|lech bao|do lech|muc lech|do chenh|muc chenh|khac biet|khac nhau|hieu so|cao hon|"
    "thap hon|nhieu hon|it hon|vuot hon|kem hon|hon kem|co tang|co giam|le tang|le giam|"
    "tram tang|tram giam"
)
_NUM_W, _TL_P = _w("khong mot hai ba bon nam sau bay tam chin muoi"), _p("ti le|ti trong")
_RAT_W = _w("so chiem chia tinh lay ratio share proportion percentage percent")
_RAT_EN, _REV_P = _w("percentage ratio proportion share"), _p("doanh thu|doanh so")
_TL_BAD = _p("ti le phat|ti le muc|so voi to")
_RAT_P = _p(
    "doi chieu|ti le|ti trong|ty le|ty trong|voi doanh|tren doanh|trong doanh|cua doanh|"
    "voi tong|tren tong|trong tong|cua tong|voi revenue|of revenue|against revenue"
)


def has_exceed_limit_cue(folded: str) -> bool:
    ts = folded.translate(_CUE_SEP).split()
    n, tset = len(ts), set(ts)
    for i, t in enumerate(ts):
        if t in _EXC_V and i + 1 < n:
            nx, nx2 = ts[i + 1], (ts[i + 2] if i + 2 < n else "")
            m_num = nx2 == "thang" and i + 3 < n and ts[i + 3].isdigit()
            ok_m = nx == "muc" and nx2 not in _EXC_BAD and (
                nx2 in _EXC_MUC_OK or (bool(tset & _EXC_EW_CTX) and not m_num)
            )  # fmt: skip
            if (nx, nx2) in _EXC_P or (nx in _EXC_TN and nx2 != "phat") or ok_m:
                return True
    en_cap = any(ts[i] == "cap" and (not i or ts[i - 1] not in _EN_PEN) for i in range(n))
    return bool(tset & _EN_EXC_V) and bool((tset & _EN_EXC_N) or en_cap)


def has_compare_change_cue(folded: str) -> bool:
    ts = folded.translate(_CUE_SEP).split()
    tset, ps = set(ts), set(zip(ts, ts[1:], strict=False))
    return bool((tset & _CMP_W) or (_TG <= tset) or (ps & _CMP_P)) or any(
        (ts[i], ts[i + 1]) in _TD_P and (i + 2 >= len(ts) or ts[i + 2] not in _BAD_TD)
        for i in range(len(ts) - 1)
    )


def has_ratio_pct_ask(folded: str) -> bool:
    ts = folded.translate(_CUE_SEP).split()
    tset, ps = set(ts), set(zip(ts, ts[1:], strict=False))
    if not (((ps & _REV_P) or "revenue" in tset) and ((tset & _RAT_W) or (ps & _RAT_P))):
        return False
    pct = any(c == "%" and not folded[:i].rstrip()[-1:].isdigit() for i, c in enumerate(folded))
    if pct or (tset & _RAT_EN) or any(
        (t == "percent" or (t, ts[i + 1] if i + 1 < len(ts) else "") in _PT_P)
        and not (pv := ts[i - 1] if i > 0 else "")[-1:].isdigit() and pv not in _NUM_W
        for i, t in enumerate(ts)
    ):  # fmt: skip
        return True
    return bool(ps & _TL_P) and not (set(zip(ts, ts[1:], ts[2:], strict=False)) & _TL_BAD)
