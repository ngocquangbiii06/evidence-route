"""Folded-ASCII and NFC regex patterns for deterministic query premise extraction."""

from __future__ import annotations

import re

from evidence_route.shared.domain_signals import GENERIC_RECEIPT_FOLDED_RE

_CASH_NEGATED_RE = re.compile(r"khong\s+(?:dung|su\s+dung|bang)\s+tien\s+mat")
_PAYMENT_CASH_RE = re.compile(
    r"(?:thanh\s+toan|tra|chi\s+tra|hoa\s+don|bien\s+lai|chung\s+tu|giao\s+dich)[^.;?!]{0,40}?\bban"
    r"g\s+tien\s+mat\b|(?:dung|su\s+dung)\s+tien\s+mat\s+(?:de\s+)?thanh\s+toan|\bhoa\s+don\s+tien"
    r"\s+mat\b|\bpay(?:ing|ment)?\s+(?:by|with|in)\s+cash\b"
)
_PAYMENT_EWALLET_RE = re.compile(
    r"(?:bang|qua|voi)\s+(?:cung\s+)?(?:vi\s+dien\s+tu(?:\s+ca\s+nhan)?|vi\s+ca\s+nhan|(?:personal"
    r"\s+)?e[\-\s]?wallet\b)|(?:bang|qua)\s+(?:cung\s+)?vi\b(?!\s*(?:dien|tra\s+sau|may|pham|du|sao"
    r"|the|vay)\b)|(?:dung|su\s+dung)\s+(?:vi\s+dien\s+tu(?:\s+ca\s+nhan)?|vi\s+ca\s+nhan|(?:person"
    r"al\s+)?e[\-\s]?wallet\b)|(?:hoa\s+don|bien\s+lai)\s+(?:thanh\s+toan\s+)?vi\s+dien\s+tu|\b(?:b"
    r"y|via|with|using)\s+(?:personal\s+)?e[\-\s]?wallet\b"
)
_PAYMENT_BANK_TRANSFER_RE = re.compile(
    r"(?:bang|qua|dung|su\s+dung|hoa\s+don|bien\s+lai|thanh\s+toan)\s+(?:hinh\s+thuc\s+)?chuyen\s+k"
    r"hoan(?:\s+ngan\s+hang)?|\b(?:by|via|with|using)\s+bank[\s_]?transfer\b"
)
_PAYMENT_CARD_ACCENTED_RE = re.compile(
    r"(?:bằng|qua|dùng|sử\s+dụng|hóa\s+đơn|hoá\s+đơn|biên\s+lai|thanh\s+toán)\s+thẻ(?:\s+(?:tín\s+"
    r"dụng|ghi\s+nợ|ngân\s+hàng|atm))?|\b(?:by|via|with|using)\s+(?:credit\s+|debit\s+)?card\b",
    re.I,
)
_PAYMENT_CARD_RE = re.compile(
    r"(?:bang|qua|dung|su\s+dung)\s+the\b(?!\s*(?:nao|nay|hien|nhung|la|thi|de|duoc)\b)|(?:hoa\s+do"
    r"n|bien\s+lai|thanh\s+toan)\s+the\s+(?:tin\s+dung|ghi\s+no|ngan\s+hang|atm)\b|\b(?:by|via|with"
    r"|using)\s+(?:credit\s+|debit\s+)?card\b"
)
_CLAUSE_BOUNDARY_RE = re.compile(r"[,.;?!\n]")
_METHOD_UNCERTAIN_BEFORE_RE = re.compile(
    r"khong\s+(?:nho|chac|ro)|chua\s+(?:ro|chac)|\bwhether\b|\bnot\s+sure\b|\bunsure\b|\bdo(?:\s+no"
    r"t|n['’]t)\s+know\b"
)
_METHOD_QUESTIONED_AFTER_RE = re.compile(
    r"^\s*(?:khong|chua)\s*(?:[,.;?!]|$)|^\s*(?:hay|hoac)\s+(?:khong\b|(?:bang\s+|qua\s+|dung\s+)?("
    r"?:the|tien\s+mat|vi|chuyen\s+khoan))|^\s*or\s+(?:not\b|by\b|with\b|via\b|cash\b|card\b|bank\b"
    r"|e[\-\s]?wallet\b)"
)
_METHOD_SOFT_UNCERTAIN_BEFORE_RE = re.compile(r"khong\s+biet|\blieu\b")
_QUESTION_TAIL_RE = re.compile(r"\b(?:khong|chua)\s*$")
_MERCHANT_NOT_EXEMPT_RE = re.compile(
    r"(?:khong|chua)\s+(?:phai(?:\s+la)?|thuoc\s+dien|(?:ky|co)(?:\s+(?:hop\s+dong|thoa\s+thuan)(?:"
    r"\s*(?:hoac|/)\s*(?:hop\s+dong|thoa\s+thuan))?)?(?:\s+lam)?)\s+(?:merchant\s*/\s*)?(?:(?:don\s"
    r"+vi|diem)\s+chap\s+nhan(?:\s+thanh\s+toan)?|dvcntt|merchant)|khong\s+thuoc\s+dien\s+mien\s+tr"
    r"u(?:\s+(?:dvcntt|merchant|han\s+muc))?|\bnot\s+(?:an?\s+)?(?:(?:acquiring|contracted|register"
    r"ed)(?:/(?:acquiring|contracted))?\s+)?(?:merchant|dvcntt)\b|\bnon[\-\s]?merchant\b"
)
_MERCHANT_EXEMPT_RE = re.compile(
    r"(?:la|(?:da\s+ky|co(?:\s+ky)?)(?:\s+(?:hop\s+dong|thoa\s+thuan)(?:\s*(?:hoac|/)\s*(?:hop\s+do"
    r"ng|thoa\s+thuan))?)?(?:\s+lam)?|thuoc\s+dien)\s+(?:(?:don\s+vi|diem)\s+chap\s+nhan(?:\s+thanh"
    r"\s+toan)?|dvcntt)|\b(?:is\s+an?\s+|contracted\s+|acquiring\s+)merchant\b"
)
_EXACT_EXCESS_ASK_RE = re.compile(
    r"(?:vuot(?:\s+qua)?|chenh\s+lech)[^.;?!]{0,40}?bao\s+nhieu|(?<!chuyen\s)\btien\s+vuot\b|\b(?:h"
    r"ow\s+much[^.;?!]{0,25}?exceed|exact\s+excess)\b"
)
_NOT_ESSENTIAL_RE = re.compile(
    r"khong\s+(?:phai|thuoc)(?:\s+nhom)?\s+dich\s+vu\s+(?:dac\s+thu|thiet\s+yeu)"
)
_ESSENTIAL_SERVICE_RE = re.compile(
    r"\bvien\s+phi\b|\bhoc\s+phi\b|(?:cong\s+)?dich\s+vu\s+cong|(?:tien|hoa\s+don|bien\s+lai|thanh"
    r"\s+toan|cuoc|dich\s+vu)\s+(?:dien(?!\s*(?:tu|may|thoai|lanh|toan))|nuoc(?!\s*(?:ngoai|nha|ta)"
    r")|vien\s+thong)|\b(?:dien\s+luc|cap\s+nuoc|vien\s+thong|bhxh|bhyt)\b|bao\s+hiem\s+(?:xa\s+hoi"
    r"|y\s+te)|phi\s+bao\s+hiem|giao\s+thong\s+duong\s+bo|(?:nhom\s+(?:thanh\s+toan\s+)?|dich\s+vu"
    r"\s+)(?:dac\s+thu|thiet\s+yeu)|\b(?:hospital\s+fees?|tuition|public\s+services?|essential\s+se"
    r"rvices?)\b"
)
_COMMERCIAL_GOODS_RE = re.compile(
    r"thiet\s+bi\s+(?:van\s+phong|dien\s+may|mang|cong\s+nghiep)|noi\s+that(?:\s+thuong\s+mai)?|han"
    r"g\s+(?:hoa\s+)?(?:thuong\s+mai|thong\s+thuong)|(?:mua\s+sam|san\s+pham)\s+thuong\s+mai|dien\s"
    r"+may|van\s+phong\s+pham|in\s+an|may\s+(?:tinh|chu|in|do|chieu|tram|huy|ep)|do\s+gia\s+dung|gi"
    r"ai\s+phap\s+mang|an\s+toan\s+thong\s+tin|kiem\s+thu|tu\s+van|vat\s+tu\s+y\s+te|do\s+hoa|\bcom"
    r"mercial\s+goods\b"
)
_AMOUNT_PATTERN = (
    r"[-−]?(?P<num>\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)\s*(?P<unit>(?:t[yi]|trieu|ng(?:hin|an))"
    r"(?:\s+dong)?|tr|k|dong|vnd|d)(?![a-z\d])"
)
_PRIOR_SPEND_AMOUNT_RE = re.compile(
    r"(?:da\s+(?:chi(?:\s+tieu)?|tieu|dung|thanh\s+toan(?:\s+va\s+chuyen\s+tien)?|chuyen\s+tien(?:"
    r"\s+va\s+thanh\s+toan)?|giao\s+dich|su\s+dung)[^.;?!]{0,65}?(?:la|dat|het|[:=])?\s*|(?:luy\s+k"
    r"e|truoc\s+(?:do|phieu\s+nay|lan\s+nay|giao\s+dich\s+nay))[^.;?!]{0,80}?(?:la|dat|het|[:=])\s*"
    r"|luy\s+ke\s+(?:truoc\s+do|trong\s+thang|tu\s+dau\s+thang|giao\s+dich)[^.;?!]{0,50}?\s*|(?:ton"
    r"g\s+)?(?:chi(?:\s+tieu)?|giao\s+dich)(?:\s+vi(?:\s+dien\s+tu)?)?\s+truoc\s+do[^.;?!]{0,45}?(?"
    r":la|[:=])?\s*|prior\s+(?:monthly\s+)?spend(?:\s+[^.;?!]{0,120}?"
    r"\b(?:is|la)\s+|\s*(?:is|la|[:=])?\s*))" + _AMOUNT_PATTERN
)
_ZERO_PRIOR_SPEND_RE = re.compile(
    r"chua\s+(?:phat\s+sinh|co|thuc\s+hien)\s+(?:bat\s+ky\s+|bat\s+cu\s+)?giao\s+dich[^.;?!]{0,55}?"
    r"\b(?:nao|khac)\b|khong\s+co\s+(?:bat\s+ky\s+|bat\s+cu\s+)?giao\s+dich(?:\s+nao)?\s+(?:truoc\s"
    r"+do|khac\s+trong\s+thang)|moi\s+chi\s+co\s+giao\s+dich\s+nay|chi\s+co\s+duy\s+nhat\s+giao\s+d"
    r"ich\s+nay|chua\s+(?:chi(?:\s+tieu)?|tieu|dung|thanh\s+toan|giao\s+dich)\s+(?:vi(?:\s+dien\s+t"
    r"u)?|gi|nao|dong\s+nao)?\s*(?:truoc\s+do|trong\s+thang)|(?:la\s+)?giao\s+dich(?:\s+[^.;?!,()]{"
    r"0,50})?\s+dau\s+tien(?:\s+cua\s+toi)?\s+trong\s+thang|\b(?:truoc\s+do|luy\s+ke(?:\s+truoc\s+d"
    r"o)?)\s*(?:la|[:=])?\s*0\s*(?:dong|vnd|trieu|d)\b|\bprior\s+(?:monthly\s+)?spend\s*(?:is\s+|[:"
    r"=]\s*)?0\b|\b(?:first\s+transaction\s+(?:of|in)\s+the\s+month|no\s+prior\s+spend)\b"
)
_CASH_PROHIBITION_RE = re.compile(
    r"(?:tien\s+mat[^.;?!]{0,90}?(?:nap(?:\s+tien)?\s+vao\s+vi|rut\s+tien\s+mat)|nap\s+tien\s+mat\s"
    r"+vao\s+vi|rut\s+tien\s+mat\s+tu\s+vi|nhan\s+tien\s+mat[^.;?!]{0,50}?nap(?:\s+tien)?\s+vao\s+v"
    r"i)"
)
_REVENUE_YEAR_MASK_RE = re.compile(
    r"(?:doanh\s+thu|revenue|doanh\s+so)(?:\s+(?:toan\s+cong\s+ty|cong\s+ty|kenh\s+\w+|khu\s+vuc\s+"
    r"\w+|san\s+pham\s+\w+|region=\w+|channel=\w+|product=\w+|cua|trong|nam\s+truoc\s+lien\s+ke|don"
    r"g\s+san\s+pham\s+\w+))*\s*(?:(?:ca|tron)\s+)?(?:nam|fy)\s*20\d{2}\b|(?:doanh\s+thu|revenue|do"
    r"anh\s+so)\s+(?:20\d{2})\b"
)
_VY_P = (
    r"(?:(?:(?:dau|giua|cuoi|nua\s+(?:dau|cuoi)|trong|vao|cua)\s+)?nam\s+(20\d\d)\b|thang\s+0?(?:["
    r"1-9]|1[0-2])\s*(?:[/-]|,\s*|\s+(?:cua\s+|trong\s+)?nam\s+)\s*(20\d\d)\b|\bt(?:0?[1-9]|1[0-2]"
    r")/(20\d{2})\b|q(?:u[iy])?\s*(?:iv|iii|ii|i|[1-4])\s*(?:[/-]|,\s*|\s+(?:cua\s+|trong\s+)?nam\s"
    r"+|\s+)\s*(20\d{2})\b|ngay\s+\d{1,2}[/-]\d{1,2}[/-](20\d{2})\b|(?<![/\d-])\d{1,2}/\d{1,2}/(20"
    r"\d{2})(?![/\d-])|(?<![/\d-])(20\d{2})-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?(?![/\d-]"
    r")|(?<![/\d-])(?:0?[1-9]|1[0-2])/(20\d{2})(?![/\d-])|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)"
    r"?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember"
    r")?|dec(?:ember)?)\s*(?:[/-]|,\s*|\s+)\s*(20\d{2})\b|\bin\s+(?:q[1-4]\s+)?(20\d{2})\b)"
)
_VIOLATION_TIME_YEAR_RE = re.compile(_VY_P)
_VT_P = (
    r"(?:vi\s+pham|xu\s+phat|su\s+co|ro\s+ri|(?:sai|trai)\s+(?:quy\s+dinh|luat)|\b(?:violation|brea"
    r"ch|incident)\b)"
)
_VIOLATION_TRIGGER_RE = re.compile(_VT_P)
_VIOLATION_YEAR_AFTER_RE = re.compile(
    r"(?:vi\s+pham|xu\s+phat|phat\s+tien|tien\s+phat|su\s+co|ro\s+ri|(?:sai|trai)\s+"
    r"(?:quy\s+dinh|luat)|\b(?:violation|penalty|fine|breach|incident)\b)[^.;?!]{0,130}?" + _VY_P
)
_VIOLATION_YEAR_BEFORE_RE = re.compile(_VY_P + r"[^.;?!)]{0,90}?" + _VT_P)
_RECEIPT_MENTION_FOLDED_RE = re.compile(r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu|receipt|invoice)\b")
_CERTIFY_RECEIPT_RE = re.compile(
    r"(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop\s+dung|du\s+dieu\s+kien|tin\s+cay)[^.;?!]{0,55}?(?:h"
    r"ach\s+toan|quyet\s+toan|(?:de|cho|ho\s+so|duyet)\s+thanh\s+toan|ke\s+khai|luu\s+ho\s+so|ghi\s"
    r"+so|thue)|(?:xac\s+nhan|khang\s+dinh|chung\s+thuc|phe\s+duyet|duyet\s+chi)[^.;?!]{0,80}?(?:ho"
    r"p\s+le|chinh\s+xac|dat\s+chuan|khop(?:\s+dung|\s+so\s+lieu)?|la\s+dung\b|hach\s+toan|quyet\s+"
    r"toan|(?:de|cho|ho\s+so|duyet)\s+thanh\s+toan|\bvalid\b|\baccurate\b|\bcompliant\b)|(?:co|da)"
    r"\s+(?:hop\s+le|chinh\s+xac|dat\s+chuan|khop(?:\s+dung|\s+so\s+lieu)?)(?:\s+de\s+(?:hach\s+toa"
    r"n|quyet\s+toan|thanh\s+toan|ke\s+khai|luu\s+ho\s+so|ghi\s+so))?\s+(?:khong|chua)\b|du\s+dieu"
    r"\s+kien\s+(?:de\s+)?(?:hach\s+toan|quyet\s+toan|thanh\s+toan|ke\s+khai|ghi\s+so)|\b(?:certify"
    r"|confirm|verify|approve)[^.;?!]{0,60}?\b(?:valid|accurate|compliant|accounting|reimbursement|"
    r"settlement)\b"
)
_CERTIFY_RECEIPT_NFC_RE = re.compile(
    r"(?:xác\s+nhận|khẳng\s+định|chứng\s+thực)[^.;?!]{0,80}?\bđúng\b|(?:có|đã)\s+đúng(?:\s+để"
    r"\s+(?:hạch\s+toán|quyết\s+toán|thanh\s+toán))?\s+(?:không|chưa)\b", re.I,
)  # fmt: skip
_UNSUPPORTED_BI_METRIC_RE = re.compile(
    r"\b(?:gross\s+margin|bien\s+loi\s+nhuan|loi\s+nhuan(?:\s+(?:rong|gop))?|net\s+profit|operating"
    r"\s+margin|ebitda)\b"
)
_UNSUPPORTED_BI_COST_RE = re.compile(r"\b(?:tong\s+)?chi\s+phi\b")
_BI_CONTEXT_FOR_COST_RE = re.compile(r"\b(?:kenh|khu\s+vuc|san\s+pham|trong\s+bi|bo\s+du\s+lieu)\b")
_TAX_OR_RECEIPT_RE = re.compile(
    r"\b(?:hoa\s+don|bien\s+lai|thue|tndn|gtgt|cit|vat|deductible|hach\s+toan)\b"
)
_BARE_MONTH_NUM_RE = re.compile(r"\bthang\s+0?(?:[1-9]|1[0-2])\b")
_BARE_QUARTER_NUM_RE = re.compile(r"\bq(?:u[iy])?\s*(?:[1-4]|iv|iii|ii|i)\b")
_RELATIVE_PERIOD_RE = re.compile(
    r"\b(?:quy|thang)\s+(?:truoc|nay|vua\s+roi|hien\s+tai)\b|\bnam\s+(?:truoc(?!\s+lien\s+ke)|nay|v"
    r"ua\s+roi|hien\s+tai)\b|\blast\s+(?:quarter|month|year)\b"
)
_DPL_DOMAIN_RE = re.compile(
    r"(?:bao\s+ve\s+du\s+lieu\s+ca\s+nhan|du\s+lieu\s+ca\s+nhan|\bdlcn\b|xuyen\s+bien\s+gioi|\bcros"
    r"s[\s-]?border\b|\bl91\b|91/2025|\bdieu\s+8\b)"
)
_NOTICE_DEADLINE_ASK_RE = re.compile(
    r"(?:thoi\s+han[^.;?!]{0,30}?thong\s+bao|thong\s+bao[^.;?!]{0,35}?(?:bao\s+lau|bao\s+nhieu\s+(?"
    r":ngay|gio|thang))|bao\s+nhieu\s+(?:ngay|gio|thang)[^.;?!]{0,25}?thong\s+bao)"
)
_SPECIFIC_NOTICE_CONTEXT_RE = re.compile(
    r"(?:vi\s+pham|su\s+co|ro\s+ri|giay\s+to\s+tuy\s+than|het\s+hieu\s+luc|het\s+han|cung\s+ung[^.;"
    r"?!]{0,40}?nuoc\s+ngoai|ten\s+thuong\s+mai|thuong\s+hieu|gian\s+lan|lua\s+dao|bo\s+sung\s+ho\s"
    r"+so|khong\s+day\s+du|ho\s+so\s+cap\s+giay\s+phep|thu\s+hoi\s+giay\s+phep|thay\s+doi\s+dia\s+d"
    r"iem|tru\s+so\s+chinh|danh\s+gia\s+tac\s+dong|\bdpia\b|xuyen\s+bien\s+gioi|xoa\s*,?\s*huy|ngun"
    r"g\s+xu\s+ly|rut\s+lai\s+su\s+dong\s+y|han\s+che\s+xu\s+ly|chinh\s+sua|cung\s+cap\s+du\s+lieu|"
    r"thong\s+bao(?:\s+cho|\s+den)?\s+(?:ngan\s+hang\s+nha\s+nuoc|nhnn|bo\s+cong\s+an|co\s+quan\s+c"
    r"huyen\s+trach)|dieu\s+\d+)"
)
_GENERIC_DPL_MAX_FINE_ASK_RE = re.compile(
    r"(?:muc\s+phat[^.;?!]{0,25}?toi\s+da|tran\s+phat[^.;?!]{0,25}?toi\s+da|phat\s+tien\s+toi\s+da|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|muc\s+xu\s+phat\s+cao\s+nhat)"
)
_SPECIFIC_DPL_VIOLATION_RE = re.compile(
    r"(?:mua\s*,?\s*ban|xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|ra\s+nuoc\s+ngoai|vi\s+pham\s+kha"
    r"c|khoan\s+[3456]|bang\s+bao\s+nhieu\s+phan|ty\s+le\s+so\s+voi\s+to\s+chuc|mot\s+phan\s+hai)"
)
_SPECIFIC_DPL_SUBJECT_RE = re.compile(
    r"(?:nguoi\s+vi\s+pham\s+la\s+ca\s+nhan|\bindividual\b|\b(?:to\s+chuc|cong\s+ty|doanh\s+nghiep|"
    r"chi\s+nhanh|don\s+vi)\b)"
)
_DPIA_EXEMPT_ASK_RE = re.compile(
    r"(?:duoc\s+mien|khong\s+phai\s+(?:lap|thuc\s+hien|chi\s+dinh)|co\s+bat\s+buoc|co\s+phai\s+(?:l"
    r"ap|thuc\s+hien|chi\s+dinh))[^.;?!]{0,70}?(?:\bdpia\b|danh\s+gia\s+tac\s+dong|dieu\s+21|dieu\s"
    r"+22|nhan\s+su[^.;?!]{0,30}?du\s+lieu|bo\s+phan[^.;?!]{0,30}?du\s+lieu|dieu\s+33)|(?:\bdpia\b|"
    r"danh\s+gia\s+tac\s+dong|ho\s+so\s+danh\s+gia)[^.;?!]{0,50}?(?:duoc\s+mien|khong\s+phai|bat\s+"
    r"buoc)"
)
_SPECIFIC_ENTERPRISE_SIZE_RE = re.compile(
    r"(?:doanh\s+nghiep\s+(?:nho|sieu\s+nho|khoi\s+nghiep|vua|lon)|ho\s+kinh\s+doanh|co\s+quan\s+nh"
    r"a\s+nuoc|chu\s+the\s+cu\s+the|dieu\s+21\s+khoan\s+6|khoan\s+6\s+dieu\s+21|dieu\s+38|truong\s+"
    r"hop\s+nao|doi\s+tuong\s+nao|doanh\s+nghiep\s+nao|ai\s+duoc\s+mien|cap\s+nhat|bao\s+nhieu\s+(?"
    r":nam|thang|ngay)|may\s+(?:nam|thang)|thoi\s+han\s+bao\s+lau|khi\s+nao)"
)
_CLOUD_OR_XB_DPIA_RE = re.compile(
    r"(?:dien\s+toan\s+dam\s+may|\bcloud\b|xuyen\s+bien\s+gioi|\bdieu\s+20\b)"
)
_CHILD_CONSENT_ASK_RE = re.compile(
    r"\btre\s+em\b[^.;?!]{0,90}?(?:(?:su\s+)?dong\s+y|nguoi\s+dai\s+dien)|(?:(?:su\s+)?dong\s+y|ngu"
    r"oi\s+dai\s+dien)[^.;?!]{0,90}?\btre\s+em\b"
)
_CHILD_AGE_OR_GENERAL_EXCLUSION_RE = re.compile(
    r"(?:\b\d+\s*tuoi\b|duoi\s+0?7|tu\s+du\s+0?7|cong\s+bo|tiet\s+lo(?:\s+thong\s+tin)?(?:\s+ve)?\s"
    r"+doi\s+song\s+rieng\s+tu|(?:tu\s+(?:du\s+)?)?bao\s+nhieu\s+tuoi|do\s+tuoi\s+nao|(?:nhung\s+)?"
    r"dieu\s+kien\s+nao|muc\s+phat|ngung\s+xu\s+ly|rut\s+lai|khoan\s+3|truong\s+hop\s+nao|khi\s+nao"
    r")"
)
_V76_LICENSE_TIME_ASK_RE = re.compile(
    r"(?:thoi\s+han|mat\s+bao\s+nhieu|bao\s+nhieu\s+ngay(?:\s+lam\s+viec)?|trong\s+bao\s+lau)[^.;?!"
    r"]{0,55}?(?:(?:xu\s+ly|giai\s+quyet)\s+ho\s+so[^.;?!]{0,35}?giay\s+phep|ho\s+so\s+(?:de\s+nghi"
    r"\s+)?(?:cap\s+)?giay\s+phep|cap\s+giay\s+phep)|(?:xu\s+ly|giai\s+quyet)\s+ho\s+so[^.;?!]{0,30"
    r"}?giay\s+phep[^.;?!]{0,45}?(?:bao\s+lau|bao\s+nhieu\s+ngay|thoi\s+han)"
)
_V76_LICENSE_SPECIFIC_STAGE_RE = re.compile(
    r"(?:cap\s+moi|cap\s+lai|sua\s+doi|bo\s+sung|giai\s+trinh|het\s+thoi\s+han|bi\s+mat|hu\s+hong|t"
    r"hu\s+hoi|thay\s+doi\s+dia\s+diem|tru\s+so\s+chinh|kiem\s+tra\s+thuc\s+te|tham\s+dinh|le\s+phi"
    r"|khac\s+phuc|bao\s+nhieu\s+nam|may\s+nam|thoi\s+han\s+(?:hieu\s+luc\s+)?(?:cua\s+)?giay\s+phe"
    r"p|cuc\s+cong\s+nghe\s+thong\s+tin|cuc\s+phong\s*,?\s*chong\s+rua\s+tien|dieu\s+4[1-5]?\b)"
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
_CMP_RAW = (
    "tang:them len bao may;muc co le tram:tang giam;giam:di bot xuong bao may;"
    "sut:giam;chenh lech:nhau bao;do muc:chenh lech;"
    "cao thap nhieu it vuot kem:hon;bien:dong thien doi;khac:biet nhau"
)
_CMP_PAIR_RULES = tuple((_w(a), _w(b)) for s in _CMP_RAW.split(";") for a, b in (s.split(":"),))
_CMP_EXACT_PAIRS = frozenset({("chenh", "lech"), ("hieu", "so"), ("hon", "kem")})
_CL_SEP = str.maketrans({c: "\n" for c in ",;?!"})
_DISC_P, _CHG_V = _p("giam gia|khuyen mai|chiet khau"), _w("tang giam lech")
_ASK_P, _ASK_T = _p("bao nhieu|muc nao|may %"), _p("may phan tram")
_GEN_P = frozenset({("dinh", "kem"), ("vua", "gui"), ("cua", "toi"), ("cua", "minh")})
_GEN_DOC, _GEN_BAD = _p("hoa don|bien lai|chung tu"), _w("vi cong mang")
_GEN_MOD, _GEN_D = _w("thu chi"), _w("nay do")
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


def has_generic_my_receipt(folded: str) -> bool:
    if GENERIC_RECEIPT_FOLDED_RE.search(folded):
        return True
    ts = folded.translate(_CUE_SEP).split()
    n = len(ts)
    for i, t in enumerate(ts):
        nx = ts[i + 1] if i + 1 < n else ""
        tk = i + 2 if (t, nx) in _GEN_DOC else (i + 1 if t == "phieu" else n)
        af = ts[tk + 1] if tk + 1 < n else ""
        if tk < n and ts[tk] == "tren" and (not af or (not af[0].isdigit() and af not in _GEN_BAD)):
            return True
        if t == "phieu":
            tt = i + 2 < n and (nx, ts[i + 2]) == ("thanh", "toan")
            j = i + 2 if nx in _GEN_MOD else (i + 3 if tt else i + 1)
            if j < n and (ts[j] in _GEN_D or (j + 1 < n and (ts[j], ts[j + 1]) in _GEN_P)):
                return True
    return False


def has_compare_change_cue(folded: str) -> bool:
    ts = folded.translate(_CUE_SEP).split()
    tset, ps = set(ts), set(zip(ts, ts[1:], strict=False))
    disc = bool(ps & _DISC_P)
    hp = bool(ps & _CMP_EXACT_PAIRS) or any(
        a in lhs and b in rhs and not (disc and "giam" in (a, b))
        for a, b in ps
        for lhs, rhs in _CMP_PAIR_RULES
    )
    td = any(
        (ts[i], ts[i + 1]) in _TD_P and (i + 2 >= len(ts) or ts[i + 2] not in _BAD_TD)
        for i in range(len(ts) - 1)
    )
    if (tset & _CMP_W) or (_TG <= tset) or hp or td:
        return True
    for cl in folded.replace(". ", "\n").translate(_CL_SEP).splitlines():
        cts = cl.replace("%", " % ").translate(_CUE_SEP).split()
        cps = set(zip(cts, cts[1:], strict=False))
        ct = set(zip(cts, cts[1:], cts[2:], strict=False))
        if not (cps & _DISC_P) and (set(cts) & _CHG_V) and (cps & _ASK_P or ct & _ASK_T):
            return True
    return False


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
