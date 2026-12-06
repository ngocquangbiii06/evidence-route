"""Shared domain-signal regular expressions and pure query classification helpers."""

from __future__ import annotations

import re

RECEIPT_ID_RE = re.compile(r"\br[0-9]{4}\b", re.IGNORECASE)
RECEIPT_KEYWORD_RE = re.compile(
    r"(?:hóa\s+đơn|hoá\s+đơn|biên\s+lai|chứng\s+từ|\breceipt\b|\breceipt_get\b)",
    re.IGNORECASE,
)
RECEIPT_KEYWORD_FOLDED_RE = re.compile(
    r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu|receipt|receipt_get)\b"
)
GENERIC_RECEIPT_FOLDED_RE = re.compile(
    r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu)\s+"
    r"(?:cua\s+toi|toi\s+(?:gui|dinh|tai)\s+(?:kem|len)|(?:duoc\s+)?dinh\s+kem|"
    r"nay|vua\s+gui|tai\s+len|ban\s+vua\s+gui|vua\s+tai\s+len)\b|"
    r"\b(?:hoa\s+don|bien\s+lai|chung\s+tu)\b[^.;?!]{0,40}"
    r"(?:\b(?:cua\s+toi|dinh\s+kem|toi\s+(?:gui|dinh)\s+kem|vua\s+gui|tai\s+len|"
    r"ban\s+vua\s+gui)\b|"
    r"(?<!\bhien\s)(?<!\bngay\s)(?<!\bhom\s)(?<!\bnam\s)(?<!\bthang\s)(?<!\bsau\s)\bnay\b)|"
    r"\b(?:my|attached|this|the\s+attached)\s+(?:receipt|invoice)\b|"
    r"\b(?:receipt|invoice)\s+(?:attached|i\s+(?:just\s+)?(?:sent|uploaded|attached))\b"
)
EXPLICIT_TAX_LAW_OOS_FOLDED_RE = re.compile(
    r"(?:thue\s+suat|khau\s+tru|duoc\s+tru|quyet\s+toan|\btndn\b|\btncn\b|\bcit\b|"
    r"8\s*%|10\s*%|\bgtgt\b|thu\s+nhap\s+(?:doanh\s+nghiep|ca\s+nhan)|deductible\s+expense)"
)

CHANNEL_EWALLET_LABEL_FOLDED_RE = re.compile(r"\bkenh\s+(?:thanh\s+toan\s+)?vi\s+dien\s+tu\b")

LEGAL_SIGNAL_FOLDED_RE = re.compile(
    r"(?:\bluat\b|nghi\s+dinh|thong\s+tu|\bv76\b|\bl91\b|76/vbhn|91/2025|"
    r"40/2024|41/2025|22/2026|52/2024|\b13/2023\b|vbhn-nhnn|"
    r"trung\s+gian\s+thanh\s+toan|to\s+chuc\s+cung\s+ung|"
    r"bu\s+tru\s+dien\s+tu|chuyen\s+mach\s+tai\s+chinh|\bky\s+quy\b|"
    r"thu\s+ho\s*,?\s*chi\s+ho|thanh\s+vien\s+quyet\s+toan|"
    r"tai\s+khoan\s+dam\s+bao\s+thanh\s+toan|dam\s+bao\s+thanh\s+toan|"
    r"\bmo\s+vi\b|lien\s+ket\s+vi|the\s+ghi\s+no|can\s+cuoc|\bcccd\b|sinh\s+trac\s+hoc|so\s+du\s+vi|"
    r"han\s+muc|vuot\s+tran|vuot\s+muc\s+toi\s+da|\bover\s+limit\b|\bmonthly\s+limit\b|"
    r"\bwallet\s+limit\b|\bprior\s+spend\b|\be-wallet\b|vi\s+dien\s+tu|"
    r"cong\s+dich\s+vu\s+cong|cong\s+thanh\s+toan\s+dien\s+tu|"
    r"xu\s+phat|muc\s+phat|tran\s+phat|vi\s+pham(?:\s+hanh\s+chinh)?|"
    r"\bmax(?:imum)?\s+(?:fine|penalty)\b|\bpenalty\s+cap\b|"
    r"du\s+lieu\s+ca\s+nhan|du\s+lieu\s+nhay\s+cam|\bpersonal\s+data\b|"
    r"\bsensitive\s+(?:personal\s+)?data\b|\bdlcn\b|"
    r"xuyen\s+bien\s+gioi|\bcross[\s-]?border\b|72\s*gio|"
    r"\bdgtd\b|\bdpia\b|danh\s+gia\s+tac\s+dong|dien\s+toan\s+dam\s+may|\bcloud\b|"
    r"le\s+phi|giay\s+phep|cap\s+lai\s+giay\s+phep|sua\s+doi\s+giay\s+phep|thu\s+hoi\s+giay\s+phep|"
    r"vu\s+thanh\s+toan|cuc\s+cong\s+nghe\s+thong\s+tin|"
    r"cuc\s+phong\s*,?\s*chong\s+rua\s+tien|phong\s*,?\s*chong\s+rua\s+tien|\bso\s+giao\s+dich\b|"
    r"ngan\s+hang\s+nha\s+nuoc|\bnhnn\b|ngan\s+hang\s+hop\s+tac|"
    r"tham\s+dinh|kiem\s+tra\s+thuc\s+te|ngay\s+lam\s+viec|"
    r"giay\s+to\s+tuy\s+than|gian\s+lan|lua\s+dao|"
    r"nuoc\s+ngoai|ten\s+thuong\s+mai|thuong\s+hieu\s+vi|"
    r"quy\s+dinh\s+(?:phap\s+luat|hien\s+hanh|ve\s+vi|chuyen\s+du\s+lieu)|phap\s+luat|"
    r"\bdieu\s+(?:2[0-9]|3[0-9]|\d+)\b|\bkhoan\s+\d+\b|hieu\s+luc|tuan\s+thu|"
    r"don\s+vi\s+chap\s+nhan\s+thanh\s+toan|\bdvcntt\b|"
    r"nap\s+tien(?:\s+mat)?\s+vao\s+vi|rut\s+tien\s+mat\s+tu\s+vi|"
    r"cap\s+tin\s+dung|tra\s+lai(?:\s+tren\s+so\s+du)?|ho\s+so\s+vi|"
    r"thoi\s+han\s+(?:phai\s+)?thong\s+bao|doi\s+song\s+rieng\s+tu|"
    r"nhom\s+(?:thanh\s+toan\s+)?thiet\s+yeu|\bessential\s+services?\b|"
    r"ho\s+kinh\s+doanh|doanh\s+nghiep\s+(?:nho|sieu\s+nho|khoi\s+nghiep)|"
    r"mien\s+(?:lap|thuc\s+hien)|"
    r"su\s+dong\s+y|khong\s+dong\s+y|rut\s+lai\s+su\s+dong\s+y|khong\s+can\s+su\s+dong\s+y|"
    r"su\s+im\s+lang|khong\s+phan\s+hoi|xoa\s*,?\s*huy|\bkhoi\s+phuc\b|khu\s+nhan\s+dang|"
    r"\bma\s+hoa\b|\bchuyen\s+giao\b|\bcong\s+khai\b|"
    r"ben\s+kiem\s+soat|ben\s+xu\s+ly|ben\s+thu\s+ba|chu\s+the\s+du\s+lieu|"
    r"tre\s+em|nguoi\s+(?:bi\s+)?mat(?:\s+hoac\s+han\s+che)?\s+nang\s+luc\s+hanh\s+vi|"
    r"nguoi\s+dai\s+dien\s+theo\s+phap\s+luat|tuyen\s+dung\s+lao\s+dong|nguoi\s+lao\s+dong|"
    r"thong\s+tin\s+suc\s+khoe|kinh\s+doanh\s+bao\s+hiem|\bquang\s+cao\b|mang\s+xa\s+hoi|"
    r"truyen\s+thong\s+truc\s+tuyen|\bcookies\b|khong\s+theo\s+doi|"
    r"nghe\s+len|nghe\s+trom|\bghi\s+am\b|\bghi\s+hinh\b|noi\s+cong\s+cong|"
    r"tri\s+tue\s+nhan\s+tao|chuoi\s+khoi|vu\s+tru\s+ao|du\s+lieu\s+vi\s+tri|"
    r"co\s+quan\s+chuyen\s+trach|bo\s+phan[^.;?!]{0,40}du\s+lieu\s+ca\s+nhan|"
    r"nhan\s+su\s+bao\s+ve\s+du\s+lieu|"
    r"\b(?:data\s+subject|data\s+controller|data\s+processor|biometric|"
    r"data\s+protection\s+officer|dpo|location\s+data|social\s+media|"
    r"artificial\s+intelligence|blockchain|metaverse|withdraw\s+consent|"
    r"payment\s+intermediar\w*|electronic\s+clearing|financial\s+switching|"
    r"settlement\s+member)\b)"
)


def is_receipt_field_lookup(cleaned: str, folded: str) -> bool:
    """Return True when a query asks about a receipt field rather than external tax law."""
    has_receipt_ref = bool(
        GENERIC_RECEIPT_FOLDED_RE.search(folded)
        or (
            RECEIPT_ID_RE.search(cleaned)
            and (RECEIPT_KEYWORD_RE.search(cleaned) or RECEIPT_KEYWORD_FOLDED_RE.search(folded))
        )
    )
    return has_receipt_ref and not EXPLICIT_TAX_LAW_OOS_FOLDED_RE.search(folded)
