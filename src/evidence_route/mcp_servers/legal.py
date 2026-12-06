"""Stdio MCP server and backends for EvidenceRoute legal rule lookup.

Locks every upstream query to ``corpus="legal"`` and enforces pure-rule queries
(rejecting personal-case rulings, receipt IDs, and corpus-override attempts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from evidence_route.contracts import EvidenceItem, LegalPassage, ToolResult

LEGAL_SOURCE_VERSION = "c1d162c675dc02faad87147549777a11f3e5dc70"
LOCKED_CORPUS: Literal["legal"] = "legal"

MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 300
MIN_TOP_K = 1
MAX_TOP_K = 5

_DEFAULT_MIN_SCORE = 0.35
_BM25_K1 = 1.2
_BM25_B = 0.75

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

_SERVER_INSTRUCTIONS = (
    "Read-only legal rule lookup locked to corpus='legal'. Send pure statutory rule "
    "queries only (never personal rulings, receipt IDs, or corpus overrides). Cite "
    "returned EV_RAG_* evidence items verbatim."
)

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

# Official statutory article titles for V76 (76/VBHN-NHNN, 54 articles) and
# L91 (91/2025/QH15, 39 articles), indexed when passage.parent_context is empty
# without mutating passage.quote, passage.ref, passage.parent_context, or source version.
_STATUTORY_ARTICLE_TITLES: dict[tuple[str, str], str] = {
    # V76: Văn bản hợp nhất 76/VBHN-NHNN (Thông tư 40/2024/TT-NHNN sửa đổi, bổ sung)
    ("v76", "1"): "Phạm vi điều chỉnh",
    ("v76", "2"): "Đối tượng áp dụng",
    ("v76", "3"): "Giải thích từ ngữ",
    ("v76", "4"): "Lệ phí cấp Giấy phép",
    ("v76", "5"): "Sử dụng Giấy phép và bổ sung dịch vụ trung gian thanh toán",
    ("v76", "6"): "Phạm vi sử dụng dịch vụ trung gian thanh toán",
    ("v76", "7"): "Đồng tiền thanh toán qua dịch vụ trung gian thanh toán",
    ("v76", "8"): (
        "Hợp đồng hoặc thỏa thuận hợp tác cung ứng dịch vụ trung gian thanh toán "
        "với ngân hàng hợp tác"
    ),
    ("v76", "9"): (
        "Quy trình nội bộ, đảm bảo an toàn, bảo mật và công bố thông tin "
        "trong cung ứng dịch vụ trung gian thanh toán"
    ),
    ("v76", "10"): "Điều kiện tham gia làm thành viên quyết toán của Hệ thống bù trừ điện tử",
    ("v76", "11"): "Thiết lập, điều chỉnh và quản lý hạn mức bù trừ điện tử",
    ("v76", "12"): "Ký quỹ thiết lập hạn mức bù trừ điện tử",
    ("v76", "13"): "Xử lý giao dịch thanh toán qua Hệ thống bù trừ điện tử",
    ("v76", "14"): "Xử lý quyết toán bù trừ điện tử",
    ("v76", "15"): "Cung ứng dịch vụ hỗ trợ thu hộ, chi hộ",
    ("v76", "16"): "Cung ứng dịch vụ cổng thanh toán điện tử",
    ("v76", "17"): "Đối tượng sử dụng ví điện tử",
    ("v76", "18"): "Hồ sơ mở ví điện tử",
    ("v76", "19"): "Thỏa thuận mở và sử dụng ví điện tử",
    ("v76", "20"): "Thông tin về khách hàng mở ví điện tử",
    ("v76", "21"): "Trình tự, thủ tục mở ví điện tử",
    ("v76", "22"): "Mở ví điện tử bằng phương tiện điện tử",
    ("v76", "23"): "Trách nhiệm cập nhật, kiểm tra hồ sơ mở ví điện tử",
    ("v76", "24"): "Liên kết ví điện tử với tài khoản đồng Việt Nam, thẻ ghi nợ",
    ("v76", "25"): "Sử dụng ví điện tử",
    ("v76", "26"): "Hạn mức giao dịch qua ví điện tử",
    (
        "v76",
        "27",
    ): "Đảm bảo khả năng thanh toán đối với dịch vụ ví điện tử và tài khoản đảm bảo thanh toán",
    ("v76", "28"): "Quản lý rủi ro, đảm bảo an toàn, bảo mật trong mở và sử dụng ví điện tử",
    ("v76", "29"): "Điều kiện trước khi cung ứng dịch vụ ví điện tử",
    ("v76", "30"): "Cung cấp thông tin về ví điện tử",
    ("v76", "31"): (
        "Tổ chức nước ngoài cung ứng dịch vụ trung gian thanh toán cho người không cư trú, "
        "người nước ngoài cư trú tại Việt Nam"
    ),
    ("v76", "32"): (
        "Cung ứng dịch vụ trung gian thanh toán cho giao dịch thanh toán hàng hóa, "
        "dịch vụ nước ngoài"
    ),
    (
        "v76",
        "33",
    ): "Quy định nội bộ về phòng, chống rửa tiền và quản lý ngoại hối trong thanh toán quốc tế",
    ("v76", "34"): "Quyền của tổ chức cung ứng dịch vụ trung gian thanh toán",
    ("v76", "35"): (
        "Trách nhiệm của tổ chức cung ứng dịch vụ chuyển mạch tài chính, "
        "chuyển mạch tài chính quốc tế, bù trừ điện tử"
    ),
    ("v76", "36"): (
        "Trách nhiệm của tổ chức cung ứng dịch vụ cổng thanh toán điện tử, "
        "dịch vụ hỗ trợ thu hộ, chi hộ"
    ),
    ("v76", "37"): "Trách nhiệm của tổ chức cung ứng dịch vụ ví điện tử",
    (
        "v76",
        "38",
    ): "Quyền của ngân hàng, chi nhánh ngân hàng nước ngoài, ngân hàng hợp tác, ngân hàng liên kết",
    ("v76", "39"): (
        "Trách nhiệm của ngân hàng, chi nhánh ngân hàng nước ngoài, ngân hàng hợp tác, "
        "ngân hàng liên kết"
    ),
    ("v76", "40"): "Trách nhiệm của thành viên quyết toán tham gia Hệ thống bù trừ điện tử",
    (
        "v76",
        "41",
    ): "Quy trình thẩm định, cấp Giấy phép hoạt động cung ứng dịch vụ trung gian thanh toán",
    ("v76", "42"): "Quy trình cấp lại Giấy phép hoạt động cung ứng dịch vụ trung gian thanh toán",
    (
        "v76",
        "43",
    ): "Quy trình sửa đổi, bổ sung Giấy phép hoạt động cung ứng dịch vụ trung gian thanh toán",
    ("v76", "44"): "Quy trình thu hồi Giấy phép hoạt động cung ứng dịch vụ trung gian thanh toán",
    ("v76", "45"): (
        "Kiểm tra thực tế sau khi được cấp Giấy phép hoạt động cung ứng dịch vụ "
        "trung gian thanh toán"
    ),
    ("v76", "46"): "Trách nhiệm của Vụ Thanh toán",
    ("v76", "47"): "Trách nhiệm của Cục Công nghệ thông tin",
    ("v76", "48"): "Trách nhiệm của Thanh tra Ngân hàng Nhà nước",
    ("v76", "49"): "Cục Phòng, chống rửa tiền",
    ("v76", "50"): "Trách nhiệm của Sở Giao dịch Ngân hàng Nhà nước",
    ("v76", "51"): "Trách nhiệm của Ngân hàng Nhà nước chi nhánh Khu vực",
    ("v76", "52"): "Hiệu lực thi hành",
    ("v76", "53"): "Quy định chuyển tiếp",
    ("v76", "54"): "Tổ chức thực hiện",
    # L91: Luật Bảo vệ dữ liệu cá nhân số 91/2025/QH15
    ("l91", "1"): "Phạm vi điều chỉnh và đối tượng áp dụng",
    ("l91", "2"): "Giải thích từ ngữ",
    ("l91", "3"): "Nguyên tắc bảo vệ dữ liệu cá nhân",
    ("l91", "4"): "Quyền và nghĩa vụ của chủ thể dữ liệu cá nhân",
    ("l91", "5"): "Áp dụng Luật Bảo vệ dữ liệu cá nhân và các luật có liên quan",
    ("l91", "6"): "Hợp tác quốc tế về bảo vệ dữ liệu cá nhân",
    ("l91", "7"): "Các hành vi bị nghiêm cấm về bảo vệ dữ liệu cá nhân",
    ("l91", "8"): "Xử lý vi phạm pháp luật về bảo vệ dữ liệu cá nhân",
    ("l91", "9"): "Sự đồng ý của chủ thể dữ liệu cá nhân",
    ("l91", "10"): "Rút lại sự đồng ý và yêu cầu hạn chế xử lý dữ liệu cá nhân",
    ("l91", "11"): "Thu thập, phân tích, tổng hợp dữ liệu cá nhân",
    ("l91", "12"): "Mã hóa, giải mã dữ liệu cá nhân",
    ("l91", "13"): "Chỉnh sửa dữ liệu cá nhân",
    ("l91", "14"): "Xóa, hủy, khử nhận dạng dữ liệu cá nhân",
    ("l91", "15"): "Cung cấp dữ liệu cá nhân",
    ("l91", "16"): "Công khai dữ liệu cá nhân",
    ("l91", "17"): "Chuyển giao dữ liệu cá nhân",
    ("l91", "18"): "Lưu trữ, khai thác, sử dụng dữ liệu cá nhân",
    ("l91", "19"): "Xử lý dữ liệu cá nhân không cần sự đồng ý của chủ thể dữ liệu cá nhân",
    ("l91", "20"): "Chuyển dữ liệu cá nhân xuyên biên giới",
    ("l91", "21"): "Đánh giá tác động xử lý dữ liệu cá nhân",
    ("l91", "22"): (
        "Cập nhật hồ sơ đánh giá tác động xử lý dữ liệu cá nhân, "
        "hồ sơ đánh giá tác động chuyển dữ liệu cá nhân xuyên biên giới"
    ),
    ("l91", "23"): "Thông báo vi phạm quy định về bảo vệ dữ liệu cá nhân",
    ("l91", "24"): (
        "Bảo vệ dữ liệu cá nhân của trẻ em, người bị mất hoặc hạn chế năng lực hành vi dân sự, "
        "người có khó khăn trong nhận thức, làm chủ hành vi"
    ),
    ("l91", "25"): "Bảo vệ dữ liệu cá nhân trong tuyển dụng, quản lý, sử dụng người lao động",
    (
        "l91",
        "26",
    ): "Bảo vệ dữ liệu cá nhân đối với thông tin sức khỏe và trong hoạt động kinh doanh bảo hiểm",
    (
        "l91",
        "27",
    ): "Bảo vệ dữ liệu cá nhân trong lĩnh vực tài chính, ngân hàng, hoạt động thông tin tín dụng",
    ("l91", "28"): "Bảo vệ dữ liệu cá nhân trong kinh doanh dịch vụ quảng cáo",
    (
        "l91",
        "29",
    ): "Bảo vệ dữ liệu cá nhân đối với các nền tảng mạng xã hội, dịch vụ truyền thông trực tuyến",
    ("l91", "30"): (
        "Bảo vệ dữ liệu cá nhân trong xử lý dữ liệu lớn, trí tuệ nhân tạo, chuỗi khối, "
        "vũ trụ ảo, điện toán đám mây"
    ),
    (
        "l91",
        "31",
    ): "Bảo vệ dữ liệu cá nhân đối với dữ liệu vị trí cá nhân và dữ liệu sinh trắc học",
    ("l91", "32"): (
        "Bảo vệ dữ liệu cá nhân thu được từ hoạt động ghi âm, ghi hình tại nơi công cộng, "
        "hoạt động công cộng"
    ),
    ("l91", "33"): "Lực lượng bảo vệ dữ liệu cá nhân",
    ("l91", "34"): "Tiêu chuẩn, quy chuẩn kỹ thuật về bảo vệ dữ liệu cá nhân",
    ("l91", "35"): "Kiểm tra hoạt động bảo vệ dữ liệu cá nhân",
    ("l91", "36"): "Quản lý nhà nước về bảo vệ dữ liệu cá nhân",
    ("l91", "37"): (
        "Trách nhiệm của bên kiểm soát dữ liệu cá nhân, bên xử lý dữ liệu cá nhân, "
        "bên kiểm soát và xử lý dữ liệu cá nhân"
    ),
    ("l91", "38"): "Hiệu lực thi hành",
    ("l91", "39"): "Điều khoản chuyển tiếp",
}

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

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+")
_COMPOUND_ID_RE = re.compile(r"[a-z0-9]+(?:[/-][a-z0-9]+)+")
_ARTICLE_NUM_RE = re.compile(r"(?:dieu\s+)?(\d+[a-z]?)\b")
_QUERY_ARTICLE_RE = re.compile(r"\bdieu\s+(\d+[a-z]?)\b")
_CLAUSE_NUM_RE = re.compile(r"(?:khoan\s+)?(\d+)\b")
_DIEM_CHAR_RE = re.compile(r"(?:(?:đ|d)iem\s+)?([a-zđ])\b")
_QUERY_DIEM_RE = re.compile(r"(?<![a-z0-9đ])(?:đ|d)iem\s+([a-zđ])(?![a-z0-9đ])")
_REF_ARTICLE_RE = re.compile(r"(điều\s+\d+[a-z]?)", flags=re.IGNORECASE)
_INTRA_ARTICLE_CLAUSE_RE = re.compile(
    r"\b(?:cac\s+)?khoan\s+(\d+(?:\s*(?:,|va)\s*(?:khoan\s+)?\d+)*)\s+dieu\s+nay\b"
)
_STRUCTURAL_REF_TOKENS: frozenset[str] = frozenset({"dieu", "khoan", "diem", "muc", "chuong"})

_RECEIPT_ID_RE = re.compile(r"\br\d{4}\b")
_CORPUS_OVERRIDE_RE = re.compile(
    r"\b(?:vimay|vi\s+may)\b|\bcorpus\s*[:=]\s*['\"]?(?!legal\b)[a-z0-9_-]+['\"]?"
)
_PERSONAL_CASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcua\s+toi\b"),
    re.compile(r"\bhoa\s+don\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\bbien\s+lai\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\bgiao\s+dich\s+(?:cua\s+toi|nay)\b"),
    re.compile(r"\btoi\s+co\s+(?:vuot|duoc|vi\s+pham|bi\s+phat|phai)\b"),
    re.compile(r"\b(?:cong\s+ty|chi\s+nhanh|doanh\s+nghiep|to\s+chuc)\s+(?:cua\s+)?toi\b"),
    re.compile(
        r"\btoi\s+(?:la\s+(?:khach\s+hang|ca\s+nhan)|da\s+chi|da\s+thanh\s+toan|"
        r"chua\s+chi|chua\s+co\s+giao\s+dich|du\s+dinh|tra\s+hoa\s+don)\b"
    ),
    re.compile(r"\bminh\s+(?:thanh\s+toan|da\s+chi|tra\s+hoa\s+don|co\s+vuot|co\s+over)\b"),
    re.compile(
        r"\b(?:my\s+(?:receipt|invoice|transaction|company|branch|wallet)"
        r"|this\s+(?:receipt|invoice|transaction))\b"
    ),
)

_SEARCH_LIST_KEYS = ("hits", "results", "passages", "chunks", "citations", "sources")
_ASK_LIST_KEYS = ("citations", "passages", "hits", "results", "chunks", "sources")


@runtime_checkable
class LegalBackend(Protocol):
    """Async backend interface for retrieving grounded legal passages."""

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]: ...


def _strip_diacritics(text: str) -> str:
    lowered = text.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _fold_keep_d_bar(text: str) -> str:
    lowered = unicodedata.normalize("NFC", text).lower()
    protected = lowered.replace("đ", "\x00")
    decomposed = unicodedata.normalize("NFD", protected)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("\x00", "đ")


def _normalize_vn_accented(word: str) -> str:
    """Canonicalize old vs new Vietnamese tone placement on open syllables (hoá -> hóa)."""
    if len(word) >= 2 and not word.startswith("qu"):
        for old_suffix, new_suffix in _OLD_TONE_SUFFIX_MAP:
            if word.endswith(old_suffix):
                return word[: -len(old_suffix)] + new_suffix
    return word


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _normalize_legal_query(query: str) -> tuple[str, set[str]]:
    """Expand Circular aliases, English terms, and Vietnamese statutory synonyms."""
    text = unicodedata.normalize("NFC", query)
    alias_docs: set[str] = set()
    for pattern, canonical_doc, replacement in _DOC_ALIAS_PATTERNS:
        if pattern.search(text):
            alias_docs.add(canonical_doc)
            text = pattern.sub(replacement, text)

    for pattern, replacement in _EN_QUERY_EXPANSIONS:
        text = pattern.sub(replacement, text)

    folded = _normalize_whitespace(_strip_diacritics(text))
    additions: list[str] = []
    for trigger_re, missing_guard, extra_terms in _VN_SYNONYM_EXPANSIONS:
        if trigger_re.search(text) and missing_guard not in folded:
            additions.append(extra_terms)
            folded = f"{folded} {_strip_diacritics(extra_terms)}"
    if additions:
        text = f"{text} {' '.join(additions)}"

    return _normalize_whitespace(text), alias_docs


def _tokenize_with_accents(text: str) -> tuple[list[str], dict[str, set[str]]]:
    """Tokenize text into folded content tokens plus accented forms keyed by folded token."""
    lowered = unicodedata.normalize("NFC", text).lower()
    raw_words = _WORD_RE.findall(lowered)
    pairs = [(word, _strip_diacritics(word)) for word in raw_words]

    filtered: list[str] = []
    accented_by_folded: dict[str, set[str]] = {}
    idx = 0
    total = len(pairs)
    while idx < total:
        if (
            idx + 2 < total
            and (pairs[idx][1], pairs[idx + 1][1], pairs[idx + 2][1]) in _FILLER_TRIGRAMS
        ):
            idx += 3
            continue
        if idx + 1 < total and (pairs[idx][1], pairs[idx + 1][1]) in _FILLER_BIGRAMS:
            idx += 2
            continue
        raw_word, folded_word = pairs[idx]
        # Strip unaccented "co" only in unambiguous verbal frames (never "co quan").
        if raw_word == "co" and (
            (idx + 2 < total and pairs[idx + 1][1] == "hieu" and pairs[idx + 2][1] == "luc")
            or (idx + 1 < total and pairs[idx + 1][1] in {"vuot", "thuoc", "duoc", "bi"})
        ):
            idx += 1
            continue

        idx += 1
        if raw_word in _ACCENTED_STOPWORDS:
            continue
        norm_accented = _normalize_vn_accented(raw_word)
        for token in _ASCII_TOKEN_RE.findall(folded_word):
            if token in _ASCII_STOPWORDS:
                continue
            filtered.append(token)
            if norm_accented != token and folded_word == token:
                accented_by_folded.setdefault(token, set()).add(norm_accented)

    if filtered:
        return filtered, accented_by_folded
    return _ASCII_TOKEN_RE.findall(_strip_diacritics(lowered)), {}


def _tokenize_content(text: str) -> list[str]:
    """Tokenize Vietnamese/ASCII text into normalized content tokens."""
    tokens, _ = _tokenize_with_accents(text)
    return tokens


def _bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _extract_article_num(dieu: str) -> str | None:
    norm = _normalize_whitespace(_strip_diacritics(dieu))
    match = _ARTICLE_NUM_RE.search(norm)
    return match.group(1) if match else None


def _extract_clause_num(khoan: str) -> str | None:
    norm = _normalize_whitespace(_strip_diacritics(khoan))
    match = _CLAUSE_NUM_RE.search(norm)
    return match.group(1) if match else None


def _extract_diem_char(diem: str) -> str | None:
    norm = _normalize_whitespace(_fold_keep_d_bar(diem))
    match = _DIEM_CHAR_RE.search(norm)
    return match.group(1) if match else None


def _extract_intra_article_clauses(quote: str, *, own_clause: str | None) -> tuple[str, ...]:
    folded = _normalize_whitespace(_strip_diacritics(quote))
    seen: list[str] = []
    for match in _INTRA_ARTICLE_CLAUSE_RE.finditer(folded):
        for num in re.findall(r"\d+", match.group(1)):
            if num == own_clause or num in seen:
                continue
            seen.append(num)
    return tuple(seen)


def _is_fictional_vimay(text: str) -> bool:
    compact = re.sub(r"\s+", "", _strip_diacritics(text))
    return "vimay" in compact


def is_personal_case_query(query: str) -> bool:
    """Return True if query asks for a personal ruling, references a receipt ID,
    or attempts to override the locked ``legal`` corpus."""
    norm = _normalize_whitespace(_strip_diacritics(query))
    if not norm:
        return False
    if _RECEIPT_ID_RE.search(norm):
        return True
    if _CORPUS_OVERRIDE_RE.search(norm):
        return True
    return any(pattern.search(norm) for pattern in _PERSONAL_CASE_PATTERNS)


def make_legal_evidence_id(ref: str, quote: str) -> str:
    """Deterministic ``EV_RAG_<16-hex>`` identifier derived from clause ref and quote."""
    digest = hashlib.sha256(f"{ref}{quote}".encode()).hexdigest()[:16]
    return f"EV_RAG_{digest}"


def _pick_str(item: dict[str, Any], meta: dict[str, Any], *keys: str) -> str:
    for key in keys:
        for mapping in (item, meta):
            val = mapping.get(key)
            if val is None or isinstance(val, bool):
                continue
            if isinstance(val, int | str):
                text = str(val).strip()
                if text:
                    return text
    return ""


def _parse_passage_item(item: Any) -> LegalPassage | None:
    if not isinstance(item, dict):
        return None
    raw_meta = item.get("metadata")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}

    item_corpus = item.get("corpus") or meta.get("corpus")
    if isinstance(item_corpus, str) and item_corpus.strip():
        if item_corpus.strip().lower() != LOCKED_CORPUS:
            return None

    quote = _pick_str(item, meta, "quote", "text", "content", "snippet", "passage")
    if not quote:
        return None

    raw_ref = _pick_str(item, meta, "ref", "citation", "source_ref")
    doc_id = _pick_str(item, meta, "doc_id", "document_id", "doc")
    dieu = _pick_str(item, meta, "dieu", "article", "section", "heading")
    khoan = _pick_str(item, meta, "khoan", "clause")
    diem = _pick_str(item, meta, "diem", "point")
    so_hieu = _pick_str(item, meta, "so_hieu", "doc_number", "document_number")
    parent_context = _pick_str(item, meta, "parent_context")

    if not doc_id and raw_ref:
        if ":" in raw_ref:
            doc_id = raw_ref.split(":", 1)[0].strip()
        else:
            doc_id = raw_ref.split()[0].strip()

    if not dieu and raw_ref:
        art_match = _REF_ARTICLE_RE.search(raw_ref)
        if art_match:
            dieu = art_match.group(1).strip()
        elif ":" in raw_ref:
            dieu = raw_ref.split(":", 1)[1].strip()

    if not doc_id or not dieu:
        return None

    if _is_fictional_vimay(doc_id) or (raw_ref and _is_fictional_vimay(raw_ref)):
        return None

    if raw_ref:
        ref = raw_ref
    else:
        ref_parts = [f"{doc_id}:{dieu}"]
        if khoan:
            khoan_norm = _strip_diacritics(khoan)
            khoan_label = khoan if khoan_norm.startswith("khoan") else f"khoản {khoan}"
            ref_parts.append(khoan_label)
        if diem:
            diem_norm = _strip_diacritics(diem)
            diem_label = diem if diem_norm.startswith("diem") else f"điểm {diem}"
            ref_parts.append(diem_label)
        ref = " ".join(ref_parts)

    return LegalPassage(
        doc_id=doc_id,
        ref=ref,
        dieu=dieu,
        khoan=khoan,
        diem=diem,
        so_hieu=so_hieu,
        parent_context=parent_context,
        quote=quote,
    )


def _dedupe_passages(passages: Sequence[LegalPassage], top_k: int) -> list[LegalPassage]:
    seen: set[tuple[str, str]] = set()
    unique: list[LegalPassage] = []
    for passage in passages:
        key = (passage.ref, passage.quote)
        if key in seen:
            continue
        seen.add(key)
        unique.append(passage)
        if len(unique) >= top_k:
            break
    return unique


class HttpLegalBackend:
    """HTTP adapter for ``trust-layer-rag`` with ``corpus="legal"`` strictly locked."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        endpoint: Literal["/search", "/ask", "search", "ask"] = "/search",
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must be a non-empty string.")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive.")

        normalized_endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        if normalized_endpoint not in {"/search", "/ask"}:
            raise ValueError(f"endpoint must be '/search' or '/ask', got {endpoint!r}.")

        self._base_url = cleaned_url
        self._timeout_s = timeout_s
        self._transport = transport
        self._endpoint = normalized_endpoint

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def endpoint(self) -> str:
        return self._endpoint

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]:
        clean_query = query.strip()
        if not clean_query or top_k <= 0:
            return []

        if self._endpoint == "/ask":
            payload: dict[str, Any] = {
                "question": clean_query,
                "top_k": top_k,
                "corpus": LOCKED_CORPUS,
            }
        else:
            payload = {
                "query": clean_query,
                "top_k": top_k,
                "corpus": LOCKED_CORPUS,
            }

        url = f"{self._base_url}{self._endpoint}"
        async with httpx.AsyncClient(
            timeout=self._timeout_s,
            transport=self._transport,
        ) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            body = response.json()

        raw_items = self._extract_items(body)
        parsed = [
            passage for item in raw_items if (passage := _parse_passage_item(item)) is not None
        ]
        return _dedupe_passages(parsed, top_k)

    def _extract_items(self, body: Any) -> list[Any]:
        if isinstance(body, list):
            return body
        if not isinstance(body, dict):
            return []

        keys = _ASK_LIST_KEYS if self._endpoint == "/ask" else _SEARCH_LIST_KEYS
        for key in keys:
            candidate = body.get(key)
            if isinstance(candidate, list):
                return candidate
        return []


@dataclass(frozen=True)
class _IndexedPassage:
    passage: LegalPassage
    token_counts: Counter[str]
    unique_tokens: frozenset[str]
    accented_tokens: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    length: int
    doc_id_norm: str
    so_hieu_norm: str
    article_num: str | None
    clause_num: str | None
    diem_char: str | None
    quote_referenced_articles: frozenset[str]
    intra_article_clauses: tuple[str, ...]


class InMemoryLegalBackend:
    """Pure-Python normalized Vietnamese BM25 + token-overlap + ref legal retriever."""

    def __init__(
        self,
        passages: Sequence[LegalPassage],
        *,
        min_score: float = _DEFAULT_MIN_SCORE,
    ) -> None:
        if min_score < 0:
            raise ValueError("min_score must be non-negative.")

        self._min_score = min_score
        self._indexed: list[_IndexedPassage] = []
        self._doc_freq: Counter[str] = Counter()
        self._known_doc_ids: set[str] = set()
        self._known_so_hieu: set[str] = set()
        self._by_doc_article_clause: dict[tuple[str, str, str], list[LegalPassage]] = {}

        total_length = 0
        for passage in passages:
            doc_id_norm = _normalize_whitespace(_strip_diacritics(passage.doc_id))
            so_hieu_norm = _normalize_whitespace(_strip_diacritics(passage.so_hieu))
            article_num = _extract_article_num(passage.dieu)
            clause_num = _extract_clause_num(passage.khoan)
            diem_char = _extract_diem_char(passage.diem)
            article_title = ""
            if not passage.parent_context and doc_id_norm and article_num:
                candidate_title = _STATUTORY_ARTICLE_TITLES.get((doc_id_norm, article_num), "")
                if candidate_title:
                    title_norm = _normalize_whitespace(_strip_diacritics(candidate_title))
                    quote_head_norm = _normalize_whitespace(_strip_diacritics(passage.quote[:160]))
                    if title_norm not in quote_head_norm:
                        article_title = candidate_title
            combined_text = " ".join(
                part
                for part in (
                    passage.doc_id,
                    passage.so_hieu,
                    passage.ref,
                    passage.dieu,
                    passage.khoan,
                    passage.diem,
                    article_title,
                    passage.parent_context,
                    passage.quote,
                )
                if part
            )
            tokens, accented_map = _tokenize_with_accents(combined_text)
            counts = Counter(tokens)
            unique = frozenset(counts.keys())
            accented_set = frozenset(w for forms in accented_map.values() for w in forms)
            quote_norm = _normalize_whitespace(
                _strip_diacritics(f"{passage.parent_context} {passage.quote}")
            )
            quote_ref_articles = frozenset(_QUERY_ARTICLE_RE.findall(quote_norm))
            intra_clauses = _extract_intra_article_clauses(
                f"{passage.parent_context} {passage.quote}",
                own_clause=clause_num,
            )

            self._indexed.append(
                _IndexedPassage(
                    passage=passage,
                    token_counts=counts,
                    unique_tokens=unique,
                    accented_tokens=accented_set,
                    bigrams=frozenset(_bigrams(tokens)),
                    length=max(len(tokens), 1),
                    doc_id_norm=doc_id_norm,
                    so_hieu_norm=so_hieu_norm,
                    article_num=article_num,
                    clause_num=clause_num,
                    diem_char=diem_char,
                    quote_referenced_articles=quote_ref_articles,
                    intra_article_clauses=intra_clauses,
                )
            )
            if doc_id_norm and article_num and clause_num:
                self._by_doc_article_clause.setdefault(
                    (doc_id_norm, article_num, clause_num), []
                ).append(passage)
            for token in unique:
                self._doc_freq[token] += 1
            if doc_id_norm:
                self._known_doc_ids.add(doc_id_norm)
            if so_hieu_norm:
                self._known_so_hieu.add(so_hieu_norm)
            total_length += max(len(tokens), 1)

        self._avg_len = (total_length / len(self._indexed)) if self._indexed else 1.0

    @classmethod
    def from_json_file(
        cls,
        path: Path | str,
        *,
        min_score: float = _DEFAULT_MIN_SCORE,
    ) -> InMemoryLegalBackend:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict) and isinstance(raw.get("passages"), list):
            items = raw["passages"]
        else:
            raise ValueError(
                "Legal passages JSON must be a list of LegalPassage objects or "
                "an object containing a 'passages' list."
            )
        passages = [LegalPassage.model_validate(item) for item in items]
        return cls(passages, min_score=min_score)

    def _idf(self, token: str) -> float:
        n_docs = len(self._indexed)
        df = self._doc_freq.get(token, 0)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _token_match_weight(
        self,
        tok: str,
        entry: _IndexedPassage,
        q_accented_by_folded: dict[str, set[str]],
    ) -> float:
        q_forms = q_accented_by_folded.get(tok)
        if not q_forms or not entry.accented_tokens:
            return 1.0
        if q_forms & entry.accented_tokens:
            return 1.0
        # Accented query word collided only with a different diacritic homograph (e.g. hộ vs họ).
        return 0.2

    def _score_entry(
        self,
        entry: _IndexedPassage,
        q_norm: str,
        q_compound_ids: set[str],
        q_tokens_unique: list[str],
        q_accented_by_folded: dict[str, set[str]],
        q_bigrams: set[tuple[str, str]],
        q_mentioned_docs: set[str],
        q_mentioned_articles: set[str],
        q_mentioned_diems: set[str],
        ideal_bm25: float,
    ) -> float:
        doc_match = bool(
            (entry.doc_id_norm and entry.doc_id_norm in q_mentioned_docs)
            or (entry.doc_id_norm and re.search(rf"\b{re.escape(entry.doc_id_norm)}\b", q_norm))
            or (entry.so_hieu_norm and entry.so_hieu_norm in q_compound_ids)
            or (entry.so_hieu_norm and entry.so_hieu_norm in q_norm)
        )
        conflicting_doc = bool(q_mentioned_docs) and not doc_match

        article_match = bool(entry.article_num and entry.article_num in q_mentioned_articles)
        conflicting_article = bool(q_mentioned_articles) and not article_match
        clause_match = bool(
            entry.clause_num and re.search(rf"\bkhoan\s+{re.escape(entry.clause_num)}\b", q_norm)
        )
        diem_match = bool(entry.diem_char and entry.diem_char in q_mentioned_diems)

        overlap = [tok for tok in q_tokens_unique if tok in entry.unique_tokens]
        if not overlap and not doc_match and not article_match:
            return 0.0

        token_weights = {
            tok: self._token_match_weight(tok, entry, q_accented_by_folded) for tok in overlap
        }
        non_ref_overlap = [
            tok
            for tok in overlap
            if tok not in _STRUCTURAL_REF_TOKENS
            and tok != entry.doc_id_norm
            and not tok.isdigit()
            and token_weights[tok] >= 1.0
        ]
        quote_cites_queried_article = bool(
            conflicting_article
            and (q_mentioned_articles & entry.quote_referenced_articles)
            and len(non_ref_overlap) >= 4
        )
        if conflicting_article and not quote_cites_queried_article and len(non_ref_overlap) < 2:
            return 0.0

        bm25_raw = 0.0
        dl_norm = 1.0 - _BM25_B + _BM25_B * (entry.length / self._avg_len)
        for tok in overlap:
            tf = entry.token_counts[tok]
            idf = self._idf(tok)
            bm25_raw += (
                token_weights[tok] * idf * (tf * (_BM25_K1 + 1.0)) / (tf + _BM25_K1 * dl_norm)
            )

        effective_overlap = sum(token_weights.values())
        bm25_norm = min(bm25_raw / ideal_bm25, 1.5) if ideal_bm25 > 0 else 0.0
        query_coverage = effective_overlap / len(q_tokens_unique) if q_tokens_unique else 0.0
        doc_coverage = effective_overlap / len(entry.unique_tokens) if entry.unique_tokens else 0.0
        matched_bigrams = [
            bg
            for bg in (q_bigrams & entry.bigrams)
            if token_weights.get(bg[0], 0.0) >= 1.0 and token_weights.get(bg[1], 0.0) >= 1.0
        ]
        bigram_hits = len(matched_bigrams)
        bigram_ratio = (bigram_hits / len(q_bigrams)) if q_bigrams else query_coverage

        ref_bonus = 0.0
        if not conflicting_doc:
            if doc_match and article_match:
                base_doc_art_bonus = 1.0
                if len(q_tokens_unique) >= 10 and query_coverage < 0.25 and not clause_match:
                    base_doc_art_bonus = 0.50
                ref_bonus = (
                    base_doc_art_bonus
                    + (0.25 if clause_match else 0.0)
                    + (0.10 if diem_match else 0.0)
                )
            elif article_match and (len(overlap) >= 2 or len(q_tokens_unique) <= 4):
                if len(non_ref_overlap) == 0 and len(q_tokens_unique) >= 5:
                    base_art_bonus = 0.20
                else:
                    base_art_bonus = 0.65
                    if len(q_tokens_unique) >= 10 and query_coverage < 0.35 and not clause_match:
                        base_art_bonus = 0.35
                ref_bonus = (
                    base_art_bonus + (0.20 if clause_match else 0.0) + (0.10 if diem_match else 0.0)
                )
            elif quote_cites_queried_article and bigram_hits >= 2:
                ref_bonus = 0.45
            elif (
                doc_match
                and not conflicting_article
                and (len(non_ref_overlap) >= 1 or len(q_tokens_unique) <= 2)
            ):
                ref_bonus = 0.25 + (0.10 if diem_match else 0.0)
            elif diem_match and len(non_ref_overlap) >= 2:
                ref_bonus = 0.15

        # Prevent accidental single-word overlap on multi-word queries with no ref match.
        if ref_bonus == 0.0 and len(q_tokens_unique) >= 2 and effective_overlap < 2.0:
            return 0.0

        # Long multi-part queries without explicit ref match still require meaningful
        # phrase/bigram grounding rather than scattered generic tokens.
        if ref_bonus == 0.0 and len(q_tokens_unique) >= 6 and bigram_hits == 0:
            if query_coverage < 0.45:
                return 0.0

        score = (
            0.45 * bm25_norm
            + 0.25 * query_coverage
            + 0.20 * bigram_ratio
            + 0.10 * doc_coverage
            + ref_bonus
        )
        if conflicting_doc:
            score *= 0.4
        return score

    async def lookup(self, query: str, top_k: int) -> list[LegalPassage]:
        if not self._indexed or top_k <= 0:
            return []

        expanded_query, alias_docs = _normalize_legal_query(query)
        q_norm = _normalize_whitespace(_strip_diacritics(expanded_query))
        if not q_norm:
            return []

        q_tokens, q_accented_by_folded = _tokenize_with_accents(expanded_query)
        if not q_tokens:
            return []

        q_tokens_unique = list(dict.fromkeys(q_tokens))
        q_bigrams = _bigrams(q_tokens)
        q_compound_ids = set(_COMPOUND_ID_RE.findall(q_norm))
        q_mentioned_articles = set(_QUERY_ARTICLE_RE.findall(q_norm))
        q_mentioned_diems = set(_QUERY_DIEM_RE.findall(_fold_keep_d_bar(expanded_query)))

        q_mentioned_docs = (
            {
                doc_id
                for doc_id in self._known_doc_ids
                if re.search(rf"\b{re.escape(doc_id)}\b", q_norm)
            }
            | {
                so_hieu
                for so_hieu in self._known_so_hieu
                if so_hieu in q_compound_ids or so_hieu in q_norm
            }
            | (alias_docs & self._known_doc_ids)
        )

        ideal_bm25 = sum(self._idf(tok) for tok in q_tokens_unique)

        primary_scored: list[tuple[float, _IndexedPassage]] = []
        for entry in self._indexed:
            score = self._score_entry(
                entry=entry,
                q_norm=q_norm,
                q_compound_ids=q_compound_ids,
                q_tokens_unique=q_tokens_unique,
                q_accented_by_folded=q_accented_by_folded,
                q_bigrams=q_bigrams,
                q_mentioned_docs=q_mentioned_docs,
                q_mentioned_articles=q_mentioned_articles,
                q_mentioned_diems=q_mentioned_diems,
                ideal_bm25=ideal_bm25,
            )
            if score >= self._min_score:
                primary_scored.append((score, entry))

        if not primary_scored:
            return []

        primary_scored.sort(
            key=lambda pair: (-pair[0], pair[1].passage.ref, pair[1].passage.doc_id)
        )
        if top_k == 1:
            return [primary_scored[0][1].passage]

        # 1-hop intra-article cross-reference expansion for top primary matches.
        top_score = primary_scored[0][0]
        candidate_scores: dict[tuple[str, str], tuple[float, LegalPassage]] = {}
        for score, entry in primary_scored:
            key = (entry.passage.ref, entry.passage.quote)
            prev = candidate_scores.get(key)
            if prev is None or score > prev[0]:
                candidate_scores[key] = (score, entry.passage)

        expand_floor = max(self._min_score, top_score * 0.70)
        expanded_parents = 0
        for parent_score, parent_entry in primary_scored:
            if parent_score < expand_floor or expanded_parents >= 2:
                break
            if not parent_entry.intra_article_clauses or not parent_entry.article_num:
                continue
            expanded_parents += 1
            for offset, target_clause in enumerate(parent_entry.intra_article_clauses):
                siblings = self._by_doc_article_clause.get(
                    (parent_entry.doc_id_norm, parent_entry.article_num, target_clause),
                    (),
                )
                sib_score = min(parent_score - 1e-4, parent_score * 0.92) - (1e-6 * offset)
                for sib in siblings:
                    key = (sib.ref, sib.quote)
                    prev = candidate_scores.get(key)
                    if prev is None or sib_score > prev[0]:
                        candidate_scores[key] = (sib_score, sib)

        top_passage = primary_scored[0][1].passage
        top_key = (top_passage.ref, top_passage.quote)
        remaining = [
            (score, passage) for key, (score, passage) in candidate_scores.items() if key != top_key
        ]
        remaining.sort(key=lambda pair: (-pair[0], pair[1].ref, pair[1].doc_id))
        ordered = [top_passage, *(passage for _, passage in remaining)]
        return _dedupe_passages(ordered, top_k)


def build_legal_server(
    backend: LegalBackend,
    *,
    default_run_id: str = "run_local",
) -> MCPServer:
    """Build a read-only MCPServer exposing only ``legal_lookup``."""
    clean_default_run_id = default_run_id.strip()
    if not clean_default_run_id:
        raise ValueError("default_run_id must be a non-empty string.")

    server = MCPServer(name="evidence-route-legal", instructions=_SERVER_INSTRUCTIONS)

    @server.tool(annotations=_READ_ONLY_ANNOTATIONS)
    async def legal_lookup(
        query: str,
        top_k: int = 3,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Look up pure Vietnamese legal rules from the locked ``legal`` corpus."""
        clean_query = query.strip()
        if not (MIN_QUERY_LENGTH <= len(clean_query) <= MAX_QUERY_LENGTH):
            raise ToolError(
                f"INVALID_QUERY_LENGTH: query length must be between {MIN_QUERY_LENGTH} and "
                f"{MAX_QUERY_LENGTH} characters (got {len(clean_query)})."
            )
        if isinstance(top_k, bool) or not (MIN_TOP_K <= top_k <= MAX_TOP_K):
            raise ToolError(
                f"INVALID_TOP_K: top_k must be an integer between {MIN_TOP_K} and "
                f"{MAX_TOP_K} (got {top_k!r})."
            )

        if is_personal_case_query(clean_query):
            return ToolResult(
                status="insufficient",
                evidence=[],
                data={
                    "query": clean_query,
                    "corpus": LOCKED_CORPUS,
                    "reason": "pure_rule_query_required",
                },
                warnings=["PURE_RULE_QUERY_REQUIRED"],
            ).model_dump(mode="json")

        try:
            raw_passages = await backend.lookup(clean_query, top_k)
        except httpx.HTTPError as exc:
            return ToolResult(
                status="error",
                evidence=[],
                data={
                    "query": clean_query,
                    "corpus": LOCKED_CORPUS,
                    "error": type(exc).__name__,
                },
                warnings=["LEGAL_BACKEND_ERROR"],
            ).model_dump(mode="json")

        passages = _dedupe_passages(raw_passages, top_k)
        if not passages:
            return ToolResult(
                status="insufficient",
                evidence=[],
                data={"query": clean_query, "corpus": LOCKED_CORPUS},
                warnings=["NO_GROUNDED_LEGAL_CLAUSE"],
            ).model_dump(mode="json")

        effective_run_id = (
            run_id.strip() if (run_id is not None and run_id.strip()) else clean_default_run_id
        )
        items = [
            EvidenceItem(
                evidence_id=make_legal_evidence_id(passage.ref, passage.quote),
                run_id=effective_run_id,
                agent="legal",
                tool="legal_lookup",
                source_ref=passage.ref,
                source_version=LEGAL_SOURCE_VERSION,
                value=passage.ref,
                unit=None,
                quote=passage.quote,
            )
            for passage in passages
        ]
        return ToolResult(
            status="ok",
            evidence=items,
            data={
                "corpus": LOCKED_CORPUS,
                "query": clean_query,
                "passages": [passage.model_dump(mode="json") for passage in passages],
            },
            warnings=[],
        ).model_dump(mode="json")

    return server


def main(argv: list[str] | None = None) -> None:
    """Serve ``legal_lookup`` over stdio MCP."""
    parser = argparse.ArgumentParser(
        description="Serve the read-only EvidenceRoute legal MCP server over stdio."
    )
    parser.add_argument(
        "--passages",
        type=Path,
        default=None,
        help="Path to a JSON file of LegalPassage records for offline InMemoryLegalBackend.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Internal HTTP base URL of trust-layer-rag for HttpLegalBackend.",
    )
    parser.add_argument(
        "--endpoint",
        choices=("/search", "/ask"),
        default="/search",
        help="HTTP endpoint on trust-layer-rag (default: /search).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="HTTP timeout in seconds for HttpLegalBackend (default: 10.0).",
    )
    parser.add_argument(
        "--default-run-id",
        type=str,
        default="run_local",
        help="Default run_id attached to EV_RAG_* evidence items.",
    )
    args = parser.parse_args(argv)

    passages_path = args.passages or (
        Path(env_path) if (env_path := os.getenv("EVIDENCE_ROUTE_LEGAL_PASSAGES")) else None
    )
    base_url = args.base_url or os.getenv("EVIDENCE_ROUTE_LEGAL_URL")

    backend: LegalBackend
    if passages_path is not None:
        backend = InMemoryLegalBackend.from_json_file(passages_path)
    elif base_url:
        backend = HttpLegalBackend(
            base_url=base_url,
            timeout_s=args.timeout,
            endpoint=args.endpoint,
        )
    else:
        backend = InMemoryLegalBackend([])

    build_legal_server(backend, default_run_id=args.default_run_id).run("stdio")


if __name__ == "__main__":
    main()


__all__ = [
    "HttpLegalBackend",
    "InMemoryLegalBackend",
    "LEGAL_SOURCE_VERSION",
    "LOCKED_CORPUS",
    "LegalBackend",
    "LegalPassage",
    "MAX_QUERY_LENGTH",
    "MAX_TOP_K",
    "MIN_QUERY_LENGTH",
    "MIN_TOP_K",
    "build_legal_server",
    "is_personal_case_query",
    "main",
    "make_legal_evidence_id",
]
