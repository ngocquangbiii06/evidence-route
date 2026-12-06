"""Official statutory article titles for V76 (76/VBHN-NHNN) and L91 (91/2025/QH15)."""

from __future__ import annotations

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

STATUTORY_ARTICLE_TITLES = _STATUTORY_ARTICLE_TITLES

__all__ = ["STATUTORY_ARTICLE_TITLES", "_STATUTORY_ARTICLE_TITLES"]
