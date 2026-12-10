# Lộ trình chốt sau v3.0.0 (2026-12-10)
Ngân sách API cứng cho toàn bộ phần còn lại: ~$7,77 (số dư credit, không nạp thêm). Trước MỖI lượt live: báo đã chi, số dư, ước tính; chờ người dùng duyệt. Khoá API hiện tại hết hạn 2027-01-04: mọi lượt live tháng 1 phải chờ người dùng đổi khoá.
Thứ tự:
1. v3.1 (+3.2): plan `2026-12-09-v3.1-plan.md`; ngân sách ≤ $1,50.
2. UI mới (song song, $0): spec ở nhánh `docs/ui-v3-spec` (thư mục `docs/design/`); Neon dựng trên nhánh `feat/ui` cắt từ `main` sau khi v3.1 merge + spec; phạm vi `src/evidence_route/api/static/`; không chiếm quá 2 luồng `antigravity_2`.
3. v3.3: cổng người duyệt (hàng đợi theo mức rủi ro), nhật ký kiểm toán chỉ ghi thêm, rule đối soát (người dùng tự viết tay, agent chỉ review), kèm backlog từ A-3: lọc bề mặt / gắn cờ duyệt cho trường văn bản tự do của chứng từ (`EV_REC_*_seller_name`) khi chứa chuỗi nghi injection để không echo nguyên văn vào claim `fact`; ≤ $0,50.
4. v3.5 (làm TRƯỚC v3.4): embedding chạy cục bộ + vector search + truy hồi lai BM25+vector, so sánh bằng replay; ≤ $0,50.
5. v3.4: OCR ảnh hoá đơn thật chạy cục bộ, vùng ảnh làm bằng chứng; ≤ $0,50.
6. Test niêm phong tổng kết: bản mới vs `M_v3` vs `S_v3`, R = 3 (~$2,30; thiếu tiền thì bỏ `S_v3`), soạn bởi thread sạch khác họ.
7. Đóng gói: README 1 trang, `docs/EVALUATION.md`, `docs/ENGINEERING.md`, demo replay lên một cloud.

Mỗi giai đoạn: plan riêng ở `docs/plans/`, review plan 1 vòng, tối đa 2 vòng review–fix code. Không thêm tính năng ngoài danh sách này khi chưa hỏi người dùng.
Vai sau khi hết Claude: bảng ở `docs/plans/2026-12-10-handover-claude.md` mục 5 (dùng Opus qua Antigravity nếu có).
