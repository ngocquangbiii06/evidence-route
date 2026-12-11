# Giao diện v3: brief cho T3

Thiết kế đã chốt: **bản 3 "Dễ đọc hơn"** trên canvas EvidenceRoute UX redesign (claude.ai, artboard `V3-HoiDap`).
Mã nguồn mockup chép ở `HoiDap-v3.dc.html` cạnh file này: đó là spec, không phải code để chép thẳng.
Dữ liệu trong mockup là tổng hợp (kịch bản hạn mức ví 120 triệu, hoá đơn r0001, V76 Điều 26 khoản 1).

## Mục tiêu

Làm lại trang `GET /` (`src/evidence_route/api/static/index.html`) theo bản 3, dùng dữ liệu thật từ API, chạy offline replay, $0.
Xong khi: ba kịch bản (thiếu dữ kiện, đủ dữ kiện, hỏi "tại sao") chạy đúng trên `127.0.0.1:8080`, đúng bố cục bản 3 ở 1280px và 390px, mọi kiểm tra bên dưới xanh.

## Phạm vi

- Chỉ sửa: `src/evidence_route/api/static/index.html`. Có thể thêm ảnh chụp mới vào `docs/assets/app-v3/`.
- Không sửa: `src/evidence_route/api/app.py`, `schemas.py`, mọi thứ ngoài `static/`, các test hiện có.
- Không đọc: `.env*`, `eval/private/**`, `tmp/**`.
- Ngoài phạm vi: màn Hàng chờ duyệt và nhật ký kiểm toán (v3.3, chưa có backend).

## Ràng buộc cứng (đọc trước khi viết dòng nào)

1. `tests/unit/test_api.py::test_index_html_offline_and_csp`: trong `index.html` **không được có** chuỗi `http://`, `https://`, `innerHTML`. Dựng DOM bằng `createElement` và `textContent`. SVG nội tuyến thì bỏ thuộc tính `xmlns`.
2. CSP của `/`: `default-src 'self'`, style và script chỉ inline. Không tải font, CSS, JS nào từ ngoài. **Không dùng Google Fonts**, dùng chồng font hệ thống:
   - chữ: `"IBM Plex Sans", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif`
   - mã: `"IBM Plex Mono", "Cascadia Mono", Consolas, ui-monospace, monospace`
   - trích luật: `"Source Serif 4", Cambria, Georgia, serif`
   Muốn tự host IBM Plex thì phải thêm route tĩnh ở backend: hỏi người dùng trước, không tự làm.
3. Server chỉ phục vụ đúng một file `index.html`: mọi CSS và JS nằm trong file đó.
4. **CI chặn commit trên 500 dòng diff (thêm + xoá), tính cả `.html`.** Làm lại theo từng phần, mỗi commit ≤ 500 dòng (gợi ý thứ tự ở mục Kế hoạch). Mỗi commit giữ `test_api.py` xanh.
5. Mô hình ngôn ngữ không tính số, và giao diện cũng không: **JS không được cộng, trừ hay suy ra con số mới**. Chỉ định dạng lại (`120000000` thành `120.000.000 ₫`) các giá trị đã có trong `evidence[].value`.
6. Không viết chuỗi hay regex khớp nguyên văn một ca cụ thể (theo Playbook). Mọi ánh xạ phải theo trường của API (`status`, `reason_code`, tiền tố `EV_*`, `agent`, `rule_id`).

## Đọc spec `.dc.html` thế nào

- Bỏ qua `support.js`, thẻ `<x-dc>` và `<helmet>`: đó là khung của công cụ thiết kế.
- `{{ten}}` là chỗ điền dữ liệu, tính trong `renderVals()` ở cuối file. `<sc-if>` là hiện/ẩn, `<sc-for>` là lặp.
- Style viết inline trong spec để dễ chỉnh. Khi dựng thật, gom về class và biến CSS ở `:root` theo bảng token dưới đây.

## Token thiết kế

| Token | Giá trị | Dùng cho |
|---|---|---|
| `--ink` | `#0B1F3A` | thanh đầu, nút chính, chữ tiêu đề |
| `--text` | `#101828` | chữ thân |
| `--text-2` | `#1D2939` | chữ phụ đậm |
| `--mute` | `#475467` | nhãn, chú thích (tương phản > 7:1 trên trắng) |
| `--line` | `#D9DEE6` | viền thẻ |
| `--page` | `#EDF0F4` | nền trang |
| `--stamp` | `#1D3FAF` | dấu đối chiếu, liên kết |
| `--over` | `#B42318` | phần vượt, lỗi |
| `--ok` | `#067647` | đã kết luận, còn trong hạn mức |
| `--warn` | `#B54708` | cần bổ sung |

Màu bằng chứng (đã chạy `validate_palette.js` của skill dataviz, đạt cả 5 tiêu chí trên nền trắng, kể cả mù màu):

| Loại | Tiền tố | Vạch/chấm | Nền tô số | Chữ |
|---|---|---|---|---|
| Hoá đơn | `EV_REC_` | `#C47F00` | `#FCE7BC` | `#7A4B00` |
| Pháp lý | `EV_RAG_` | `#2D6BE0` | `#DCE6FC` | `#1E3F99` |
| Tính toán | `EV_CALC_` | `#0F9F8F` | `#CFEFEA` | `#0B5F55` |
| Số liệu BI | `EV_BI_` | `#8A55D6` | `#ECE3FB` | `#5B2DA8` |

Chữ: thân 18px giãn dòng 1,8 cho lời giải thích, 15–16px cho giao diện, không chữ nào dưới 13px. Tiêu đề kết quả 34px giãn dòng 1,25 (để dấu tiếng Việt không dính nhau). Số dùng `font-variant-numeric: tabular-nums`. Không có nhãn viết hoa toàn bộ, không có mũi tên → trong nút.

## Ánh xạ thiết kế sang API

| Phần trên bản 3 | Lấy từ đâu |
|---|---|
| Tab kịch bản | `GET /v1/demo/presets`: `title`, `query`, `attached_receipt_ids`, `expected_status`. Hiện đủ các preset, nhóm flagship lên đầu. |
| Ô câu hỏi | `<textarea>` sửa được, chữ 18px. Thẻ hoá đơn từ `attached_receipt_ids`. Nút "Kiểm chứng" gọi `POST /v1/query` `{query, attached_receipt_ids, variant}`. Ctrl+Enter cũng chạy. |
| Nhãn trạng thái | `response.status`: `answered` thành "Đã kết luận" (xanh lá), `needs_clarification` thành "Cần bổ sung thông tin" (cam), `abstained` thành "Từ chối có lý do" (xám). |
| Tiêu đề kết quả | Bảng tra `reason_code` → câu tiếng Việt viết sẵn trong JS (vd. `exceeds_limit` → "Giao dịch vượt hạn mức"). Mã chưa có trong bảng thì dùng câu chung theo `status`. Tiêu đề không chứa số tự tính. Lấy danh sách `reason_code` từ replay thật, không đoán. |
| Dấu đối chiếu | Vòng chữ theo `status`. Số giữa = số khẳng định có `evidence_ids` / tổng `claims` (chỉ đếm, không tính toán nghiệp vụ). Khi cần bổ sung: viền đứt màu cam. |
| Lời giải thích | Mỗi `claims[].text` là một câu hoặc đoạn. Nếu chuỗi giá trị đã định dạng của một bằng chứng trong `evidence_ids` của câu đó xuất hiện nguyên văn trong `text`, tô màu đoạn đó và gắn số chú thích. Nếu không xuất hiện, đặt các chú thích ngay sau câu. Chú thích đánh số theo thứ tự xuất hiện. Bấm vào thì mở bằng chứng ở cột phải. |
| Phiếu tính | Với claim `kind = "derived"`: bảng các bằng chứng `EV_CALC_*` của claim (nhãn dễ đọc, giá trị + đơn vị, `quote` công thức ở dạng chữ mã). Dòng tổng cuối kẻ đôi. Giữ khối "Tiền đề dùng để kết luận" (bản hiện tại đã có) trong phiếu tính. |
| Biểu đồ thác nước | Chỉ vẽ khi `rule_id = "ewallet_monthly_limit"`, và **chỉ vẽ các giá trị có sẵn trong `evidence[].value`**: tổng hoá đơn, tổng chi tháng, phần vượt, chi trước đó (nếu tiền đề có giá trị). Không có bằng chứng nào chứa hạn mức dưới dạng số thì không vẽ đường hạn mức, chỉ để bảng, rồi ghi lại để báo người dùng. Luôn kèm bảng số ngay cạnh. |
| Hỏi lại | Hiện `clarification_question`. Bên dưới là `<textarea>` "Thông tin bổ sung" và khung xem trước "Câu hỏi sẽ gửi lại" (câu hỏi gốc + " Thông tin bổ sung: " + câu trả lời). Nút "Bổ sung và chạy lại" gọi lại `POST /v1/query` với cùng hoá đơn, rồi tự bấm phát lại luồng. Nút chọn nhanh (ví điện tử, thẻ...) trong mockup chỉ là minh hoạ: không làm, vì API chưa trả câu hỏi có cấu trúc. |
| Từ chối có lý do | `status = "abstained"`: tiêu đề + lời giải thích từ `claims` (nếu có) + `reason_code` trong chế độ đánh giá. Bỏ khối "Có thể hỏi thay" vì API không trả gợi ý. |
| Ngăn bằng chứng | `response.evidence[]` nhóm theo tiền tố, đếm số mỗi nhóm. Chi tiết: tên dễ đọc, giá trị lớn, `quote` (pháp lý dùng chữ có chân, tính toán dùng chữ mã), Nguồn = `source_ref`, Tác nhân = `agent`, Công cụ = `tool`, Mã = `evidence_id`, phiên bản = `source_version`. Tên dễ đọc: REC lấy mã hoá đơn + phần đuôi của id, RAG lấy `source_ref`, CALC và BI lấy nhãn theo phần đuôi id kèm `source_ref`. |
| Đường đi của bằng chứng | `GET /v1/traces/{trace_id}` → `trace[]` (`step`, `agent`, `tool`, `status`, `started_ms`, `latency_ms`, `evidence_ids`). Chia 4 vùng theo `agent`/`status`: An toàn, Mô hình ngôn ngữ (bước định tuyến, lập kế hoạch), Agent và công cụ (`receipt`, `legal`, `bi`; các bước chồng thời gian thì đặt cạnh nhau), Tất định (`rules`, kiểm chứng, chính sách từ `states_visited`). Mỗi ô có số bước, mili giây, công cụ, kết quả (`N bằng chứng`). Nút "Phát lại lượt chạy" làm sáng từng ô theo `started_ms`, mỗi bước khoảng 0,5 giây. Khi `prefers-reduced-motion` thì hiện ngay toàn bộ. Dòng thông tin: `trace_id`, `trace_summary.total_latency_ms`, token vào/ra. |
| Chế độ đánh giá | Nút trên thanh đầu, mặc định tắt. Bật thì hiện dải chọn biến thể M/K/S (gửi trong `variant`), `reason_code` thô và khung JSON trace đã làm sạch (bản hiện tại có). Người dùng thường không thấy M/K/S. |
| Huy hiệu offline | `GET /health` → `mode`. `offline` thì hiện "Chạy offline, dữ liệu không rời máy". |

## Trạng thái cần có

- Chưa chạy lần nào: ô kết quả hiện một câu hướng dẫn chọn kịch bản, không để trống.
- Đang chạy: nút đổi thành "Đang kiểm chứng…" và khoá lại, `aria-busy` trên vùng kết quả.
- Lỗi mạng hoặc 4xx/5xx: báo ngay dưới ô câu hỏi, nói rõ chuyện gì và cách làm tiếp, không xin lỗi.
- Thiếu `trace_id` hoặc lỗi trace: vẫn hiện kết quả, ô luồng ghi "Không tải được lượt chạy".

## Bố cục và truy cập

- Rộng ≥ 1100px: hai cột (kết quả, rộng khoảng 2/3 | bằng chứng). Dưới 900px: xếp một cột, bằng chứng nằm dưới kết quả. Ở 360px không có cuộn ngang; bảng và luồng nằm trong khung `overflow-x: auto`.
- Nút và ô nhập cao ≥ 44px, focus thấy rõ (`outline: 3px solid #1D3FAF`), `aria-pressed` cho nút bật/tắt, `aria-expanded` cho phần mở rộng.
- Không dựa vào màu đơn thuần: số đang chọn có gạch chân, mỗi nhóm bằng chứng có tên chữ.

## Kế hoạch commit (mỗi commit ≤ 500 dòng diff, `test_api.py` xanh)

1. Token, CSS nền, thanh đầu, ô câu hỏi, tab preset (thay phần CSS và header cũ).
2. Thẻ kết quả: trạng thái, tiêu đề, dấu đối chiếu, lời giải thích có chú thích.
3. Ngăn bằng chứng (danh sách nhóm + chi tiết).
4. Phiếu tính, tiền đề, biểu đồ thác nước + bảng số.
5. Hỏi lại và từ chối có lý do.
6. Đường đi của bằng chứng + phát lại.
7. Chế độ đánh giá (M/K/S, JSON trace), xoá CSS và JS cũ còn sót, ảnh chụp mới.

## Kiểm tra

```powershell
uv run --python 3.12 pytest -q tests/unit/test_api.py
```
```powershell
.\.venv\Scripts\python.exe tools/quality_gates.py check --base-ref main
```
```powershell
.\.venv\Scripts\python.exe tools/quality_gates.py commits origin/main..HEAD
```
Chạy thật (offline, không cần khoá API):
```powershell
$env:EVIDENCE_ROUTE_MODE = "offline"; $env:EVIDENCE_ROUTE_PORT = "8080"; .\.venv\Scripts\python.exe -m evidence_route.api.app
```
Mở `http://127.0.0.1:8080`, lần lượt chạy flagship 120tr (A), (B) và câu "tại sao", ở 1280px và 390px. Hoặc chạy `docker compose up --build -d` rồi `scripts/compose_smoke.py`. Chụp ảnh vào `docs/assets/app-v3/`. Báo lại những phần chưa làm được (vd. đường hạn mức nếu không có bằng chứng).

## Prompt dán vào T3

> Bạn là worker Frontend (`ultrababi`, Gemini 4 Neon, `thought_level: "xhigh"`). Repo `D:\multi-agent-assistant`. Tạo worktree mới từ `origin/main` trên nhánh `feat/ui`; không làm trong checkout gốc (đang chạy v3.1). Đọc `AGENTS.md`, rồi `docs/design/ui-v3/README.md` và spec `docs/design/ui-v3/HoiDap-v3.dc.html`. Làm lại `src/evidence_route/api/static/index.html` theo bản 3, đúng mục "Ràng buộc cứng" (không `http(s)://`, không `innerHTML`, không font ngoài, JS không tự tính số, commit ≤ 500 dòng). Chỉ sửa file đó, cộng ảnh chụp trong `docs/assets/app-v3/`. Đi theo "Kế hoạch commit", mỗi commit chạy `pytest -q tests/unit/test_api.py` và `quality_gates.py check --base-ref main`. Xong thì chạy server offline ở `127.0.0.1:8080`, thử 3 kịch bản ở 1280px và 390px, chụp ảnh, báo lại danh sách việc đã làm, việc chưa làm và lý do. Không push, không mở PR, không sửa backend. Gặp chỗ spec mâu thuẫn với API thì dừng và hỏi.
