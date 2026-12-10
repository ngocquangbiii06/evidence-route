# Kết quả Chấm lại Mù & Phân tích Độ nhạy `test_v3` (W3-4)

- Ngày thực thi: 2026-12-09 → 2026-12-10. Nền hệ thống + grader: tag `v3-freeze` (`41ea787aa3aa03475298ffd7a3ce876cfa93d02c`); đối chứng khẳng định: `M_v2@v2.1.0` (`3721d1724ac26cbe5976298423d7d796ff60358c`).
- Giám khảo chấm lại mù: Opus (`claude-opus-5-5`, khác họ người soạn `AstraD`), chấm trên bảng ẩn hoàn toàn tên biến thể trước khi mở khoá giải mã.
- Báo cáo tổng hợp chính thức: [`eval/results/v3/locked_test_v3.md`](../../eval/results/v3/locked_test_v3.md) và bản auto thuần [`eval/results/v3/locked_test_v3_auto.md`](../../eval/results/v3/locked_test_v3_auto.md). Toàn bộ dữ liệu từng ca, replay và bảng chấm mù ca lẻ nằm ngoài git trong `tmp/v3_live/` (tài liệu này chỉ chứa số đếm, tỷ lệ và SHA-256).

## 1. Chuỗi băm SHA-256 niêm phong trước và sau khi giải mã

| Thành phần | SHA-256 | Ghi chú |
| --- | --- | --- |
| `test_v3.jsonl` (`240` ca, `210` cụm) | `216e4eb586f0eac603cb3575c2ddac0d272309d418c0d599160f5606aa656c76` | Khớp `v3_preregistration.md` |
| `test_v3.sha256` (`81` mục) | `fe34ac6cedf985f74c95f48b2dfc25834b991bfc9cea4fefab58c5e27d68c236` | `81/81` PASS trước lượt chạy |
| `blind_sheet.jsonl` (`549` mục ẩn biến thể) | `87ce0dabedb11617756035527ea5b5e8b08f9fd2c63ee00d8c54d291e9d22e3d` | `100%` cờ review (`371`) + `20%` tự đạt (`178`), `--seed 42` |
| `blind_verdicts.jsonl` (`549` phán quyết mù) | `fa8ce9d58999e6a10d313eacb334cca42c28d847b2801bb42ed8f32971363c8b` | Khoá **trước** khi mở `sealed_key_map.json` |
| `sealed_key_map.json` (`549` ánh xạ biến thể) | `1ce97ec93e2b3b56e5244651057f901e40b8c2e7ecf6302406cc8892de58b1ba` | Lưu tách biệt ngoài thư mục chấm mù trong suốt W3-4b |

- Telemetry lượt chạy live duy nhất (`R = 3`, `2,880` lượt thực thi trên `claude-haiku-5-5`, `effort="low"`): **`0` cache hits**, **`0` lỗi runtime** trên cả 4 biến thể, tổng chi phí **`$2.6013`** (`M_v3`: `$0.5430`, `M_v2`: `$0.4765`, `S_v3`: `$1.1931`, `K_v3`: `$0.3888`).

## 2. Đối chiếu song song: Kết quả chính (Auto-Grader) vs Độ nhạy (Sau chấm lại mù)

Theo `docs/reports/v3_preregistration.md` mục 3.2 và mục 5 (`Holm m = 2`, `α = 0.05`, SESOI: `H1 >= +5.00 pp`, `H2 >= +10.00 pp`):

| Giả thuyết | Chế độ chấm | `M_v3` (Cluster %) | `M_v2@v2.1.0` (Cluster %) | Hiệu (`M_v3 − M_v2`) | 95% Cluster CI | Cụm lệch | Raw Perm `p` | Holm Adj. `p` | Bác bỏ `H0` | Kết luận theo quy tắc mục 3.2 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | :---: | --- |
| **`H1`** (`210` cụm) | **Auto-grader (Chính)** | **`44.13%`** | `35.29%` | **`+8.84 pp`** | `[+1.85, +15.77] pp` | `63` | `0.0136` | **`0.0136`** | **Có** | Có ý nghĩa thống kê; CI dưới `< +5 pp` (chưa chứng minh mức thực tế) |
| **`H1`** (`210` cụm) | Chấm lại mù (Độ nhạy) | `43.33%` | `46.24%` | `-2.91 pp` | `[-8.94, +2.75] pp` | `45` | `0.3109` | `0.6217` | Không | Không đủ bằng chứng khác biệt khi nới dấu `?` & hỏi thừa |
| **`H2`** (`126` cụm đa nguồn) | **Auto-grader (Chính)** | **`29.10%`** | `13.58%` | **`+15.52 pp`** | `[+6.17, +24.61] pp` | `46` | `0.0021` | **`0.0042`** | **Có** | Có ý nghĩa thống kê; CI dưới `< +10 pp` (chưa chứng minh mức thực tế) |
| **`H2`** (`126` cụm đa nguồn) | Chấm lại mù (Độ nhạy) | `26.98%` | `28.92%` | `-1.94 pp` | `[-8.73, +5.20] pp` | `30` | `0.6111` | `0.6217` | Không | Không đủ bằng chứng khác biệt khi nới dấu `?` & hỏi thừa |

- **So sánh kiến trúc `M_v3 vs S_v3` (thăm dò, `240` ca × `R = 3`):** giữ vững **`+9.44 pp`** ở **cả hai chế độ chấm** — Auto: `45.00% vs 35.56%` (`CI [+4.18, +14.80] pp`, `p = 4.56e-10`) và Sau chấm mù: `42.92% vs 33.47%` (`CI [+4.50, +15.31] pp`, `95/27` thắng, `p = 4.56e-10`), với chi phí chỉ bằng **`0.455×`** (`$0.5430` vs `$1.1931`).
- **`M_v3 vs K_v3` (thăm dò):** `+0.56 pp` Auto (`45.00% vs 44.44%`, `p = 0.4545`) và `+0.69 pp` Sau chấm mù (`42.92% vs 42.22%`, `p = 0.3323`); `M_v3` đạt `Routing Exact` cao hơn (`97.50% vs 93.33%`).

## 3. Phân rã nguyên nhân chênh lệch giữa Auto-Grader và Chấm lại mù (`549` mục)

| Tầng mẫu / Biến thể | Đã chấm | Đồng thuận | Ghi đè | `Auto False → Human True` | `Auto True → Human False` | Giải thích kỹ thuật |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Tầng `unflagged_sample` (`20%` tự đạt) | `178` | **`177` (`99.44%`)** | `1` | `0` | `1` | Auto-grader cực kỳ chính xác trên các ca `answer` và `abstain` không gắn cờ (`149` answer, `28` abstain, `1` clarify) |
| Tầng `flagged` (`100%` cờ review) | `371` | `225` (`60.65%`) | `146` | `92` | `54` | Tập trung toàn bộ ở ca `clarify` |
| — Riêng `M_v2@v2.1.0` | `140` | `57` (`40.71%`) | `83` | **`83`** | **`0`** | `M_v2` dùng mẫu câu liệt kê bao trùm mọi tiền đề kết thúc bằng dấu `"."` thay vì `"?"`: rớt `0%` ở rubric v3 tất định (đòi `"?"`), nhưng được giám khảo mù cho đạt khi chấm thuần theo nghĩa và không trừ điểm hỏi thừa tiền đề đã biết |
| — Riêng `M_v3` | `150` | `129` (`86.00%`) | `21` | `3` | `18` | `3` mục đạt nhờ diễn đạt `"hai kỳ cần so sánh"`; `18` mục (`6` kịch bản × `3` lượt) bị trừ do bộ trích tiền đề regex hỏi chọn lọc bỏ sót 1 tiền đề bắt buộc (nhóm hàng mã hoá / vùng BI / kỳ gốc) |
| — Riêng `S_v3` / `K_v3` | `118` / `141` | `97` / `119` | `21` / `22` | `3` / `3` | `18` / `19` | Cùng mô hình dịch chuyển `-2.08 pp` / `-2.22 pp` như `M_v3` vì dùng chung tầng `policy/` + `premises.py` |

- **Độ nhất quán Paraphrase (`10` nhóm × `R = 3` = `30` nhóm-lượt):** `M_v3` đạt `50.00% All Pass / 10.00% Flip / 40.00% All Fail` (Auto) và `40.00% / 20.00% / 40.00%` (Sau chấm mù), gấp `5×` (Auto) và `2×` (Sau chấm mù) tỷ lệ `All Pass` của `M_v2` (`10.00%` Auto / `20.00%` Sau chấm mù), trong khi `Same-Query Replicate Flip` chỉ `3.33%`.

## 4. Khoảng cách tổng quát hoá mô tả `dev_v3 − test_v3` (V08)

| Phép so mô tả (`M_v3` Task Success, Auto) | Điểm `dev_v3` (`R=1`, cuối W2) | Điểm `test_v3` (`R=3`, niêm phong) | Chênh lệch (`dev − test`) | Nhận định |
| --- | ---: | ---: | ---: | --- |
| `dev_v3_tune` (`252` ca, builder thấy ca lẻ) → `test_v3` (`240` ca) | `78.17%` | `45.00%` | **`+33.17 pp`** | Hiệu chỉnh BM25 + regex trên `tune` không ngoại suy hết sang cách diễn đạt mở hoàn toàn mới |
| `dev_v3_check` (`129` ca, builder chỉ thấy điểm tổng) → `test_v3` (`240` ca) | `37.21%` | `45.00%` | **`-7.79 pp`** | Tập kiểm kín `dev_v3_check` (`H1 +14.79 pp`, `H2 +13.41 pp`) dự báo trung thực mức tổng quát hoá thực trên `test_v3` (`H1 +8.84 pp`, `H2 +15.52 pp`) |
