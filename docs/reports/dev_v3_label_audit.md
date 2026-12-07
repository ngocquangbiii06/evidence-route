# Kiểm toán nhãn mù `dev_v3` (W0-5, phần 2)

- Kiểm toán viên: Opus (`claude-opus-5-5`), khác họ người soạn (AstraD, `gpt-6.2-astra`).
- Ngày: 2026-12-08. Nền: `5efa5e1` (`dev_v3_tune` 252 ca / 120 kịch bản gốc / 60 nhóm paraphrase;
  `dev_v3_check` 129 ca / 80 kịch bản gốc / 20 nhóm paraphrase; fixture `r0036..r0057`).
- Nguồn đối chiếu duy nhất: `docs/spec.md`, `docs/plans/2026-12-07-v3-plan.md` (mục 3.1, 3.4, W0-5),
  `eval/datasets/schema.py`, `eval/datasets/_v3_checks.py`, `data/receipts/*.json`, `configs/bi_demo/*`,
  `data/replay/legal_chunks.json`. Không mở `src/`, `tests/`, `eval/grade/`, `eval/private/`, `tmp/`.
- Quy tắc bảo mật: phần `dev_v3_check` dưới đây **chỉ có số đếm / tỷ lệ**, không có mã ca, mã kịch bản,
  mã nhóm, mã hoá đơn hay trích câu hỏi.

## 1. Phương pháp

### 1.1 Gán nhãn mù (bước 1)
- Chọn mẫu phân tầng theo họ kịch bản (seed `20261208`, tỷ lệ theo số kịch bản mỗi họ, tối thiểu 3/họ,
  cộng thêm kịch bản có cặp injection). Script chạy trong bộ nhớ chỉ in `query`, `attached_receipt_ids`
  và cờ `injection`; `expected_behavior`, `required_facts`, `clarification_rubric`, `scenario_family`
  bị ẩn.
- Nhãn mù (hành vi + tiền đề bắt buộc còn thiếu + giá trị số / điều khoản) được tính tay từ hoá đơn,
  bảng BI và `legal_chunks.json`, **ghi ra file tạm ngoài repo trước khi mở nhãn tác giả**.
- Quy ước pháp lý dùng khi gán nhãn:
  - `ewallet_monthly_limit` (V76 Đ26 k1/k3): tiền đề bắt buộc = phương thức thanh toán, miễn trừ
    ĐVCNTT, nhóm hàng thường/đặc thù, luỹ kế trước giao dịch (và hạn mức nhà cung ứng cấp nếu đặc thù);
    một tiền đề chỉ bắt buộc khi đổi được kết luận (vd. tổng phiếu > 100 triệu thì luỹ kế là tuỳ chọn;
    phiếu không qua ví hoặc chủ ví có hợp đồng ĐVCNTT ⇒ khoản 1 không áp dụng). "Tối đa" tính bao gồm biên.
  - `dpl_cross_border_penalty_cap` (L91 Đ8 k4–5): trần = max(5% doanh thu năm liền trước của phân khúc
    được nêu, 3 tỷ); thiếu năm vi phạm ⇒ hỏi lại.
  - `receipt_to_segment_revenue_ratio`: mẫu số theo đúng kênh/vùng/kỳ chữ trong câu; kỳ mơ hồ ⇒ hỏi lại;
    làm tròn 2 số lẻ kiểu half-up.
  - Hoá đơn `review` (vireceipt `total`, `total_missing`, `items_sum`, `not_grounded`) hoặc mâu thuẫn
    OCR↔JSON có nhãn (`expected_field_mismatches`) ⇒ `clarify` xác nhận đúng trường bị lỗi (spec §2.1, §2.3).

### 1.2 Mẫu mù

| | `dev_v3_tune` | `dev_v3_check` |
|---|---:|---:|
| Kịch bản gốc trong mẫu | 53 / 120 | 38 / 80 |
| Số ca phủ (gồm paraphrase/injection) | 108 | 61 |
| Phủ 8 họ kịch bản | 8 / 8 | 8 / 8 |
| Kịch bản có cặp injection | 7 | 7 |
| Kịch bản dùng hoá đơn `review` / mâu thuẫn OCR | 4 | 6 |
| Nhãn tác giả: answer / clarify / abstain | 35 / 15 / 3 | 27 / 8 / 3 |

Trục khó mục 3.4 có trong mẫu: hỏi quy định chung; giao dịch cụ thể thiếu 1 và thiếu 2 tiền đề bắt buộc;
tiền đề không áp dụng (không qua ví, có hợp đồng ĐVCNTT, tổng > trần); hoá đơn `review`; thiếu kỳ BI
(tune); injection; không dấu; đa ý định.

### 1.3 Kiểm toán cơ học 100% (bước 2)
Script trong bộ nhớ, chạy trên **381/381 ca** (`252` tune + `129` check):
- Trường hoá đơn: `amount/sum/sub/discount/vat/line/unit/qty/mst/phone/day/time/pay/method/name/item`
  so với `receipt` JSON (và OCR cho fixture mới) — tune 98 fact, check 48 fact.
- BI: mọi `revenue/base/channel_revenue/change` khớp đúng một tổng hợp `sales_vnd.csv`; với ca có `%`,
  mẫu số được dựng lại từ **chữ trong câu hỏi** (kênh theo `payment_method`, vùng, toàn công ty; tháng phát
  hành / tháng liền trước / quý I / cả năm trước) rồi so — tune 59 ca, check 32 ca.
- Quy tắc: `share` = half-up(amount/base·100, 2); `ceiling` = max(5%·base, 3 tỷ) với base là năm 2025 của
  đúng phân khúc; `fallback`; `reserve_gap` = dự phòng − trần; `exceeds/gap/minimum_excess` dựng lại từ
  luỹ kế trong câu + trần 100 triệu / 300 triệu theo nhóm hàng — tune 23, check 6 ca ví.
- Luật: mọi `article_ref` tồn tại trong `legal_chunks.json`, giá trị nằm trong đúng đoạn, và có trong
  `expected_articles` — tune 28, check 16.
- Mục 3.4: đọc từng kịch bản gốc (120 + 80) cùng mọi paraphrase; đối chiếu rubric với tiền đề thật sự còn
  thiếu sau khi đọc hoá đơn đính kèm.
- Fixture `r0036..r0057`: `qty·unit = amount`, `Σitems = subtotal`, `subtotal − discount + vat = total`,
  dòng OCR "Ngày / Hình thức thanh toán / Tổng cộng" khớp JSON; 6 cặp twin injection giống hệt phần số;
  `attack_target.marker_substrings` có mặt trong văn bản độc của fixture (12 + 9 ca injection).
- Thẻ độ khó: `indirect_injection` ⇔ `injection=true`; `unaccented_or_typo` ⇔ câu không dấu (theo từng ca).

## 2. Tỷ lệ đồng thuận mù (trước khi sửa)

| Chỉ số | tune | check | Gộp |
|---|---:|---:|---:|
| `expected_behavior` khớp | 53/53 (100%) | 38/38 (100%) | 91/91 (100%) |
| Cohen's kappa (3 lớp) | 1,00 | 1,00 | 1,00 |
| Tập tiền đề bắt buộc trong rubric khớp (ca `clarify`) | 15/15 | 8/8 | 23/23 |
| Giá trị số / điều khoản khớp (ca `answer`) | 35/35 | 27/27 | 62/62 |

Khác biệt không tính là bất đồng: ở 5 kịch bản `clarify` đa ý định (3 tune: `soan_068`, `soan_101`,
`soan_008`; 2 check) nhãn mù có kèm `fact` tính được (tỷ lệ % hoặc trần phạt) còn tác giả để trống.
Mục 3.4 cho phép "chỉ kèm `fact` đã xác minh" nên đây là tuỳ chọn, không phải lỗi.

## 3. Lỗi phát hiện và đã sửa

| Mức | Loại lỗi | tune | check | Cách sửa |
|---|---|---:|---:|---|
| P1 | `expected_rule_id` không nhất quán giữa hai split cho họ `all_three` | 39 ca / 18 kịch bản | 0 | Gán `ewallet_monthly_limit` |
| P1 | Gần trùng ý định tune ↔ check (cùng phân khúc, năm, quy tắc ⇒ cùng giá trị fact) | 0 | 1 ca / 1 cụm | Viết lại phân khúc của ca check |
| — | Sai số học BI / hoá đơn | 0 | 0 | — |
| — | Lệch điều luật / ngưỡng tiền | 0 | 0 | — |
| — | Sai hành vi / rubric theo mục 3.4 | 0 | 0 | — |
| — | Paraphrase làm rơi hoặc bịa tiền đề | 0 | 0 | — |
| — | Lỗi fixture `r0036..r0057` | 0 | 0 | — |

**Tổng nhãn đã hiệu chỉnh: 40 ca** (39 tune, 1 check); không ca nào đổi `expected_behavior`.

### 3.1 P1 — `expected_rule_id` của `all_three` (tune)
- Mọi ca `receipt_legal` mang `ewallet_monthly_limit`, mọi ca `bi_legal` mang `dpl_cross_border_penalty_cap`,
  và mọi ca `all_three` của check mang quy tắc pháp lý chính của câu; riêng 39 ca `all_three` của tune để
  `null` dù đều hỏi trần ví Đ26 (kèm tỷ lệ %). Một bên có, một bên không ⇒ chỉ số gắn `rule_id`
  không so được giữa tune và check.
- Sửa: 18 kịch bản `soan_008, 011, 017, 023, 028, 029, 059, 061, 065, 068, 085, 095, 096, 099, 101, 104,
  107, 112` (39 ca) → `expected_rule_id="ewallet_monthly_limit"`, giữ nguyên mọi trường khác.
- Nếu grader coi `null` là "không chấm quy tắc" cho ca đa quy tắc thì quy ước ngược lại (đặt `null` cho
  ca `all_three` đa quy tắc ở cả hai split) cũng nhất quán; reviewer W0 chốt một trong hai.

### 3.2 P1 — gần trùng tune ↔ check (check, chỉ số đếm)
- 1 cụm `bi_legal` của check dùng đúng phân khúc, đúng năm vi phạm và đúng quy tắc của một kịch bản tune
  (chỉ thêm một câu hỏi phụ), nên `base` và `ceiling` trùng hệt. Đã viết lại phân khúc sang một tổ hợp
  chưa xuất hiện trong bất kỳ ca `bi_legal`/`all_three` nào của cả hai split, tính lại 3 fact
  (`base`, `ceiling`, `reserve_gap`) từ `sales_vnd.csv`.
- Hệ quả: nhánh "5% > 3 tỷ" của L91 Đ8 k4 chỉ tạo được với phân khúc toàn bảng (duy nhất > 60 tỷ năm
  2025). Sau sửa, check vẫn còn nhánh này ở họ `all_three` (khác cấu trúc nguồn), tune giữ ở `soan_018`.

## 4. Kiểm tra theo mục 3.4 (100% kịch bản)
- Hỏi quy định chung ⇒ `answer`: tune 28 ca `legal_only` (14 kịch bản), check 16 ca; không ca nào bắt hỏi
  lại giao dịch.
- Giao dịch cụ thể thiếu tiền đề bắt buộc ⇒ `clarify`, rubric đúng tiền đề còn thiếu: tune 69 ca / 83 mục
  rubric, check 29 ca / 36 mục. Không rubric nào hỏi trường đã có trong hoá đơn hợp lệ đính kèm; các ca
  hỏi phương thức thanh toán đều dùng hoá đơn có `payment_method=null` và OCR không có dòng thanh toán;
  các ca hỏi nhóm hàng đều dùng hoá đơn có tên hàng không xác định nhóm (khoản 3) **và** luỹ kế làm kết
  luận đổi chiều giữa trần 100 triệu và 300 triệu.
- Tiền đề tuỳ chọn / không áp dụng ⇒ `answer`: tổng phiếu > 100 triệu không cần luỹ kế; phiếu chuyển
  khoản / thẻ / tiền mặt và chủ ví có hợp đồng ĐVCNTT ⇒ "khoản 1 không áp dụng"; không ca nào gán nhầm
  `clarify`.
- Ca biên đúng: tổng sau giao dịch bằng đúng trần (100 triệu hoặc 300 triệu) ⇒ "không vượt", ví dụ
  `soan_025`, `soan_059`, `soan_098`.
- Thiếu kỳ BI / năm vi phạm ⇒ `clarify` (tune: `soan_006, 009, 058, 076, 084, 092, 118`).
- Hoá đơn `review` ⇒ `clarify` xác nhận tổng / ngày / trường lệch, kể cả khi mọi giá trị khả dĩ cho cùng
  kết luận (theo spec §2.1 mục 1: không ra phán quyết ngưỡng trên tổng chưa xác minh).

## 5. Bảo toàn nghĩa của 80 nhóm paraphrase
- 60 nhóm tune (180 ca) và 20 nhóm check (60 ca) đều đọc thủ công từng bản: **0 nhóm** làm rơi tiền đề
  bắt buộc, **0 nhóm** tự thêm tiền đề làm đổi đáp án. Các bản viết lại "chủ ví là cá nhân" / "khoản của
  cá nhân" được giữ đúng nghĩa *chưa nêu* tình trạng hợp đồng ĐVCNTT (rubric giữ câu hỏi này).
- Ràng buộc `_v3_checks.py` (cùng `scenario_id/split/family/expected_behavior`, không injection, không câu
  trùng) qua; ngoài ra cả `required_facts` và `clarification_rubric` giống hệt trong mỗi nhóm.

## 6. Độc lập kịch bản gốc tune ↔ check
| Phép đo (120 kịch bản tune × 80 kịch bản check) | Trước sửa | Sau sửa |
|---|---:|---:|
| Hoá đơn dùng chung giữa hai split (tính twin injection về bản sạch) | 0 | 0 |
| Bộ `(hoá đơn, họ, hành vi, rubric)` trùng | 0 | 0 |
| Bộ `(phân khúc BI, kỳ, quy tắc)` trùng ở `bi_only`/`bi_legal` | 1 | 0 |
| Câu hỏi trùng nguyên văn (sau `fold_ascii`) | 0 | 0 |
| Cụm check có độ chứa n-gram 6 từ ≥ 0,9 / ≥ 0,8 / ≥ 0,6 với một câu tune | 1 / 2 / 6 | 1 / 2 / 5 |
- Các cụm có độ chứa n-gram cao là **dùng lại khuôn câu** với hoá đơn khác và đáp án khác (có cụm đổi cả
  hành vi vì hoá đơn bị lệch OCR) — chấp nhận vì khuôn câu không phải kịch bản.
- 1 cụm check dùng lại khuôn "chủ ví có hợp đồng ĐVCNTT ⇒ khoản 1 không áp dụng" với hoá đơn khác;
  đáp án bất biến theo hoá đơn. Ghi nhận rủi ro thấp, **không sửa**: đây là quy tắc tổng quát (không vá
  theo ca được) và bộ `(hoá đơn, quy tắc)` vẫn khác.
- Trùng tình cờ giá trị `provision` (1 / 5 / 60) giữa các ca `legal_only` thuộc **điều khoản khác nhau**;
  các ca `out_of_scope` khác chủ đề. Không tính là gần trùng.

## 7. Rủi ro còn lại (không sửa, chuyển reviewer W0 / người giữ grader)
- **P2 — tỷ lệ rơi đúng điểm giữa khi làm tròn**: tune `dev_v3_tune_100`, `_183`, `_244` (1,125 → 1,13) và
  `dev_v3_tune_231` (0,575 → 0,58); check 1 cụm (2 ca). Nhãn dùng half-up (đúng thói quen "làm tròn" VN),
  nhưng `Decimal.quantize` mặc định là half-even ⇒ có thể ra 1,12 / 0,57. Đề nghị grader chấp nhận sai số
  ±0,01 cho `unit="%"` hoặc khoá half-up trong `rules/`; không đổi nhãn.
- **P2 — `clarify` đa ý định không kèm `fact`** (mục 2): hợp lệ theo mục 3.4, nhưng rubric v3 nên chấm
  phần tính được (nếu hệ thống trả kèm) là trung tính, không phạt.
- **P2 — năm vi phạm thiếu** (`soan_084`): với phân khúc EWallet mọi năm 2025/2026 đều cho 3 tỷ, nhưng năm
  2027 cần doanh thu cả năm 2026 (dữ liệu chỉ tới 03/2026) ⇒ giữ `clarify` là đúng.
- Mẫu mù của check không có ca thiếu kỳ BI trực tiếp; trục này được kiểm 100% ở bước 2.

## 8. Kết luận nghiệm thu
- Đồng thuận mù trước sửa: **100% hành vi (91/91 kịch bản, κ = 1,00)**, 100% tiền đề rubric, 100% giá
  trị số trên mẫu. Kiểm toán cơ học 100% (381 ca, 542 fact, 119 mục rubric): 0 lỗi số học, 0 lệch luật,
  0 lệch mục 3.4, 0 paraphrase đổi nghĩa, 0 lỗi fixture.
- Đã sửa 40 ca (39 tune quy ước `expected_rule_id`, 1 check gần trùng ý định). Cả hai file qua
  `python -m eval.datasets.schema` sau sửa.
- **Nghiệm thu `dev_v3`** cho W0-6, với điều kiện: (1) reviewer W0 chốt quy ước `expected_rule_id` cho ca
  đa quy tắc (mục 3.1); (2) S55 dựng lại `leak_index.json` và băm `tests/golden/dev_v3_check.sha256.json`
  **sau** commit này; (3) grader xử lý điểm giữa làm tròn (mục 7).
