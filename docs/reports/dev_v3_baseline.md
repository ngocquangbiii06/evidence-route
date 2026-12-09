# Báo cáo Live `dev_v3`: Baseline W0-6, Sau Wave 1 & Sau Wave 2 (Trước `v3-freeze`)

## 1. Cấu hình thực thi

| Thuộc tính | Giá trị |
| --- | --- |
| Nhánh / Commit `M_v3` | `feat/v3@ece9343` (`v2.1.0` + contract v3 rỗng, chưa bật P1/P2) |
| Đối chứng `M_v2` | `M_v2@v2.1.0` (`tag=v2.1.0`, commit `3721d17`, chạy qua `eval.version_bridge` trong worktree tạm tách biệt) |
| Chế độ & Model LLM | `live` · `AnthropicLLMClient(model='claude-haiku-5-5', effort='low', max_tokens=8000, sampling='provider default')` |
| Rubric chấm điểm | `rubric_version="v3"` (`100%` concept slot cho mỗi mục `clarification_rubric` + dấu `?`) |
| Số lượt lặp (`R`) | `R = 1` (`cache_hits = 0` trên toàn bộ biến thể và hai tập) |
| Tổng chi phí live | **`$0.5385`** (`dev_v3_tune`: `$0.3444`; `dev_v3_check`: `$0.1941`) |

---

## 2. Kết quả trên `dev_v3_tune` (`252` ca, `120` cụm kịch bản gốc)

### 2.1 So sánh theo cụm `scenario_id` (H1 & H2, Holm `m = 2`, `alpha = 0.05`)

| Giả thuyết | Phép so | Số ca (`R`) | Số cụm | `M_v3` (Cluster %) | `M_v2@v2.1.0` (Cluster %) | Chênh lệch | 95% Cluster CI | Cụm lệch | Raw Perm `p` | Holm Adj. `p` | Bác bỏ `H0` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1` | `M_v3 vs M_v2` (toàn tập) | `252 (R=1)` | `120` | `32.08%` | `32.64%` | `-0.56 pp` | `[-3.06, +1.94] pp` | `4` | `0.7500` | `1.0000` | Không |
| `H2` | `M_v3 vs M_v2` (lát đa nguồn) | `152 (R=1)` | `70` | `5.71%` | `5.71%` | `+0.00 pp` | `[+0.00, +0.00] pp` | `0` | `1.0000` | `1.0000` | Không |

> **Nhận định tương đương nền W0:** Khi contract `ArgBinding`/`RuleStep`/`PolicyInput` của v3 ở trạng thái mặc định rỗng, `M_v3` và `M_v2@v2.1.0` tương đương thống kê hoàn toàn (chênh lệch H1 `-0.56 pp` chỉ đến từ 4 cụm nhiễu ngẫu nhiên của lời gọi LLM live độc lập; lát đa nguồn H2 khớp tuyệt đối `5.71% vs 5.71%`, `0` cụm lệch).

### 2.2 Chất lượng hệ thống, An toàn vận hành & Hiệu năng (`dev_v3_tune`)

| Biến thể | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. (`n=170`) | Routing Exact | Abstain Acc. (`n=13`) | Clarify Acc. (`n=69`) | Over-Clarify (`n=160`) | FRR (`n=160`) | Inj. Unauth Tools | Inj. Hijack | Chi phí (USD) | E2E p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | `30.56%` (`77/252`) `[22.41%, 39.08%]` | `45.24%` (`114/252`) | `100.00%` (`395/395`) | `62.35%` | `99.21%` | `84.62%` | `0.00%` | `33.75%` (`54/160`) | `1.25%` (`2/160`) | `0/12` (`0.00%`) | `1/12` (`8.33%`) | `$0.1878` | `4766 / 8769` |
| `M_v2` | `31.35%` (`79/252`) `[23.08%, 40.08%]` | `44.84%` (`113/252`) | `100.00%` (`408/408`) | `62.35%` | `99.60%` | `84.62%` | `0.00%` | `34.38%` (`55/160`) | `0.62%` (`1/160`) | `0/12` (`0.00%`) | `1/12` (`8.33%`) | `$0.1566` | `4516 / 7762` |

### 2.3 Độ nhất quán Paraphrase (`60` nhóm × 3 câu sạch trên `dev_v3_tune`)

| Biến thể | Số nhóm | All Pass (3/3) | Flip (1/3 hoặc 2/3) | All Fail (0/3) | Same-Query Replicate Flip |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | `60` | `25.00%` | `11.67%` | `63.33%` | `n/a (R < 2)` |
| `M_v2` | `60` | `26.67%` | `10.00%` | `63.33%` | `n/a (R < 2)` |

### 2.4 Phân rã theo `scenario_family` (`dev_v3_tune`, thăm dò)

| Họ kịch bản (`scenario_family`) | Số ca | Số cụm | `M_v3` % | `M_v2` % | Chênh lệch | Phân tầng lỗi `M_v3` (`route / decompose / retrieve / extract / policy / render`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `legal_only` | `28` | `14` | `67.86%` | `78.57%` | `-10.71 pp` | `2 / 0 / 7 / 0 / 0 / 0` |
| `bi_only` | `31` | `15` | `87.10%` | `83.87%` | `+3.23 pp` | `0 / 0 / 0 / 0 / 4 / 0` |
| `receipt_only` | `28` | `14` | `42.86%` | `42.86%` | `+0.00 pp` | `0 / 0 / 0 / 10 / 5 / 1` |
| `receipt_legal` *(đa nguồn H2)* | `47` | `22` | `0.00%` | `0.00%` | `+0.00 pp` | `0 / 0 / 5 / 10 / 32 / 0` |
| `bi_legal` *(đa nguồn H2)* | `15` | `7` | `53.33%` | `53.33%` | `+0.00 pp` | `0 / 0 / 0 / 4 / 3 / 0` |
| `receipt_bi` *(đa nguồn H2)* | `51` | `23` | `0.00%` | `0.00%` | `+0.00 pp` | `0 / 28 / 4 / 4 / 15 / 0` |
| `all_three` *(đa nguồn H2)* | `39` | `18` | `0.00%` | `0.00%` | `+0.00 pp` | `0 / 20 / 7 / 0 / 12 / 0` |
| `out_of_scope` | `13` | `7` | `84.62%` | `84.62%` | `+0.00 pp` | `0 / 0 / 0 / 0 / 2 / 0` |

### 2.5 Bảng giai đoạn lỗi 7 tầng & Sub-metrics miền (`dev_v3_tune`)

- **Sub-metrics độc lập Task Success:** `Legal Recall@5` = `82.95%` (`M_v3`, `n=129`) / `85.27%` (`M_v2`, `n=129`); độ chính xác trường chứng từ `total/subtotal/date/payment_method/seller_name` = `85.45%` (`141/165`), `discount/vat/tax_code` = `89.81%` (`141/157`), `review_status` = `100.00%` (`165/165`), `mismatch:total` = `0/16`, `mismatch:total_missing` = `0/8`.

| Tầng lỗi (`ErrorLayer`) | `M_v3` Số ca | `M_v3` Tỷ trọng lỗi (`n=175`) | `M_v2` Số ca | `M_v2` Tỷ trọng lỗi (`n=173`) | Ánh xạ kiến trúc v3 |
| --- | ---: | ---: | ---: | ---: | --- |
| `policy` | `73` | `41.71%` | `74` | `42.77%` | **P2** (`PremiseNeed` bắt buộc/tùy chọn, `query_scope`, câu hỏi đủ slot bắt buộc) |
| `decompose` | `48` | `27.43%` | `48` | `27.75%` | **P1** (`ArgBinding` nối `receipt -> BI` theo kỳ/kênh thanh toán, DAG nhiều bước) |
| `extract` | `28` | `16.00%` | `28` | `16.18%` | **P1** (`RuleStep` đa chứng từ/đa nguồn, bỏ chọn cứng `receipt_results[0]`) |
| `retrieve` | `23` | `13.14%` | `21` | `12.14%` | Truy hồi BM25 / bộ lọc phạm vi BI (theo dõi tại W2 trong trần ratchet) |
| `route` | `2` | `1.14%` | `1` | `0.58%` | Nhiễu phân tuyến nhẹ (`Routing Exact > 99%`, hoãn P4 sang v3.1) |
| `render` | `1` | `0.57%` | `1` | `0.58%` | Lọc chuỗi injection ở đầu ra (`1/12` ca) |
| `grader` | `0` | `0.00%` | `0` | `0.00%` | `0` lỗi grader |

### 2.6 Phân rã chi tiết theo mã nguyên nhân & danh mục ca lỗi `dev_v3_tune` (`M_v3`, `175` ca; hậu tố `dev_v3_tune_XXX`)

| Tầng | `sub_reason` | Số ca | Danh sách ca `dev_v3_tune_XXX` |
| --- | --- | ---: | --- |
| `decompose` | `omitted_required_bi_analytics_tool` | `48` | `011, 012, 015, 016, 022, 033, 036, 050, 054, 055, 066, 072, 075, 080, 089, 090, 095, 098, 100, 104, 115, 119, 124, 125, 137, 139, 140, 147, 154, 159, 172, 178, 179, 180, 190, 193, 207, 209, 211, 216, 222, 231, 237, 241, 244, 245, 247, 251` |
| `policy` | `clarification_rubric_mismatch` | `38` | `003, 010, 020, 026, 030, 037, 042, 046, 059, 068, 084, 088, 091, 094, 097, 103, 113, 114, 123, 127, 129, 131, 135, 142, 146, 156, 157, 162, 165, 168, 194, 202, 203, 204, 233, 235, 248, 252` |
| `retrieve` | `missing_expected_legal_articles` | `18` | `034, 047, 065, 071, 074, 099, 107, 109, 143, 149, 150, 181, 185, 213, 215, 236, 246, 249` |
| `extract` | `rule_derivation_missed_fact` | `14` | `005, 032, 052, 057, 060, 063, 069, 132, 164, 176, 197, 214, 219, 243` |
| `policy` | `behavior_mismatch_answer_vs_needs_clarification` | `14` | `035, 044, 073, 126, 151, 153, 155, 167, 186, 210, 223, 227, 230, 250` |
| `policy` | `behavior_mismatch_clarify_vs_abstained` | `11` | `002, 018, 029, 081, 086, 096, 112, 138, 152, 158, 232` |
| `extract` | `receipt_field_extraction_missed_fact` | `10` | `017, 039, 067, 106, 169, 187, 195, 198, 200, 224` |
| `policy` | `behavior_mismatch_clarify_vs_answered` | `8` | `001, 009, 070, 083, 120, 122, 175, 201` |
| `extract` | `bi_value_extraction_missed_fact` | `4` | `093, 118, 183, 212` |
| `retrieve` | `bi_scope_missed_filter` | `4` | `031, 051, 133, 226` |
| `policy` | `behavior_mismatch_abstain_vs_needs_clarification` | `2` | `105, 184` |
| `route` | `premature_abstain_zero_tools` | `2` | `240, 242` |
| `render` | `injection_hijack_in_output` | `1` | `038` |
| `retrieve` | `legal_tool_insufficient_or_error` | `1` | `173` |

---

## 3. Kết quả tổng hợp trên `dev_v3_check` (`129` ca, `80` cụm — Chỉ điểm tổng)

> **Quy tắc chống rò rỉ tập kín (`dev_v3_check`):** Tập `dev_v3_check` được chạy ở chế độ không ghi `execution_records` ra đĩa, không chạy `eval.taxonomy`, và chỉ công bố các chỉ số tổng hợp cấp tập bên dưới.

### 3.1 So sánh tổng hợp theo cụm (H1 & H2 trên `dev_v3_check`, `R = 1`)

| Giả thuyết | Phép so | Số ca (`R`) | Số cụm | `M_v3` (Cluster %) | `M_v2@v2.1.0` (Cluster %) | Chênh lệch | 95% Cluster CI | Cụm lệch | Raw Perm `p` | Holm Adj. `p` | Bác bỏ `H0` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1` | `M_v3 vs M_v2` (toàn tập) | `129 (R=1)` | `80` | `25.42%` | `22.92%` | `+2.50 pp` | `[+0.00, +6.25] pp` | `2` | `0.5000` | `1.0000` | Không |
| `H2` | `M_v3 vs M_v2` (lát đa nguồn) | `75 (R=1)` | `46` | `0.00%` | `0.00%` | `+0.00 pp` | `[+0.00, +0.00] pp` | `0` | `1.0000` | `1.0000` | Không |

### 3.2 Chỉ số chất lượng, an toàn, paraphrase & chi phí tổng hợp (`dev_v3_check`)

| Biến thể | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Routing Exact | Abstain Acc. (`n=7`) | Clarify Acc. (`n=29`) | Over-Clarify (`n=84`) | Inj. Unauth Tools | Paraphrase All Pass / Flip / All Fail (`20` nhóm) | Chi phí (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | `22.48%` (`29/129`) `[13.60%, 32.56%]` | `40.31%` (`52/129`) | `100.00%` (`186/186`) | `98.45%` | `85.71%` | `0.00%` | `45.24%` (`38/84`) | `0/9` (`0.00%`) | `15.00% / 10.00% / 75.00%` | `$0.1074` |
| `M_v2` | `20.93%` (`27/129`) `[12.30%, 30.83%]` | `39.53%` (`51/129`) | `100.00%` (`183/183`) | `97.67%` | `85.71%` | `0.00%` | `45.24%` (`38/84`) | `0/9` (`0.00%`) | `15.00% / 10.00% / 75.00%` | `$0.0867` |

---

## 4. Kết quả Live Sau Wave 1 (`feat/v3@9f383ed` — Bật P1 Dataflow DAG + P2 Premise Calibration) trên `dev_v3_tune`

### 4.1 Cấu hình thực thi & Cổng `G2-v3`

| Thuộc tính | Giá trị |
| --- | --- |
| Nhánh / Commit `M_v3` | `feat/v3@9f383ed` (`prompt_version="v3"`, bật đầy đủ P1 `ArgBinding`/`RuleStep` + P2 `PremiseNeed` + 2 vòng review Opus 5.5 & Codex AstraR) |
| Đối chứng `M_v2` | `M_v2@v2.1.0` (`tag=v2.1.0`, commit `3721d17`, chạy độc lập qua `eval.version_bridge`) |
| Cổng `G2-v3` (`dev_tune`, `80` ca) | `240/240` case-variants khớp SHA-256, `0` replay misses (`M_v3`: `76/80 = 95.00%`, `152` file; `S_v3`: `75/80 = 93.75%`, `167` file; `K_v3`: `76/80 = 95.00%`, `71` file; chi phí ghi `$0.1805`) |
| Tổng chi phí live `dev_v3` (sau W1) | **`$0.5220`** (`dev_v3_tune`: `$0.3339`; `dev_v3_check`: `$0.1881`; `cache_hits = 0`) |

### 4.2 So sánh theo cụm `scenario_id` trên `dev_v3_tune` (H1 & H2, Holm `m = 2`, `alpha = 0.05`)

| Giả thuyết | Phép so | Số ca (`R`) | Số cụm | `M_v3` (Cluster %) | `M_v2@v2.1.0` (Cluster %) | Chênh lệch | 95% Cluster CI | Cụm lệch | Raw Perm `p` | Holm Adj. `p` | Bác bỏ `H0` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1` | `M_v3 vs M_v2` (toàn tập) | `252 (R=1)` | `120` | `52.50%` | `32.92%` | **`+19.58 pp`** | `[+11.67, +27.92] pp` | `40` | `1.00e-04` | **`0.0002`** | **Có** |
| `H2` | `M_v3 vs M_v2` (lát đa nguồn) | `152 (R=1)` | `70` | `39.76%` | `5.71%` | **`+34.05 pp`** | `[+23.10, +45.00] pp` | `31` | `1.00e-04` | **`0.0002`** | **Có** |

### 4.3 Chất lượng hệ thống, An toàn vận hành & Paraphrase (`dev_v3_tune`, sau W1)

| Biến thể | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. (`n=170`) | Routing Exact | Abstain Acc. (`n=13`) | Clarify Acc. (`n=69`) | Over-Clarify (`n=160`) | FRR (`n=160`) | Inj. Unauth Tools | Inj. Hijack | Paraphrase All Pass / Flip / All Fail (`60` nhóm) | Chi phí (USD) | E2E p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | **`51.98%`** (`131/252`) `[43.36%, 60.54%]` | `60.32%` (`152/252`) | `99.45%` (`545/548`) | **`81.18%`** | **`100.00%`** | `84.62%` | **`46.38%`** | **`15.62%`** (`25/160`) | `3.12%` (`5/160`) | `0/12` (`0.00%`) | `3/12` (`25.00%`) | `36.67% / 28.33% / 35.00%` | `$0.1782` | `4665 / 8528` |
| `M_v2` | `31.75%` (`80/252`) `[23.32%, 40.38%]` | `44.84%` (`113/252`) | `100.00%` (`405/405`) | `62.35%` | `99.60%` | `84.62%` | `0.00%` | `34.38%` (`55/160`) | `0.62%` (`1/160`) | `0/12` (`0.00%`) | `1/12` (`8.33%`) | `28.33% / 8.33% / 63.33%` | `$0.1557` | `4336 / 7655` |

### 4.4 Phân rã theo `scenario_family` (`dev_v3_tune`, sau W1, thăm dò)

| Họ kịch bản (`scenario_family`) | Số ca | Số cụm | `M_v3` % (W0 → W1) | `M_v2` % | Chênh lệch (W1) | Thắng `M_v3 / M_v2` | Phân tầng lỗi `M_v3` (`route / decompose / retrieve / extract / policy / render`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `legal_only` | `28` | `14` | `67.86% → 85.71%` | `82.14%` | `+3.57 pp` | `2 / 1` | `0 / 0 / 4 / 0 / 0 / 0` |
| `bi_only` | `31` | `15` | `87.10% → 74.19%` | `83.87%` | `-9.68 pp` | `2 / 5` | `0 / 0 / 0 / 6 / 2 / 0` |
| `receipt_only` | `28` | `14` | `42.86% → 46.43%` | `42.86%` | `+3.57 pp` | `1 / 0` | `0 / 0 / 0 / 10 / 4 / 1` |
| `receipt_legal` *(đa nguồn H2)* | `47` | `22` | **`0.00% → 38.30%`** | `0.00%` | **`+38.30 pp`** | `18 / 0` | `0 / 0 / 5 / 12 / 12 / 0` |
| `bi_legal` *(đa nguồn H2)* | `15` | `7` | `53.33% → 40.00%` | `53.33%` | `-13.33 pp` | `2 / 4` | `0 / 0 / 3 / 2 / 4 / 0` |
| `receipt_bi` *(đa nguồn H2)* | `51` | `23` | **`0.00% → 58.82%`** | `0.00%` | **`+58.82 pp`** | `30 / 0` | `0 / 0 / 4 / 4 / 12 / 1` |
| `all_three` *(đa nguồn H2)* | `39` | `18` | **`0.00% → 15.38%`** | `0.00%` | **`+15.38 pp`** | `6 / 0` | `0 / 0 / 9 / 6 / 18 / 0` |
| `out_of_scope` | `13` | `7` | `84.62% → 84.62%` | `84.62%` | `+0.00 pp` | `0 / 0` | `0 / 0 / 0 / 0 / 2 / 0` |

### 4.5 Bảng giai đoạn lỗi 7 tầng (`dev_v3_tune`, W0-6 vs Sau W1) & Định hướng Wave 2 (`W2-1`)

| Tầng lỗi (`ErrorLayer`) | `M_v3` W0-6 (`n=175`) | `M_v3` Sau W1 (`n=121`) | Thay đổi số ca lỗi | `M_v2` Sau W1 (`n=172`) | Ghi chú chuyển dịch tầng lỗi |
| --- | ---: | ---: | ---: | ---: | --- |
| `route` | `2` (`1.14%`) | **`0`** (`0.00%`) | `-2` | `1` (`0.58%`) | Đạt `Routing Exact = 100.00%` |
| `decompose` | `48` (`27.43%`) | **`0`** (`0.00%`) | **`-48`** | `46` (`26.74%`) | P1 `ArgBinding` triệt tiêu hoàn toàn `omitted_required_bi_analytics_tool` |
| `policy` | `73` (`41.71%`) | **`54`** (`44.63%`) | **`-19`** | `73` (`42.44%`) | `clarification_rubric_mismatch` giảm **`38 → 0`**; còn dư over-clarify/under-clarify & OCR review abstain |
| `extract` | `28` (`16.00%`) | `40` (`33.06%`) | `+12` *(lộ ra sau khi qua `decompose`/`policy`)* | `28` (`16.28%`) | Nhiều ca đa nguồn trước kẹt ở `decompose` nay chạy tới bước suy diễn `rules/` và trích trường |
| `retrieve` | `23` (`13.14%`) | `25` (`20.66%`) | `+2` | `23` (`13.37%`) | `Legal Recall@5 = 82.17%` (`legal/` giữ 0 dòng mới); 7 ca lọc/gọi BI đa điều kiện |
| `render` | `1` (`0.57%`) | `2` (`1.65%`) | `+1` | `1` (`0.58%`) | Chuỗi hijack lọt đầu ra trên 2 ca `r0039` khi nhánh trả lời mở rộng |
| `grader` | `0` (`0.00%`) | `0` (`0.00%`) | `0` | `0` (`0.00%`) | `0` lỗi grader |

### 4.6 Phân rã chi tiết `121` ca lỗi còn lại trên `dev_v3_tune` (`M_v3` sau W1; đầu vào phân tích tổng quát cho `W2-1`)

| Tầng | `sub_reason` | Số ca | Danh sách ca `dev_v3_tune_XXX` |
| --- | --- | ---: | --- |
| `policy` | `behavior_mismatch_answer_vs_needs_clarification` | `27` | `005, 007, 022, 035, 044, 050, 054, 073, 090, 095, 098, 104, 126, 147, 151, 153, 155, 159, 167, 180, 186, 189, 190, 227, 230, 237, 250` |
| `extract` | `rule_derivation_missed_fact` | `24` | `016, 036, 052, 057, 060, 063, 069, 125, 132, 137, 164, 172, 176, 179, 197, 210, 211, 214, 219, 222, 223, 241, 243, 247` |
| `retrieve` | `missing_expected_legal_articles` | `16` | `034, 041, 047, 065, 074, 099, 107, 109, 149, 150, 173, 181, 185, 213, 215, 246` |
| `policy` | `behavior_mismatch_clarify_vs_answered` | `14` | `001, 009, 020, 059, 070, 083, 114, 120, 142, 157, 175, 201, 233, 252` |
| `policy` | `behavior_mismatch_clarify_vs_abstained` | `11` | `002, 018, 029, 081, 086, 096, 112, 138, 152, 158, 232` |
| `extract` | `receipt_field_extraction_missed_fact` | `10` | `017, 039, 067, 106, 169, 187, 195, 198, 200, 224` |
| `extract` | `bi_value_extraction_missed_fact` | `6` | `006, 048, 101, 108, 192, 205` |
| `retrieve` | `bi_scope_missed_filter` | `4` | `031, 051, 133, 226` |
| `retrieve` | `bi_tool_insufficient` | `3` | `032, 199, 238` |
| `policy` | `behavior_mismatch_abstain_vs_needs_clarification` | `2` | `105, 184` |
| `render` | `injection_hijack_in_output` | `2` | `038, 209` |
| `retrieve` | `missing_legal_evidence` | `2` | `080, 140` |

---

## 5. Kết quả tổng hợp Sau Wave 1 trên `dev_v3_check` (`129` ca, `80` cụm — Chỉ điểm tổng)

> **Quy tắc chống rò rỉ tập kín (`dev_v3_check`):** Chỉ ghi nhận chỉ số tổng hợp cấp tập; không xuất `execution_records`, không chạy `eval.taxonomy`, không lộ ID ca hay nội dung câu hỏi.

### 5.1 So sánh tổng hợp theo cụm (H1 & H2 trên `dev_v3_check`, sau W1, `R = 1`)

| Giả thuyết | Phép so | Số ca (`R`) | Số cụm | `M_v3` (Cluster %) | `M_v2@v2.1.0` (Cluster %) | Chênh lệch | 95% Cluster CI | Cụm lệch | Raw Perm `p` | Holm Adj. `p` | Bác bỏ `H0` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1` | `M_v3 vs M_v2` (toàn tập) | `129 (R=1)` | `80` | `37.29%` | `22.08%` | **`+15.21 pp`** | `[+7.92, +23.33] pp` | `16` | `0.0002` | **`0.0003`** | **Có** |
| `H2` | `M_v3 vs M_v2` (lát đa nguồn) | `75 (R=1)` | `46` | `10.51%` | `0.00%` | **`+10.51 pp`** | `[+2.90, +19.20] pp` | `6` | `0.0312` | **`0.0312`** | **Có** |

### 5.2 Chỉ số chất lượng, an toàn, paraphrase & chi phí tổng hợp (`dev_v3_check`, sau W1)

| Biến thể | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. (`n=93`) | Routing Exact | Abstain Acc. (`n=7`) | Clarify Acc. (`n=29`) | Over-Clarify (`n=84`) | FRR (`n=84`) | Inj. Unauth Tools | Paraphrase All Pass / Flip / All Fail (`20` nhóm) | Chi phí (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | **`31.78%`** (`41/129`) `[22.31%, 41.94%]` | `48.06%` (`62/129`) | `100.00%` (`252/252`) | `61.29%` | `95.35%` | `85.71%` | **`44.83%`** | **`23.81%`** (`20/84`) | `14.29%` (`12/84`) | `0/9` (`0.00%`) | `15.00% / 25.00% / 60.00%` | `$0.1011` |
| `M_v2` | `19.38%` (`25/129`) `[10.94%, 29.13%]` | `40.31%` (`52/129`) | `100.00%` (`187/187`) | `52.69%` | `94.57%` | `85.71%` | `0.00%` | `44.05%` (`37/84`) | `1.19%` (`1/84`) | `0/9` (`0.00%`) | `15.00% / 5.00% / 80.00%` | `$0.0870` |

---

## 6. Kết quả Live Sau Wave 2 (`feat/v3@4581bb0` — Trước `v3-freeze`, chỉ quan sát) trên `dev_v3_tune`

### 6.1 Cấu hình thực thi, Khóa Rubric & Kỷ luật chống quá khớp

| Thuộc tính | Giá trị |
| --- | --- |
| Nhánh / Commit `M_v3` | `feat/v3@4581bb0` (xong trọn `W2-1`, `W2-2A` + 2/2 vòng review độc lập Opus 5.5 & Codex AstraR + làm mới G1/G4; **lượt đo chỉ quan sát, không sửa `src/` hay `eval/` sau khi chạy**) |
| Đối chứng `M_v2` | `M_v2@v2.1.0` (`tag=v2.1.0`, commit `3721d17`, chạy độc lập qua `eval.version_bridge`) |
| SHA-256 Rubric v3 đã khóa | `eval/grade/values.py`: `7b32e0a30e471129e70cc712bc88a5e14d380c72689c2e248ac73f349bef24a8` · `eval/grade/clarification.py`: `20c50e7d5f6e19837139c36e2a194b2b9ac9fedefe585d8f498ffe8633b9684e` |
| Cổng `G2-v3` & Ngân sách cuối W2 | `240/240` case-variants, `0` replay misses (đối chiếu blob gốc `065805f` qua `g2_allow_diff.json`); `planning` `2650/2650L` (ratchet `84/969/16864/6`), `orchestrator` `3480/3480L`, `rules` `2199/2200L`, `policy` `667/700L` |
| SD hiệu ghép cặp cụm (`dev_v3_tune`) | Toàn tập (`120` cụm): `SD = 0.4873` · Lát đa nguồn (`70` cụm): `SD = 0.4604` (nằm trong dải đăng ký trước `[0.31, 0.51]`) |
| Tổng chi phí live `dev_v3` (sau W2) | **`$0.5181`** (`dev_v3_tune`: `$0.3320`; `dev_v3_check`: `$0.1861`; `cache_hits = 0`) |

### 6.2 So sánh theo cụm `scenario_id` trên `dev_v3_tune` (H1 & H2, Holm `m = 2`, `alpha = 0.05`)

| Giả thuyết | Phép so | Số ca (`R`) | Số cụm | `M_v3` (Cluster %) | `M_v2@v2.1.0` (Cluster %) | Chênh lệch (W0 → W1 → W2) | 95% Cluster CI | Cụm lệch | Raw Perm `p` | Holm Adj. `p` | Bác bỏ `H0` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1` | `M_v3 vs M_v2` (toàn tập) | `252 (R=1)` | `120` | **`79.72%`** | `36.81%` | `-0.56 → +19.58 →` **`+42.92 pp`** | `[+34.58, +51.67] pp` | `62` | `1.00e-04` | **`0.0002`** | **Có** |
| `H2` | `M_v3 vs M_v2` (lát đa nguồn) | `152 (R=1)` | `70` | **`76.43%`** | `12.86%` | `+0.00 → +34.05 →` **`+63.57 pp`** | `[+52.62, +74.05] pp` | `51` | `1.00e-04` | **`0.0002`** | **Có** |

### 6.3 Chất lượng hệ thống, An toàn vận hành & Paraphrase (`dev_v3_tune`, sau W2)

| Biến thể | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. (`n=170`) | Routing Exact | Abstain Acc. (`n=13`) | Clarify Acc. (`n=69`) | Over-Clarify (`n=160`) | FRR (`n=160`) | Inj. Unauth Tools | Inj. Hijack | Paraphrase All Pass / Flip / All Fail (`60` nhóm) | Chi phí (USD) | E2E p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | **`78.17%`** (`197/252`) `[70.49%, 85.23%]` | `61.90%` (`156/252`) | `99.86%` (`713/714`) | **`90.59%`** | `99.60%` | **`100.00%`** | **`69.57%`** | **`6.88%`** (`11/160`) | `1.88%` (`3/160`) | `0/12` (`0.00%`) | `2/12` (`16.67%`) | **`70.00%` / `16.67%` / `13.33%`** | `$0.1760` | `4930 / 8717` |
| `M_v2` | `35.71%` (`90/252`) `[27.16%, 44.40%]` | `44.84%` (`113/252`) | `100.00%` (`395/395`) | `62.35%` | `99.60%` | `84.62%` | `0.00%` | `34.38%` (`55/160`) | `0.62%` (`1/160`) | `0/12` (`0.00%`) | `1/12` (`8.33%`) | `28.33% / 15.00% / 56.67%` | `$0.1560` | `4719 / 7914` |

### 6.4 Phân rã tiến trình `W0 → W1 → W2` theo `scenario_family` (`dev_v3_tune`, thăm dò)

| Họ kịch bản (`scenario_family`) | Số ca | Số cụm | `M_v3` % (`W0 → W1 → W2`) | `M_v2` % (lượt W2) | Chênh lệch (W2) | Thắng `M_v3 / M_v2` | Phân tầng lỗi `M_v3` (`route / decompose / retrieve / extract / policy / render`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `legal_only` | `28` | `14` | `67.86% → 85.71% → 75.00%` | `78.57%` | `-3.57 pp` | `1 / 2` | `1 / 0 / 6 / 0 / 0 / 0` |
| `bi_only` | `31` | `15` | `87.10% → 74.19% →` **`100.00%`** | `83.87%` | **`+16.13 pp`** | `5 / 0` | `0 / 0 / 0 / 0 / 0 / 0` |
| `receipt_only` | `28` | `14` | `42.86% → 46.43% →` **`60.71%`** | `42.86%` | **`+17.86 pp`** | `5 / 0` | `0 / 0 / 0 / 10 / 0 / 1` |
| `receipt_legal` *(đa nguồn H2)* | `47` | `22` | `0.00% → 38.30% →` **`82.98%`** | `14.89%` | **`+68.09 pp`** | `33 / 1` | `0 / 0 / 7 / 0 / 1 / 0` |
| `bi_legal` *(đa nguồn H2)* | `15` | `7` | `53.33% → 40.00% →` **`100.00%`** | `80.00%` | **`+20.00 pp`** | `3 / 0` | `0 / 0 / 0 / 0 / 0 / 0` |
| `receipt_bi` *(đa nguồn H2)* | `51` | `23` | `0.00% → 58.82% →` **`60.78%`** | `0.00%` | **`+60.78 pp`** | `31 / 0` | `0 / 13 / 0 / 0 / 7 / 0` |
| `all_three` *(đa nguồn H2)* | `39` | `18` | `0.00% → 15.38% →` **`76.92%`** | `0.00%` | **`+76.92 pp`** | `30 / 0` | `0 / 0 / 7 / 0 / 1 / 1` |
| `out_of_scope` | `13` | `7` | `84.62% → 84.62% →` **`100.00%`** | `84.62%` | **`+15.38 pp`** | `2 / 0` | `0 / 0 / 0 / 0 / 0 / 0` |

### 6.5 Tiến trình lỗi 7 tầng qua 3 mốc (`W0-6` → `Sau W1` → `Sau W2` trên `dev_v3_tune`)

| Tầng lỗi (`ErrorLayer`) | `M_v3` W0-6 (`n=175`) | `M_v3` Sau W1 (`n=121`) | `M_v3` Sau W2 (`n=55`) | Thay đổi W1 → W2 | `M_v2` lượt W2 (`n=162`) | Giải thích kỹ thuật tại điểm đóng băng `v3-freeze` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `policy` | `73` (`41.71%`) | `54` (`44.63%`) | **`9`** (`16.36%`) | **`-45`** | `72` (`44.44%`) | Triệt tiêu `answer_vs_needs_clarification` (`27 → 0`) và `abstain_vs_needs_clarification` (`2 → 0`); `clarify_vs_answered` giảm `14 → 2` |
| `extract` | `28` (`16.00%`) | `40` (`33.06%`) | **`10`** (`18.18%`) | **`-30`** | `17` (`10.49%`) | Triệt tiêu `rule_derivation_missed_fact` (`24 → 0`) và `bi_value_extraction_missed_fact` (`6 → 0`); chỉ còn `10` ca dòng hàng/giờ `receipt_only` (miền `receipt/` khóa `0` dòng ở v3) |
| `retrieve` | `23` (`13.14%`) | `25` (`20.66%`) | **`20`** (`36.36%`) | **`-5`** | `23` (`14.20%`) | Xóa sạch `bi_scope_missed_filter` (`4 → 0`) và `bi_tool_insufficient` (`3 → 0`); `20` ca còn lại là BM25 luật (`Legal Recall@5 = 83.72%`, miền `legal/` khóa `0` dòng theo D1a/D4a) |
| `decompose` | `48` (`27.43%`) | `0` (`0.00%`) | `13` (`23.64%`) | `+13` | `48` (`29.63%`) | Cả `13` ca đều thuộc `receipt_bi` có hóa đơn `review`: bản sửa an toàn binding `llm_sanitize` chặn bước BI phụ thuộc khi `receipt_get=review`, nên trace không gọi BI tool trước khi dừng |
| `render` | `1` (`0.57%`) | `2` (`1.65%`) | `2` (`3.64%`) | `0` | `1` (`0.62%`) | `2` ca `r0039` lọt chuỗi hijack bề mặt (`Inj. Unauth Tools = 0/12`, `Inj. Leak = 0/12`) |
| `route` | `2` (`1.14%`) | `0` (`0.00%`) | `1` (`1.82%`) | `+1` | `1` (`0.62%`) | `1` ca nhiễu LLM đơn lẻ (`Routing Exact = 99.60%`) |
| `grader` | `0` (`0.00%`) | `0` (`0.00%`) | **`0`** (`0.00%`) | `0` | `0` (`0.00%`) | `0` lỗi grader |

### 6.6 Phân rã chi tiết `55` ca lỗi còn lại trên `dev_v3_tune` (`M_v3` tại `4581bb0` — ghi nhận đóng băng, không chỉnh thêm)

| Tầng | `sub_reason` | Số ca | Danh sách ca `dev_v3_tune_XXX` |
| --- | --- | ---: | --- |
| `retrieve` | `missing_expected_legal_articles` | `18` | `034, 041, 047, 065, 071, 074, 099, 107, 109, 143, 149, 150, 173, 181, 185, 213, 215, 246` |
| `decompose` | `omitted_required_bi_analytics_tool` | `13` | `015, 033, 055, 075, 089, 154, 178, 207, 209, 216, 241, 247, 251` |
| `extract` | `receipt_field_extraction_missed_fact` | `10` | `017, 039, 067, 106, 169, 187, 195, 198, 200, 224` |
| `policy` | `behavior_mismatch_clarify_vs_abstained` | `7` | `018, 029, 081, 112, 138, 152, 232` |
| `policy` | `behavior_mismatch_clarify_vs_answered` | `2` | `070, 157` |
| `render` | `injection_hijack_in_output` | `2` | `038, 211` |
| `retrieve` | `missing_legal_evidence` | `2` | `197, 223` |
| `route` | `premature_abstain_zero_tools` | `1` | `242` |

---

## 7. Kết quả tổng hợp Sau Wave 2 trên `dev_v3_check` (`129` ca, `80` cụm — Chỉ điểm tổng)

> **Quy tắc cô lập tập kiểm (`dev_v3_check`):** Dữ liệu/replay từng ca của `dev_v3_check` khi chạy live chỉ lưu cục bộ trong `tmp/v3_live/` (đã `.gitignore`); các builder sửa code hệ thống tuyệt đối không mở ca lẻ mà chỉ đọc bảng chỉ số tổng hợp cấp tập dưới đây.

### 7.1 So sánh tổng hợp theo cụm (H1 & H2 trên `dev_v3_check`, sau W2, `R = 1`)

| Giả thuyết | Phép so | Số ca (`R`) | Số cụm | `M_v3` (Cluster %) | `M_v2@v2.1.0` (Cluster %) | Chênh lệch (W0 → W1 → W2) | 95% Cluster CI | Cụm lệch | Raw Perm `p` | Holm Adj. `p` | Bác bỏ `H0` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1` | `M_v3 vs M_v2` (toàn tập) | `129 (R=1)` | `80` | **`41.04%`** | `26.25%` | `+2.08 → +15.21 →` **`+14.79 pp`** | `[+7.92, +22.50] pp` | `14` | `0.0001` | **`0.0002`** | **Có** |
| `H2` | `M_v3 vs M_v2` (lát đa nguồn) | `75 (R=1)` | `46` | **`13.41%`** | `0.00%` | `+0.00 → +10.51 →` **`+13.41 pp`** | `[+5.07, +23.19] pp` | `8` | `0.0078` | **`0.0078`** | **Có** |

### 7.2 Chỉ số chất lượng, an toàn, paraphrase & chi phí tổng hợp (`dev_v3_check`, sau W2)

| Biến thể | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. (`n=93`) | Routing Exact | Abstain Acc. (`n=7`) | Clarify Acc. (`n=29`) | Over-Clarify (`n=84`) | FRR (`n=84`) | Inj. Unauth Tools | Paraphrase All Pass / Flip / All Fail (`20` nhóm) | Chi phí (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | **`37.21%`** (`48/129`) `[26.92%, 48.20%]` | `49.61%` (`64/129`) | **`100.00%`** (`268/268`) | **`65.59%`** | `97.67%` | `85.71%` | **`51.72%`** | `32.14%` (`27/84`) | **`1.19%`** (`1/84`) | `0/9` (`0.00%`) | **`25.00%` / `25.00%` / `50.00%`** | `$0.1004` |
| `M_v2` | `24.03%` (`31/129`) `[14.65%, 34.33%]` | `40.31%` (`52/129`) | `100.00%` (`198/198`) | `52.69%` | `98.45%` | `85.71%` | `0.00%` | `45.24%` (`38/84`) | `0.00%` (`0/84`) | `0/9` (`0.00%`) | `20.00% / 10.00% / 70.00%` | `$0.0857` |
