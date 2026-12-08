# Báo cáo Baseline Live `dev_v3` (W0-6 — Trước Wave 1 P1/P2)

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
