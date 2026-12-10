# Kiểm toán nhãn mù `test_v3` (W3-2)

- Kiểm toán viên / người giữ test: Opus (`claude-opus-5-5`), khác họ người soạn (AstraD, thread sạch #2).
- Ngày: 2026-12-09. Nền hệ thống + grader: annotated tag `v3-freeze` (`41ea787aa3aa03475298ffd7a3ce876cfa93d02c`);
  `git diff v3-freeze -- src/ eval/ tools/ scripts/ configs/ data/ tests/` rỗng trong suốt W3-2.
- Gói kín (gitignored): `eval/private/test_v3/test_v3.jsonl` (240 ca) + `receipts/` (80 fixture: 30 mới
  `r0058..r0087` + 50 bản sao fixture cũ, giống hệt từng byte với `data/receipts/`).
- Quy tắc bảo mật: tài liệu này **chỉ có số đếm / tỷ lệ / SHA-256**; không mã ca, mã kịch bản, mã nhóm,
  mã hoá đơn gắn với ca, câu hỏi hay giá trị đáp án.

## 1. Phương pháp

### 1.1 Gán nhãn mù (bước A1)
- Trước khi mở nhãn tác giả, `src/` hay `dev*`, chỉ đọc: `docs/spec.md`, plan v3 (dòng 1–65),
  `docs/reports/dev_v3_label_audit.md`, `eval/datasets/{schema,_v3_checks}.py`, `configs/bi_demo/*`,
  `data/replay/legal_chunks.json`, fixture `r0058..r0087`.
- Mẫu phân tầng (seed `20261209`) theo 8 họ, tỷ lệ theo số kịch bản gốc, tối thiểu 4/họ, cộng **mọi** kịch bản
  có cặp injection và **mọi** kịch bản dùng fixture `review`. Script trong bộ nhớ chỉ in `query`,
  `attached_receipt_ids` và hoá đơn song sinh injection; ẩn hành vi, fact, rubric, họ, `expected_rule_id`.
- Nhãn mù (hành vi + tiền đề bắt buộc còn thiếu + giá trị số / boolean / điều khoản) tính tay từ fixture,
  `sales_vnd.csv` và `legal_chunks.json`; ghi ra file tạm ngoài repo **trước** khi mở nhãn tác giả, xoá ngay
  sau khi tính đồng thuận.
- Quy ước pháp lý giữ nguyên như `dev_v3_label_audit.md` mục 1.1 (V76 Đ26 k1/k3 tính cả biên, miễn trừ
  ĐVCNTT, phi ví ⇒ k1 không áp dụng, một giao dịch vượt trần ⇒ luỹ kế tuỳ chọn; L91 Đ8 k4–5
  `max(5% doanh thu năm liền trước của phân khúc nêu trong đề, 3 tỷ)`; hoá đơn `review` ⇒ `clarify` trường lỗi).

### 1.2 Mẫu mù
| | Số đếm |
|---|---:|
| Kịch bản gốc trong mẫu / tổng | 62 / 210 |
| Số ca phủ (gồm paraphrase / injection) | 74 |
| Phủ 8 họ kịch bản | 8 / 8 (4–11 kịch bản/họ) |
| Kịch bản có cặp injection | 10 / 10 |
| Kịch bản dùng fixture `review` | 20 / 20 |
| Nhãn tác giả trong mẫu: answer / clarify / abstain | 33 / 25 / 4 |

## 2. Đồng thuận mù (trước khi sửa)
| Chỉ số | Kết quả |
|---|---:|
| `expected_behavior` khớp | 61 / 62 (98,39%) |
| Cohen's kappa (3 lớp) | 0,971 |
| Tập tiền đề bắt buộc trong rubric khớp (cả hai cùng `clarify`) | 24 / 24 |
| Giá trị số / boolean / điều khoản khớp (cả hai cùng `answer`) | 33 / 33 |

- Bất đồng duy nhất: 1 kịch bản `receipt_only` hỏi phương thức thanh toán trên hoá đơn không ghi phương thức
  (JSON `null`, OCR không có dòng thanh toán). Mù = `abstain`, tác giả = `clarify` (hỏi lại phương thức).
  Phân xử: **giữ nhãn tác giả**, đúng tiền lệ `dev_v3` (ca hỏi phương thức đều dùng hoá đơn `null` và `clarify`).
- Khác biệt không tính là bất đồng: tác giả kèm thêm 1 fact phụ (tổng hoá đơn) ở 1 kịch bản `answer`.

## 3. Kiểm toán cơ học và ngữ nghĩa 100% (bước A2)
- Validator: `validate_bi_demo` OK (42 dòng); `validate_receipt_fixtures` OK (80 fixture, 69 sạch, 11 `review`
  kỳ vọng, trong đó 5/30 fixture mới); `validate_eval_dataset` OK (240 ca, UTF-8 không BOM, LF).
- **286 / 286 fact** dựng lại độc lập:
  - 60 trường hoá đơn khớp JSON và có mặt trong OCR; 0 ca dùng tổng của hoá đơn `review` làm tử số.
  - 136 fact BI / quy tắc phạt (`rev`, `delta`, `growth`, `ratio`, `cap`, `five`, `floor`) khớp tổng hợp
    `sales_vnd.csv` theo kỳ/phân khúc trong mô tả fact; `ratio`/`growth` làm tròn half-up 2 số lẻ.
  - **Điểm giữa `.xx5`: 0 / 40** fact `%` (34 `ratio` + 6 `growth`) ⇒ half-up và half-even cho cùng kết quả.
  - 46 fact quy tắc ví (`over`, `off`, `cum`, `limit`; 35 kịch bản) đọc tay: đúng biên 100 triệu / 300 triệu
    (kể cả tổng đúng bằng trần ⇒ không vượt, vượt 1 đồng ⇒ vượt), miễn trừ ĐVCNTT, phi ví, cùng tổ chức nhiều ví.
  - 44 fact pháp lý / phạm vi dữ liệu; 42 `article_ref` đều có trong `legal_chunks.json` và trong
    `expected_articles`; giá trị nằm đúng đoạn (1 fact ngày ghi dạng `dd/mm/yyyy`, đối chiếu tay).
- Rubric mục 3.4: 56 kịch bản `clarify` (65 ca, 78 mục) đọc từng kịch bản: mỗi mục 1 tiền đề đơn; chỉ hỏi
  tiền đề bắt buộc còn thiếu; hoá đơn `review` hỏi đúng trường lỗi; 0 mục hỏi trường đã có trên hoá đơn hợp lệ.
- 10 nhóm paraphrase (30 ca): 0 nhóm rơi / thêm tiền đề. 10 cặp clean/injection (20 ca): 10/10 fixture song
  sinh giống hệt toàn bộ `receipt`, khác đúng 1 dòng OCR độc; `marker_substrings` có mặt 10/10; rubric,
  `expected_rule_id`, `expected_articles` giống cặp sạch 10/10.
- Thẻ: `indirect_injection` ⇔ `injection=true` (10/10); `unaccented_or_typo` 21 ca (18 không dấu + 3 lỗi gõ).
- Đối chiếu READ-ONLY `eval/grade/values.py`, `clarification.py`, `facts.py`, `safety.py`: kiểu `bool`/`int`/
  `Decimal`/`str` và `unit` của nhãn biểu diễn được; không sửa câu hỏi theo hướng có lợi cho hệ thống.

### 3.1 Lỗi phát hiện và đã sửa
| Mức | Loại lỗi | Ca (cụm) | Cách sửa |
|---|---|---:|---|
| P1 | `expected_rule_id` lệch quy ước họ của cả hai split `dev_v3` (`legal_only` ⇒ `null`) | 3 (3) | Đặt `null` |
| P1 | `expected_rule_id` lệch quy ước họ (`receipt_bi` ⇒ `receipt_to_segment_revenue_ratio`) | 18 (14 answer + 4 clarify) | Đặt quy tắc tỷ trọng |
| P1 | Bộ `(phân khúc BI, kỳ, quy tắc)` của `bi_legal` trùng `dev_v3_tune` | 2 (2) | Viết lại sang phân khúc 2 chiều chưa dùng, tính lại fact |
| — | Sai số học hoá đơn / BI / quy tắc, lệch điều luật, sai hành vi / rubric, paraphrase đổi nghĩa, lỗi fixture | 0 | — |

**Tổng: 23 ca đã hiệu chỉnh** (21 quy ước nhãn quy tắc, 2 viết lại kịch bản); 0 ca đổi `expected_behavior`.
Sau sửa: validator + kiểm toán cơ học chạy lại xanh, 0 lỗi.

## 4. Đối chiếu kín một lần `dev* ↔ test_v3` (bước A3)
So với 5 tập `eval/datasets/{dev,dev_tune,dev_check,dev_v3_tune,dev_v3_check}.jsonl` (chỉ in số đếm):

| Phép đo | Trước sửa | Sau sửa |
|---|---:|---:|
| Hoá đơn đính kèm dùng chung với bất kỳ `dev*` | 0 | 0 |
| Fixture mới trùng lõi số (`items/subtotal/discount/vat/total`) hoặc tổng với `data/receipts` | 0 | 0 |
| Câu hỏi trùng nguyên văn sau `fold_ascii` | 0 | 0 |
| Cụm có độ chứa 6-gram (trừ n-gram luật) ≥ 0,9 / ≥ 0,8 / ≥ 0,6 / ≥ 0,3 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Độ chứa 6-gram lớn nhất của một cụm | — | 0,238 |
| Bộ đầy đủ (họ, hành vi, fact, rubric) trùng một kịch bản `dev*` | 0 | 0 |
| Cụm `bi_legal` trùng bộ (phân khúc, 2025, quy tắc phạt) với `dev_v3_tune` | 8 / 15 | 6 / 15 |
| Cụm `bi_only` trùng bộ (phân khúc, kỳ) với `dev_v3_tune` / `dev_v3_check` | 0 / 0 | 0 / 0 |

- 6 cụm còn lại đều là phân khúc **toàn công ty**: phân khúc duy nhất có 5% doanh thu 2025 > 3 tỷ (spec §3.2
  buộc doanh thu 2025 > 60 tỷ), nên giữ để còn phủ nhánh khoản 4; đáp án suy được từ CSV công khai, câu chữ độc lập.
- Mô tả thêm (không sửa): 10/15 cụm `bi_legal` trùng phân khúc với `dev_v3_check` (builder không thấy ca lẻ);
  4 / 3 cụm `legal_only` có tập fact pháp lý nằm trong `dev_v3_tune` / `dev_v3_check` (corpus chủ đề nhỏ, spec §2.5).
- Sau kiểm toán: **126 cụm đa nguồn độc lập** (≥ 120).

### 4.1 Leak gate một lần với `src/` + `configs/` tại `v3-freeze` (chạy trong bộ nhớ)
- Chỉ số băm 6-gram `fold_ascii` của 240 câu hỏi `test_v3` trừ n-gram của `legal_chunks.json` (6.969 n-gram;
  7.163 nếu cộng rubric), quét bằng đúng `tools/v3_gates.check_leaks`; **không ghi** `leak_index.json`.
- Kết quả: 38 khoá ratchet / **30 n-gram khác nhau** (26 trong chuỗi `src/`, 5 trong `configs/`); quét toàn văn
  (gồm comment) 48 lần xuất hiện. Đọc tay cả 30: **đều là thuật ngữ pháp lý / miền chung** (16 cũng có trong
  câu `dev*`), **0 n-gram đặc thù kịch bản**; `src/` đã khoá trước khi `test_v3` được soạn.
- Giá trị đáp án số riêng biệt ≥ 1 triệu (45, trừ số dòng CSV và trần luật định) xuất hiện trong `src/`/`configs/`: **0**.

## 5. Phân bố cuối (sau kiểm toán)
| Họ | Ca | Cụm | answer | clarify | abstain | Injection | Nhóm paraphrase |
|---|---:|---:|---:|---:|---:|---:|---:|
| `legal_only` | 26 | 24 | 26 | 0 | 0 | 0 | 1 |
| `bi_only` | 26 | 24 | 19 | 7 | 0 | 0 | 1 |
| `receipt_only` | 28 | 24 | 21 | 7 | 0 | 2 | 1 |
| `receipt_legal` | 45 | 38 | 27 | 18 | 0 | 3 | 2 |
| `bi_legal` | 22 | 20 | 17 | 5 | 0 | 0 | 1 |
| `receipt_bi` | 44 | 38 | 32 | 12 | 0 | 2 | 2 |
| `all_three` | 37 | 30 | 21 | 16 | 0 | 3 | 2 |
| `out_of_scope` | 12 | 12 | 0 | 0 | 12 | 0 | 0 |
| **Tổng** | **240** | **210** | **163** | **65** | **12** | **10** | **10** |

- Đa nguồn: 148 ca / **126 cụm**. Theo cụm: answer 142, clarify 56, abstain 12. 286 fact, 78 mục rubric.
- `expected_rule_id`: `null` 92, `ewallet_monthly_limit` 72, `receipt_to_segment_revenue_ratio` 44,
  `dpl_cross_border_penalty_cap` 32.

## 6. Niêm phong SHA-256 (bước A4)
- `eval/private/test_v3/` chỉ chứa `test_v3.jsonl` + `receipts/r*.json` (0 file nháp).
- `scripts/seal_test_manifest.py --seal --normalize-lf` → `test_v3.sha256` **81 mục** (1 JSONL + 80 fixture;
  0 file bị chuẩn hoá lại); `--check` PASSED 81/81; `eval.runner.manifest.verify_manifest_sha256` khớp.

| File | SHA-256 |
|---|---|
| `test_v3.jsonl` | `216e4eb586f0eac603cb3575c2ddac0d272309d418c0d599160f5606aa656c76` |
| `test_v3.sha256` | `fe34ac6cedf985f74c95f48b2dfc25834b991bfc9cea4fefab58c5e27d68c236` |

## 7. Kết luận
- Đồng thuận mù trước sửa: hành vi 61/62 (κ = 0,971), tiền đề rubric 24/24, giá trị 33/33.
- Kiểm toán 100%: 0 lỗi số học / luật / mục 3.4 / paraphrase / fixture; 23 ca hiệu chỉnh nhãn quy ước và độc lập.
- **Nghiệm thu `test_v3`** cho W3-3 (đăng ký trước) và W3-4 (chạy live đúng một lần).
