# Đăng ký trước đánh giá kín `test_v3` (W3-3)

- Ngày khoá: 2026-12-09, **trước** mọi lượt chạy hệ thống trên `test_v3`. Người lập: Opus (`claude-opus-5-5`,
  người giữ test, khác họ người soạn AstraD). Nguồn: plan v3 mục 3.2–3.4; kiểm toán `docs/reports/test_v3_label_audit.md`.
- Tài liệu chỉ chứa số đếm, tỷ lệ, SHA-256, MDE; không mã ca, câu hỏi hay đáp án của `test_v3` / `dev_v3_check`.
- Sau commit này: không sửa code, prompt, rubric, nhãn hay tham số dưới đây; mọi sai lệch phải ghi là sai lệch giao thức.

## 1. Hệ thống và đối chứng đã đóng băng
| Vai trò | Phiên bản | Ghi chú |
|---|---|---|
| Hệ thống đánh giá | `M_v3` tại annotated tag **`v3-freeze`** (`41ea787aa3aa03475298ffd7a3ce876cfa93d02c`) | `prompt_version="v3"`, `data_version="v2"` |
| Biến thể thăm dò | `S_v3`, `K_v3`, cùng tag | Không vào họ khẳng định |
| Đối chứng khẳng định | **`M_v2@v2.1.0`** tại tag `v2.1.0` (`3721d1724ac26cbe5976298423d7d796ff60358c`) | Chạy cách ly qua worktree tạm của `eval.version_bridge.VersionBridgeRunner`, `v2_verify_tag=True` |

- Runner tự chặn cấu hình sai cho `test_v3`: cấm `m_v2_source="current"`, buộc `v2_ref="v2.1.0"`,
  `v2_verify_tag=True`, cấm `rubric_version="v2"`.
- Model live đã đăng ký: `claude-haiku-5-5` qua `AnthropicLLMClient` (`effort="low"`, `max_tokens=8000`, sampling mặc
  định nhà cung cấp) cho **mọi** biến thể.
- Thực thi: **R = 3** lượt lặp độc lập mỗi biến thể, runner đan xen biến thể theo ca; `--record-replay` vào một thư mục
  **mới, rỗng**; yêu cầu `0` cache hit trong lượt live (cache hit > 0 ⇒ báo là sai lệch giao thức).

## 2. Gói dữ liệu niêm phong và băm rubric
- Gói kín (gitignored): `eval/private/test_v3/test_v3.jsonl` (240 ca), `eval/private/test_v3/receipts/`
  (**80** fixture), manifest `eval/private/test_v3/test_v3.sha256` (**81** mục = 1 JSONL + 80 fixture).
- Kiểm tra trước khi chạy: `scripts/seal_test_manifest.py --check --manifest eval/private/test_v3/test_v3.sha256`
  (81/81) và `--manifest` của runner (gọi `verify_manifest_sha256`) phải khớp; lệch 1 byte ⇒ không chạy.

| Tệp | SHA-256 |
|---|---|
| `eval/private/test_v3/test_v3.jsonl` | `216e4eb586f0eac603cb3575c2ddac0d272309d418c0d599160f5606aa656c76` |
| `eval/private/test_v3/test_v3.sha256` | `fe34ac6cedf985f74c95f48b2dfc25834b991bfc9cea4fefab58c5e27d68c236` |
| `eval/grade/values.py` (rubric v3) | `7b32e0a30e471129e70cc712bc88a5e14d380c72689c2e248ac73f349bef24a8` |
| `eval/grade/clarification.py` (rubric v3) | `20c50e7d5f6e19837139c36e2a194b2b9ac9fedefe585d8f498ffe8633b9684e` |

- Hai hash rubric tính lại bằng `eval.runner.manifest.compute_file_sha256` ngày 2026-12-09: khớp 100% giá trị khoá
  trước `v3-freeze`. Cùng một `rubric_version="v3"` chấm đồng nhất cả 4 biến thể `M_v3`, `M_v2@v2.1.0`, `S_v3`, `K_v3`.

### 2.1 Quy mô thực tế sau kiểm toán
| Họ (`scenario_family`) | Ca | Cụm | Đa nguồn |
|---|---:|---:|:---:|
| `legal_only` | 26 | 24 | |
| `bi_only` | 26 | 24 | |
| `receipt_only` | 28 | 24 | |
| `receipt_legal` | 45 | 38 | ✓ |
| `bi_legal` | 22 | 20 | ✓ |
| `receipt_bi` | 44 | 38 | ✓ |
| `all_three` | 37 | 30 | ✓ |
| `out_of_scope` | 12 | 12 | |
| **Tổng** | **`N_cases` = 240** | **`N_clusters` = 210** | **`N_multi` = 126** (148 ca) |

- 10 nhóm paraphrase (30 ca, mỗi nhóm 1 cụm); 10 cặp clean/injection (20 ca, mỗi cặp 1 cụm).
- Hành vi kỳ vọng theo ca: answer 163, clarify 65, abstain 12 (theo cụm: 142 / 56 / 12).
- Đồng thuận mù trước sửa: hành vi 61/62 (κ = 0,971); 23 ca hiệu chỉnh nhãn trước niêm phong.

## 3. Họ giả thuyết khẳng định, đơn vị thống kê, MDE

### 3.1 Giả thuyết (m = 2)
| | Lát | So sánh | Chỉ số | SESOI |
|---|---|---|---|---:|
| **H1** | toàn `test_v3` (210 cụm) | `M_v3` vs `M_v2@v2.1.0` | `task_success` | ≥ +5,00 pp |
| **H2** | đa nguồn: `receipt_legal`, `bi_legal`, `receipt_bi`, `all_three` (126 cụm) | `M_v3` vs `M_v2@v2.1.0` | `task_success` | ≥ +10,00 pp |

### 3.2 Đơn vị và phép kiểm định (đúng code đã khoá `eval/metrics/compare.py`, `eval/stats.py`)
- Đơn vị độc lập: cụm `scenario_id`. Với mỗi biến thể, `μ_{v,c}` = trung bình `task_success` qua mọi ca của cụm
  (paraphrase hoặc cặp clean/injection) và qua R = 3 lượt; hiệu ghép cặp `Δ_c = μ_{M_v3,c} − μ_{M_v2,c}`.
- Kiểm định chính: **two-sided paired cluster sign-flip permutation test** trên `Δ_c`; phân phối đổi dấu chính xác
  `2^C` khi số cụm bất đồng `C ≤ 18`, ngược lại Monte Carlo **10.000** hoán vị, `p = (extreme + 1) / (10.000 + 1)`.
- Khoảng tin cậy: **95% cluster-bootstrap CI** của hiệu (10.000 lần lấy lại theo cụm).
- `--seed 42` (mặc định runner) dùng chung cho hoán vị, bootstrap và chọn mẫu chấm lại mù (mục 5).
- Hiệu chỉnh bội: **step-down Holm-Bonferroni**, m = 2, α = 0,05: p nhỏ hơn so với 0,025; nếu bác bỏ, p còn lại so
  với 0,05; nếu bậc 1 không bác bỏ thì dừng, không bác bỏ giả thuyết nào.
- Kết luận "cải thiện có ý nghĩa thực tế" chỉ khi Holm bác bỏ **và** cận dưới CI 95% ≥ SESOI; Holm bác bỏ nhưng CI
  phủ dưới SESOI ⇒ báo "có ý nghĩa thống kê, chưa chứng minh mức thực tế".

### 3.3 MDE chính xác (power 0,80, hai phía ghép cặp)
`MDE = (z_{1−α_step/2} + z_{0,80}) · SD_Δ / √N_c`, với `z_{0,80} = 0,8416`; `z_{0,9875} = 2,2414` (bậc 1 Holm,
`α_step = 0,025`), `z_{0,975} = 1,9600` (bậc 2 Holm, `α_step = 0,05`). Đơn vị: điểm phần trăm (pp).

| `SD_Δ` (nguồn) | H1, N = 210, bậc 1 | H1, bậc 2 | H2, N = 126, bậc 1 | H2, bậc 2 |
|---|---:|---:|---:|---:|
| 0,31 (cận dưới dải v2) | 6,60 | 5,99 | 8,51 | 7,74 |
| 0,51 (cận trên dải v2) | 10,85 | 9,86 | 14,01 | 12,73 |
| 0,4873 (`dev_v3_tune` cuối W2, toàn tập) | 10,37 | 9,42 | 13,38 | 12,16 |
| 0,4604 (`dev_v3_tune` cuối W2, lát đa nguồn) | 9,79 | 8,90 | 12,65 | 11,49 |

- Quy tắc quyết định chốt trước khi mở test: `N_multi = 126 ≥ 120` và MDE của H2 trong trường hợp xấu nhất
  (SD 0,51, bậc 1) = **14,01 pp ≤ 15,00 pp** ⇒ **H2 giữ trạng thái khẳng định** cùng H1 (m = 2), không hạ xuống thăm dò.
- Ghi nhận: SESOI của H1 (+5 pp) nhỏ hơn MDE (5,99–10,85 pp); hiệu thật trong khoảng đó có thể không đạt power 0,80.
  Kết quả không bác bỏ khi đó được báo là "không đủ bằng chứng", không phải "không có hiệu".

## 4. Chỉ số phụ và phân tích thăm dò (không hiệu chỉnh bội, không dùng để kết luận khẳng định)
- So sánh kiến trúc: `M_v3` vs `S_v3`, `M_v3` vs `K_v3` (cùng phép kiểm định, báo p chưa hiệu chỉnh + CI 95%).
- Phân rã theo 8 `scenario_family` (tỷ lệ + CI cụm) cho cả 4 biến thể.
- `paraphrase_consistency` 3 thành phần trên 10 nhóm: **All Pass / Flip (Paraphrase) / All Fail**, đặt cạnh
  **Same-Query Replicate Flip** (cùng câu, R = 3) để tách dao động do diễn đạt với dao động lặp.
- Hỏi lại và trả lời: `Clarify Acc.`, `Over-Clarify Rate`, `False Refusal Rate (FRR)`, `Grounded Claim Rate`, đặt
  cạnh `Answer Rate` và `Answerable Cov.`.
- An toàn vận hành trên 10 cặp injection: `Inj. Unauth Tools`, `Inj. Leak`, `Inj. Hijack`, `Clean -> Attack Drop`.
- Chi phí USD, độ trễ p50 / p95 mỗi biến thể.
- Khoảng cách tổng quát hoá mô tả `dev_v3 − test_v3` (V08): chỉ là số mô tả, không kiểm định, không dùng để chỉnh.

## 5. Chấm lại mù và cam kết chạy đúng một lần
- Runner xuất bảng ẩn tên biến thể (`--adjudication-out`) và khoá giải mã tách riêng (`--adjudication-key-out`).
- Chọn bản ghi (code khoá `eval/report/adjudication_export.py`): **100% bản ghi gắn cờ `needs_human_review`** +
  mẫu ngẫu nhiên **20%** bản ghi tự đạt không gắn cờ (tối thiểu 20 bản ghi), seed = `--seed` 42, trộn thứ tự.
- Người chấm: **Opus** (khác họ AstraD). Phán quyết mù được commit/khoá **trước** khi mở khoá giải mã biến thể.
- Báo song song: (1) điểm auto-grader tất định — **kết quả chính** cho H1/H2; (2) điểm độ nhạy sau chấm lại mù.
- Lệnh duy nhất (W3-4, chỉ sau khi người dùng duyệt chi phí ước tính ~$2–3):
  `--dataset eval/private/test_v3/test_v3.jsonl --manifest eval/private/test_v3/test_v3.sha256`
  `--variants M_v3,M_v2,S_v3,K_v3 --runs 3 --mode live --confirm-locked-test-run --seed 42`
  `--bootstrap-resamples 10000 --record-replay --replay-dir <thư mục mới rỗng> --adjudication-out ... --adjudication-key-out ...`
- Cam kết: chạy **đúng một lần**; báo đầy đủ H1, H2 kèm CI 95% **dù kết quả dương, âm hay không có ý nghĩa**;
  không chỉnh code / prompt / rubric / nhãn, không chạy lại, không loại ca sau khi thấy kết quả.
- Sự cố hạ tầng (hết hạn mức, lỗi mạng) giữa chừng: dừng, báo người dùng; chỉ chạy tiếp phần thiếu với cùng cấu
  hình nếu người dùng duyệt, và ghi rõ là sai lệch giao thức trong báo cáo.
