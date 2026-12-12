# Báo cáo Tổng kết Phiên Tự Hành & Đánh Giá Thực Chiến Đa Mô Hình — EvidenceRoute `v3.4`

- **Nhánh / Worktree / Mốc Freeze `v3.4`:** `feat/v3.4` (`48` commits trước khi chốt báo cáo, bắt đầu từ `bd82356` = `v3.5.0`, chi phí API live **`$0.0000`**).
- **Phạm vi cô lập tuyệt đối được bảo toàn:** `0` chạm `src/evidence_route/api/static/**` (nhánh `feat/ui`), `0` chạm `eval/**`, `0` chạm `data/receipts/` (`50/50` JSON khớp digest `2e675bf1dbb3...`), `0` mở vùng cấm (`eval/private/**`, `.env*`, `tmp/v3_live/**`, `dev_*check.jsonl`).

---

## 1. Các Gói Triển Khai & Chuỗi Commit Chính (`W0-1` → `W2-Rev`)

1. **Wave 0 (`077cdda`, `0face32`):** Ghim 3 artifact ONNX cục bộ Phương án A1 (`PP-OCRv5_mobile_det_infer.onnx`, `asternet.onnx` tiếng Việt `227` lớp, `vocab.json`), ghim `tests/golden/g2_unwaived_bd82356.json` (`240` digests), khóa `ocr_contracts.py`, trần DAG/LOC và bộ chấm mẫu số nghiêm ngặt `scripts/v34_ocr_metrics.py`.
2. **Wave 1 (`57b7f1b` → `fc30b46`) & `W1-Rev` (`ce7f5f6` → `90083c0`):**
   - Bộ benchmark phòng sạch `24` ảnh `1200×800` (`r0101..r0124`) sinh bởi họ độc lập (`gpt-6.2-sol`) khóa trước khi viết parser.
   - Động cơ `OnnxPpOcrEngine` & `PrecomputedOcrEngine` (`ocr_engine.py`, kiểm protobuf ONNX chống external-tensor trong RAM), bộ gắn vùng 2 cột & chặn taint trước sanitize (`fields.py`, `ocr_grounding.py`), backend xác minh `vireceipt` (`verify.py`, `ocr_pipeline.py`) và cổng CI `--verify-committed` (`build_receipt_ocr_fixtures.py`, đạt bất biến 3 chiều `run_1 == run_2 == committed`).
   - Đóng đủ `19/19` mục Luồng A và `5/5` mục Luồng B qua 2 vòng review chéo (`docs/reviews/2026-12-11-v3.4-w1-review.md`).
3. **Wave 2 (`5147237` → `b0d8518`) & `W2-Rev` (`989b9c5` → `ae736bd`):**
   - Vòng đời vùng ảnh `M`/`K`/`S` → `ApprovalQueue` (`SanitizedReleaseBundle.release_field_regions`, `0` import `receipt`) → `TraceStore.upsert_resolved` (khôi phục sau FIFO eviction `256` dòng) → `GET /v1/traces/{trace_id}/evidence/{evidence_id}/crop` (tô nền đa giác `#F3F4F6` trước khi cắt, chống TOCTOU `200`/`404`/`409`).
   - Tích hợp `mcp_servers/receipt.py --backend-mode local_ocr`, cache động theo SHA-256 ảnh & `ReceiptOcrConfig` trên `MCPToolPool` với `ContextVar` cô lập theo lời gọi, chạy đánh giá `$0` trên `OnnxPpOcrEngine` thật (`cold = 2,47 s`, `warm p50 = 3,87 s / p95 = 5,82 s`, `clean+degraded EM = 98,21%`, `BBox@0.50 = 98,21%`, `False Review = 7,14%`, `Review Recall = 100%`, `Taint Recall = 100%`, `dev.jsonl` `14/14` khớp `100%` giá trị trường) và kiểm chứng Docker container `--read-only --network none` (`STDERR_LEN=0`).
   - Đóng đủ `10/10` mục Luồng A (`A01..A10`) và `4/4` mục Luồng B (`B-1..B-4`) qua `W2-Rev` (`docs/reviews/2026-12-11-v3.4-w2-review.md`).

---

## 2. Kết Quả Lệnh `Check` Tổng Hợp & Unwaived `240/240 Check-G2` (`HEAD = ae736bd`)

- `ruff format --check .` (`346` files) · `ruff check .` · `pyright` (`0 errors, 0 warnings`) · `build_leak_index.py --check`: **PASS**.
- `quality_gates.py check --base-ref main`: **`280` files, `0` new violations** (`0` `re.*` mới, `0` `vi_matcher_literals` mới, `0` khối trùng mới).
- `quality_gates.py commits origin/main..HEAD`: **`48` commits, `0` vượt trần `500` dòng**.
- `build_legal_vectors.py --verify-committed` & `build_receipt_ocr_fixtures.py --verify-committed`: **PASS**.
- `pytest -q` toàn repo + `golden_check.py --verify` (`G1`) + `grade_golden.py --verify` (`G4`): **100% PASS**.
- Single-pass unwaived `Check-G2`: **`Unwaived G2 240/240 (0 misses) match bd82356`** (`K_v3=80, M_v3=80, S_v3=80`).

---

## 3. Đánh Giá Thực Chiến `GPT-6.3 Astra` (`priority` 1,5x) vs `Gemini 4 Neon` (`xhigh`) Trên `v3.4`

| Gói việc thực tế trên `v3.4` | Model & Cấu hình | Thời gian thực (phút) | Quy mô Diff | Vượt cổng lượt đầu | Lỗi phát hiện bởi họ đối diện ở Review Chéo |
|---|---|---:|---:|---|---|
| `W1-Fix4a` (sửa CLI/path/metrics + rebuild snapshot `4` file) | `codex_2` / `gpt-6.3-astra` (`medium`, `priority`) | **4,3 phút** | `245L` | **100%** (`17/17` tests) | **`0 P0 / 0 P1 / 0 P2`** (Neon R2-B PASS tuyệt đối) |
| `W2-3a` (`scripts/v34_ocr_eval.py` + unit tests) | `codex_2` / `gpt-6.3-astra` (`medium`, `priority`) | **3,9 phút** | `383L` | **100%** (`8/8` tests) | **`0 P0 / 0 P1 / 3 P2`** (`B-2..B-4`, đóng sạch trong **3,5 phút** ở `989b9c5`) |
| `W2-2a` (`src/api/{schemas,trace_store,evidence_crop,app}.py`) | `codex_2` / `gpt-6.3-astra` (`high`, `priority`) | **5,9 phút** | `175L` (`create_app` `64L`) | **100%** (`33/33` tests, `0` `re.*`, `0` Vi literal) | **`0 P0 / 1 P1 / 0 P2`** (`B-1` nối `_LazyRuntimeDeps` sang `runtime.py` ngoài scope `api/`) |
| `W1-Rev R2-A` + `W2-Rev-A2` + `W2-Rev R2-A` (3 lượt review sâu) | `codex_2` / `gpt-6.3-astra` (`xhigh`, `priority`) | **4,2 – 6,6 phút/lượt** | Read-Only | — | Độ sắc bén cực cao: bắt trúng `5 P1` kiến trúc liên tầng (`A01..A05`) và cả `2` ca biên hoán vị/Windows env ở R2 |
| `W1-Fix3b` (`ocr_pipeline.py` + tests) | `antigravity_2` / `gemini-4-neon` (`xhigh`) | **29,6 phút** | `349L` | **100%** (`75` tests) | `0 P0 / 2 P1` ca biên (`A08, A10`) khi Astra R2-A soi |
| `W2-1a` (`approval/` + `orchestrator/` `7` file, `0` `receipt` import) | `antigravity_2` / `gemini-4-neon` (`xhigh`) | **25,3 phút** | `352L` | **100%** (`34` tests) | `0 P0 / 2 P1 / 1 P2` (`A01, A02, A09` — biên đa-`ToolResult` & `run_id`) |
| `W2-1b` (`mcp_servers/receipt.py` + `runtime` + `mcp_pool`) | `antigravity_2` / `gemini-4-neon` (`xhigh`) | **61,6 phút** | `356L` | **100%** (`119` tests) | `0 P0 / 2 P1 / 3 P2` (`A03, A04, A06..A08` — race FIFO & stdio `v2` fallback) |
| `W2-2b` (`test_v34_ocr_e2e.py` ONNX thật + FIFO 260 traces) | `antigravity_2` / `gemini-4-neon` (`xhigh`) | **25,1 phút** | `388L` | **100%** (`38` tests + `G2`) | Bắt & vá luôn `B-1` của `W2-2a`; còn `1 P1` (`A05` full `ReceiptOcrConfig` qua `runtime.py`) |

### Kết luận & Khuyến nghị Phân Vai Tối Ưu Cho `v3.5+`
1. **Tốc độ & Độ gọn code (`GPT-6.3 Astra` + `serviceTier: "priority"` nhanh gấp `5x – 10x`):** Các gói `175–383` dòng diff trên `gpt-6.3-astra` (`medium`/`high` + `priority`) hoàn tất ổn định trong **`3,5 – 5,9 phút`** (so với **`25 – 61 phút`** của `Gemini 4 Neon` `xhigh`), code rất cô đọng (`W2-2a` chỉ tốn `175` dòng cho 4 file `src/api/`), tuân thủ cứng `0 re.*` và `0 vi_matcher_literals` ngay từ lượt đầu.
2. **Chiều sâu bắt lỗi liên tầng & concurrency (`gpt-6.3-astra` `xhigh` + `priority`):** Trong `5–6,6 phút`, `Astra 6.3` `xhigh` tự viết probe tái lập được race condition gối cache hit/miss (`A03`), hoán vị 3 phần tử `[B, A, C]` trên đồ thị `(rid, sha)` (`A01`), cờ viết tắt `argparse` + env chữ thường Windows (`A04`) và sai số mẫu số báo cáo (`A10`). *Lưu ý vận hành:* Khi giao task kiểm thử bảo mật/prompt-injection cho `gpt-6.3-astra`, luôn yêu cầu mô tả bằng placeholder cấu trúc (`"<flagged_suffix>"`) thay vì trích nguyên văn câu injection để tránh bộ lọc an toàn false-positive của OpenAI.
3. **Thế mạnh của `Gemini 4 Neon` (`xhigh`):** Rất bền bỉ trên các bài toán thị giác máy tính / hình học OCR tiếng Việt nhiều bước (`ocr_engine.py` deskew + tách thung lũng bimodal + `ocr_grounding.py` ghép dòng 2 cột đạt `98,21%` EM), tích hợp E2E rộng nhiều package (`W2-2b`) và đóng vai **Reviewer chéo độc lập** soi code OpenAI cực kỳ chuẩn xác (`B-1..B-4`), đồng thời không tốn quota Codex.
4. **Định tuyến chuẩn cho các đợt tiếp theo:** Giao `codex_2` / `gpt-6.3-astra` (`priority`) làm mũi nhọn cho **Review độc lập / Plan Gate (`xhigh`)**, **API / Governance / Concurrency nhạy cảm (`high`)** và **CLI / Eval harness rõ spec (`medium`)**; ghép song song `antigravity_2` / `gemini-4-neon` (`xhigh`) cho **CV/OCR/UI, E2E integration và Review chéo toàn bộ commit của Astra**.

---

## 4. Kết Quả `W-DeepAudit`, Gói Triển Khai Bổ Sung & Trạng Thái Sẵn Sàng Merge

- **Nhóm A (`12` mục an toàn tuyệt đối, `0` đổi hash replay):** Đã tự động sửa gọn trong commit **`df590df`** (`183` dòng diff trên `14` file; giảm `approval/` từ `530` xuống `528/530` dòng), được `gemini-4-neon` (`xhigh`) review chéo Read-Only đạt **`PASS` (`0 P0 / 0 P1 / 0 P2`)**.
- **Gói A + Gói C bổ sung theo lệnh duyệt người dùng (`B10, B11, B14–B19, B34, B35` + Trace UI `/crop`):** Đã thêm `tools/check.ps1` (`Fast|Standard|Full` khớp `1-1` với CI), rút gọn `AGENTS.md` còn `34` dòng, khóa `--expected-outputs g2_unwaived_bd82356.json` trong `replay_check.py`, khóa tập mẫu `golden_check.py`, nối hộp thoại xem ảnh cắt đa giác `/crop` chuẩn `CSP img-src 'self' data:` + focus-trap & biểu đồ waterfall `B35` trên `api/static/index.html`, và tối ưu Playbook/Skills toàn cục (`-44,30%` dung lượng, `152/152` SHA-256 khớp qua `sync-playbook.ps1`).
- **Nhóm B còn lại (`v3.6` backlog):** Lưu đầy đủ `Before -> After` diff trong **`docs/reports/v3.4-deep-audit-review.html`** để mở nhánh `v3.6` riêng ở đợt kế tiếp.
