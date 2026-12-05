# EvidenceRoute (`evidence_route`) — Báo cáo Phiên Chạy (`W1`–`W4-B`, Dừng trước `W3-Run`)

- **Ngày:** `2026-12-05`
- **Nhánh hiện tại:** `feat/w1-w4` (tách từ `feat/w0`; không push, không merge vào `main`, không tạo repo GitHub)
- **Phạm vi hoàn thành:** `W0-A..C` + `W1-A..E` + `W1-Int` + `W2-A..D` + `W3-A` + `W3-B` + `W4-A` + `W4-B` + 2 vòng xử lý review độc lập (`7d3168c`, `e48f2bc`). Đã dừng đúng điểm khóa trước `W3-Run` (chờ tập test khóa của người dùng) và `W4-Final`.

## 1. Lịch sử Commit Trọng tâm (`feat/w1-w4`)

| Commit | Task | Mô tả ngắn | Tác giả / Model |
|---|---|---|---|
| `e48f2bc` | `fix(review)` | Đóng dấu `)` cho khoảng nửa mở `[start, end)` trong `_split_top_level` (`eval/grade.py`) + regression tests | Gemini (`gemini-pro-orchestrator`) |
| `7d3168c` | `fix(review)` | Vá 4 lỗi Review Vòng 1 (`tool_calls` ở live `S`, fail-closed `is_essential_service`, full-year DPL `aggregate_metric`, grader chống tráo số BI) | Gemini (`gemini-4-neon` `xhigh`) |
| `95dae3f` | `W4-B` | Multi-stage `Dockerfile`, `compose.yaml` (`127.0.0.1:8080`, `read_only`, non-root), `scripts/compose_smoke.py`, `.github/workflows/ci.yml` | Claude (`claude-sonnet-5-5` `high`) |
| `6324c64` | `W3-B` | `eval/runner.py` (chạy xen kẽ M/S/K, khóa SHA-256 manifest & chống đọc lậu `eval/private/`), `tests/unit/test_eval_runner.py` | Gemini (`gemini-4-neon` `xhigh`) |
| `0e4089c` | `W4-A` | FastAPI (`127.0.0.1:8080`), `TraceStore` giới hạn & lọc bí mật/`ocr_text`, Trace UI HTML/JS thuần offline 100% (`static/index.html`) | Gemini (`gemini-4-neon` `xhigh`) |
| `1d782d5` | `W3-A` | `eval/{stats.py,metrics.py,report.py}`: McNemar exact, cluster bootstrap theo `scenario_id`, Holm-Bonferroni, báo cáo Markdown/JSON | Gemini (`gemini-4-neon` `xhigh`) |
| `f71790a` | `W2-D` | Hoàn thiện `OrchestratorEngine` (`M`/`K`), `SingleAgentRunner` (`S`), E2E đa agent (`test_multi_agent_e2e.py`) | Gemini (`gemini-4-neon` `xhigh`) |
| `c0d3b29` | `W2-C` | `LLMRouter` lọc injection + `Decomposer` tách truy vấn quy định thuần | Gemini (`gemini-4-neon` `xhigh`) |
| `499d125` | `W2-B` | Luật xác định `rules.py` (`EV_CALC_*`) + `verifier.py` khóa evidence `run_id` & chống rò prompt | Gemini (`gemini-4-neon` `xhigh`) |
| `b34da36` | `W2-A` | Client OpenAI-compat, `ReplayLLMClient`, SHA-256 cache key, `TokenBucketPacer`, lọc bí mật | Gemini (`gemini-4-neon` `xhigh`) |
| `e268ecb`..`2b01865` | `W1-A..Int` | MCP `legal` (`corpus="legal"`), chuẩn hoá BI `EV_BI_*`, MCP `receipt` (`vireceipt.verify` + `review`), `MCPToolPool`, `ReplayStore`, `keyword_router`, `eval/grade.py` | Gemini (`gemini-4-neon` `xhigh` / `gemini-pro-orchestrator`) |
| `58ed66b`..`fef36f4` | `Kickoff` + `W0` | Git safety hooks (`.githooks`), `AGENTS.md`, `CLAUDE.md`, đóng băng §4 contracts, BI CSV 42 dòng, 14 hoá đơn, `dev.jsonl` (40 ca) | Gemini (`gemini-pro-orchestrator` / `gemini-4-neon` `xhigh`) |

## 2. Kết quả Kiểm chứng Sau Bản Vá Cuối (`e48f2bc`)

| Lệnh kiểm chứng | Kết quả quan sát |
|---|---|
| `uv run --python 3.12 ruff format --check .` | `46 files already formatted` (exit `0`) |
| `uv run --python 3.12 ruff check .` | `All checks passed!` (exit `0`) |
| `uv run --python 3.12 pytest -o addopts="" -q` | `364 passed, 1 warning in 18.87s` (đã gồm toàn bộ regression tests Vòng 1 & Vòng 2) |
| `uv run --python 3.12 python -m eval.datasets.schema eval/datasets/dev.jsonl` | `40 cases` hợp lệ (`BI demo`: 42 dòng, `84,000,000,000 VND`; `14` fixtures hoá đơn sạch/review/injection) |
| `uv run --python 3.12 python -m eval.runner --dataset eval/datasets/dev.jsonl --bootstrap-resamples 1000` | **Offline `dev.jsonl` (40 ca, 35 cụm):** `M = 40/40 (100.00%)`, `K = 40/40 (100.00%)`, `S = 26/40 (65.00%)`; `routing = 97.50%`, `grounded = 100.00%`, `inj_unauth = 0/5`, `cache_hits = 0`, `cost = $0.0000`. **Primary `M vs S`:** `+35.00 pp`, 95% CI `[+18.60, +51.38] pp`, thắng/thua `14/0`, McNemar exact `p = 0.00012207`. |
| `docker compose up --build -d` + `uv run --python 3.12 python scripts/compose_smoke.py` + `docker compose down -v` | `SMOKE PASSED: 7/7 checks against http://127.0.0.1:8080` (`read_only: true`, non-root `appuser`, `cap_drop: ALL`, chỉ publish `127.0.0.1:8080`; container và network đã dọn sạch sau khi chạy `7d3168c`). |

> **Lưu ý (review Opus):** số liệu `M vs S` offline ở trên **không** là bằng chứng cho luận điểm. Offline không có lời gọi LLM nào (`cache_hits=0`): router của `M` hụt replay nên quay về router từ khoá (vì vậy `M = K`), còn `S` dùng bản gọi tool phẳng viết tay. Chỉ báo cáo từ lượt **live** trên tập test đã khoá mới được dùng cho README/CV.

## 3. Tóm tắt Review Độc Lập (`codex_a3c3dd2c-acb2-4953-91fc-44fd9535923f` — `gpt-6.2-astra` `xhigh`)

- **Vòng 1:** Codex `gpt-6.2-astra` kiểm tra read-only 132 bước trên 5 Review Focus và chỉ ra **4 lỗi** (`R1-1..R1-4`) trước khi gặp HTTP `400 Bad Request` ở cuối lượt:
  1. **R1-1 (`S` live `tool_calls`):** `SingleAgentRunner` thiếu `tool_calls` trên `LLMMessage(role="assistant")` cho lượt kế tiếp → Đã sửa ở `contracts/llm.py`, `orchestrator/llm.py`, `orchestrator/single_agent.py` + test `httpx.MockTransport` (`7d3168c`).
  2. **R1-2 (`V76 Điều 26`):** `evaluate_ewallet_monthly_limit` trước đây ép `bool(is_essential_service)` về `False` (100tr) → Đã sửa thành fail-closed (`needs_clarification` kèm `is_essential_service`) và cắt đuôi injection trước khi suy luận từ hóa đơn (`7d3168c`).
  3. **R1-3 (`L91 Điều 8`):** `evaluate_dpl_cross_border_penalty_cap` trước đây chấp nhận lát cắt 1 quý/1 tháng → Đã bắt buộc `aggregate_metric` trọn năm `[YYYY-01-01, (YYYY+1)-01-01)` khớp `violation_year - 1` và gắn nhãn kỳ cho `compare_periods` (`7d3168c`).
  4. **R1-4 (`eval/grade.py`):** `_match_required_fact` trước đây không phát hiện tráo số liệu giữa 2 tháng hoặc 2 nhóm phân khúc → Đã bổ sung kiểm tra `EvidenceItem` chi tiết + lọc theo mệnh đề chứa mốc kỳ/nhóm (`7d3168c`).
- **Vòng 2 (Re-audit `2/2` tối đa — hoàn tất trên `7d3168c`):**
  - `R1-1`: **PASS** · `R1-2`: **PASS** · `R1-3`: **PASS** · `R1-4`: **FAIL** (phát hiện `_split_top_level` mở `[` nhưng không đóng `)` trong ký hiệu khoảng nửa mở `[start, end)` nên 2 tháng nằm cùng một mệnh đề).
  - Orchestrator đã vá trực tiếp 10 dòng dùng stack `delims` tại `eval/grade.py:1036-1057` + 3 assertion tái lập `[2026-01-01, 2026-02-01)` / `([2026-01-01, 2026-02-01))` trong `tests/unit/test_grade.py`, chạy xanh `364 passed` và commit tại **`e48f2bc`** (dừng ở tối đa 2 vòng review–fix theo Playbook §6, chờ người dùng nghiệm thu cuối cho vá `e48f2bc`).

## 4. Mục Chờ Người Dùng Duyệt & Thao tác Trước `W3-Run` / `W4-Final`

1. **Chốt nghiệm thu bản vá `e48f2bc`:** Kiểm tra diff `e48f2bc` (sửa ca `[start, end)` theo R1-4 của Vòng 2).
2. **Đưa vào tập Test Khoá (`D2` / `W3-Run`):** Đặt file `eval/private/test.jsonl` (đủ `100` kịch bản `test_001..test_100`, gồm tối thiểu `30` ca tự viết) và tạo/commit `eval/test_manifest.sha256`.
3. **Chạy Khóa `W3-Run` & `W4-Final`:** Xác nhận chế độ chạy (`offline` hoặc `live` khóa 1 provider duy nhất + container HTTP nội bộ cho `trust-layer-rag`), sinh báo cáo cuối vào `eval/results/`, rồi thực hiện `W4-Final` (`README.md`, `docs/assets/**`).
