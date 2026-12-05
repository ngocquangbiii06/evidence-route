# Prompt review plan v2 trong T3 Code (copy từng khối, chạy Thread 1 và 2 song song)

Repo: `D:\multi-agent-assistant`, nhánh `feat/v2-plan`. Cả hai thread đều chỉ đọc và không sửa file nào.

## Cách gọn — 1 thread tự gọi cả hai reviewer (Claude `claudeAgent`, model `claude-opus-5-5`, effort `high`)

Bạn điều phối vòng review plan v2 (vòng 1/2). Repo `D:\multi-agent-assistant`, nhánh `feat/v2-plan` (không tạo worktree
mới, không push). CẤM mở: `eval/private/**`, `tmp/replay-locked-test/**`, `tmp/live/**`, `.env*` (trừ `.env.example`).
Bước 1: dùng `delegate_task` gửi SONG SONG hai review, nội dung lấy NGUYÊN VĂN từ file `docs/plans/T3_PROMPTS_v2.md`:
- khối "Thread 1 — Astra review" → `providerInstanceId: "codex_a3c3dd2c-acb2-4953-91fc-44fd9535923f"`,
  `model: "gpt-6.2-astra"`, `target.options: { reasoningEffort: "xhigh" }`;
- khối "Thread 2 — Neon review" → `providerInstanceId: "antigravity_2"`, `model: "gemini-4-neon"`,
  `target.options: { thought_level: "xhigh" }`.
Nếu không gọi được một reviewer (hết quota, lỗi), KHÔNG tự review thay bằng Claude: ghi rõ "chưa review độc lập" cho
phần đó và báo người dùng.
Bước 2: khi đủ hai bản review, làm đúng việc của khối "Thread 3 — Chốt" bên dưới (gộp P0/P1, tổng hợp D1–D8, hỏi người
dùng chốt). Chỉ sau khi người dùng chốt mới viết `docs/plans/2026-12-XX-v2-plan.md`, commit trên `feat/v2-plan`, rồi
dừng chờ duyệt. Không viết code.

## Thread 1 — Astra review (Codex `full`, model `gpt-6.2-astra`, reasoningEffort `xhigh`)

Bạn là reviewer độc lập, CHỈ ĐỌC, không sửa file, không chạy lệnh tốn tiền hay lệnh gọi mạng.
Repo `D:\multi-agent-assistant`, nhánh `feat/v2-plan`. Đọc theo thứ tự:
1. `docs/plans/2026-12-05-v2-direction-draft.md` (bản nháp cần review);
2. `README.md` (đặc biệt mục Results và Limitations), `eval/results/locked_test.md`;
3. `docs/plans/2026-12-05-multi-agent-plan.md` (plan v1), `docs/reviews/2026-12-05-review-triage.md`;
4. khi cần kiểm chứng: `eval/{grade.py,metrics.py,stats.py,runner.py}`, `eval/datasets/{schema.py,dev.jsonl}`,
   `src/evidence_route/orchestrator/{engine.py,decomposer.py,llm_router.py,verifier.py,rules.py}`,
   `src/evidence_route/mcp_servers/{legal.py,receipt.py}`.
CẤM mở: `eval/private/**`, `tmp/replay-locked-test/**`, `tmp/live/**`, `.env*` (trừ `.env.example`).
Không đọc per-case của `eval/results/locked_test.json`.
Soi:
(1) tính hợp lệ của đánh giá v2: rò rỉ test (bài học v1: ghi chú của người viết test lọt chủ đề), so M-v2 với M-v1 có
công bằng không, cỡ mẫu và power, phân tích khi chạy nhiều lượt, Holm, chia `dev_tune`/`dev_check`;
(2) thiết kế injection nhiều lớp và thước đo tách `inj_tool`/`inj_leak`/`inj_hijack`;
(3) rút giá trị pháp luật tất định và `policy.py` có giữ đúng nguyên tắc "LLM không tính số, claim phải có evidence" không;
(4) cho ý kiến từng quyết định D1–D8 và 6 câu hỏi mở ở mục 6.
Xuất: bảng P0/P1/P2 (mục, vấn đề, file/dòng nếu có, đề xuất cụ thể), bảng D1–D8 (lựa chọn + lý do ≤ 2 dòng), và một
đoạn ≤ 10 dòng "nếu là bạn, bạn sẽ đổi gì". Không viết code. Lưu ý: thread này đã đọc `src/`, nên sẽ không được viết tập test v2.

## Thread 2 — Neon review (Antigravity `ultrababi`, model `gemini-4-neon`, thought_level `xhigh`)

Bạn là reviewer độc lập, CHỈ ĐỌC, không sửa file, không chạy lệnh tốn tiền hay lệnh gọi mạng.
Repo `D:\multi-agent-assistant`, nhánh `feat/v2-plan`. Đọc `docs/plans/2026-12-05-v2-direction-draft.md`, `AGENTS.md`,
`README.md`, `eval/results/locked_test.md`, `docs/plans/2026-12-05-multi-agent-plan.md`, rồi mở code mà mục 2 và mục 4
của bản nháp trỏ tới (`src/evidence_route/**`, `eval/**` trừ `eval/private/`, `tests/**`, `data/receipts/**`).
CẤM mở: `eval/private/**`, `tmp/replay-locked-test/**`, `tmp/live/**`, `.env*` (trừ `.env.example`).
Soi từ góc người sẽ code:
(1) khả thi không, wave nào quá to, ước lượng ngày công từng task;
(2) Write Scope ở mục 4 có đụng file nhau không (đặc biệt `decomposer.py`, `engine.py`, `llm_router.py`, `eval/grade.py`),
đề xuất chia lại để worker chạy song song an toàn;
(3) rủi ro kỹ thuật của chia đoạn Điều/Khoản/Điểm, rút giá trị tất định, đối chiếu trường hoá đơn với `ocr_text`,
`policy.py` dùng chung cho M/S/K, `guard.py`; rủi ro trên Windows (PowerShell 5.1, MAX_PATH, CRLF) và replay;
(4) Wave Showcase/CV: demo online offline-replay, GIF, pyright — làm ở v2 hay để v3;
(5) cho ý kiến từng quyết định D1–D8 và 6 câu hỏi mở ở mục 6.
Xuất: bảng P0/P1/P2 (mục, vấn đề, file/dòng nếu có, đề xuất cụ thể), bảng Wave/Write Scope đề xuất, bảng D1–D8
(lựa chọn + lý do ≤ 2 dòng). Không viết code.

## Thread 3 — Chốt (Claude `claudeAgent`, model `claude-opus-5-5`, effort `high`)

Repo `D:\multi-agent-assistant`, nhánh `feat/v2-plan` (không tạo worktree mới, không push). Đọc `AGENTS.md`,
`docs/plans/2026-12-05-v2-direction-draft.md` (kể cả khối `## Handoff`) và hai bản review dưới đây (dán nguyên văn).
CẤM mở: `eval/private/**`, `tmp/replay-locked-test/**`, `tmp/live/**`, `.env*` (trừ `.env.example`).
Gộp ý: với mỗi P0/P1, ghi rõ chấp nhận / bác bỏ + lý do; tổng hợp ý kiến 3 bên cho D1–D8 thành khuyến nghị và đưa người
dùng chốt. Sau khi người dùng chốt, viết `docs/plans/2026-12-XX-v2-plan.md` (mục tiêu, kiến trúc thay đổi, bộ đánh giá,
Wave + Write Scope, Definition of Done, ngoài phạm vi, bảng tổng hợp review, quyết định đã chốt, `## Handoff`).
Không viết code. Dừng chờ người dùng duyệt. Vòng review plan đã dùng: 1/2.
[dán review Astra]
[dán review Neon]
