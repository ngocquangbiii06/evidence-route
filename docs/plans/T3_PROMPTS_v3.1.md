# T3 prompts — v3.1 (review plan 1 vòng)

Vùng CẤM với mọi thread: `eval/private/**`, `tmp/replay-locked-test/**`, `tmp/w3_test_v2/**`, `tmp/live/**`, `tmp/v3_live/**`,
`.env*` (trừ `.env.example`), `eval/datasets/dev_check.jsonl`, `eval/datasets/dev_v3_check.jsonl`. Không push, không đụng `main`.
Plan do Claude Opus 5.5 viết ⇒ reviewer là Gemini + OpenAI, **không** dùng Opus/Claude để review plan này.

## Thread 0 — Orchestrator (dán vào thread mới)
Instance `antigravity_2`, model `gemini-4-carbon`, `thought_level: "high"`. Repo `D:\multi-agent-assistant`, nhánh `docs/v3.1-plan`
(tạo worktree tạm hoặc checkout nhánh này ở root nếu root sạch; không tạo nhánh mới).
Đọc: `AGENTS.md`, `docs/plans/2026-12-09-v3.1-plan.md`, `docs/plans/2026-12-10-handover-claude.md` (mục 4–5).
Bước 1: `delegate_task` SONG SONG hai review, nội dung lấy NGUYÊN VĂN từ file này:
- khối "Thread 1 — Astra review" → `providerInstanceId: "codex_2"` ("Codex", dự phòng `"codex"`/dotai khi lỗi hoặc hết usage),
  `model: "gpt-6.2-astra"`, `target.options: { reasoningEffort: "xhigh" }`;
- khối "Thread 2 — Neon review" → `providerInstanceId: "antigravity_2"`, `model: "gemini-4-neon"`, `target.options: { thought_level: "high" }`.
Không gọi được một reviewer ⇒ ghi "chưa review độc lập" cho phần đó, báo người dùng, không tự review thay.
Bước 2: đủ hai bản review thì làm khối "Thread 3 — Chốt". Không viết code.

## Thread 1 — Astra review
Review plan `docs/plans/2026-12-09-v3.1-plan.md` trên nhánh `docs/v3.1-plan` của `D:\multi-agent-assistant` (code = `main@4a9c5ff`).
Chỉ đọc; không sửa file. Được đọc `src/`, `eval/runner/`, `tests/unit/test_*package_dag.py`. Kiểm từng điểm, dẫn `file:dòng`:
1. Các "sự thật trong code" ở mục 3 có đúng không: chỉ 2 lượt gọi LLM trên đường `M_v3`; cổng `EV_*`, chia tiền đề, policy nằm ở
   `orchestrator/verify_pipeline.py`; router/decomposer tự làm sạch câu hỏi; số dòng package.
2. Mỗi arm có tắt **đúng một** thành phần không; arm nào có thể làm đổi đầu vào LLM (⇒ replay hỏng) mà plan chưa thấy?
   Riêng `-dataflow`: `rule_steps=[]` khi vẫn có plan có thực sự rơi về đường v2 không?
3. Ngoại lệ `orchestrator` +50 dòng có cần không; có điểm cắm nào ít dòng hơn mà không phải vá kiểu monkeypatch?
4. Write Scope của W0-1, A-1, A-2, B-1 có trùng file không; thứ tự phụ thuộc có đúng không.
5. Cổng chi phí, tập kín (`dev_v3_check` chỉ điểm tổng), `local_only` khi chạy model cục bộ, nhãn "dev, thăm dò" trong báo cáo.
Xuất bảng `P0 / P1 / P2` (file, dòng, lý do, cách sửa gợi ý). Ngoài 5 điểm trên ⇒ ghi backlog, không xếp P0.

## Thread 2 — Neon review
Cùng nhiệm vụ và cùng 5 điểm như Thread 1, nhưng soi thêm góc người làm: brief từng task có đủ `file:hàm`, lệnh test hẹp, file
KHÔNG cần đọc chưa; ước lượng giờ có thực tế không; G1/G2/G4 byte-exact có kiểm được bằng lệnh nào. Chỉ đọc; xuất bảng
`P0 / P1 / P2` như Thread 1.

## Thread 3 — Chốt (Orchestrator tự làm)
1. Gộp hai bảng, bỏ trùng. Ghi `docs/reviews/2026-12-10-v3.1-plan-review.md` (bảng gộp + quyết định nhận/không nhận từng mục, lý do).
2. Sửa plan theo các mục nhận (chỉ tài liệu), cập nhật `## Handoff` (plan 1/1), commit lên `docs/v3.1-plan`.
3. Dừng, báo người dùng: số P0/P1 nhận, thay đổi chính, chi phí dự kiến. Chờ người dùng duyệt trước khi bắt đầu W0-1.
