# Prompt review hướng v3 trong T3 Code

Repo: `D:\multi-agent-assistant`, nhánh `feat/v3-plan`. Mọi reviewer đều CHỈ ĐỌC.
Trước khi chạy, checkout nhánh ở checkout chính: `git -C D:\multi-agent-assistant switch feat/v3-plan`.

Vùng CẤM mở (áp dụng cho mọi thread): `eval/private/**`, `tmp/replay-locked-test/**`, `tmp/w3_test_v2/**`, `tmp/live/**`,
`eval/datasets/dev_check.jsonl`, `.env*` (trừ `.env.example`). Không đọc dữ liệu từng ca của `eval/results/**/*.json`
(chỉ đọc các file `.md` tổng hợp). Không chạy lệnh gọi mạng hay tốn tiền.
Hai thread review này đã đọc `src/`, nên **sẽ không được dùng để soạn `dev_v3` hay `test_v3`**.

## Cách gọn — 1 thread tự gọi cả hai reviewer (Claude `claudeAgent`, model `claude-opus-5-5`, effort `high`)

Bạn điều phối vòng review hướng v3 (vòng 1/2). Repo `D:\multi-agent-assistant`, nhánh `feat/v3-plan` (không tạo worktree mới,
không push, không đụng `main`). Áp dụng vùng CẤM ở đầu file `docs/plans/T3_PROMPTS_v3.md`.
Bước 1: dùng `delegate_task` gửi SONG SONG hai review, nội dung lấy NGUYÊN VĂN từ file đó:
- khối "Thread 1 — Astra review" → `providerInstanceId: "codex_a3c3dd2c-acb2-4953-91fc-44fd9535923f"`,
  `model: "gpt-6.2-astra"`, `target.options: { reasoningEffort: "xhigh" }`;
- khối "Thread 2 — Neon review" → `providerInstanceId: "antigravity_2"`, `model: "gemini-4-neon"`,
  `target.options: { thought_level: "xhigh" }`.
Nếu không gọi được một reviewer, KHÔNG tự review thay bằng Claude: ghi "chưa review độc lập" cho phần đó và báo người dùng.
Bước 2: khi có đủ hai bản review, làm đúng khối "Thread 3 — Chốt". Không viết code.

## Thread 1 — Astra review (Codex `full`, model `gpt-6.2-astra`, reasoningEffort `xhigh`)

Bạn là reviewer độc lập, CHỈ ĐỌC, không sửa file. Repo `D:\multi-agent-assistant`, nhánh `feat/v3-plan`.
Đọc: `docs/plans/2026-12-07-v3-direction-draft.md` (bản cần review), `eval/results/v2/locked_test_v2.md`,
`tmp/w2_live_dev_tune/dev_tune_live_r2.md`, mục Results và Limitations của `README.md`, `AGENTS.md`.
Mở code chỉ khi cần kiểm chứng, theo `file:dòng` (Serena hoặc `rg`; không đọc nguyên file > 400 dòng).
Soi:
(1) tính hợp lệ của đánh giá v3: rò rỉ giữa `dev_v3` và `test_v3` khi cùng họ model soạn; trả lời Q1 (power cho H1 và H2
với R = 3, theo cụm); H2 trên lát đa nguồn có hợp lý không; có cần `S_v3` trong giả thuyết chính không;
(2) Q2: ba cổng chống vá theo ca (leak gate, regex ratchet, grader independence) bị lách thế nào, đề xuất cách chặn rẻ;
`paraphrase_consistency` có đo đúng chuyện khớp quá mức không;
(3) Q3, Q4: đồ thị phụ thuộc trong `planning/` và "trả lời có điều kiện" trong `policy/` có giữ nguyên tắc "LLM không tính
số, claim phải có `EV_*`" không; có xung đột với rubric trong `eval/grade/` không (dẫn `file:dòng`);
(4) cho ý kiến D1–D6 và Q6.
Xuất: bảng P0/P1/P2 (mục, vấn đề, `file:dòng` nếu có, đề xuất cụ thể), bảng D1–D6 (lựa chọn và lý do ≤ 2 dòng), một đoạn
≤ 10 dòng "nếu là bạn, bạn sẽ đổi gì". Không viết code.

## Thread 2 — Neon review (Antigravity `ultrababi`, model `gemini-4-neon`, thought_level `xhigh`)

Bạn là reviewer độc lập, CHỈ ĐỌC, không sửa file. Repo `D:\multi-agent-assistant`, nhánh `feat/v3-plan`.
Đọc: `docs/plans/2026-12-07-v3-direction-draft.md`, `AGENTS.md`, `eval/results/v2/locked_test_v2.md`,
`tmp/w2_live_dev_tune/dev_tune_live_r2.md`. Mở code khi cần, theo `file:dòng` (Serena hoặc `rg`), tập trung
`src/evidence_route/{planning,policy,rules,legal,routing}/`, `eval/{grade,taxonomy}/`, `tools/quality_gates.py`,
`scripts/{golden_check,replay_check}.py`.
Soi từ góc người sẽ code (bạn có thể là worker của W0–W2):
(1) khả thi không; chia Wave thành task cụ thể, mỗi task một commit ≤ 500 dòng diff, kèm Write Scope, lệnh test hẹp và giờ
công (Q5);
(2) đồ thị phụ thuộc cho P1: dạng dữ liệu đề xuất, chỗ phải đổi trong `planning/` và `rules/`, rủi ro với replay G2 khi
prompt đổi;
(3) cách cài leak gate, regex ratchet, grader independence và "golden diff khai báo trước" vào hạ tầng hiện có
(`quality_gates.py`, `golden_check.py`) mà không làm Check chậm thêm; Check-fast và marker `slow`;
(4) P1, P2, P3, P4 có thật sự là bốn miền tách nhau không; chạy song song W1 có an toàn không;
(5) cho ý kiến D1–D6 và Q6.
Xuất: bảng P0/P1/P2 (mục, vấn đề, `file:dòng`, đề xuất), bảng task theo Wave (task, Write Scope, lệnh test hẹp, giờ công),
bảng D1–D6 (lựa chọn và lý do ≤ 2 dòng). Không viết code.

## Thread 3 — Chốt (Claude `claudeAgent`, model `claude-opus-5-5`, effort `high`)

Repo `D:\multi-agent-assistant`, nhánh `feat/v3-plan` (không tạo worktree mới, không push). Đọc `AGENTS.md`,
`docs/plans/2026-12-07-v3-direction-draft.md` (kể cả `## Handoff`) và hai bản review. Áp dụng vùng CẤM ở đầu file.
1. Lưu hai bản review nguyên văn vào `docs/reviews/2026-12-07-v3-review-astra.md` và `...-v3-review-neon.md`.
2. Gộp ý vào `docs/reviews/2026-12-07-v3-review-triage.md`: mỗi P0/P1 ghi chấp nhận hay bác bỏ kèm lý do; tổng hợp ý kiến
   3 bên cho D1–D6 thành khuyến nghị.
3. Hỏi người dùng chốt D1–D6 (một câu hỏi gọn cho mỗi quyết định).
4. Chỉ sau khi người dùng chốt: viết `docs/plans/2026-12-XX-v3-plan.md` theo skill `t3-team-kickoff` (bước 5b Plan Gate phải
   qua đủ 8 mục), gồm mục tiêu, bộ đánh giá (`dev_v3`, `test_v3`, giả thuyết, chi phí), cổng chống vá theo ca, Wave và task
   (Write Scope, lệnh test hẹp, model cho từng task), Definition of Done, ngoài phạm vi, bảng tổng hợp review, quyết định đã
   chốt và `## Handoff` (7 dòng, mỗi dòng ≤ 160 ký tự).
5. Commit trên `feat/v3-plan`, rồi DỪNG chờ người dùng duyệt plan. Không viết code. Vòng review plan đã dùng: 1/2.
[dán review Astra nếu Bước 1 không tự lấy được]
[dán review Neon nếu Bước 1 không tự lấy được]
