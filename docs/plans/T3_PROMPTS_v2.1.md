# Prompt review hướng v2.1 trong T3 Code

Repo: `D:\multi-agent-assistant`, nhánh `feat/v2.1-plan`. Mọi reviewer đều CHỈ ĐỌC.
Trước khi chạy, checkout nhánh ở checkout chính: `git -C D:\multi-agent-assistant switch feat/v2.1-plan`.

Vùng CẤM mở (áp dụng cho mọi thread): `eval/private/**`, `tmp/replay-locked-test/**`, `tmp/w3_test_v2/**`, `tmp/live/**`,
`.env*` (trừ `.env.example`). Không đọc dữ liệu từng ca của `eval/results/**/*.json`. Không chạy lệnh gọi mạng hay tốn tiền.

## Cách gọn — 1 thread tự gọi cả hai reviewer (Claude `claudeAgent`, model `claude-opus-5-5`, effort `high`)

Bạn điều phối vòng review hướng v2.1 (vòng 1/2). Repo `D:\multi-agent-assistant`, nhánh `feat/v2.1-plan` (không tạo
worktree mới, không push, không đụng `main`). Áp dụng vùng CẤM ở đầu file `docs/plans/T3_PROMPTS_v2.1.md`.
Bước 1: dùng `delegate_task` gửi SONG SONG hai review, nội dung lấy NGUYÊN VĂN từ file đó:
- khối "Thread 1 — Astra review" → `providerInstanceId: "codex_a3c3dd2c-acb2-4953-91fc-44fd9535923f"`,
  `model: "gpt-6.2-astra"`, `target.options: { reasoningEffort: "xhigh" }`;
- khối "Thread 2 — Neon review" → `providerInstanceId: "antigravity_2"`, `model: "gemini-4-neon"`,
  `target.options: { thought_level: "xhigh" }`.
Nếu không gọi được một reviewer (hết quota, lỗi), KHÔNG tự review thay bằng Claude: ghi "chưa review độc lập" cho phần đó
và báo người dùng.
Bước 2: khi có đủ hai bản review, làm đúng khối "Thread 3 — Chốt". Không viết code.

## Thread 1 — Astra review (Codex `full`, model `gpt-6.2-astra`, reasoningEffort `xhigh`)

Bạn là reviewer độc lập, CHỈ ĐỌC, không sửa file. Repo `D:\multi-agent-assistant`, nhánh `feat/v2.1-plan`.
Đọc: `docs/plans/2026-12-06-v2.1-direction-draft.md` (bản cần review), `docs/reviews/2026-12-06-codebase-and-setup-audit.md`,
`AGENTS.md`, mục Results và Limitations của `README.md`. Mở code chỉ khi cần kiểm chứng, theo `file:dòng`
(ưu tiên Serena hoặc `rg`, không đọc nguyên file > 400 dòng).
Soi:
(1) bộ chứng minh "không đổi hành vi" G1/G2/G3: có lỗ hổng nào để một refactor đổi hành vi mà vẫn xanh? Trả lời Q1, Q2
bằng bằng chứng `file:dòng` (nguồn ngẫu nhiên trong đường offline, khoá cache replay trong `orchestrator/llm.py`, bản ghi
`tmp/replay-live-dev/` và `tmp/w2_live_dev_tune/` có đủ cho M_v2, S_v2, K_v2 không — chỉ đếm và xem tên file, không mở nội dung);
(2) Q3: các bản sao `_strip_diacritics`, `_fold_ascii`, `_normalize_whitespace` và khối lọc injection ở `guard.py`,
`llm_router.py`, `keyword_router.py` khác nhau thế nào về hành vi; gộp chỗ nào là an toàn;
(3) cách cài cổng và baseline (D3) có bị lách được không (ví dụ chuyển code sang file mới để né baseline, hay gắn `noqa`);
(4) rủi ro khi dời module: vòng import, đường import trong test, `eval/v1_bridge.py` chạy code `v1-freeze`;
(5) cho ý kiến D1–D6 và Q6.
Xuất: bảng P0/P1/P2 (mục, vấn đề, `file:dòng`, đề xuất cụ thể), bảng D1–D6 (lựa chọn và lý do ≤ 2 dòng), một đoạn ≤ 10 dòng
"nếu là bạn, bạn sẽ đổi gì". Không viết code.

## Thread 2 — Neon review (Antigravity `ultrababi`, model `gemini-4-neon`, thought_level `xhigh`)

Bạn là reviewer độc lập, CHỈ ĐỌC, không sửa file. Repo `D:\multi-agent-assistant`, nhánh `feat/v2.1-plan`.
Đọc: `docs/plans/2026-12-06-v2.1-direction-draft.md`, `docs/reviews/2026-12-06-codebase-and-setup-audit.md`, `AGENTS.md`.
Mở code khi cần, theo `file:dòng` (Serena hoặc `rg`), tập trung `src/evidence_route/orchestrator/{decomposer,rules,engine,
single_agent,guard,llm_router,keyword_router,legal_query,legal_extract,ratio_binding,bi_normalize}.py`,
`src/evidence_route/mcp_servers/legal.py`, `eval/{grade,report,taxonomy,runner,v1_bridge,metrics}.py`.
Soi từ góc người sẽ code (bạn có thể là worker của W1–W3):
(1) Q4: đề xuất cây thư mục đích cho `src/` và `eval/`, và cách tách `decomposer.py`, `rules.py`, `grade.py`, `report.py`
sao cho mỗi worker chỉ chạm một thư mục; chỉ ra vòng import sẽ gặp;
(2) Q5: chia Wave thành task cụ thể, mỗi task một commit ≤ 500 dòng diff (đổi tên thuần tính 0), kèm ước lượng giờ công;
chỉ ra task nào không tách được dưới 500 dòng và cách xử lý;
(3) Write Scope ở mục 5 có đụng nhau không; W1-A/W1-B/W1-C chạy song song có an toàn không;
(4) rủi ro Windows (PowerShell 5.1, MAX_PATH, CRLF trong golden) và cách làm golden tất định;
(5) cho ý kiến D1–D6 và Q6.
Xuất: bảng P0/P1/P2 (mục, vấn đề, `file:dòng`, đề xuất), cây thư mục đích, bảng task theo Wave (task, Write Scope, lệnh test
hẹp, giờ công), bảng D1–D6 (lựa chọn và lý do ≤ 2 dòng). Không viết code.

## Thread 3 — Chốt (Claude `claudeAgent`, model `claude-opus-5-5`, effort `high`)

Repo `D:\multi-agent-assistant`, nhánh `feat/v2.1-plan` (không tạo worktree mới, không push). Đọc `AGENTS.md`,
`docs/plans/2026-12-06-v2.1-direction-draft.md` (kể cả `## Handoff`) và hai bản review (từ Bước 1, hoặc dán bên dưới).
Áp dụng vùng CẤM ở đầu file.
1. Lưu hai bản review nguyên văn vào `docs/reviews/2026-12-06-v2.1-review-astra.md` và `...-v2.1-review-neon.md`.
2. Gộp ý vào `docs/reviews/2026-12-06-v2.1-review-triage.md`: mỗi P0/P1 ghi chấp nhận hay bác bỏ kèm lý do; tổng hợp
   ý kiến 3 bên cho D1–D6 thành khuyến nghị.
3. Hỏi người dùng chốt D1–D6 (một câu hỏi gọn cho mỗi quyết định).
4. Chỉ sau khi người dùng chốt: viết `docs/plans/2026-12-XX-v2.1-plan.md` theo skill `t3-team-kickoff` (bước 5b Plan Gate
   phải qua đủ 8 mục), gồm mục tiêu, bộ chứng minh G1/G2/G3, cây thư mục đích, Wave và task (Write Scope, lệnh test hẹp,
   model cho từng task), Definition of Done, ngoài phạm vi, bảng tổng hợp review, quyết định đã chốt và `## Handoff`
   (7 dòng, mỗi dòng ≤ 160 ký tự).
5. Commit trên `feat/v2.1-plan`, rồi DỪNG chờ người dùng duyệt plan. Không viết code. Vòng review plan đã dùng: 1/2.
[dán review Astra nếu Bước 1 không tự lấy được]
[dán review Neon nếu Bước 1 không tự lấy được]
