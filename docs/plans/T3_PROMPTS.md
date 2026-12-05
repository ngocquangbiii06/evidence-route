# Prompt dùng trong T3 Code (copy từng khối)

## Thread 1 — Astra review (Codex `full`, model `gpt-6.2-astra`, reasoningEffort `xhigh`)

Bạn là reviewer độc lập, CHỈ ĐỌC, không sửa file nào. Đọc `docs/plans/2026-12-05-direction-draft.md`.
Đây là hướng đi cho một dự án portfolio multi-agent (CV AI Engineer Intern). Ba repo tái dùng là public:
ngocquangbiii06/trust-layer-rag, ngocquangbiii06/evidence-bi-analyst, ngocquangbiii06/vireceipt (đọc README của chúng nếu cần).
Soi: (1) kiến trúc có lỗ hổng hoặc phức tạp thừa không; (2) cách đánh giá có hợp lệ không (rò rỉ dữ liệu, cỡ mẫu,
baseline công bằng, kiểm định thống kê); (3) bảo mật: prompt injection, quyền tool, PII, egress; (4) trả lời 7 câu hỏi mở ở mục 7.
Xuất bảng P0/P1/P2 (mục, vấn đề, đề xuất cụ thể) và một đoạn ≤ 10 dòng "nếu là bạn, bạn sẽ đổi gì". Không viết code.

## Thread 2 — Neon review (Antigravity `ultrababi`, model `gemini-4-neon`, thought_level `xhigh`)

Bạn là reviewer độc lập, CHỈ ĐỌC, không sửa file nào. Đọc `docs/plans/2026-12-05-direction-draft.md`.
Soi từ góc người sẽ code: (1) khả thi trong ~2 tuần không, wave nào quá to; (2) chia Write Scope để worker làm song song
không đụng file nhau; (3) chọn thư viện (LangGraph, mcp 2.x, cách gọi 3 repo cũ) và rủi ro tích hợp trên Windows + Docker;
(4) UI trace nên tối giản thế nào; (5) trả lời 7 câu hỏi mở ở mục 7.
Xuất bảng P0/P1/P2 (mục, vấn đề, đề xuất cụ thể) và đề xuất chia wave/Write Scope. Không viết code.

## Thread 3 — Chốt (Claude `claudeAgent`, model `claude-opus-5-5`, effort `high`)

Đọc `docs/plans/2026-12-05-direction-draft.md` và hai bản review dưới đây (dán nguyên văn).
Gộp ý: với mỗi P0/P1, ghi rõ chấp nhận / bác bỏ + lý do. Viết bản `docs/plans/2026-12-05-multi-agent-plan.md`
(plan chốt: luận điểm, kiến trúc, contract MCP, bộ đánh giá, wave + Write Scope, Definition of Done, ngoài phạm vi),
cập nhật khối `## Handoff`. Không viết code. Dừng chờ người dùng duyệt.
[dán review Astra]
[dán review Neon]

## Sau khi người dùng duyệt plan chốt

Thread Orchestrator (Antigravity `ultrababi`, `gemini-pro-orchestrator` hoặc `gemini-4-carbon`, thought_level `high`):
chạy skill `t3-team-kickoff` theo `docs/plans/2026-12-05-multi-agent-plan.md` (git init, AGENTS.md ≤ 60 dòng, hook,
lệnh check, nhánh `feat/...`), rồi chạy W0.
