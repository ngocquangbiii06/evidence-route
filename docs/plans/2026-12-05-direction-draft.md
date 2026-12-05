# Multi-Agent Document Assistant — bản nháp hướng đi (chờ review)

Trạng thái: NHÁP v0, do Claude Opus 5.5 viết 2026-12-05. Chưa có code. Cần Astra + Neon review, rồi 3 bên chốt.
Mục tiêu nghề nghiệp: dự án chủ lực cho CV "AI Engineer Intern" (Innotech: nền tảng Multi-Agent AI, workflow xử lý
yêu cầu người dùng, phân tích tài liệu, RAG, AI Agent, đánh giá chất lượng, FastAPI, Docker/Linux, Git/GitLab).

## 1. Luận điểm
Hệ thống multi-agent mà orchestrator KHÔNG tự trả lời: chỉ phân loại, chia nhỏ, giao việc cho agent chuyên trách và
ghép kết quả. Mọi nhận định trong câu trả lời cuối phải trỏ về bằng chứng (evidence ID) do agent con trả. Chứng minh bằng
số đo là tốt hơn một agent ôm hết tool.

## 2. Tài sản sẵn có (tái dùng, không viết lại)
| Agent | Nguồn | Hiện trạng |
|---|---|---|
| Pháp luật (RAG) | `ngocquangbiii06/trust-layer-rag` (private source: `ops-knowledge-rag`) | FastAPI, trích nguyên văn Điều/Khoản, từ chối khi thiếu căn cứ, 310 test. Chưa có MCP. |
| Doanh thu (BI) | `ngocquangbiii06/evidence-bi-analyst` | Đã có MCP server read-only (`bi-analyst-mcp`, mcp 2.3, 4 tool, EV_ evidence ID). |
| Hoá đơn | `ngocquangbiii06/vireceipt` | FastAPI `POST /v1/extract`, verifier số học, hàng chờ review. Chưa có MCP. Chưa đo accuracy thật (demo synthetic). |

## 3. Kiến trúc đề xuất
- MCP là "bus" giữa các agent: mỗi project cũ có 1 MCP server (thêm adapter cho RAG và ViReceipt); orchestrator là MCP client.
- Orchestrator bằng LangGraph (state, checkpoint, interrupt chờ người duyệt). Router 2 chế độ: từ khoá (baseline) và LLM.
- Yêu cầu ghép nhiều agent là trọng tâm. Ví dụ: "Hoá đơn này 120 triệu, chuyển qua ví điện tử trong tháng có vượt hạn
  mức không?" → agent hoá đơn (tổng tiền, có evidence) + agent pháp luật (hạn mức 100 triệu, Điều 26 khoản 1) →
  orchestrator ghép, mỗi vế giữ evidence riêng; bộ kiểm chứng từ chối câu trả lời có vế không có evidence.
- Chế độ offline/replay không cần API key (giống evidence-bi-analyst) để nhà tuyển dụng clone là chạy.
- FastAPI cho orchestrator + UI trace từng bước (router → agent → tool → evidence → kiểm chứng → kết quả/từ chối).
- Docker Compose dựng cả 3 agent + orchestrator; chỉ bind 127.0.0.1.

## 4. Đánh giá (điểm khác biệt chính)
- Bộ ~150 yêu cầu, 5 loại: 1 agent; ghép 2 agent; ngoài phạm vi (phải từ chối); mơ hồ (phải hỏi lại); prompt injection
  nằm trong tài liệu/hoá đơn.
- Chia dev/test; đóng băng test + luật chọn phương án TRƯỚC khi đo. Người dùng tự viết ≥30 yêu cầu.
- Baseline: (a) một agent cầm hết tool; (b) router từ khoá.
- Chỉ số: routing accuracy; task success; tỷ lệ nhận định có evidence hợp lệ; abstention đúng; chi phí + p50/p95 độ trễ
  mỗi bước; số lần handoff lỗi. Kiểm định thống kê khi so sánh (McNemar/bootstrap) như các repo trước.

## 5. Wave dự kiến (~2 tuần, tối đa 2 vòng review–fix mỗi wave)
| Wave | Việc | Xong khi |
|---|---|---|
| W0 | Spec, contract/schema MCP tool, thiết kế bộ đánh giá | Người dùng duyệt; test set đóng băng |
| W1 | MCP adapter RAG + ViReceipt; orchestrator khung + router từ khoá; offline replay | Chạy end-to-end offline |
| W2 | Router LLM, decomposition, ghép kết quả có kiểm chứng (LangGraph) | Ca ghép 2 agent chạy |
| W3 | Eval harness, baseline, test injection, báo cáo | Bảng số so baseline |
| W4 | UI trace, Docker Compose, README showcase, cập nhật CV | Đạt chuẩn README 5 repo hiện có |

## 6. Ngoài phạm vi
Không thêm agent thứ 4; không fine-tune; không deploy production; không thao tác ghi ra hệ thống ngoài.

## 7. Câu hỏi mở cho reviewer
1. LangGraph hay tự viết vòng điều phối (dễ giải thích hơn)? Có nên giữ cả hai làm so sánh không?
2. Repo mới gọi 3 project cũ thế nào: pip install từ git tag, git submodule, hay chỉ gọi qua Docker image/HTTP?
3. ViReceipt chưa có accuracy thật: có nên dùng nó làm agent không, hay thay bằng agent tài liệu khác?
4. 150 yêu cầu có đủ để kiểm định thống kê giữa router LLM và baseline không?
5. Rate limit LLM free-tier (Groq): chiến lược cache/replay để đo lặp lại?
6. Tên dự án.
7. Có gì trong plan quá tham hoặc thiếu so với JD Multi-Agent của Innotech?

## Handoff
- Branch / worktree / code HEAD: chưa có repo git; chỉ có file này.
- Xong / đang dở: bản nháp hướng đi v0.
- Lệnh check gần nhất + kết quả: không có.
- Quyết định đã chốt / hướng đã fail: chưa chốt gì.
- Số vòng review & debug đã dùng: 0.
- Họ model đã viết: Claude (Opus 5.5) — chỉ viết plan.
- Bước kế tiếp (chỉ 1): Astra và Neon review độc lập file này.
