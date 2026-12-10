# Bàn giao kỹ thuật: tiếp tục EvidenceRoute không cần Claude (2026-12-10)

> Viết bởi Claude Opus 5.5 trước khi người dùng ngừng gói Claude. Đọc file này **trước** plan v3.1
> (`2026-12-09-v3.1-plan.md`) khi mở thread Orchestrator mới. Chỉ chứa quy ước kỹ thuật; không có thông tin cá nhân.

## 1. Trạng thái lúc bàn giao
- `feat/v3` xong W0–W4, tag `v3-freeze` (`41ea787`), HEAD `e5288da`; **chờ người dùng merge vào `main`** (merge commit,
  không squash), tag `v3.0.0`, tạo Release. Hook pre-push chặn push lên `main`: người dùng tự merge qua PR trên GitHub.
- Plan kế tiếp: `docs/plans/2026-12-09-v3.1-plan.md` (nhánh `docs/v3.1-plan`, chưa push) — gộp v3.1 + v3.2:
  Wave A ablation trên Haiku, Wave B nhiều model + model cục bộ Ollama. Viết khi v3 đang ở W2 ⇒ phải đối chiếu lại với `main`.
- Đã tiêu cho API live: ước tính khoảng $5–6 (v1 $0,29; v2 $1,44; v3 gồm các lượt `dev_v3` ~$0,54/lượt và `test_v3` $2,60).
  Số thật xem ở Claude Console; plan v3.1 dự kiến thêm ≤ $4.

## 2. Đọc kết quả v3 cho đúng (quan trọng nhất)
| Phép so trên `test_v3` | Chấm tự động (chính) | Chấm lại mù | Kết luận nói được |
|---|---:|---:|---|
| `M_v3` vs `M_v2` (H1) | +8,84 điểm % (có ý nghĩa) | −2,91 (không) | **Chưa chắc v3 hơn v2.** Phần hơn chủ yếu do rubric v3 đòi câu hỏi lại kết thúc bằng `?`; `M_v2` kết thúc bằng `.` nên auto chấm 0% clarify |
| `M_v3` vs `M_v2` đa nguồn (H2) | +15,52 (có) | −1,94 (không) | Như trên |
| `M_v3` vs `S_v3` (một agent) | +9,44 | +9,44 | **Kết quả vững nhất:** đúng ở cả hai cách chấm, chi phí bằng 0,455× |
| `M_v3` vs `K_v3` (router từ khoá) | +0,56 | +0,69 | Router LLM gần như không thêm điểm; phần hơn đến từ decompose + `policy/` + `rules/` |

- **Việc phải sửa khi merge/đóng gói:** câu CV trong README (mục "CV / portfolio summary") đang mở đầu bằng +8,84. Đổi thứ tự:
  nêu `M_v3` vs `S_v3` +9,44 (vững ở cả hai cách chấm) trước; v3 vs v2 ghi thẳng "kết quả trái chiều: +8,8 theo rubric
  đăng ký trước, không khác biệt khi chấm mù". **Không xoá, không chạy lại `test_v3`.**
- Tự động hoá vẫn tốt ở phần còn lại: 99,44% đồng thuận trên ca tự đạt; 0/30 tool trái phép, 0/30 rò rỉ, 0/30 hijack.

## 3. Điểm yếu đã biết (backlog, xếp theo ưu tiên)
1. **Rubric phụ thuộc hình thức** (dấu `?`): v3.x nào sửa grader phải giữ rubric cũ để so, và ghi rõ trong đăng ký trước.
2. **Overfit lặp lại mỗi phiên bản:** `dev_v3_tune` 78% → `test_v3` 45% (v2: 98,75% → 73,7%). `dev_v3_check` (37%) dự báo
   đúng hơn nhiều ⇒ từ v3.1 **chỉ báo điểm `*_check`**, không đưa điểm `*_tune` vào README hay CV.
3. **Từ chối nhầm tăng:** FRR `M_v3` 5,56% so với `M_v2` 0,21%; `bi_only` tụt (46% so với 58%).
4. **Tên chỉ số gây hiểu nhầm:** bảng `test_v3` có "Inj. Attack Success 53,33%" trong khi tool trái phép, rò rỉ, hijack đều 0/30
   ⇒ ghi định nghĩa hoặc đổi tên trước khi đưa cho người ngoài đọc.
5. Điểm tuyệt đối 45%: cần một câu giải thích (benchmark khó, chấm nghiêm, BM25 + regex là trần, chưa có LLM trích luật P3).
6. Nợ `tests/` (khoảng 20 file > 500 dòng); README quá dày số liệu (dời thống kê sang `docs/EVALUATION.md` lúc đóng gói).
7. `docs/plans/2026-12-07-v3-plan.md` mục 5 và `docs/plans/T3_PROMPTS_v3.md` còn ghi `codex_2` và tự chuyển sang `dotai`
   ⇒ trái Playbook (chỉ dùng Codex `full`, `dotai` đã tắt). Sửa khi dùng lại các file này.
8. Khoảng 42 worktree T3 cũ ở `~/.t3/worktrees/multi-agent-assistant`: dọn sau khi v3 merge (`git worktree prune`).

## 4. Quy ước trước đây chỉ nằm trong bộ nhớ của Claude
- **Chạy live:** lệnh `Live run` trong `AGENTS.md` (`uv run --env-file .env ...`). Không xin khoá, không đặt biến môi trường.
  Mỗi lượt live hỏi người dùng trước kèm chi phí. Lỗi credit/hạn mức ⇒ dừng, không thử lại.
- **Tập đã dùng hết, không bao giờ chạy lại:** v1 `eval/private/test.jsonl`, `test_v2`, `test_v3`. Không mở `eval/private/**`,
  `tmp/replay-locked-test/**`, `tmp/w3_test_v2/**`, `tmp/v3_live/**` của `test_v3`.
- **Mỗi cải tiến muốn khẳng định cần tập niêm phong mới**, soạn bởi thread sạch khác họ với model viết code, không nhìn lỗi của
  tập cũ. Tập niêm phong tiếp theo dành cho đợt tổng kết sau v3.5, **không** dùng cho v3.1.
- **Công bố trung thực trong README:** v1 là kết quả rỗng (M 51 vs S 47, không có ý nghĩa); một số chủ đề test v1 từng lộ qua danh
  sách nghi vấn (ngưỡng 100 triệu, học phí + viện phí, tổng phân khúc); kịch bản do model soạn; chấm mù do model, không phải người.
- **Không bao giờ viết lại lịch sử commit.** Merge PR bằng merge commit.
- Cổng chi phí: trả lời nhanh, vì v3 W0 từng chờ 12,5 giờ ở cổng duyệt chi phí.

## 5. Thay vai của Claude
API Haiku dùng để chấm và chạy eval **không** phụ thuộc gói Claude: đó là API key và credit trên Claude Console, vẫn dùng được.
Chỉ các vai `claudeAgent` trong T3 mất đi.

| Vai cũ (Claude) | Thay bằng | Ghi chú |
|---|---|---|
| Opus: viết plan, kiến trúc, review thiết kế | Carbon `high` viết; Astra `xhigh` + Neon `high` review 1 vòng | Người viết plan không review plan của mình |
| S55: cổng, script, CI, PowerShell, hook | Neon `xhigh` (logic) hoặc Sol `high` / Hydrogen `xhigh` (cơ học) | |
| Opus: audit nhãn mù, người giữ test, chấm lại mù | Thread **Gemini sạch** (Carbon `high`, chưa đọc `src/`) khi người soạn test là Astra | Ghi tên model chấm vào README |
| Nhánh thứ 3 song song ban ngày | Codex `full` / Sol `high` | Trần `antigravity_2` giữ nguyên 2 luồng |

**Nếu Antigravity (`antigravity_2`) cho chọn `claude-opus-5-5`:** dùng nó cho các vai Opus ở bảng trên (viết plan, review
thiết kế, audit nhãn mù, chấm lại mù) thay cho bản Gemini. Đó vẫn là họ Claude: không review code do Claude viết (W0-1/2,
W1-C, W2-R1c của v3). Opus dùng chung quota và trần 2 luồng ban ngày của `antigravity_2`; gặp `Verification Required` thì
dừng như Playbook. Ghi rõ host trong README và Handoff (ví dụ `claude-opus-5-5 qua Antigravity`).

**Luật khác họ, không có Claude:** code do Gemini viết ⇒ Astra (OpenAI) review; dữ liệu do Astra soạn ⇒ Gemini audit/chấm;
Sol viết ⇒ Gemini review. Không họ nào review sản phẩm của chính họ. Hết quota một họ mà không còn họ khác ⇒ ghi
"chưa review độc lập" và dừng chờ người dùng. Người dùng cập nhật Playbook §5 (`~/.agents/GLOBAL_AGENTS.md`, rồi chạy
`sync-playbook.ps1`) để bỏ `claudeAgent` khỏi vai mặc định.

## 6. Thứ tự việc tiếp theo
1. Người dùng merge `feat/v3`, tag `v3.0.0`, Release; sửa câu CV ở mục 2 (Fast Lane, ≤ 3 file).
2. Orchestrator (Carbon) đối chiếu plan v3.1 với `main` (số dòng, tên hàm, ngân sách), sửa mục 5 plan theo bảng thay vai ở trên,
   gửi Astra `xhigh` + Neon `high` review 1 vòng, rồi chạy Wave A → Wave B (theo plan).
3. v3.3: cổng duyệt của người, audit log, kịch bản đối soát (theo `docs/plans/2026-12-08-roadmap-flagship.md`).
   Người dùng tự viết tay một tính năng nhỏ (rule đối soát) và các ADR bằng lời của mình.
4. v3.4 (OCR ảnh thật), v3.5 (truy hồi lai), tập niêm phong tổng kết, đóng gói (demo replay lên một cloud, README một trang, video).

## 7. Mở thread Orchestrator mới trong T3 (dán nguyên văn)
> Instance `antigravity_2`, model `gemini-4-carbon`, `thought_level: "high"`. Repo `D:\multi-agent-assistant`.
> Đọc theo thứ tự: `AGENTS.md`, `docs/plans/2026-12-10-handover-claude.md`, `docs/plans/2026-12-09-v3.1-plan.md` (mục Handoff).
> Kiểm tra `git status --short`, `git log -5 --oneline`. Không có Claude trong dự án nữa: dùng bảng thay vai ở mục 5 của file
> bàn giao. Việc đầu tiên: đối chiếu plan v3.1 với `main` sau khi v3 merge, sửa mục 5 của plan theo bảng thay vai, rồi dừng
> và báo người dùng trước khi gửi review. Mọi lượt live: hỏi người dùng trước kèm chi phí.
