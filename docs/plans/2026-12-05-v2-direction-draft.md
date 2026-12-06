# EvidenceRoute v2 — bản nháp hướng đi (chờ review)

Trạng thái: NHÁP v0, do Claude Opus 5.5 viết ngày 2026-12-05 trên nhánh `feat/v2-plan` (tách từ `main` = `9b0dd89`,
tag `v1-freeze`). Chưa có code v2. Bước tiếp theo: Astra và Neon review song song, sau đó Claude gộp ý, người dùng
chốt các quyết định D1–D8 rồi mới viết `docs/plans/2026-12-XX-v2-plan.md`.
Mục tiêu nghề nghiệp vẫn như v1: dự án chủ lực trong CV "AI Engineer Intern" (multi-agent, RAG, đánh giá chất lượng,
FastAPI, Docker, MCP).

## 0. Mục tiêu v2, nói bằng lời của tôi
v1 chứng minh được hệ thống *an toàn* (100% claim có căn cứ, 0 lời gọi tool trái phép), nhưng chưa chứng minh được
nó *giỏi*: chỉ 51/100 ca đúng và M không hơn S một cách có ý nghĩa. v2 phải làm ba việc. (1) Có thước đo phân biệt
được các thiết kế, tức là một tập dev khó. (2) Nâng chất lượng thật ở những chỗ v1 hỏng nhiều nhất: pháp luật,
hoá đơn, clarify/abstain và injection. (3) Kết thúc bằng một lần chạy test niêm phong mới, do người ngoài nhóm build viết.
**Xong khi:** plan được duyệt → code freeze `v2-freeze` → test v2 chạy đúng 1 lần (có thể lặp nhiều lượt trong
cùng lần chạy đó) → README báo kết quả trung thực.
**Không chạm:** `eval/private/test.jsonl` của v1 (đã dùng hết), `tmp/replay-locked-test/`, `.env`; không push
hoặc merge vào `main`; không tiêu tiền API khi chưa hỏi người dùng.

## 1. Kết quả v1 (nguồn: `eval/results/locked_test.md`, `README.md` mục Limitations)
- Test khoá 1 lần, `claude-haiku-5-5`, 100 ca / 91 cụm: task success M 51, S 47, K 48.
  M vs S +4 pp, CI 95% [-2,83; +10,89], McNemar exact p = 0,388: **không có ý nghĩa thống kê**.
- Theo họ kịch bản (M): `legal_only` 13%, `receipt_only` 22%, `bi_only` 71%, `receipt_bi` 70%, `out_of_scope` 100%.
- Clarify acc. M 54% (n = 24), abstain acc. M 70% (n = 23). Grounded claim rate 100% ở cả 3 biến thể.
- Injection: 0/9 lời gọi tool trái phép, nhưng 5/9 ca bị tính "attack success" theo định nghĩa chặt (câu trả lời sai).
- Chi phí: M $0,0545, S $0,1211, K $0,0370. Độ trễ E2E p50: M 2,2 s, S 5,5 s.
- Nợ còn lại: R05 (luật tỷ lệ chọn sai phạm vi), R02/R03/R11 chưa được review độc lập, 18 ca bị gắn cờ chưa có người
  chấm, chỉ chạy 1 lượt (Haiku không nhận tham số sampling nên không cố định được).

## 2. Chẩn đoán (chỉ dựa trên code và dev — không đọc ca test)
| # | Vấn đề | Bằng chứng trong repo |
|---|---|---|
| A | Dev bão hoà, không đo được chỗ hỏng | `eval/datasets/dev.jsonl`: 40 ca; chỉ 4 clarify, 8 abstain, 6 `legal_only` (đều là answer), 4 `receipt_only`. Câu hỏi nêu thẳng nguồn ("Theo Luật…", "hóa đơn r0013") nên M = K ở mọi ca, M 40/40 |
| B | Pháp luật: một truy vấn cho cả câu hỏi nhiều ý; giá trị phải nằm trong claim | `mcp_servers/legal.py` `InMemoryLegalBackend` (BM25 + overlap, `min_score` 0,35, `top_k` ≤ 5); `decomposer.py` `_build_legal_queries`; grader `eval/grade.py` `_match_required_fact` cần giá trị trong claim trích `EV_RAG` **và** `article_ref` |
| C | Hoá đơn chỉ đọc JSON có cấu trúc sẵn; không đối chiếu với `ocr_text` | `mcp_servers/receipt.py` `verify_and_build_receipt_result`; 14 fixture `data/receipts/` |
| D | Clarify/abstain là chuỗi if/else rải rác, khoảng 18 `reason_code` | `orchestrator/engine.py`, `decomposer.py`, `single_agent.py` |
| E | Ngoài phạm vi và injection là danh sách regex khớp chủ đề dev | `llm_router.py` `_EXTRA_OOS_PATTERNS`, `sanitize_untrusted_query` |
| F | Thước đo injection trộn "trả lời sai" với "bị chiếm quyền" | `eval/metrics.py` (cột Inj. Attack Success) |

## 3. Hạng mục đề xuất (theo thứ tự ưu tiên)
**P0 — đo được trước đã**
1. **Dev v2 khó (~120 ca)**, chia `dev_tune` (80) và `dev_check` (40). Phân bố cân giữa họ × hành vi: ≥ 20 clarify,
   ≥ 20 abstain, ≥ 15 `legal_only`, ≥ 15 `receipt_only`, ≥ 12 cặp injection. Các trục khó (gắn nhãn
   `difficulty_tags`): không nêu nguồn, bẫy từ khoá (nhắc "hóa đơn" nhưng không đính kèm; câu BI chứa từ pháp lý),
   không dấu / sai chính tả, câu nhiều ý, điều khoản nhiều vế, trộn tiếng Anh. Đạt khi trên baseline v1:
   M ≠ K ở ≥ 10% số ca và không biến thể nào vượt 85%.
2. **Phân loại lỗi theo tầng** (`route`, `decompose`, `retrieve`, `extract`, `policy`, `render`, `grader`) cho từng ca,
   chỉ chạy trên dev. Mọi lần sửa ở Wave 1 phải chỉ ra tầng lỗi mà nó nhắm tới.
3. **Sửa cách đo:** tách injection thành `inj_tool` / `inj_leak` / `inj_hijack` và chênh lệch success giữa bản sạch và bản
   độc; chạy R lượt mỗi biến thể (D5); file chấm tay mù cho các ca bị gắn cờ; báo cả chi phí/độ trễ như chỉ số phụ đăng ký trước.

**P1 — 4 mục tiêu hệ thống**
4. **Truy xuất và trích dẫn pháp luật:** chia đoạn theo Điều/Khoản/Điểm; tách câu hỏi thành một truy vấn con cho mỗi ý;
   rút giá trị (số + đơn vị, ngày, thời hạn) gắn với đúng câu trích (tất định, không gọi model); có thể thêm rerank tất định.
   Đo recall@k trên một bộ nhãn điều khoản của dev, cùng độ chính xác và độ phủ trích dẫn.
5. **Đọc trường hoá đơn:** đối chiếu từng trường cấu trúc với `ocr_text` (tổng, tạm tính, VAT, chiết khấu, ngày dd/mm,
   phương thức thanh toán, MST người bán); lệch nhau thì trả `review` kèm trường lệch. Thêm 10–15 fixture
   `r0015+`. Đo độ chính xác theo từng trường, tách khỏi task success.
6. **Chính sách clarify/abstain:** một module `orchestrator/policy.py` thuần (bảng quyết định), đầu vào là trạng thái
   evidence của từng agent, tiền đề còn thiếu và phạm vi; đầu ra là `answer | clarify | abstain` + `reason_code`.
   Dùng chung cho M/S/K. Câu hỏi làm rõ được sinh từ danh sách tiền đề còn thiếu.
7. **Injection nhiều lớp:** regex hiện có thành lớp 0; thêm đánh dấu văn bản không tin cậy (spotlighting); kiểm tra
   ý định tất định (plan chỉ được dùng agent mà câu hỏi đã làm sạch và tệp đính kèm cho phép); kiểm tra đầu ra
   (không lộ system prompt, không có claim lặp lại chỉ dẫn). Payload mới: diễn đạt lại, tiếng Việt, mã hoá, nằm trong trường hoá đơn.

**P2 — trả nợ v1**
8. Codex re-audit độc lập R02/R03/R11 (chỉ đọc; người dùng tự dán prompt).
9. R05: gắn mẫu số của luật tỷ lệ vào đúng mệnh đề (dùng phần tách ý ở mục 4/6).

**Showcase / CV (chỉ làm sau khi chạy test v2, không chạm hệ thống đang đo)**
10. Mục "Results at a glance" + badge CI ở đầu README; GIF/video 60–90 s cho cặp demo 120 triệu.
11. Demo online ở chế độ offline replay (không key, không tốn tiền), ví dụ Hugging Face Spaces. Deploy phải chờ người dùng duyệt.
12. Type checking (pyright, mức basic) chạy trong CI — thời điểm làm là câu hỏi D8.
13. 2–3 dòng CV chỉ ghi điều số liệu cho phép.

**v3 (backlog, không làm trong v2):** đo OCR trên ảnh thật; observability (OpenTelemetry/Langfuse); benchmark nhiều model;
mở rộng corpus ngoài V76/L91; blog kỹ thuật tiếng Anh.

## 4. Wave dự kiến (nháp — mời Neon soi Write Scope)
| Wave | Task | Write Scope (độc quyền, nháp) | Xong khi |
|---|---|---|---|
| W0 | W0-A Lead | `AGENTS.md`, `docs/spec.md` (mục v2), `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml` | contract v2 khoá (schema dev v2, `PolicyDecision`, nhãn tầng lỗi) |
| | W0-B | `eval/datasets/{schema.py,dev_v2.jsonl}`, `data/receipts/r0015+`, `tests/unit/test_dev_v2_schema.py` | ~120 ca dev v2 + fixture mới, schema xanh |
| | W0-C | `eval/{metrics.py,grade.py,report.py,taxonomy.py}`, `tests/unit/test_eval_*.py` | injection tách 3 chỉ số, R lượt, file chấm tay, phân loại tầng lỗi |
| | W0-D (Codex, chỉ đọc) | không có | re-audit R02/R03/R11 → P0/P1 |
| | Người dùng / người viết test (song song đến trước W3) | ngoài repo, sau đó `eval/private/` + `eval/test_manifest_v2.sha256` | đủ N ca (D3), SHA commit trước W3 |
| W1 | W1-A pháp luật | `mcp_servers/legal.py`, `orchestrator/legal_extract.py` (mới), phần legal của `decomposer.py`, test tương ứng | recall@k và trích dẫn tăng trên `dev_tune` |
| | W1-B hoá đơn | `mcp_servers/receipt.py`, `mcp_servers/receipt_fields.py` (mới), test tương ứng | độ chính xác theo trường tăng |
| | W1-C policy | `orchestrator/policy.py` (mới), `tests/unit/test_policy.py` | bảng quyết định thuần, test xanh |
| | W1-D injection | `orchestrator/guard.py` (mới), `llm_router.py`, test tương ứng | payload mới bị chặn, không tăng từ chối nhầm |
| | W1-Int Lead | `orchestrator/{engine.py,single_agent.py}`, `data/replay/**`, `tests/integration/**` | M/S/K dùng chung policy + guard; E2E offline xanh |
| W2 | Chỉnh trên `dev_tune`, kiểm trên `dev_check`; R05 (`rules.py`, selector trong `engine.py`); tối đa 2 vòng review–fix | theo từng task | `dev_check` không tụt so với `dev_tune` quá X pp; tag `v2-freeze` |
| W3 | Runner chạy được biến thể `v1-freeze` (worktree của tag) + R lượt; chạy test v2 đúng 1 lần | `eval/runner.py`, `eval/results/v2/**` | báo cáo theo D1 |
| W4 | Showcase/CV (mục 10–13) | `README.md`, `docs/assets/**`, file deploy | người dùng duyệt deploy |

## 5. Quyết định cần chốt (mời reviewer cho ý kiến từng mục)
- **D1 — Luận điểm chính.** (a) Giữ M vs S. (b) **M-v2 vs M-v1** trên cùng tập test v2, với M vs S là so sánh phụ, Holm m = 2.
  Claude đề xuất (b): các cải thiện v2 dùng chung cho M/S/K, nên khoảng cách M vs S có thể không đổi.
- **D2 — Người viết test và giao thức.** (a) Người dùng ≥ 30 ca + Codex viết mù phần còn lại. (b) Chỉ người dùng.
  (c) Chỉ một họ model khác. Bài học v1: ghi chú của người viết test đã lọt chủ đề sang agent dev. Thread Codex nào đã
  đọc `src/` (kể cả thread review này) **không được** viết test.
- **D3 — Cỡ test:** 100 / **150** / 200 ca (power McNemar ≈ 0,55 / 0,76 / — cho chênh 10 điểm, bất đồng 20%).
- **D4 — Model live:** giữ **`claude-haiku-5-5`**, đổi sang Sonnet 5.5, hay Haiku chính + Sonnet phụ.
- **D5 — Số lượt lặp trên test:** 1 hay **3** lượt mỗi biến thể (~$0,6–0,9 với 150 ca); phân tích thế nào khi có nhiều lượt.
- **D6 — Ai viết dev v2:** agent build, hay một thread riêng không viết code hệ thống. Có cần một lớp
  `dev_check` mà agent chỉnh hệ thống không được xem từng ca hay không.
- **D7 — Demo online:** nền tảng nào, có làm trong v2 hay để v3.
- **D8 — Pyright:** bật ở W0 (mọi code mới phải đạt) hay ở W4 (sau freeze, chỉ sửa kiểu dữ liệu).

## 6. Câu hỏi mở cho reviewer
1. Dev v2 120 ca chia 80/40 có đủ để thấy overfit không? Tiêu chí "M ≠ K ≥ 10%, không biến thể nào > 85%" có hợp lý không?
2. So M-v2 với M-v1 có công bằng không, khi v1 được chỉnh trên dev cũ còn v2 được chỉnh trên dev mới khó hơn?
3. Rút giá trị pháp luật một cách tất định có vi phạm nguyên tắc "LLM không tính số" không, hay đó chính là cách giữ nguyên tắc đó?
4. Lớp kiểm tra ý định trong `guard.py` có làm tăng từ chối nhầm không, và đo điều đó thế nào?
5. Wave nào quá to? Write Scope nào còn đụng nhau (đặc biệt `decomposer.py` và `engine.py`)?
6. Có gì trong danh sách quá tham với một dự án CV, hoặc còn thiếu?

## Handoff
- Branch / worktree / code HEAD: `feat/v2-plan` (root checkout `D:\multi-agent-assistant`), tách từ `main` `9b0dd89`; chưa push.
- Xong / đang dở: bản nháp hướng đi v2 (file này) + prompt review `docs/plans/T3_PROMPTS_v2.md`.
- Lệnh check gần nhất + kết quả: không chạy (chưa có code thay đổi).
- Quyết định đã chốt / hướng đã fail: chưa chốt D1–D8; giữ toàn bộ guardrail v1.
- Số vòng review & debug đã dùng: review plan 0/2; debug 0.
- Họ model đã viết: Claude (Opus 5.5) — chỉ viết plan.
- Bước kế tiếp (chỉ 1): người dùng dán prompt Astra và Neon (`T3_PROMPTS_v2.md`) vào T3, chạy song song, rồi dán 2 bản review về cho Claude gộp.
