# EvidenceRoute v3 — hướng đi (bản nháp để review, 2026-12-07)

Người viết: Claude Opus 5.5. Trạng thái: **bản nháp, chưa duyệt, chưa viết code.** Nền: tag `v2.1.0` (`3721d17`), hành vi
giống hệt `v2.0.0`. Nguồn số liệu: `eval/results/v2/locked_test_v2.md` (chỉ số tổng hợp),
`tmp/w2_live_dev_tune/dev_tune_live_r2.md`, `eval/datasets/{dev,dev_tune}.jsonl`. Không mở `eval/private/**`,
`tmp/w3_test_v2/**`, `eval/datasets/dev_check.jsonl`; không đọc dữ liệu từng ca của `test_v2`.

## 1. Phát hiện chính: v2 khớp quá mức với dev
| Thước đo (`M_v2`) | `dev_tune` live (80 ca, R = 1) | `test_v2` niêm phong (180 ca, R = 3) | Chênh |
|---|---:|---:|---:|
| Task success | 98,75% | 73,70% | **−25 điểm %** |
| `all_three` | 100% (5 ca) | 25,00% | −75 |
| `legal_only` | 100% (14 ca) | 61,90% (S_v2: 64,29%) | −38 |
| `receipt_legal` | 100% (12 ca) | 57,69% | −42 |
| Hỏi lại thừa (over-clarify) | 0/41 | 51/267 (19,10%) | +19 |
| Clarify đúng | 100% (n = 13) | 69,17% (n = 120) | −31 |
| `M_v2` vs `S_v2` | +2,86 điểm %, không ý nghĩa | +9,27 điểm %, có ý nghĩa | |

Dev đã bão hoà (gần 100%), nên không còn phân biệt được bản tốt với bản xấu. Nguyên nhân: W2-B v2 sửa từng ca dev
("close N micro-cases"), `src` có 679 lời gọi regex, và `eval/grade.py` cùng `src` dùng chung nhiều chuỗi tiếng Việt viết
cứng. **Mục tiêu số một của v3 là khả năng tổng quát hoá, không phải thêm tính năng.**

## 2. Mục tiêu v3 (một câu)
Thu hẹp khoảng cách dev và test bằng một bộ dev khó hơn cùng các cổng máy chống vá theo ca, rồi cải thiện câu hỏi đa nguồn
và việc hỏi lại; tất cả được đo một lần trên tập niêm phong mới `test_v3`.

## 3. Trụ cột (nháp, chờ reviewer cắt bớt)
**P0 — Đo đúng trước khi sửa (bắt buộc, làm ở W0)**
1. **`dev_v3` khó hơn** (khoảng 200 ca): do một họ model chưa viết code `src` soạn (đề xuất Codex `gpt-6.2-astra`, một
   thread sạch không đọc `src/` và chưa từng thấy `test_v2`). Phân bố theo trục, không theo chủ đề của dev cũ: câu không nêu
   nguồn, ghép 2–3 nguồn có phụ thuộc (kết quả nguồn A là đầu vào cho B), thiếu một tiền đề so với thiếu hai, câu không dấu
   hoặc có lỗi gõ, nhiều câu hỏi trong một lượt, injection nằm trong trường hoá đơn. Chia `dev_v3_tune` (khoảng 120, builder
   được xem) và `dev_v3_check` (khoảng 80, builder chỉ thấy điểm tổng).
2. **Độ bền diễn đạt:** mỗi ca `dev_v3_tune` có 2 bản diễn đạt lại (do họ khác soạn). Thước đo mới `paraphrase_consistency`
   là tỉ lệ ca đúng ở cả 3 bản. Vá theo ca sẽ hiện ra ngay vì chỉ một bản đúng.
3. **Cổng chống vá theo ca** (thêm vào `tools/quality_gates.py`, chạy ở pre-commit và CI):
   - *leak gate:* fail nếu `src/` chứa một chuỗi 6 từ liên tiếp trở lên lấy từ `query` của bất kỳ bộ dev hay test nào;
   - *regex ratchet:* số lời gọi regex trong `src/` không được tăng so với baseline (679), chỉ được giảm;
   - *grader independence:* cảnh báo khi một chuỗi tiếng Việt dài ≥ 12 ký tự xuất hiện ở cả `src/` lẫn `eval/grade/`.
4. **Bảng giai đoạn lỗi trên dev:** gắn mỗi lỗi vào route, decompose, retrieve, extract, policy, compose hoặc grader (đã có
   `eval/taxonomy`). Mỗi bản sửa phải ghi giai đoạn và kèm test tổng quát, theo đúng luật "Không vá theo ca" của Playbook.

**P1 — Câu hỏi đa nguồn** (`all_three` 25%, `receipt_legal` 58%, `receipt_bi` 75%)
- Planner xuất **đồ thị phụ thuộc** giữa các bước (ví dụ: lấy số tiền và kênh thanh toán từ hoá đơn, rồi tra hạn mức
  luật cho đúng kênh đó, rồi so với tổng chi BI trong tháng), không chỉ là danh sách agent.
- Kết quả của bước trước được truyền sang bước sau dưới dạng giá trị có `EV_*`. LLM vẫn không tự tính số; mọi phép tính
  vẫn đi qua `rules/`.

**P2 — Hỏi lại có hiệu chỉnh** (over-clarify 19%, clarify đúng 69%)
- `policy/` chỉ hỏi lại khi một tiền đề **bắt buộc theo luật đang áp dụng** bị thiếu. Tiền đề không bắt buộc thì trả lời
  có điều kiện ("nếu thanh toán bằng ví điện tử thì …").
- Câu hỏi lại được sinh từ danh sách tiền đề thiếu, để rubric chấm được.

**P3 — Pháp luật tổng quát hơn** (`legal_only` 62%, M thua S)
- Lựa chọn (D4): (a) tiếp tục BM25 và regex nhưng có regex ratchet; (b) LLM trích **đoạn trích nguyên văn** cùng giá trị,
  rồi code kiểm tra đoạn trích có thật trong văn bản và tự đọc số (LLM vẫn không tính số).

**P4 — Định tuyến rẻ hơn** (K_v2 kém M_v2 chỉ khoảng 3 điểm %, rẻ hơn 37%)
- Router lai: từ khoá trước, LLM chỉ khi từ khoá không chắc. Không phải giả thuyết chính, chỉ báo cáo chi phí và độ trễ.

**Để v3.1 hoặc v4 (D3):** đọc hoá đơn từ ảnh thật bằng OCR; trả nợ `tests/` (20 file trên 500 dòng, 67 hàm trên 80 dòng).

## 4. Đánh giá v3
- `test_v3` niêm phong: khoảng 240 ca, nặng phần đa nguồn và clarify; R = 3; `claude-haiku-5-5`; một lần sau `v3-freeze`.
  Người viết khác thread và khác lúc với người viết `dev_v3`; script kiểm tra trùng n-gram giữa dev và test chỉ in số đếm.
- Giả thuyết đăng ký trước (D2), Holm m = 2: **H1** `M_v3` vs `M_v2` (chạy từ tag `v2.1.0`) trên toàn bộ `test_v3`;
  **H2** `M_v3` vs `M_v2` trên lát đa nguồn (`receipt_legal` + `bi_legal` + `receipt_bi` + `all_three`).
  Báo cáo thêm `paraphrase_consistency`, over-clarify, chi phí, và `S_v3`/`K_v3` ở phần exploratory.
- Chấm lại mù: model khác họ với người viết test, như v2.
- Chi phí ước tính (để reviewer sửa): dev live khoảng $0,05–0,10 mỗi lượt; `test_v3` khoảng $2–3. Mọi lần chạy live phải
  hỏi người dùng trước.

## 5. Setup chống lặp lỗi (kế thừa v2.1 và thêm mới)
| Lỗi cũ | Cơ chế chặn ở v3 |
|---|---|
| Vá theo ca để dev đạt 100% | leak gate, regex ratchet, `paraphrase_consistency`, `dev_v3_check` chỉ thấy điểm tổng, cấm vòng tự chỉnh qua đêm |
| Grader và hệ thống dùng chung chuỗi | grader independence gate; đổi rubric chỉ qua review |
| Sửa một chỗ làm đổi chỗ khác | "golden diff khai báo trước": mỗi task ghi trước những ca dev nào được phép đổi; G1 lệch ngoài danh sách thì fail |
| File, hàm, code trùng phình to | giữ nguyên cổng v2.1 (file ≤ 500, hàm ≤ 80, 0 khối trùng, commit ≤ 500) |
| Check chậm (khoảng 8 phút mỗi task) | Check-fast mỗi task (ruff, cổng, test của miền, G1); Check đầy đủ và G2 một lần mỗi lô; gắn `@pytest.mark.slow` |
| Nhiều worker cùng sửa một miền | một luồng ghi mỗi miền; P1 (`planning/`), P2 (`policy/`), P3 (`legal/`), P4 (`routing/`) là bốn miền tách nhau |

## 6. Wave (nháp)
| Wave | Việc | Người làm |
|---|---|---|
| W0 | `dev_v3` cùng bản diễn đạt lại, ba cổng chống vá, Check-fast và marker `slow`, golden diff khai báo trước, baseline đo `M_v2` trên `dev_v3` | Astra soạn dữ liệu (thread sạch); Neon high viết code; Opus audit `dev_v3` mù |
| W1 | P1 đa nguồn và P2 hỏi lại (hai miền song song) | Neon xhigh mỗi miền một worker |
| W2 | P3 pháp luật và P4 router | Neon high |
| W3 | `v3-freeze`, tạo `test_v3`, chạy niêm phong một lần, chấm lại mù | Astra soạn test, Opus chấm mù, người dùng duyệt chi phí |
| W4 | README, Release `v3.0.0` | Orchestrator |
Orchestrator: picker "Gemini 4 Carbon" đơn, `thought_level: high`. Reviewer code: Astra xhigh cuối mỗi wave; Opus soi thiết
kế P1/P2. Tối đa 2 vòng review–fix mỗi mốc.

## 7. Quyết định cần chốt
- **D1 Phạm vi:** (a) P0 + P1 + P2 (**khuyến nghị**); (b) thêm P3; (c) thêm cả P3 và P4.
- **D2 Giả thuyết chính:** (a) H1 toàn bộ và H2 lát đa nguồn (**khuyến nghị**); (b) H2 là `M_v3` vs `S_v3`.
- **D3 OCR ảnh thật:** (a) để v3.1 (**khuyến nghị**, vì cần dữ liệu ảnh có giấy phép và engine OCR chạy cục bộ); (b) đưa vào v3.
- **D4 Pháp luật:** (a) giữ regex cùng ratchet (**khuyến nghị** nếu D1 = a); (b) LLM trích đoạn và code kiểm chứng.
- **D5 Người viết `dev_v3` và `test_v3`:** (a) Astra ở hai thread sạch khác nhau, Opus audit mù (**khuyến nghị**);
  (b) người dùng tự viết ít nhất 30 ca test.
- **D6 Cỡ `test_v3`:** khoảng 240 ca (**khuyến nghị**, cần reviewer tính power cho lát đa nguồn) hay 180 như v2.

## 8. Câu hỏi cho reviewer
- Q1: Với lát đa nguồn khoảng 100 ca, R = 3, cần chênh bao nhiêu điểm % để đạt power 0,8? Có nên đổi H2?
- Q2: leak gate (6 từ) và regex ratchet có bị lách dễ không (tách chuỗi, ghép chuỗi, chuyển regex sang `str.find`)?
  Cách chặn rẻ nhất là gì?
- Q3: Đồ thị phụ thuộc trong `planning/` nên có dạng nào để giữ nguyên tắc "LLM không tính số"? Chỗ nào trong
  `planning/` và `rules/` phải đổi?
- Q4: "Trả lời có điều kiện" có mâu thuẫn với rubric clarify hiện tại trong `eval/grade/` không?
- Q5: Wave nào quá to? Ước lượng ngày công.
- Q6: Điều gì trong v3 đáng ghi vào CV, và nên ghi thế nào cho trung thực?

## Handoff
- Branch / worktree / code HEAD: `feat/v3-plan` từ `main` = `v2.1.0` (`3721d17`); chỉ có tài liệu.
- Xong / đang dở: xong bản nháp hướng v3; đang chờ Astra và Neon review (`docs/plans/T3_PROMPTS_v3.md`).
- Lệnh check gần nhất + kết quả: không có (chỉ tài liệu); số đo lấy từ báo cáo `test_v2` và `dev_tune_live_r2.md`.
- Quyết định đã chốt / hướng đã fail: chưa chốt D1–D6; hướng "vá từng ca dev cho đạt 100%" của v2 đã bị loại.
- Số vòng review & debug đã dùng: review plan 0/2; debug 0.
- Họ model đã viết code: chưa có code v3 (nháp do Claude Opus 5.5 viết).
- Bước kế tiếp (chỉ 1): chạy prompt "Cách gọn" trong `docs/plans/T3_PROMPTS_v3.md` trên `claudeAgent` / Opus.
