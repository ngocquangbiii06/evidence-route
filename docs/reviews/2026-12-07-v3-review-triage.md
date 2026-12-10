# Triage review hướng v3 — vòng 1/2 (2026-12-07)

Người gộp: Claude Opus 5.5 (tác giả bản nháp, không phải reviewer độc lập). Nguồn:
[`…-review-astra.md`](2026-12-07-v3-review-astra.md) (Codex `dotai` / `gpt-6.2-astra` xhigh) và
[`…-review-neon.md`](2026-12-07-v3-review-neon.md) (`ultrababi` / `gemini-4-neon` xhigh), trên bản nháp
[`2026-12-07-v3-direction-draft.md`](../plans/2026-12-07-v3-direction-draft.md) @ `0bba12a`.
Cột "Kiểm" = người gộp đã tự mở `file:dòng` xác nhận (✓) hay chỉ dựa vào reviewer (–).
Vòng 2 (nếu có) chỉ xác nhận các P0/P1 "Nhận" dưới đây đã vào `v3-plan`; không mở phát hiện mới ngoài P0.
Hai thread review đã đọc `src/` ⇒ không được dùng để soạn `dev_v3` hay `test_v3`.

## 1. P0

| ID | Nguồn | Vấn đề | Kiểm | Quyết định | Cách đưa vào plan |
|---|---|---|---|---|---|
| V01 | Astra + Neon | Leak gate trong pre-commit/CI đối chiếu cả test ⇒ pass/fail lặp lại làm rò tập kín; in chuỗi khớp càng rò. Đồng thời gate 6 từ fail ngay trên `v2.1.0` (466 hit: cụm luật đơn âm tiết, `CURATED_DEMO_PRESETS` nhúng nguyên query dev) | ✓ `api/schemas.py:131` | **Nhận** | Gate của builder chỉ quét tập builder được thấy (`dev`, `dev_tune`, `dev_v3_tune`), so qua chỉ mục **hash** n-gram đã `fold_ascii`, trừ n-gram có trong `legal_chunks.json`; chỉ in `path:line + hash_id`. `dev_v3_check`/`test_v3`: người giữ test đối chiếu kín **một lần** trên mã đã freeze, quy tắc xử lý trùng khoá trước, không trả kết quả từng ca. Dời demo preset sang `configs/demo_presets.json`; hit cũ ratchet vào baseline. |
| V02 | Astra + Neon | "Trả lời có điều kiện" xung đột contract và grader: `FinalResponse` cấm claim `derived` khi `needs_clarification`; grader đòi đúng `status`; câu hai nhánh "nếu X thì vượt / nếu Y thì không" kích cả pattern khẳng định lẫn phủ định ở `values.py` | ✓ `models.py:228-242`, `case.py:69`, `clarification.py:148-190` | **Nhận** | Bỏ "trả lời có điều kiện hai chiều" khỏi P2. Quy tắc khoá ở W0 theo **điều người dùng hỏi**: hỏi quy định chung → `answered` (mệnh đề điều kiện có `EV_*` luật, không đảo cực tính); hỏi kết quả giao dịch cụ thể mà thiếu tiền đề **bắt buộc** → `needs_clarification`, hỏi đúng phần thiếu, chỉ kèm `fact` đã xác minh; tiền đề không bắt buộc → `answered` thẳng. Rubric khoá trước freeze, áp dụng như nhau cho `M_v2` và `M_v3`. |
| V03 | Neon (Astra P2) | P1 và P2 **không** là hai miền tách nhau: `missing_premise_keys` sinh ở `planning/premises.py` + `rules/{ewallet,dpl_penalty}`; cả hai cùng sửa `contracts/models.py`, `rules/`, `verify_pipeline.py` | ✓ `verify_pipeline.py:313-319`, `decide.py:158` | **Nhận một phần** | W0-4 khoá contract chung (`ArgBinding`, `RuleStep`, tiền đề bắt buộc/tuỳ chọn). W1-A song song **2** worker (không phải 3 như Neon): P1-core `planning/{models,bi_plan,llm_sanitize,decomposer}` ‖ P2 `planning/{premises,premise_patterns}` + `rules/{ewallet,dpl_penalty}` + `policy/` (một chuỗi ngữ nghĩa, giữ luật "một luồng ghi mỗi miền"). W1-B tuần tự 1 worker: `orchestrator/` + `rules/{common,receipt_ratio,claims}`. |
| V04 | Neon | Đổi prompt hay schema `ExecutionPlan` làm lệch khoá cache LLM ⇒ 100% replay miss ở G2 | ✓ `llm/base.py:143,161` (`_normalize_schema` → `model_json_schema()`) | **Nhận** | G2-v2 lưu làm mốc tại tag `v2.1.0`; trong W1 test nhánh LLM bằng client giả lập kịch bản; ghi G2-v3 (`prompt_version="v3"`) **một lần** sau khi đóng băng prompt/schema cuối W1-B (lượt live ⇒ xin duyệt chi phí), rồi khoá manifest cho W2–W3. |
| V05 | Neon | `eval/` thiếu plumbing v3: schema cấm trùng `scenario_id` ở ca không injection (paraphrase không nạp được); runner/metrics cứng `M_v2/S_v2/K_v2/M_v1`; chưa có bridge chạy `M_v2@v2.1.0` | ✓ `schema.py:298-302`, `runner/config.py:22-30` | **Nhận** | W0-3a: split `dev_v3_*`/`test_v3`, `paraphrase_group_id`, lát H2, `paraphrase_consistency`. W0-3b: bridge theo git tag chạy `M_v2@v2.1.0`. |
| V06 | Neon | `ExecutionPlan` chỉ có một `rule_id`; `verify_pipeline` lấy cứng `receipt_results[0]` ⇒ `all_three` (nhiều luật / nhiều hoá đơn) không biểu diễn được | ✓ `models.py:160`, `verify_pipeline.py:173` | **Nhận** | `ExecutionPlan.rule_steps: list[RuleStep]` (giữ `rule_id` làm fallback), mỗi bước map slot → `subtask_id`; `claim_id` duy nhất theo `(rule_id, receipt/scope)`. Khoá ở W0-4. |

## 2. P1

| ID | Nguồn | Vấn đề | Kiểm | Quyết định | Cách đưa vào plan |
|---|---|---|---|---|---|
| V07 | Astra + Neon | Cùng họ Astra soạn cả `dev_v3` và `test_v3` (khác thread) vẫn tương quan khung lập luận, văn phong | – | **Nhận rủi ro; người dùng chốt D5(a)** (2026-12-07) | Giữ Astra soạn cả hai bộ ở **hai thread sạch khác nhau** (chưa đọc `src/`, chưa thấy `test_v2`); chia theo kịch bản gốc **trước** khi viết paraphrase; Opus audit nhãn mù; người giữ test kiểm gần trùng ý định / quan hệ nguồn / tiền đề thiếu. Rủi ro còn lại ghi thành giới hạn trung thực trong README và báo cáo: "kịch bản do model soạn theo giao thức niêm phong 2 thread độc lập". |
| V08 | Astra | Làm dev khó hơn tự thu hẹp khoảng cách dev–test dù hệ thống đứng yên; khoảng cách v2 so hai tập khác thành phần và khác `R` | – | **Nhận** | Viết lại mục tiêu: tiêu chí chính = mức tăng ghép cặp `M_v3 − M_v2` trên `test_v3`; khoảng cách dev–test chỉ là mô tả phụ. Khoá trước freeze: mức tăng có ý nghĩa thực tế, trọng số cụm, phiên bản grader, cách chấm mù. |
| V09 | Astra + Neon | Regex ratchet đếm tổng dễ lách (gộp mega-alternation, chuyển `str.find`/`in`); baseline thực là **687**, không phải 679 | ✓ `rg` đếm `re.<fn>(` = 687 | **Nhận** | Ratchet theo **từng package** 3 số: lời gọi `re.*` (AST), số nhánh `\|` + độ dài pattern, literal tiếng Việt trong `in`/`find`/`startswith`. Ratchet là tín hiệu; diff thêm điều kiện hoặc bảng tra mới bắt buộc review kèm invariant miền + test biến đổi đầu vào. Sửa số 679 → 687 trong plan. |
| V10 | Astra + Neon | Grader independence ≥ 12 ký tự vừa nhiễu (thuật ngữ luật) vừa sót (`_t("a\|b")`, import chung chuẩn hoá và registry công cụ) | – (`grade/models.py:12`, `grade/safety.py:11`) | **Nhận** | Tách `_t("a\|b")` theo `\|`, ngưỡng ≥ 18 ký tự hoặc ≥ 4 từ, trừ cụm có trong `legal_chunks.json`, ratchet cặp cũ. Khoá danh sách dependency dùng chung được phép + hash grader trước khi so sánh; thay đổi rubric review tách khỏi thay đổi hệ thống. |
| V11 | Astra + Neon | `paraphrase_consistency` "đúng cả 3" gộp "sai cả 3" với "sai 1 bản"; paraphrase chỉ ở tune thì builder đã thấy; 120 × 3 + 80 = 440 câu/lượt đắt gấp 3–5× ước tính | – | **Nhận** | Báo 3 số trên cùng cụm: đúng cả 3 / đổi kết quả theo diễn đạt / sai cả 3; so với dao động lặp nguyên câu ở `R = 3`. Paraphrase cho tập con phân tầng 60 ca của tune + một mẫu paraphrase kín trong `dev_v3_check` (builder chỉ thấy điểm tổng). |
| V12 | Astra + Neon | DAG: `depends_on` và wave đã có, thiếu **truyền dữ liệu có nguồn gốc** qua cạnh; giá trị có `EV_*` vẫn có thể sai nghĩa (doanh thu BI ≠ tiền cá nhân đã chi); bind từ hoá đơn `review`/taint vào args bước sau là lỗ bảo mật | – (`engine.py:194`, `llm_sanitize.py:318`) | **Nhận** | `ArgBinding`: `source_field` thuộc enum đóng (cấm free-text như `seller_name`), `transform` thuộc tập hàm thuần tất định; LLM chỉ chọn nối dây. Runtime giải tham chiếu từ kết quả hợp lệ của đúng run, kiểm chủ thể/kỳ/đơn vị/taint, chạy lại guard (`check_tool_dispatch`) trên giá trị đã giải; nguồn `review`/`error`/taint ⇒ dừng nhánh phụ thuộc. Test xuyên suốt: đổi giá trị nguồn thì bước sau đổi theo; bỏ chứng cứ bắt buộc thì hỏi lại. |
| V13 | Astra | Policy hỏi lại khi còn **bất kỳ** khoá thiếu; rubric chấp nhận khớp một phần ≥ 50% rồi gắn cờ; v2 chấm mù đã lật 13 câu hỏi lại thành fail | ✓ `decide.py:158`, `clarification.py:186-190` | **Nhận** | Phân loại bắt buộc/tuỳ chọn tại rule biết nghĩa tiền đề, trước khi gộp; giữ riêng ca thiếu kỳ BI, hoá đơn `review`, chứng cứ mâu thuẫn. Rubric v3 chấm đủ từng tiền đề bắt buộc; audit mù mọi ca khớp một phần. |
| V14 | Neon | Test DAG v2.1 khoá tổng dòng sát nút (`policy/` 565/590, `routing/` 744/780, `orchestrator/` 3172/3230 …) và tập module cứng | ✓ `test_policy_package_dag.py:142`, `policy/` = 565 dòng | **Nhận một phần** | Không bỏ trần (trần do v2.1 đặt để chặn phình). W0-2 đổi thành **ngân sách dòng theo package khai báo trong plan** cho mỗi Wave; giữ 500 dòng/file và hướng DAG một chiều; kiểm tập module đổi sang kiểm tầng + phi chu trình. |
| V15 | Neon | `tools/quality_gates.py` đã 378/500 dòng | ✓ `wc -l` | **Nhận** | Ba cổng mới ở `tools/v3_gates.py`, dùng lại AST đã parse. |
| V16 | Neon | Ước tính chi phí dev live thấp (~$0,24/lượt/biến thể trên 440 câu) | – (`dev_tune_live_r2.md:68-71`) | **Nhận** | Cập nhật bảng chi phí trong plan theo cỡ `dev_v3` đã chốt (sau V11 còn ~240 câu ⇒ ~$0,13/biến thể/lượt). Mọi lượt live vẫn hỏi người dùng trước. |
| V17 | Neon | `SingleAgentRunner` dùng chung `extract_premises` + `verify_pipeline` ⇒ cải thiện P2 chảy cả vào `S_v3` | – (`single_agent.py:281,299`) | **Nhận** (thông tin) | Củng cố D2(a); `S_v3` ở phần thăm dò. |

## 3. P2 (nhận, đưa thẳng vào plan)
- Golden diff khai báo trước (Astra ↔ Neon khác ý): manifest `--allow-diff` khai **quy tắc nghiệp vụ / thuộc tính đầu vào** làm lý do, `case_id` chỉ để truy vết; `dev_check`/`dev_v3_check` chỉ kiểm số ca đổi ≤ `max_changed`, không lộ ID (Astra P2 + Neon P2).
- Làm mới G1 và G4 cùng lúc ở cuối mỗi Wave (Neon).
- Trần fixture hoá đơn `12..35` nâng lên `≤ 80` ở W0-3a; tài liệu v3 dùng nhãn `render`, không dùng `compose` (✓ `models.py:28`).
- Nếu sau này bật P3(b): `legal/` không được import `evidence_route.llm`; inject qua `contracts.LLMClient` (Neon) — chỉ áp dụng khi D4 = b.
- Check-fast mỗi task (ruff, cổng, test miền `-m "not slow"`, G1 `dev`) ~40–55 s; Check-full + G2 cuối Wave (số đo của Neon).

## 4. Trả lời câu hỏi của bản nháp
- **Q1 (power):** đơn vị phân tích là cụm `scenario_id` (paraphrase, cặp clean/injection cùng cụm). Với Holm `m = 2`
  (α bước 1 = 0,025), power 0,8: H2 với 100 cụm đa nguồn cần chênh ≈ **9,5–15,8 điểm %** (Astra, SD theo cụm 0,31–0,51);
  Neon ra 13–16 điểm %. Với 120 cụm: ≈ 8,7–14,4 điểm %. H2 **không đủ lực cho +5 điểm %**, nhưng dư địa đa nguồn lớn
  (`all_three` 25%, `receipt_legal` 58%) nên mục tiêu ≥ 10 điểm % là hợp lý. Ghi MDE vào giả thuyết đăng ký trước.
- **Q2:** xem V01, V09, V10, V11.
- **Q3, Q4:** xem V02, V06, V12, V13.
- **Q5:** W0 và W1 quá to. W0 tách 6 task (W0-1 cổng, W0-2 Check-fast/`slow`/ngân sách dòng, W0-3a schema+metrics,
  W0-3b bridge `M_v2@v2.1.0`, W0-4 contract, W0-5 dữ liệu song song). W1 tách W1-A (2 worker song song) → W1-B (tuần tự).
  Ước lượng D1(a): **~64–76 giờ công (~7,5–9,5 ngày)** gồm 2 vòng review–fix và W3–W4; +P3(b) ~11 giờ, +P4 ~4 giờ.
- **Q6 (CV):** chỉ ghi sau khi có số `test_v3`. Mẫu trung thực: "Thiết kế và chạy đánh giá ghép cặp cho trợ lý đa nguồn
  tiếng Việt trên N cụm kịch bản nội bộ niêm phong, R = 3; task success thay đổi Δ điểm % (CI 95% […], Holm)". Điểm đáng
  ghi: (1) tự phát hiện khoảng cách dev–test −25 điểm % ở v2 và dựng cổng máy chống vá theo ca; (2) DAG có dữ liệu truyền
  kèm chứng cứ, LLM không tính số; (3) đánh giá đăng ký trước, chấm lại mù khác họ. Luôn nêu: benchmark tự soạn, fixture
  tổng hợp, tách confirmatory với exploratory.

## 5. D1–D6: ý kiến ba bên và khuyến nghị

| Mục | Bản nháp | Astra | Neon | **Khuyến nghị** |
|---|---|---|---|---|
| D1 Phạm vi | (a) P0+P1+P2 | (a) | (a) | **(a) P0 + P1 + P2.** P3, P4 sang v3.1. Ba bên đồng thuận; ~64–76 giờ công. |
| D2 Giả thuyết chính | (a) H1 toàn tập + H2 đa nguồn, `M_v3` vs `M_v2` | (a) có điều kiện | (a) | **(a), so với `M_v2@v2.1.0`, Holm m = 2**, ghi MDE vào đăng ký trước; nếu số cụm đa nguồn chốt ở D6 không đạt MDE ≤ 15 điểm % thì hạ H2 xuống thăm dò **trước khi soạn test**. `S_v3`, `K_v3` ở phần thăm dò. |
| D3 OCR ảnh thật | (a) để v3.1 | (a) | (a) | **(a) để v3.1.** Ba bên đồng thuận. |
| D4 Pháp luật | (a) giữ BM25 + regex, có ratchet | (a) | (a) | **(a)**, với ratchet theo package (V09). Đánh giá lại ở v3.1 khi bảng lỗi `dev_v3` tách rõ `retrieve` và `extract`. |
| D5 Người viết dữ liệu | (a) Astra hai thread sạch + Opus audit mù | **(b)** | **(b)** | Khuyến nghị lúc triage: (b). **Người dùng chốt (a)** (2026-12-07): Astra soạn `dev_v3` và `test_v3` ở hai thread sạch khác nhau, chia theo kịch bản gốc trước khi paraphrase; Opus audit nhãn mù; kiểm gần trùng ý định / quan hệ nguồn / tiền đề thiếu; README và báo cáo ghi rõ giới hạn "kịch bản do model soạn". |
| D6 Cỡ `test_v3` | ~240 ca | 240, ≥ 100 cụm đa nguồn | ~240 (~210 cụm, ≥ 100–110 cụm đa nguồn) | **~240 ca, R = 3, ≥ 120 cụm đa nguồn độc lập** (mỗi cụm đa nguồn 1 ca gốc) ⇒ MDE H2 ≈ 9–14 điểm %. Chi phí live một lần ~$2–3. |

## 6. Việc sửa vào `v3-plan` (tóm tắt)
1. Mục tiêu: "mức tăng ghép cặp `M_v3` vs `M_v2@v2.1.0` trên `test_v3`", khoảng cách dev–test là mô tả phụ (V08).
2. P2 bỏ "trả lời có điều kiện hai chiều"; thêm quy tắc `answered`/`needs_clarification` theo điều người dùng hỏi (V02, V13).
3. W0 gồm 6 task, W0-4 khoá contract `ArgBinding`/`RuleStep`/tiền đề bắt buộc trước W1 (V03, V05, V06, V12).
4. W1 = W1-A (2 worker) → W1-B (1 worker); G2-v3 ghi một lần cuối W1-B (V03, V04).
5. Cổng chống vá: hash index, gate kín cho tập niêm phong, ratchet theo package, `tools/v3_gates.py` (V01, V09, V10, V15).
6. Ngân sách dòng theo package thay trần đóng băng (V14); chi phí dev live cập nhật (V16).

## 7. Quyết định người dùng chốt (2026-12-07)
D1a · D2a (MDE ghi trước) · D3a · D4a (ratchet 3 chỉ số theo package) · **D5a** · D6 ~240 ca, R = 3, ≥ 120 cụm đa nguồn.
Plan: [`2026-12-07-v3-plan.md`](../plans/2026-12-07-v3-plan.md).
