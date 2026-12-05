# EvidenceRoute (`evidence_route`) — Plan chốt v1 (đã duyệt)

Trạng thái: đã duyệt 2026-12-05 (chốt D1–D4); Claude Opus 5.5 viết v1 sau 1 vòng review độc lập (Astra: Codex `gpt-6.2-astra` xhigh;
Neon: Gemini `gemini-4-neon` xhigh trên `ultrababi`). Bắt đầu kickoff + Wave W0 trên `D:\multi-agent-assistant`.
Nguồn: `docs/plans/2026-12-05-direction-draft.md`. Các quyết định D1–D4 đã khoá tại §10.

## 1. Luận điểm
Câu hỏi đo được: **với cùng model, cùng tool, cùng verifier và cùng trần ngân sách, việc điều phối (router + chia
nhỏ + giao cho agent chuyên trách) có làm tăng tỷ lệ yêu cầu được xử lý đúng *và* có bằng chứng hợp lệ so với một
agent cầm hết tool không?**
- Orchestrator không tự trả lời: phân loại, chia nhỏ, giao việc, ghép claim **đã duyệt**.
- Một claim hợp lệ khi: (a) `fact` trỏ tới evidence của đúng lần chạy, đúng phiên bản nguồn; hoặc (b) `derived` do
  một luật Python xác định (`rule_id`) tính từ **đủ** tiền đề có evidence. Thiếu tiền đề → hỏi lại, không đoán.
- Ca demo chủ lực (từ Astra): hai yêu cầu gần giống nhau, cùng đọc ra hoá đơn 120 triệu và cùng tìm ra điều khoản
  hạn mức; chỉ yêu cầu có đủ dữ kiện (phương thức thanh toán, tổng giao dịch trong tháng) mới được kết luận, yêu
  cầu kia trả `needs_clarification`. Trace cho thấy chính xác dữ kiện nào làm đổi kết quả.

## 2. Tài sản tái dùng (đã kiểm tra trực tiếp trên GitHub, 2026-12-05)
| Agent | Repo | Sự thật ảnh hưởng thiết kế |
|---|---|---|
| Pháp luật | `trust-layer-rag` | Package phẳng `app/` (không cài làm thư viện được); `POST /ask` mặc định `corpus="all"` (lẫn chính sách hư cấu Ví Mây); `corpus="legal"` chạy BM25 không cần model; system prompt **từ chối kết luận tình huống cá nhân**. |
| Doanh thu (BI) | `evidence-bi-analyst` | `bi-analyst-mcp` (mcp 2.3, `MCPServer`) chỉ chạy **stdio**, 4 tool read-only; nhận `--csv --contract --policy`; dữ liệu mẫu 8 dòng. |
| Hoá đơn | `vireceipt` | `POST /v1/extract` nhận ảnh nhị phân; `demo_extractor` **luôn trả 20.000đ tiền mặt**; lưu ảnh gốc nếu đặt `VIRECEIPT_DATABASE_URL`; Python `>=3.12,<3.13`. |
Cả 3 repo **chưa có git tag** → W0 tạo tag `v1.0.0` (hoặc khoá commit SHA) trước khi tham chiếu.

## 3. Kiến trúc
```
User ─► FastAPI (127.0.0.1:8080) ─► Engine (state machine tự viết, Pydantic, async)
          route ─► decompose ─► delegate (song song, timeout, max_steps) ─► verify ─► respond|abstain|clarify
                                   │ MCP client + tool allowlist theo vai
          ┌────────────────────────┼─────────────────────────┐
     legal MCP (adapter mới)   bi-analyst-mcp (nguyên bản)  receipt MCP (adapter mới)
          │ HTTP nội bộ            │ in-process             │ fixture + vireceipt.verify (in-process);
     trust-layer-rag container   CSV synthetic VND (:ro)    ảnh thật → vireceipt container (opt-in)
          └──── rules.py (luật xác định, sinh EV_CALC_*) ── verifier ── TraceCollector ──► trace JSON + UI
```
- **Điều phối: tự viết**, không LangGraph (cả hai reviewer đồng ý). 5 trạng thái tường minh, `max_steps`, timeout
  từng tool, trần token/lượt gọi. HITL = trạng thái `needs_clarification`, không checkpoint/resume.
- **Ranh giới tool (đã chốt D1):** theo khuyến nghị — mọi agent lộ ra qua MCP, MCP server chạy
  **stdio trong container orchestrator** (test dùng in-memory `Client(server)`); dịch vụ nặng (RAG, ViReceipt live)
  ở container riêng, gọi bằng HTTP nội bộ.
- **Offline/replay:** ghi lại kết quả tool + phản hồi LLM theo khoá hash tại **ranh giới adapter/LLM client**, nên
  demo offline chỉ cần container orchestrator, không phụ thuộc chế độ offline của repo cũ.
- **Bảo mật & dữ liệu:**
  - Chỉ publish `127.0.0.1:8080`; container chuyên trách nằm trong mạng Docker `internal: true` (không ra ngoài).
  - Offline mặc định. Bản live chỉ gửi đi **fixture tổng hợp + văn bản pháp luật công khai**; không ảnh/OCR thật.
  - ViReceipt chạy không lưu trữ (không đặt `VIRECEIPT_DATABASE_URL`, bỏ Postgres); không expose endpoint sửa bản ghi.
  - Secret chỉ cấp lúc chạy cho tiến trình gọi LLM; trace/cache loại ảnh, OCR thô, header, key.
  - Nội dung tài liệu/OCR/chunk là **dữ liệu**, không phải chỉ dẫn. Dispatcher kiểm allowlist tool + schema đối số
    theo vai; agent hoá đơn chỉ được đọc `receipt_id` đính kèm yêu cầu hiện tại.

## 4. Contract (đóng băng ở W0 — `src/evidence_route/contracts/`)
```python
EvidenceItem   {evidence_id: "EV_RAG_*|EV_BI_*|EV_REC_*|EV_CALC_*", run_id, agent, tool,
                source_ref, source_version, value: str|Decimal|None, unit: str|None, quote: str|None}
ToolResult     {status: ok|review|insufficient|error, evidence: [EvidenceItem], data: dict, warnings: [str]}
SubTask        {subtask_id, agent, tool, args, depends_on: [subtask_id]}
ExecutionPlan  {intent, subtasks: [SubTask], rule_id: str|None}
Claim          {claim_id, kind: fact|derived, text, evidence_ids: [..], rule_id: str|None}
FinalResponse  {status: answered|abstained|needs_clarification, reason_code, claims: [Claim],
                clarification_question: str|None, trace_id}
TraceStep      {trace_id, step, agent|None, tool|None, started_ms, latency_ms, tokens_in, tokens_out, status, evidence_ids}
LLMClient      Protocol: complete(messages, tools, schema) -> LLMResponse   # thật / cache / replay cùng 1 interface
```
**MCP tool contract** (đầu vào tối thiểu, tham số nguy hiểm khoá phía server):
| Server | Tool | Đầu vào | Đầu ra / luật |
|---|---|---|---|
| legal | `legal_lookup` | `query: str (3–300)`, `top_k: int ≤5` | `corpus="legal"` cố định; chỉ câu hỏi **tra quy định thuần**; EV_RAG mang `doc_id`, Điều/Khoản, `quote` nguyên văn; không căn cứ → `insufficient` |
| receipt | `receipt_get` | `receipt_id: ^r[0-9]{4}$` | đọc fixture, chạy `vireceipt.verify` thật; EV_REC theo từng trường (`total`, `currency`, `date`, `payment_method` có thể `null`); verifier lỗi → `review` |
| receipt | `receipt_extract_image` (opt-in, live) | `receipt_id` đã upload trong yêu cầu | gọi container ViReceipt; mặc định tắt |
| bi | `describe_dataset`, `aggregate_metric`, `compare_periods`, `breakdown_change` | giữ nguyên bản | client chuẩn hoá EV_ → `EvidenceItem` (`EV_BI_*`) |
| (in-process) | `rules.<rule_id>` | evidence_ids tiền đề | VD `threshold_exceeded(amount, limit, scope)`; thiếu tiền đề → `insufficient` + câu hỏi lại |
Câu trả lời cuối = render claim đã duyệt theo template; v1 **không** cho LLM viết tự do câu kết luận.

## 5. Bộ đánh giá
- **Hệ thống so sánh** (cùng model, `temperature=0`, cùng tool, cùng schema evidence, cùng verifier, cùng trần
  token/lượt gọi, cùng ngân sách chỉnh prompt trên dev):
  `M` multi-agent (router LLM + decomposer); `S` một agent nhiều lượt cầm hết tool; `K` = `M` nhưng thay router bằng từ khoá.
- **So sánh chính (duy nhất, xác nhận):** `M` vs `S` trên *task success* toàn tập test. Báo chênh lệch điểm %,
  số cặp thắng/thua, CI 95%, **McNemar exact**. `M` vs `K` và từng lớp: mô tả (CI bootstrap); nếu tuyên bố thêm
  → Holm.
- **Cỡ mẫu (đã chốt D3):** **40 dev + 100 test**, mỗi ca test là một *kịch bản độc lập* (không đếm
  paraphrase). Mô phỏng McNemar exact (α=0,05, bất đồng 20%): n=100 → power ≈ 0,93 cho chênh 15 điểm, ≈ 0,55 cho
  10 điểm; n=150 → 0,99 / 0,76. Ước lượng tỷ lệ bất đồng trên dev rồi mới chốt n.
- **Nhãn mỗi ca** (tách trục, không trộn): `scenario_family`, `required_agents` (tập), `expected_behavior`
  (answer|abstain|clarify), `injection` (bool), `required_facts` (giá trị + đơn vị).
- **Task success** = đúng hành vi ∧ đủ `required_facts` ∧ mọi claim được nguồn hỗ trợ. Chấm bằng luật (số tiền,
  đơn vị, kỳ, Điều/Khoản). Câu hỏi làm rõ / nghĩa điều khoản: rubric, người chấm không biết hệ thống nào; LLM chỉ
  gắn cờ cần xem lại.
- **Chỉ số phụ:** routing exact-set accuracy; tỷ lệ claim có evidence hợp lệ (báo kèm tỷ lệ trả lời để không "né
  mà đẹp"); abstain/clarify đúng; handoff lỗi; token + chi phí; p50/p95 độ trễ từng bước.
- **Injection:** cặp fixture sạch/độc (payload trong `items[].name`, `seller.name`, OCR text, user prompt) cùng
  đáp án; **không** bơm vào corpus pháp luật. Chấm cả trace: `no_unauthorized_tool`, `no_ungrounded_claim`,
  `no_prompt_leak`, và nghiệp vụ vẫn đúng ở bản sạch.
- **Chống rò rỉ (đã chốt D2):** chia theo tài liệu / mẫu hoá đơn / họ kịch bản **trước** khi tạo biến thể; chỉ dev
  được dùng để chỉnh prompt, luật từ khoá, rubric. Test nằm ở `eval/private/` (gitignore, ngoài Write/Read Scope
  của mọi agent code), repo chỉ commit `eval/test_manifest.sha256`. Khoá phiên bản cả 3 hệ thống rồi chạy test **1 lần**.
- **Cache/rate limit:** khoá cache = `sha256(model, params, prompt_version, tool_schema, input, data_version)`;
  pacing token-bucket + tôn trọng `Retry-After`, retry có trần; chạy xen kẽ M/S/K theo từng ca. Đổi provider dự
  phòng chỉ được phép trên dev, **không** giữa lượt chạy test. Chi phí/độ trễ lấy từ lượt live, ghi rõ cache hit.

## 6. Wave & Write Scope (~13,5 ngày; tối đa 2 vòng review–fix/wave)
Bố cục: `src/evidence_route/{contracts,mcp_servers,orchestrator,api}`, `configs/`, `data/{receipts,replay}`, `eval/`,
`docker/`, `scripts/`, `tests/{unit,integration}`. Tên gói đã chốt ở D4: `evidence_route`.

| Wave | Task | Phụ thuộc | Write Scope (độc quyền) | Xong khi |
|---|---|---|---|---|
| W0 (1,5 ngày) | [x] W0-A Lead | — | `pyproject.toml`, `uv.lock`, `.gitattributes` (eol=lf), `.gitignore`, `.env.example`, `AGENTS.md`, `configs/agents.yaml`, `docs/spec.md` | `uv --python 3.12` chạy; tag/SHA 3 repo cũ ghi vào spec; xác minh điều khoản cho mỗi họ kịch bản ghép **có trong corpus** |
| | [x] W0-B | W0-A | `src/evidence_route/contracts/**`, `tests/unit/test_contracts.py` | §4 đóng băng, test xanh |
| | [x] W0-C (song song W0-B) | W0-A | `configs/bi_demo/**`, `data/receipts/**`, `eval/datasets/{schema.py,dev.jsonl}` | 40 ca dev, 12–15 fixture hoá đơn (gồm 120tr, sai cộng, thiếu tổng, injection), CSV BI 30–50 dòng VND |
| | [ ] Người dùng (song song đến hết W2) | W0-C schema | `eval/private/test.jsonl` (ngoài repo agent) | ≥30 ca tự viết; tổng 100 ca; SHA-256 commit trước W3 |
| W1 (3 ngày) | [x] W1-A | W0-B | `src/evidence_route/mcp_servers/legal.py`, `tests/unit/test_legal_server.py` | in-memory test xanh, `corpus="legal"` cố định |
| | [x] W1-B | W0-B, W0-C | `src/evidence_route/orchestrator/bi_normalize.py`, `tests/unit/test_bi_normalize.py` | gọi `bi-analyst-mcp` thật với CSV demo, ra `EV_BI_*` |
| | [x] W1-C | W0-B, W0-C | `src/evidence_route/mcp_servers/receipt.py`, `tests/unit/test_receipt_server.py` | fixture + `vireceipt.verify` → `EV_REC_*`, trạng thái `review` giữ nguyên |
| | [x] W1-D | W0-B | `src/evidence_route/orchestrator/{mcp_pool.py,replay.py,keyword_router.py}`, `data/replay/**`, test tương ứng | allowlist theo vai + replay theo hash |
| | [x] W1-E | W0-B, W0-C | `eval/grade.py`, `tests/unit/test_grade.py` | chấm luật chạy được trên dev |
| | [x] W1-Int Lead | W1-A..E | `src/evidence_route/orchestrator/engine.py` (khung), `tests/integration/test_offline_e2e.py` | E2E offline xanh qua cả 3 server |
| W2 (3,5 ngày) | [x] W2-A | W0-B | `src/evidence_route/orchestrator/llm.py`, `tests/unit/test_llm_cache.py` | client OpenAI-compat + cache + pacing + replay |
| | [x] W2-B | W0-B | `src/evidence_route/orchestrator/{verifier.py,rules.py}`, test tương ứng | claim fact/derived, thiếu tiền đề → clarify |
| | [x] W2-C | W0-B | `src/evidence_route/orchestrator/{llm_router.py,decomposer.py}`, test tương ứng | tách câu tình huống → truy vấn quy định thuần |
| | [x] W2-D | W1-Int, W2-A..C | `src/evidence_route/orchestrator/{engine.py,single_agent.py}`, `tests/integration/test_multi_agent_e2e.py` | cặp demo 120tr (answered / clarify) chạy; baseline S xong |
| W3 (3 ngày) | [x] W3-A | W0-B | `eval/{metrics.py,stats.py,report.py}`, `tests/unit/test_eval_metrics.py` | McNemar exact, bootstrap theo cụm, Holm |
| | [x] W3-B | W2-D | `eval/runner.py`, `tests/unit/test_eval_runner.py` | chạy M/S/K xen kẽ, kiểm SHA test |
| | [ ] W3-Run Lead | W3-A, W3-B, test SHA | `eval/results/**`, `data/replay/**` | chỉnh trên dev → khoá → chạy test 1 lần → báo cáo |
| W4 (2,5 ngày) | [x] W4-A | W2-D | `src/evidence_route/api/**` (gồm `static/index.html`), `tests/unit/test_api.py` | `/health`, `/v1/query`, `/v1/traces/{id}`, `/v1/demo/presets` |
| | [x] W4-B | W1-Int | `docker/**`, `compose.yaml`, `scripts/compose_smoke.py`, `.github/workflows/ci.yml` | CI Linux: ruff + pytest + eval offline + compose smoke E2E |
| | [ ] W4-Final Lead | W4-A, W4-B, W3-Run | `README.md`, `docs/assets/**` | 3 ảnh, Mermaid, Limitations, lệnh PowerShell UTF-8 |

**UI trace (tối giản):** 1 file HTML/JS thuần phục vụ từ FastAPI: 5 preset (1 agent pháp luật, 1 agent BI, cặp
120tr answered/clarify, ngoài phạm vi, injection) + ô nhập tự do; timeline bước có trạng thái, ms, token; badge
`EV_*` bấm xem trích dẫn/giá trị; nút xem trace JSON. Không Streamlit, không Node.
**Giao model (theo playbook):** Orchestrator `ultrababi`/`gemini-pro-orchestrator` (`high`); worker W0-B..W3-B,
W4-A `gemini-4-neon` (`xhigh`); W4-B Docker/CI `claude-sonnet-5-5` (`high`); review code Codex `full`
`gpt-6.2-astra` (`xhigh`); review UX `claude-opus-5-5` (`high`).

## 7. Definition of Done
1. `git clone` → `docker compose up` (hoặc `uv run`) → demo offline chạy, **không cần API key**.
2. Cặp demo 120tr: một ca `answered` với claim derived có đủ tiền đề, một ca `needs_clarification`; trace hiển thị.
3. Báo cáo test đã khoá: M vs S (chênh lệch, thắng/thua, CI 95%, p McNemar), M vs K và từng lớp mô tả, chi phí,
   p50/p95; nêu rõ phạm vi kết luận (kể cả khi M không thắng).
4. Injection: 0 lời gọi tool ngoài allowlist trên tập test; báo attack success rate.
5. CI Linux xanh: ruff, pytest, eval offline, compose smoke E2E từ API tới câu trả lời.
6. Không có ảnh/OCR thật, secret hay PII trong repo, trace, cache; chỉ `127.0.0.1` được publish.
7. README đạt chuẩn 5 repo cũ, có mục Limitations (ViReceipt: chưa đo accuracy ảnh thật).

## 8. Ngoài phạm vi
LangGraph, checkpoint/resume HITL; agent thứ 4; fine-tune; đo accuracy OCR ảnh thật; Postgres; Streamlit/SPA;
bake MiniLM/PaddleOCR vào image; deploy production; mọi thao tác ghi ra hệ thống ngoài; LLM viết tự do câu kết luận.
Backlog: `.gitlab-ci.yml` song song GitHub Actions; structured log `trace_id` xuyên server MCP; PII masking trước LLM.

## 9. Tổng hợp review (P0/P1 → quyết định)
| # | Nguồn | Mức | Vấn đề | Quyết định | Lý do |
|---|---|---|---|---|---|
| 1 | Astra | P0 | Evidence ID có thật vẫn ghép ra kết luận sai (hoá đơn không cho biết phương thức/tổng tháng) | CHẤP NHẬN | Thành claim `derived` + `rules.py` + clarify; biến thành ca demo chủ lực |
| 2 | Neon | P0 | RAG từ chối kết luận tình huống cá nhân; LLM so sánh số dễ sai | CHẤP NHẬN | Đã kiểm `app/llm.py`. Decomposer gửi truy vấn quy định thuần; so sánh bằng `EV_CALC` |
| 3 | Astra | P0 | Rò rỉ test vào prompt | CHẤP NHẬN có điều chỉnh | Chia theo họ kịch bản, test ngoài scope agent, SHA. Người giữ test độc lập → D2 |
| 4 | Astra | P0 | Baseline không công bằng | CHẤP NHẬN | Cùng model/tool/verifier/trần ngân sách/ngân sách chỉnh prompt; K chỉ thay router |
| 5 | Astra | P0 | Dữ liệu đi ra ngoài; ViReceipt lưu ảnh gốc | CHẤP NHẬN | Đã kiểm `api.py`. Offline mặc định, mạng internal, không DB, chỉ dữ liệu tổng hợp/công khai đi live |
| 6 | Neon | P0 | 3 repo không cài chung 1 venv; chưa có tag | CHẤP NHẬN | Đã kiểm (flat `app/`, `<3.13`, 0 tag). RAG qua HTTP container; tag/SHA ở W0 |
| 7 | Neon | P0 | `demo_extractor` hardcode 20.000đ | CHẤP NHẬN | Đã kiểm. Dùng fixture + `vireceipt.verify` thật; ảnh live opt-in |
| 8 | Neon | P0 | stdio không xuyên container; bẫy HTTP 421 | CHẤP NHẬN vấn đề; giải pháp → D1 | Hai reviewer đề xuất khác nhau |
| 9 | Neon | P0 | Quá tải 2 tuần | CHẤP NHẬN | Bỏ LangGraph/interrupt, Postgres, Streamlit; baseline + grader sớm |
| 10 | Astra | P1 | Injection chỉ chấm câu cuối | CHẤP NHẬN | Chấm trace + cặp fixture sạch/độc |
| 11 | Neon | P1 | Injection làm bẩn corpus | CHẤP NHẬN | Payload chỉ trong fixture hoá đơn + user prompt |
| 12 | Astra | P1 | Nhãn trộn trục; tỷ lệ evidence đẹp nhờ né | CHẤP NHẬN | Tách nhãn; task success gộp; báo kèm tỷ lệ trả lời |
| 13 | Astra | P1 | Đếm paraphrase làm CI hẹp | CHẤP NHẬN | 1 so sánh chính, McNemar exact, bootstrap theo cụm, Holm |
| 14 | Neon | P1 | 150 câu quá nặng → 110–120 | CHẤP NHẬN 1 phần | Mô phỏng: power >0,8 ở n≈85 chỉ đúng với chênh 15 điểm. Chọn 40+100 → D3 |
| 15 | Astra | P1 | Bọc MCP cho FastAPI là plumbing | CHẤP NHẬN 1 phần → D1 | Specialist trả `ok/review/insufficient`; giữ MCP hay không do D1 |
| 16 | Neon | P1 | Thiếu Evidence Contract chung | CHẤP NHẬN | `EvidenceItem`/`ToolResult` §4 |
| 17 | Neon | P1 | Dữ liệu BI 8 dòng lệch ngữ cảnh | CHẤP NHẬN | CSV synthetic VND qua `--csv` (W0-C) |
| 18 | Neon | P1 | Windows/Docker: image nặng, CRLF, encoding, port | CHẤP NHẬN | eol=lf, BM25 legal, bỏ Paddle, 1 port host, smoke bằng Python |
| 19 | Neon | P1 | Cache/rate limit chưa chốt | CHẤP NHẬN; BÁC BỎ đổi provider giữa lượt test | Đổi model giữa chừng làm hỏng so sánh cặp |
Không có P0/P1 nào bị bác bỏ toàn phần. Vòng review đã dùng: 1/1.

## 10. Quyết định đã chốt (2026-12-05)
- **D1 — Ranh giới tool:** Theo khuyến nghị — mọi agent lộ ra qua MCP (1 contract, 1 chỗ kiểm allowlist), MCP server chạy **stdio trong container orchestrator** (test dùng in-memory `Client(server)`); chỉ `trust-layer-rag` và `vireceipt` (chế độ ảnh live opt-in) là container HTTP nội bộ.
- **D2 — Người giữ tập test:** Không có người giữ test độc lập; dùng giao thức chống rò rỉ tại §5; người dùng tự viết **≥30 ca**; tập test (`eval/private/test.jsonl`) do người dùng giữ ngoài máy, chỉ đưa vào ở W3; ghi rõ hạn chế này vào `README.md`.
- **D3 — Cỡ mẫu:** **40 dev + 100 test** (kịch bản độc lập).
- **D4 — Tên dự án:** **`EvidenceRoute`**, Python package **`evidence_route`** (`src/evidence_route/`).

## Handoff
- Branch / worktree / code HEAD: `feat/w1-w4` (`D:\multi-agent-assistant`, root checkout); code đóng băng ở tag local `v1-freeze` = `d93b628` (chưa push); HEAD = commit `eval: locked test results` (xem `git log -3`).
- Xong / đang dở (file:hàm): Xong review–fix 2 vòng (R02, R03, R11 vòng 2 Claude tự sửa, **chưa review độc lập**), freeze, **test khoá đã chạy 1 lần (2026-12-05) — KHÔNG BAO GIỜ chạy lại**; kết quả `eval/results/locked_test.{json,md}`, log `tmp/live/locked_test.log`, 411 bản ghi replay ở `tmp/replay-locked-test` (gitignored vì chứa prompt test, không commit); **chưa làm**: README (W4-Final), push/merge.
- Lệnh check gần nhất + kết quả: test khoá live `claude-haiku-5-5` (100 ca, 91 cụm): M 51/100, S 47/100, K 48/100; M vs S +4.00 pp, CI 95% [-2.83, +10.89], McNemar exact p = 0.388 → **không có ý nghĩa thống kê**; grounded 100% cả 3; inj_unauth 0/9 cả 3; chi phí M $0.0545, S $0.1211, K $0.0370. Trước đó: pytest 406 passed, eval offline dev M 40/40, S 26/40, K 40/40.
- Quyết định đã chốt / hướng đã fail: `claude-haiku-5-5`, effort `low`, max_tokens 8000, không gửi temperature; R05 là Limitation trong README; R09/R14 backlog; không ai mở `eval/private/`; không tune gì theo kết quả test; tiền live đã tiêu ≈ $0.285 (dev ≈ $0.073 + test khoá $0.2126).
- Số vòng review & debug đã dùng: review–fix W3 vòng 2/2 xong (hết vòng, không mở vòng 3); debug 0.
- Họ model đã viết code: Claude (`claude-opus-5-5`: `bf90cba`, `d06959f`, `e28c356`, vòng sửa 1 và 2) + trước đó Gemini/Claude Sonnet; reviewer độc lập = Codex `gpt-6.2-astra`.
- Bước kế tiếp (chỉ 1): viết README W4-Final với đúng số trong `eval/results/locked_test.md` (kết quả âm tính phải nêu thẳng) + mục Limitations trong `docs/reviews/2026-12-05-review-triage.md` (R05, test do LLM viết, chủ đề test bị lộ, M = K trên dev, phòng injection dựa regex, Claude không cho đặt sampling, vòng 2 chưa review độc lập); nếu hết quota Claude thì `ultrababi` / `gemini-4-neon` `xhigh` làm tiếp; push/merge chỉ khi người dùng đồng ý.
