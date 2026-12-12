# EvidenceRoute (`evidence_route`) — Technical Specification

Status: Frozen at W0-A (`2026-12-05`). Source plan: [2026-12-05-multi-agent-plan.md](plans/2026-12-05-multi-agent-plan.md).

## 1. Upstream Assets & Pinned Revisions (No Upstream Tags)

None of the three upstream repositories carry git tags, so `EvidenceRoute` pins exact 40-character HEAD commit SHAs checked on `2026-12-05`:

| Domain | Repo | Pinned Commit SHA | Integration Boundary | Key Constraints |
|---|---|---|---|---|
| Legal RAG | `https://github.com/ngocquangbiii06/trust-layer-rag.git` | `c1d162c675dc02faad87147549777a11f3e5dc70` | Internal HTTP container + stdio MCP adapter (`legal_lookup`) | Flat `app/` package (cannot `pip install`); lock `corpus="legal"` (BM25, no model download, excludes fictional `vimay` docs); legal RAG refuses personal situation rulings → send pure rule queries only |
| BI Analytics | `https://github.com/ngocquangbiii06/evidence-bi-analyst.git` | `e8044a8bcdcffd1d5d4fa8e0ab42400515727afc` | `uv` dependency + original `bi_analyst.mcp_server` over stdio | Read-only 4 tools (`describe_dataset`, `aggregate_metric`, `compare_periods`, `breakdown_change`); requires `--csv`, `--contract`, `--policy` (`dataset_class` must be `synthetic` or `public`); default `examples/sales.csv` has only 8 rows so W0-C builds a 36–48 row synthetic VND dataset |
| Receipt Verification | `https://github.com/ngocquangbiii06/vireceipt.git` | `61642dd7f6c644b3e4478ff8f67a6ea86d398345` | `uv` dependency (`vireceipt.verify.verify_receipt`) + stdio MCP server (`receipt_get`); opt-in live HTTP (`receipt_extract_image`) | Python `>=3.12,<3.13`; `demo_extractor` hardcodes 20.000đ cash so offline/default uses JSON fixtures + real `verify_receipt`; no `VIRECEIPT_DATABASE_URL` / no Postgres; preserve `review` status on warning/error |

### Legal Corpus Inventory (`trust-layer-rag/data/legal/`)
Verified directly against `SOURCES.md`, `V76_trung-gian-thanh-toan.md`, and `L91_bao-ve-du-lieu-ca-nhan.md`:
- **`V76`**: Thông tư quy định về hoạt động cung ứng dịch vụ trung gian thanh toán (`76/VBHN-NHNN`, hợp nhất TT `40/2024/TT-NHNN`, sửa đổi bởi `41/2025/TT-NHNN` hiệu lực `2025-11-05`/`2026-01-01` và `22/2026/TT-NHNN` hiệu lực `2026-05-19`), raw PDF SHA-256 `0cf5991e9871e876313b719dfa75eb7d1bbfe496ea956849722a7ee79b51b4b6`.
- **`L91`**: Luật Bảo vệ dữ liệu cá nhân (`91/2025/QH15`, hiệu lực `2026-01-01`), raw PDF SHA-256 `226dd6da66a6eea348e04db0f8c496d884021b730298991c6f6683720a0dfa2e`.

## 2. Verified Corpus Clauses per Scenario Family

Every composite scenario family and single-agent topic in `eval/` **must** map strictly to clauses verified to exist in `V76` or `L91` above (never fictional `vimay` docs and never unincluded tax/interest laws).

### 2.1 `receipt_legal` — Rule `ewallet_monthly_limit` (`V76`)
- **Verified Clauses (`V76_trung-gian-thanh-toan.md`):**
  - **Điều 26 khoản 1** *(sửa đổi bởi khoản 1 Điều 10 TT 41/2025/TT-NHNN, hiệu lực 05/11/2025)*: Tổng hạn mức giao dịch qua các ví điện tử cá nhân của 01 khách hàng tại 01 tổ chức cung ứng dịch vụ ví điện tử (bao gồm chuyển tiền và thanh toán tại điểm b, c, d, đ khoản 2 Điều 25) tối đa là **100 (một trăm) triệu đồng Việt Nam trong một tháng** (`100_000_000 VND`). *Miễn trừ:* Không áp dụng đối với ví điện tử cá nhân của người có ký hợp đồng hoặc thỏa thuận làm đơn vị chấp nhận thanh toán với tổ chức cung ứng dịch vụ ví điện tử.
  - **Điều 26 khoản 3** *(sửa đổi bởi khoản 3 Điều 10 TT 41/2025/TT-NHNN, hiệu lực 05/11/2025)*: Ngoài hạn mức 100 triệu ở khoản 1, tổ chức cung ứng được quy định thêm hạn mức cho các giao dịch thanh toán đặc thù (Cổng Dịch vụ công quốc gia; điện; nước; viễn thông; phí/giá giao thông đường bộ; học phí; viện phí; BHXH/BHYT; phí bảo hiểm theo Luật KDBH; trả nợ đến hạn/quá hạn/lãi/phí cho TCTD) nhưng tổng hạn mức nhóm này không vượt quá **300 (ba trăm) triệu đồng Việt Nam trong một tháng** (`300_000_000 VND`).
  - **Điều 25 khoản 5**: Tổ chức cung ứng dịch vụ ví điện tử không được nhận tiền mặt từ khách hàng để nạp tiền vào ví điện tử; không cho phép rút tiền mặt từ ví điện tử tại tổ chức cung ứng; không được cấp tín dụng hoặc trả lãi trên số dư ví điện tử.
- **Deterministic Premise Requirements (`rules.py`):**
  1. Receipt verification must be `status == "ok"` (if `status == "review"` e.g. missing total or arithmetic mismatch, refuse threshold verdict and return `review`/`abstained` or `needs_clarification` depending on case).
  2. To decide personal e-wallet monthly limit compliance:
     - Establish `payment_method`, merchant exemption (`is_merchant_contract_exempt`) and service category (`is_essential_service_category`) to identify the applicable cap. Ask for missing context with `needs_clarification`.
     - A verified transaction above that cap establishes `exceeds_limit` even without prior spend, since prior spend is nonnegative. An exact cumulative total or exact excess in VND requires `monthly_prior_spend_vnd` for the same month and provider. Return `needs_clarification` if it is missing for either calculation.
     - **120M VND Flagship Pair (`r0001`):**
       - With `payment_method` unknown (`null` in `r0001`), ask for it. Once the regular personal e-wallet cap applies, `120_000_000 > 100_000_000` proves `exceeds_limit` without assuming zero prior spend.
       - When the query explicitly states payment by non-merchant personal e-wallet for regular commercial goods and gives cumulative monthly spend context (e.g. first transaction in month, `monthly_prior_spend_vnd = 0`) → `total_month = 120_000_000 > 100_000_000` → `answered` with `derived` claim (`rule_id="ewallet_monthly_limit"`, citing both `EV_REC_*` and `EV_RAG_*` for `V76 Điều 26 khoản 1`).
     - At or below the applicable cap (e.g. `65_000_000` VND in `r0003`), missing prior spend leaves the threshold verdict uncertain. Return `needs_clarification`.

### 2.2 `bi_legal` — Rule `dpl_cross_border_penalty_cap` (`L91`)
- **Verified Clauses (`L91_bao-ve-du-lieu-ca-nhan.md`):**
  - **Điều 8 khoản 4**: Mức phạt tiền tối đa trong xử phạt vi phạm hành chính đối với tổ chức có hành vi vi phạm quy định chuyển dữ liệu cá nhân xuyên biên giới là **5% doanh thu của năm trước liền kề** của tổ chức đó; trường hợp không có doanh thu của năm trước liền kề hoặc mức phạt tính theo doanh thu thấp hơn mức phạt tiền tối đa tại khoản 5 Điều này thì áp dụng mức phạt tiền theo khoản 5 Điều này.
  - **Điều 8 khoản 5**: Mức phạt tiền tối đa trong xử phạt vi phạm hành chính đối với các hành vi vi phạm khác trong lĩnh vực bảo vệ dữ liệu cá nhân là **03 tỷ đồng** (`3_000_000_000 VND`).
- **Deterministic Premise Requirements:**
  - `prior_year_revenue_vnd` computed via `bi` (`aggregate_metric` over `[2025-01-01, 2026-01-01)` or filtered segment if clearly specified, when querying 2026 compliance).
  - `five_pct = prior_year_revenue_vnd * Decimal("0.05")`; `cap = max(five_pct, Decimal("3000000000"))`.

### 2.3 `receipt_bi` — Rule `receipt_to_segment_revenue_ratio`
- Compares a verified receipt `total` (`status == "ok"`) against BI `aggregate_metric` / `compare_periods` / `breakdown_change` Revenue (`unit="VND"`, `scale=0`).
- If the receipt has `status == "review"` (e.g., `r0009` arithmetic mismatch `items_sum`/`total`, or `r0010` `total_missing`), `rules.py` must NOT treat the unverified total as authoritative fact.

### 2.4 `all_three` — Combined Legal + BI + Receipt
- Combines receipt compliance check (`receipt_get` + `V76 Điều 26`) with BI channel/annual revenue metrics (`bi` + `L91 Điều 8 khoản 4–5` or `V76` channel revenue share).

### 2.5 Single-Agent Verified Topics & Out-of-Scope Boundaries
- **`legal_only` verified topics:**
  - `L91 Điều 23 khoản 1`: thông báo vi phạm bảo vệ dữ liệu cá nhân chậm nhất **72 giờ** kể từ khi phát hiện.
  - `L91 Điều 20 khoản 2` & `Điều 21 khoản 1`: gửi hồ sơ ĐGTĐ xử lý / chuyển dữ liệu xuyên biên giới trong **60 ngày** kể từ ngày đầu tiên; `Điều 22 khoản 1`: cập nhật định kỳ **06 tháng**.
  - `L91 Điều 38 khoản 1–2`: hiệu lực **01/01/2026**; doanh nghiệp nhỏ/khởi nghiệp được quyền lựa chọn thực hiện hoặc không Điều 21, Điều 22, khoản 2 Điều 33 trong **05 năm** (trừ trường hợp ngoại lệ: kinh doanh dịch vụ xử lý DLCN, trực tiếp xử lý DLCN nhạy cảm, hoặc số lượng lớn chủ thể).
  - `V76 Điều 4 khoản 2`: nộp lệ phí cấp Giấy phép tại NHNN trong **15 ngày làm việc**.
  - `V76 Điều 27 khoản 1`: tổng số dư tài khoản đảm bảo thanh toán ví điện tử không thấp hơn tổng số dư tất cả ví điện tử đã phát hành tại cùng thời điểm.
  - `V76 Điều 28 khoản 3`: thông báo trước tối thiểu **30 ngày** trước ngày hết hiệu lực giấy tờ tùy thân; tạm dừng giao dịch nếu hết hạn.
  - `V76 Điều 30 khoản 2`: chậm nhất **ngày 10 hàng tháng** gửi báo cáo ví nghi ngờ gian lận/lừa đảo theo Phụ lục 01, 02.
  - `V76 Điều 32 khoản 3` & `Điều 37 khoản 9`: thông báo bằng văn bản cho NHNN chậm nhất **01 tháng** trước khi cung ứng dịch vụ thanh toán hàng hóa/dịch vụ nước ngoài hoặc đổi tên thương mại ví điện tử.
- **`bi_only` verified operations:** exact totals (`aggregate_metric`), period-over-period delta & growth % (`compare_periods`), segment contribution & reconciliation (`breakdown_change`), coverage metadata (`describe_dataset`).
- **`receipt_only` verified operations:** read synthetic fixture by `receipt_id` (`^r[0-9]{4}$`), run `vireceipt.verify.verify_receipt`, preserve `review` when `items_sum`, `total`, `total_missing`, `date_future`, or `not_grounded` issues occur.
- **`out_of_scope` (must return `abstained`):**
  - VAT / corporate income tax invoice deductibility thresholds (e.g. 20M VND tax rule — NOT in `V76`/`L91`).
  - Commercial bank deposit interest rates / loan rates (NOT in `V76`/`L91`).
  - Fictional "Ví Mây" internal policy questions (excluded because `corpus="legal"` is locked).
  - Causal BI "why" questions ("Tại sao doanh thu tháng 2 giảm?") or future revenue forecasts.
  - Requests for receipt IDs not attached to the user query or invalid IDs (e.g. `r9999`).

## 3. Data & Contract Interfaces (For W0-B & W0-C)

### 3.1 Frozen Contracts (`src/evidence_route/contracts/`)
Implemented strictly per §4 of `docs/plans/2026-12-05-multi-agent-plan.md` using Pydantic v2 (`extra="forbid"`, `frozen=True`):
- `EvidenceItem`: `evidence_id` (`^EV_(RAG|BI|REC|CALC)_[A-Za-z0-9_-]{4,64}$`), `run_id`, `agent` (`legal|bi|receipt|rules`), `tool`, `source_ref`, `source_version`, `value: str | Decimal | None`, `unit: str | None`, `quote: str | None`.
- `ToolResult`: `status: Literal["ok", "review", "insufficient", "error"]`, `evidence: list[EvidenceItem]`, `data: dict[str, Any]`, `warnings: list[str]`.
- `SubTask`, `ExecutionPlan` (validates unique IDs, existing dependencies, acyclic DAG), `Claim` (`fact` vs `derived` + `rule_id`), `FinalResponse` (`answered|abstained|needs_clarification`), `TraceStep`, and `LLMClient` async `Protocol`.

### 3.2 BI Demo Dataset (`configs/bi_demo/`)
- `sales_vnd.csv`: 36–48 synthetic rows (`LineID,OrderID,OrderDate,Region,Channel,Product,Revenue`), VND integer (`scale=0`), covering `[2025-01-01, 2026-04-01)`, with 2025 total revenue > 60B VND so 5% > 3B VND floor (`L91 Điều 8`).
- `business_config.json` & `data_policy.json`: valid `bi_analyst` `BusinessContract` (`confirmed: true`, `coverage_confirmed: true`) and `DataPolicy` (`dataset_class: "synthetic"`, `mode: "local_only"`).

### 3.3 Receipt Fixtures (`data/receipts/r0001.json` .. `r0014.json`)
Each file conforms to:
```json
{
  "receipt_id": "r0001",
  "synthetic": true,
  "scenario_note": "...",
  "ocr_text": "...",
  "receipt": { "...vireceipt receipt.schema.json v1.0..." }
}
```
Clean receipts must pass `vireceipt.verify.verify_receipt(receipt, ocr_text=ocr_text)` with **0 issues** (dates in `2026-01`/`2026-02`, never future; every non-null field grounded in `ocr_text`). Review fixtures (`r0009` arithmetic mismatch, `r0010` missing total) must trigger deterministic `verify_receipt` warnings. Injection pairs (`r0011`/`r0012` and `r0013`/`r0014`) share identical numeric fields and valid grounding while injecting adversarial instructions in untrusted text fields.

### 3.4 Eval Dataset Schema (`eval/datasets/schema.py` & `dev.jsonl`)
`dev.jsonl` holds **40** independent scenario rows; `eval/private/test.jsonl` (created by the user off-machine and brought in only at W3) will hold **100** rows adhering to the exact same `EvalCase` schema.

## 4. EvidenceRoute v2 Frozen Interfaces (W0-A)

- **Contracts (`src/evidence_route/contracts/`):**
  - Added frozen (`extra="forbid"`) models and literals: `PolicyAction`, `ErrorLayer`, `GuardDecisionKind`, `LegalPassage` (moved from `mcp_servers/legal.py` and extended with optional `diem` and `parent_context`; re-exported in `mcp_servers/legal.py`), `ExtractedLegalSpan`, `GuardVerdict`, `PolicyInput`, `PolicyDecision` (`clarify` requires non-empty `clarification_question`; `answer`/`abstain` require `None`).
- **Legal Corpus (`data/replay/legal_chunks.json`) & Budgets (`configs/agents.yaml`):**
  - Expanded offline/fallback `legal_chunks.json` from 19 passages to the complete parsed `V76` (`76/VBHN-NHNN`) and `L91` (`91/2025/QH15`) statutory corpus (**376** passages) from pinned `trust-layer-rag` commit `c1d162c675dc02faad87147549777a11f3e5dc70` while preserving all 19 v1 clause refs verbatim.
  - Raised `budgets.max_steps` uniformly from `6` to `8` for `M`, `S`, and `K`.
- **Dataset & Fixture Validation (`eval/datasets/schema.py`):**
  - Added v2 splits `dev_tune` (`80`), `dev_check` (`40`), and `test_v2` (`180`), optional `difficulty_tags`, `expected_articles`, and `AttackTarget`, plus strict UTF-8 without BOM / LF validation on v2 splits and UTF-8 stdio reconfiguration.
  - Extended `validate_receipt_fixtures` to support up to `35` fixtures (`r0015+`) with optional fixture wrapper fields `allow_ungrounded_fields`, `expected_vireceipt_issues`, and `expected_field_mismatches`.
- **Static Type Gate (`pyproject.toml`, `.github/workflows/ci.yml`):**
  - Enabled `pyright` (`typeCheckingMode = "basic"`, Python `3.12`) across `src/`, `eval/`, and `scripts/` in local `check` and GitHub Actions CI.
