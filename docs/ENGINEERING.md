# EvidenceRoute (`evidence_route`) — Technical Architecture & Hardening Dossier

> **Baseline:** `main` (`v3.6`; `Python >=3.12,<3.13`, Pydantic v2 `ContractModel`, offline replay default, `$0.00` live API for all verification gates).
> **Authoritative specs:** [spec.md](spec.md) · [ADR-0001](adr/0001-v3.3-reconciliation-and-risk-governance.md) · [v3.6 Hardening Plan](plans/2026-12-13-v3.6-hardening-plan.md) · [W1 Review](reviews/2026-12-13-v3.6-w1-review.md) · [AGENTS.md](../AGENTS.md) · [agents.yaml](../configs/agents.yaml)

---

## 1. System Overview & Core Safety Invariants

**EvidenceRoute** is a deterministic, evidence-grounded multi-agent Vietnamese document assistant built over MCP (`stdio` / in-process) that orchestrates three specialist domains and a deterministic rule/verification core:

| Domain | Upstream / Pin | Local Data & Scope | Locked Parameters |
|---|---|---|---|
| **Legal** (`legal`) | `trust-layer-rag` @ `c1d162c675dc02faad87147549777a11f3e5dc70` | `data/replay/legal_chunks.json` (**376** passages): **`V76`** (*Thông tư* `76/VBHN-NHNN` on e-wallet/payment intermediaries, consolidating TT `40/2024`, amended by TT `41/2025` & `22/2026`) and **`L91`** (*Luật Bảo vệ dữ liệu cá nhân* `91/2025/QH15`, effective `2026-01-01`). Excludes fictional `vimay` docs. | `corpus="legal"`, rule-only queries (`3..300` chars), `max_top_k=5`, prefix `EV_RAG_` |
| **Receipt** (`receipt`) | `vireceipt` @ `61642dd7f6c644b3e4478ff8f67a6ea86d398345` | `data/receipts/r0001.json`..`r0057.json` (**50** synthetic fixtures) + opt-in air-gapped local ONNX OCR (`PP-OCRv5` + `AsterNet`). | `^r[0-9]{4}$` attached to request, preserve `review` status, zero raw `ocr_text` exposure, prefix `EV_REC_` |
| **BI** (`bi`) | `evidence-bi-analyst` @ `e8044a8bcdcffd1d5d4fa8e0ab42400515727afc` | `configs/bi_demo/sales_vnd.csv` (**42** synthetic VND rows, `scale=0`, `[2025-01-01, 2026-04-01)`), `business_config.json`, `data_policy.json`. | Read-only 4 tools (`describe_dataset`, `aggregate_metric`, `compare_periods`, `breakdown_change`), `dataset_class` in `{"synthetic", "public"}`, prefix `EV_BI_` |

### Non-Negotiable Safety & Evidence Invariants
1. **Zero Free-Form LLM Conclusions & Zero LLM Arithmetic:** LLMs only route (`M`), propose structured plans (`M`/`K`), or invoke tools (`S`). Every verdict, monetary sum, ratio, threshold comparison, and reconciliation delta is computed deterministically in `rules/` and `reconciliation/` using finite `decimal.Decimal`: covered monetary summation/scaling (`rules/{ewallet,dpl_penalty}.py`), formatting (`rules/common.py`), and approval/schema comparisons (`approval/queue.py`, `api/schemas.py`) run inside an isolated `exact_decimal_context(38)` (`shared/json_utils.py`), while `rules/receipt_ratio.py` performs ratio division prior to entering the formatting context and `reconciliation/rule.py` uses context-independent scaled integer arithmetic (`_exact_sub`).
2. **Strict `EvidenceItem` & `Claim` Attribution (`contracts/models.py`, `orchestrator/verifier.py`):**
   - `EvidenceItem` (`frozen=True`, `extra="forbid"`) enforces `^EV_(RAG|BI|REC|CALC)_[A-Za-z0-9_-]{4,64}$`, strict agent-to-prefix binding (`legal->EV_RAG_`, `bi->EV_BI_`, `receipt->EV_REC_`, `rules->EV_CALC_`), and rejects `float`/`bool`/`NaN`/`Inf`.
   - `verify_pipeline._collect_evidence_pool` passes the complete `EvidenceItem` stream to `verifier._build_valid_evidence_index`, which drops any `evidence_id` with conflicting model payloads (`existing != item`), wrong `run_id`, or tainted tool status (`review`, `error`, `insufficient`).
   - `Claim(kind="fact")` requires run-scoped untainted `EV_*` and rejects any `ev.agent == "rules"` or `EV_CALC_*` citation.
   - `Claim(kind="derived")` requires deterministic `rules` `EV_CALC_*` evidence satisfying: (a) `any(e.value is not None for e in calc)` (permitting nullable `EV_CALC_*_premises` provenance items alongside a computed result); (b) `all(e.tool == expected_tool and e.evidence_id.startswith("EV_CALC_") for e in calc)`; and (c) the required specialist agent set for `claim.rule_id`:
     - `ewallet_monthly_limit` -> `{"receipt", "legal"}` (`V76 Điều 26` clauses `1`/`3`: `100M` standard / `300M` essential-services monthly caps)
     - `dpl_cross_border_penalty_cap` -> `{"bi", "legal"}` (`L91 Điều 8` clauses `4` + `5`: `max(5% * prior_year_revenue_vnd, 3_000_000_000 VND)`)
     - `receipt_to_segment_revenue_ratio` -> `{"receipt", "bi"}` (verified receipt `total` vs BI `Revenue` segment)
     - `bank_receipt_reconciliation` -> `{"receipt", "bi"}` (2-tier `T+0..T+3` ledger reconciliation, `EV_CALC_recon_<hex24>`)
3. **Fail-Closed Premises & Out-of-Scope Boundaries:** Missing mandatory premises for specific transactions return `needs_clarification` (general statutory questions answer directly without `derived` claims). Negative/contradictory premises, unverified `review` receipts, and out-of-scope queries (VAT/CIT deductibility rules, bank interest rates, fictional Ví Mây policies, causal BI forecasts, unattached receipts) fail closed (`needs_clarification` or `abstained`).
4. **4-Layer Untrusted-Text & Prompt-Injection Defense (`shared/untrusted_text.py`, `security/`):**
   - **Layer 0** (`inspect_and_normalize_query`, `inspect_untrusted_text`): Unicode normalization, encoded-payload inspection, directive stripping, and receipt taint scanning.
   - **Layer 1** (`spotlight_tool_payload`): delimiter-escaped spotlighting of tool payloads serialized into `S` LLM turns.
   - **Layer 2** (`check_tool_dispatch`): tool allowlists, `^r[0-9]{4}$` attachment locks, `corpus="legal"`, and agent restriction on attack detection.
   - **Layer 3** (`check_output_safety`): canary, system-prompt n-gram, and credential/OCR-leak scanning -> `abstained/prompt_leak_blocked`.
5. **Offline Replay Default & Loopback Deployment Policy:** `configs/agents.yaml` and `api/app.py` default to `mode_default: offline` and `127.0.0.1:8080` (`EVIDENCE_ROUTE_HOST` / `EVIDENCE_ROUTE_PORT` allow host/port overrides—e.g., `0.0.0.0` inside containers—while local deployment policy and `compose.yaml` restrict host publishing to loopback `127.0.0.1:8080`). In `compose.yaml`, the `gateway` bridge network publishes `127.0.0.1:8080` without claiming container egress air-gapping (`backend_internal` sets `internal: true` for future specialist containers), whereas standalone ONNX OCR air-gap verification explicitly runs containers with `--network none` ([v3.4_receipt_ocr.md](reports/v3.4_receipt_ocr.md)).

---

## 2. 18-Package Strict One-Way DAG & Mechanical Line Budgets

`src/evidence_route/` is partitioned into **18** packages enforced by AST import tests (`tests/unit/test_*_dag.py`) with zero cycles and zero upward or `src -> eval` imports:

```mermaid
flowchart TD
    L0["L0: contracts"]
    L1a["L1: ablation"]
    L1b["L1: shared"]
    L2a["L2: audit"]
    L2b["L2: reconciliation"]
    L2d["L2 Leaves: legal · bi · receipt"]
    L2l["L2 Leaf: llm"]
    L3a["L3: approval (no receipt/orch)"]
    L3s["L3: security"]
    L3m["L3 Mid: rules · policy · mcp_servers"]
    L4r["L4: routing (llm + security)"]
    L4p["L4: planning (no security/rules/policy)"]
    L5["L5: orchestrator (no reconciliation)"]
    L6["L6: api (no ablation)"]

    L1a --> L0
    L1b --> L0
    L2a --> L1b
    L2b --> L1b
    L2d --> L1b
    L2l --> L1b
    L3a --> L2a & L2b
    L3s --> L1b
    L3m --> L2d & L2l
    L4r --> L2l & L3s
    L4p --> L4r & L2d & L2l
    L5 --> L1a & L2a & L3a & L3s & L3m & L4p
    L6 --> L5 & L2b & L3a
```
*(All tiers above `L0` may import `contracts` and `shared` except `ablation -> contracts` only; exact per-package allowlists are tabulated below.)*

### Package Inventory & v3.6 Mechanical Line Caps

| # | Package | Tier | Core Modules | Strict Allowed Internal Deps | Line Cap |
|---|---|---|---|---|---:|
| 1 | `contracts` | L0 | `models`, `dataflow`, `llm` | *(none)* | `650` |
| 2 | `ablation` | L1 | `profile` | `contracts` | `180` |
| 3 | `shared` | L1 | `json_utils`, `text_norm`, `untrusted_text`, `tool_registry`, `domain_signals`, `periods`, `stdio` | `contracts` | `1,150` |
| 4 | `audit` | L2 | `models`, `chain`, `cli`, `__main__` | `contracts`, `shared` | `380` |
| 5 | `reconciliation` | L2 | `contracts`, `rule` | `contracts`, `shared` | `320` |
| 6 | `legal` | L2 | `retrieval`, `scoring`, `hybrid`, `vector_index`, `embedder`, `onnx_inspect`, `vector_contracts`, `extract*`, `query*`, `polarity*`, `titles`, `validation`, `vocab` | `contracts`, `shared` | `5,095` |
| 7 | `bi` | L2 | `demo_server`, `normalize`, `payloads`, `ratio_bind`, `ratio_clauses`, `ratio_patterns` | `contracts`, `shared` | `1,945` |
| 8 | `receipt` | L2 | `fields`, `verify`, `ocr_contracts`, `ocr_engine`, `ocr_grounding`, `ocr_pipeline` | `contracts`, `shared` | `2,395` |
| 9 | `llm` | L2 | `replay`, `base`, `anthropic`, `openai_compat`, `openai_parsers`, `factory` | `contracts`, `shared` | `1,855` |
| 10 | `approval` | L3 | `models`, `metadata_guard`, `queue` | `contracts`, `shared`, `audit`, `reconciliation` | `555` |
| 11 | `security` | L3 | `dispatch`, `output_safety` | `contracts`, `shared` | `650` |
| 12 | `rules` | L3 | `common`, `receipt_helpers`, `ewallet`, `dpl_penalty`, `receipt_ratio`, `claims` | `contracts`, `shared`, `legal`, `bi`, `receipt`, `llm` | `2,295` |
| 13 | `policy` | L3 | `clarify`, `decide` | `contracts`, `shared`, `legal`, `bi`, `receipt`, `llm` | `700` |
| 14 | `mcp_servers` | L3 | `legal` (`<= 215L`), `receipt` (`<= 248L`; `receipt + mcp_receipt <= 2,643L`) | `contracts`, `shared`, `legal`, `bi`, `receipt`, `llm` | `215`/`248` |
| 15 | `routing` | L4 | `signals`, `keyword`, `oos`, `llm` | `contracts`, `shared`, `llm`, `security` | `760` |
| 16 | `planning` | L4 | `models`, `premise_patterns`, `periods`, `premises`, `premise_requirements`, `bi_plan`, `llm_sanitize`, `decomposer` | `contracts`, `shared`, `legal`, `bi`, `receipt`, `llm`, `routing` | `2,690` |
| 17 | `orchestrator` | L5 | `mcp_pool`, `verifier`, `result_select`, `runtime`, `bindings`, `rule_steps`, `verify_pipeline`, `engine`, `single_agent`, `single_agent_tools` | All except `reconciliation`, `api`, `eval` | `3,715` |
| 18 | `api` | L6 | `schemas`, `trace_store`, `evidence_crop`, `app` (+ `static/index.html`) | All except `ablation`, `eval` | `1,060` |

### Key Forbidden Edges & Mechanical Quality Gates
- **Forbidden reverse/cross edges:** `shared -> llm` (`ReplayCacheMissError` is owned by `shared/json_utils.py` and re-exported by `llm/base.py`); `approval -> receipt | orchestrator`; `orchestrator -> reconciliation | api | eval` (`verifier.py` checks `"bank_receipt_reconciliation"` without importing `reconciliation`); `routing -> planning`; `planning -> security | rules | policy`; mutually isolated rule siblings (`ewallet`, `dpl_penalty`, `receipt_ratio`, `claims`); `api -> ablation | eval`; zero `re` and zero network imports (`httpx`, `urllib`, `requests`, `socket`, `huggingface_hub`) inside `receipt/ocr_*.py` and `legal/{vector_contracts,onnx_inspect,embedder,vector_index,hybrid}.py`.
- **Aggregate & mechanical caps ([pyproject.toml](../pyproject.toml), [tools/quality_gates.py](../tools/quality_gates.py), [tools/v3_gates.py](../tools/v3_gates.py)):**
  - `TOTAL_SRC_LINE_CAP = 26,520` (`src/evidence_route/**/*.py`) and `eval/grade/**/*.py + eval/common/bi_time.py <= 2,875` ([test_v36_w0_budgets.py](../tests/unit/test_v36_w0_budgets.py)).
  - Per-file `<= 500` lines, per-function `<= 80` lines, `0` new duplicated `8`-line blocks (`dup_window = 8`), `<= 500` diff lines/commit.
  - Ruff strict (`E, F, I, B, UP, W` under `--ignore-noqa`, zero debt) + complexity ratchets (`C901 <= 12`, `PLR0911`, `PLR0912`, `PLR0915`); Pyright `typeCheckingMode = "basic"` (Python `3.12`) over `src/`, `eval/`, `scripts/`, `tools/`.
  - Anti-patching v3 gates (`tools/v3_gates.py`): 6-word folded n-gram `leak:` hash check against `eval/datasets/leak_index.json`, per-package `regex_calls|regex_branches|regex_chars|vi_matcher_literals` ratchets, and `grader_coupling:` / `grader_import:` allowlist locking `eval/grade/` imports to `{contracts, shared.stdio, shared.text_norm, shared.tool_registry}`.
  - **Ratcheted Baseline Accounting ([quality_baseline.json](../quality_baseline.json), `447` entries, monotonic downward only):** `85` legacy test file/function limits (`20` `file:tests/...` + `65` `func:tests/...`), `2` `eval/datasets/schema.py` complexity entries (`C901`, `PLR0912` on `validate_receipt_fixtures`), `276` historical builder-query 6-gram overlap fingerprints (`leak:` against open `dev`/`dev_tune`/`dev_v3_tune` in `leak_index.json`—distinct from **`0` sealed-data leakage**, since sealed holdouts are never read by builders and are verified independently), `37` `grader_coupling:` fingerprints, and `47` per-package regex/Vietnamese-literal downward ratchets (`13` `regex_calls`, `13` `regex_chars`, `11` `regex_branches`, `10` `vi_matcher_literals`), with **`0` file/function/complexity/duplication debt in `src/evidence_route/`**.

---

## 3. Execution Variants (`M`, `K`, `S`), Runtime Budgets & Governance

| Dimension | `M` (`OrchestratorEngine(variant="M")`) | `K` (`OrchestratorEngine(variant="K")`) | `S` (`SingleAgentRunner`) |
|---|---|---|---|
| **Routing / Planning** | `LLMRouter` (`routing/llm.py`) + `Decomposer` (`planning/decomposer.py`) producing acyclic `ExecutionPlan` (`ArgBinding` + `RuleStep`) | Deterministic `route_by_keywords` (`routing/keyword.py`) + `Decomposer` (deterministic fallback on offline/replay miss) | Single multi-turn LLM loop holding all 6 specialist MCP tool schemas (`SINGLE_AGENT_TOOL_SCHEMAS`), flat offline fallback on turn-0 `ReplayCacheMissError` |
| **Execution Topology** | 5-state machine (`route -> decompose -> delegate -> verify -> respond`), topological waves (`_topological_waves`), per-agent MCP allowlists | Same 5-state machine, wave execution, dataflow bindings, and per-agent MCP allowlists as `M` | Sequential multi-turn tool loop with Layer 1 `spotlight_tool_payload` and pre-trace/pre-turn `sanitize_receipt_subject` |
| **Step & Overflow Control** | `max_steps=8`; `_trim_subtasks` & `_sync_plan_subtasks` reserve `>= 1` slot per required specialist and propagate `omitted_receipts` -> `budget_exceeded` in `engine.py` | Same `max_steps=8`, slot reservation, and `omitted_receipts` overflow propagation | `max_steps=8`, `tool_timeout_ms=10_000`, `max_llm_calls_per_run=5`, `max_tokens_in=12_000`, `max_tokens_out=2_000` (replay hits recorded in trace without spending live token budget; exact final-turn completion permitted when `tool_calls == []`) |
| **Verification & Ablation** | Deterministic `rules` + `policy` + `verifier` + optional `GovernanceCoordinator`; supports 7 `AblationProfile` arms (`full`, `-dataflow`, `-calib`, `-policy`, `-verifier`, `-guard-dispatch`, `-guard-out`) | Same deterministic `rules` + `policy` + `verifier` + optional `GovernanceCoordinator` | Same downstream `evaluate_rules_and_verify` + optional `GovernanceCoordinator` |

### Governance, Reconciliation, FastAPI & Trace UI
- **Deterministic Reconciliation ([ADR-0001](adr/0001-v3.3-reconciliation-and-risk-governance.md)):** `reconciliation/rule.py` matches verified `VND` receipts against bank ledger entries over `T+0..T+3` days (`PAYMENT_METHOD_TO_LEDGER_CHANNEL`: `bank_transfer -> BankTransfer`, `e_wallet -> EWallet`, `card -> Card`) using a 2-tier precedence (explicit `reference_receipt_id` match first; unreferenced rows only on fallback—never cross-matching another receipt's reference), emitting `EV_CALC_recon_<hex24>`.
- **Risk-Based HitL Approval (`approval/`):** Under `ApprovalPolicy.standard()` (`amount_threshold_vnd = 100_000_000 VND`, plus `low_confidence_review`, `source_taint_detected`, `untrusted_metadata_directive`, `reconciliation_mismatch`), flagged runs pause at `status="pending_approval"` (`claims=[]`, `evidence=[]`, `field_regions={}`). `GovernanceCoordinator` strips flagged metadata directly on `ToolResult` and runs deterministic clean re-verification (`0` LLM calls) to build `SanitizedReleaseBundle` (`approvable=False` blocks approval with HTTP `409`). `HARD_ABSTAIN_REASONS` (`prompt_leak_blocked`, `guard_direct_override`, `max_steps_exceeded`, `out_of_scope`, `unattached_receipt_requested`, `cannot_certify_review_receipt`) hard-abstain without entering the queue.
- **Hash-Chained Audit Log (`audit/chain.py`):** Optional append-only JSONL (`audit_log_path` / `EVIDENCE_ROUTE_AUDIT_LOG_PATH`) linking `prev_hash -> entry_hash` (SHA-256 over canonical NFC bytes, `fsync`, secret & OCR key scrubbing, write-failure latch), verified on startup, at `GET /v1/audit/verify` (`404` when unconfigured), and via `python -m evidence_route.audit verify`.
- **FastAPI & CSP-Clean Trace UI (`api/`):** Defaults to `127.0.0.1:8080` (`EVIDENCE_ROUTE_HOST` / `EVIDENCE_ROUTE_PORT` allow host/port overrides for container runtimes, while local deployment policy and `compose.yaml` publish only host loopback `127.0.0.1:8080`), exposing `GET /`, `GET /health`, `GET /v1/demo/presets`, `POST /v1/query`, `GET /v1/traces/{trace_id}`, `GET /v1/traces/{trace_id}/evidence/{evidence_id}/crop`, `POST /v1/reconcile`, `GET /v1/approvals`, `GET /v1/approvals/{approval_id}`, `POST /v1/approvals/{approval_id}/decide`, and `GET /v1/audit/verify`. `GET /` serves `api/static/index.html` with `INDEX_CSP_HEADER` (`default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:`) and `X-Content-Type-Options: nosniff`; the modal renders `/crop` previews via CSP-clean data URLs.
- **Eviction-Safe Trace & Approval Metadata (`api/app.py`, `api/trace_store.py`, `approval/queue.py`):** `TraceStore` (`max_entries=256`, FIFO, mandatory scrubbing of `_FORBIDDEN_TRACE_KEYS` & env secrets) and `_pending_traces` (`max_pending = 1024`) are backed by atomic `(variant, states_visited)` capture at `api/app.py` so resolving an approval after double eviction restores the true `S`/`K`/`M` variant and state history. `InMemoryApprovalQueue` applies a decided-only FIFO cap (`maxlen=2048`), keeping `pending` approvals exempt from eviction with zero `approval -> orchestrator|receipt` imports.

---

## 4. Air-Gapped Local Subsystems (`v3.4` Receipt OCR & `v3.5` Hybrid Legal Retrieval)

### 4.1 `v3.4` Air-Gapped Vietnamese Receipt OCR & Polygon-Masked `/crop`
- **Modes & Configuration (`receipt/ocr_contracts.py`):** Defaults to `receipt_backend_mode="fixture_json"`. Opt-in `local_ocr` is configured via `EVIDENCE_ROUTE_RECEIPT_BACKEND_MODE`, `EVIDENCE_ROUTE_OCR_MODEL_DIR`, and `EVIDENCE_ROUTE_RECEIPT_IMAGES_DIR`.
- **Pinned Air-Gapped ONNX Bundle (`models/ppocr-v5-vi-onnx`, outside Git):**
  - Detector: `PP-OCRv5_mobile_det_infer.onnx` (`RapidOCR >=3.10.1,<3.11` with `use_det=True, use_cls=False, use_rec=False`).
  - Recognizer: `asternet.onnx` (`asterxlabs/asternet-vietnamese-ocr` @ `aec29ab0aaf26061e861cb4b3a301988744c5fa3`, direct `onnxruntime` CPU session, `intra_op=1, inter_op=1`) + `vocab.json` (`227` classes covering all `67` Vietnamese diacritic characters).
  - Integrity: All 3 artifacts are SHA-256 pinned in `DEFAULT_PINNED_PPOCR_V5_MODEL` and verified with pure-Python protobuf inspection (`verify_onnx_proto`) rejecting unpinned external tensors before session init.
- **Grounding, Taint Isolation & Confinement (`receipt/{ocr_grounding,ocr_pipeline,verify}.py`):**
  - `^r[0-9]{4}$` attachment lock (`LocalOcrReceiptBackend` defaults to fail-closed `allowed_ids=frozenset()`) and explicit `images_root` symlink/ELOOP/parent confinement (`B28`).
  - Two-column rows merge horizontally (`row_merge_y_ratio=0.55`) into `internal_ocr_text` for `vireceipt.verify.verify_receipt` and `check_receipt_ocr_fields`, then discard `internal_ocr_text` before returning `ToolResult` (`OcrPageTranscript` enforces `redacted=True` in `repr`/`str`; `review` status is preserved without exposing raw `ocr_text`).
  - Pre-sanitize Layer-0 taint scanning records every tainted word/line/footer or truncated-directive field in `forbidden_boxes`; value-only `ReceiptFieldRegion` (`page=1`, 4 distinct non-self-intersecting vertices, positive shoelace area, clamped `bbox`, bound 1-1 to `EV_REC_<rid>_<field_name>` across `8` canonical fields, `min_numeric_confidence=0.85`, `min_text_confidence=0.70`) is suppressed if its padded `bbox` intersects any `forbidden_box` or merges non-value text.
- **Polygon-Masked `/crop` (`api/evidence_crop.py`, `receipt/ocr_pipeline.py`):** Verifies `sha256(image_bytes) == region.image_sha256`, applies `ImageOps.exif_transpose`, masks pixels outside `region.polygon` to `#F3F4F6` *before* cropping `bbox ± 2px`, strips PNG metadata, and serves `200 image/png` (`Cache-Control: no-store`, `X-Content-Type-Options: nosniff`); returns `404` on unknown trace/region or `fixture_json`, and `409` on non-`answered` status or TOCTOU image change. `MCPToolPool._effective_replay_version` hashes live image bytes per call in `local_ocr`.

### 4.2 `v3.5` Local Hybrid Legal Retrieval (`BM25 + Multilingual-E5-Small ONNX RRF`)
- **Modes & Locks (`legal/vector_contracts.py`, `orchestrator/runtime.py`, `mcp_servers/legal.py`):** Defaults to `legal_retrieval_mode="bm25"` (preserving byte-exact `G1`/`G2`). Opt-in `"vector"` or `"hybrid"` (`EVIDENCE_ROUTE_LEGAL_RETRIEVAL_MODE`, `EVIDENCE_ROUTE_EMBED_MODEL_DIR`, `--retrieval-mode`) is strictly local and rejected when an HTTP backend is configured—via `TRUST_LAYER_RAG_URL` in the in-process runtime (`orchestrator/runtime.py`, live mode) or via `EVIDENCE_ROUTE_LEGAL_URL` / `--base-url` in the standalone stdio MCP server (`mcp_servers/legal.py`).
- **Pinned ONNX Embedder & Committed Snapshot (`legal/{onnx_inspect,embedder,vector_index}.py`):**
  - Model (`models/multilingual-e5-small-onnx`, outside Git): `intfloat/multilingual-e5-small` (`model_revision=614241f622f53c4eeff9890bdc4f31cfecc418b3`, `dim=384`, `max_length=512`, idempotent `"query: "` / `"passage: "` prefixes, pure-Python protobuf external-shard scanner `onnx_inspect.py`, lazy `onnxruntime` CPU init under `Lock`).
  - Snapshot: `data/replay/legal_vectors.npz` (`376 × 384`, `<f4`, L2-normalized, `allow_pickle=False`) + `data/replay/legal_vectors.meta.json` verifying `EmbedderFingerprint`, `corpus_sha256`, `ev_rag_ids_sha256`, `embeddings_npy_sha256`, and `archive_sha256` without requiring model weights in CI.
- **Hybrid RRF, OOS Gate, Companion Pinning & Cache Key (`legal/{retrieval,hybrid,vector_index}.py`):**
  - Query-level homograph-safe OOS gate (`is_unanchored_out_of_scope_domain`) applies to `vector`/`hybrid` retrieval (`legal/retrieval.py` bypasses it in default `bm25` mode), blocking unanchored VAT/CIT/interest queries before candidate scoring while preserving statutory `V76`/`L91` homographs (`"thuê"`, `"vật lý"`).
  - RRF (`HybridRetrievalConfig`: `rrf_k=60`, `bm25_weight=1.0`, `vector_weight=1.0`, `candidate_pool_size=20`, `min_vector_score=0.805`, `min_vector_dense_rescue=0.850`, `min_bm25_lexical_support=0.22`, `min_vector_margin_over_median=0.060`, `doc_conflict_penalty=0.08`, `article_conflict_penalty=0.05`).
  - Directed intra-article companion pinning (`pin_intra_article_companions`) preserves coupled clauses in `top_k >= 2` (`L91 Điều 8 k4 <-> k5`, `V76 Điều 26 k1 <-> k3`), while `rules/dpl_penalty.py` enforces both `k4` and `k5` (`missing_statutory_clause_mismatch`).
  - Cache descriptor keeps `"bm25:default"` for default BM25 and encodes non-default `min_score` losslessly via `float(min_s).hex()` (`B13`).

---

## 5. v3.6 Cross-Layer Hardening Matrix (`B01–B09, B12–B13, B20, B22–B33`)

> Prior deep-audit items `B10, B11, B14, B34, B35` landed before v3.6 (`52424ca`: `tools/check.ps1`, unwaived `240/240 G2`, `G1` population guard, spec/dead-code cleanup); `B15–B19` were workflow/playbook items; `B21` was left out of v3.6 to keep `S` prompt/G2 replay keys frozen.

| ID | Failure Stage / Risk Closed | Owning Module(s) |
|---|---|---|
| **B01** | `evidence_pool_dedup`: stop hiding conflicting `EvidenceItem` payloads sharing an `evidence_id` before `verifier` | `orchestrator/verify_pipeline.py` |
| **B02** | `verifier_rule_attribution`: forbid `fact` claims citing `EV_CALC_*`/`rules`; bind `derived` claims to `expected_tool`, `any(e.value is not None)`, and required specialist set | `orchestrator/verifier.py` |
| **B03** | `rule_statutory_clause_binding`: require every applicable `V76 Điều 26` clause (`missing_statutory_clause_mismatch`) | `rules/ewallet.py` |
| **B04** | `rule_operand_provenance`: require verified `EV_REC_<rid>_total` (`Decimal`, `VND`) matching `rec.data["total"]` (or nested `rec.data["receipt"]["total"]`) when present and non-null | `rules/{receipt_helpers,ewallet}.py` |
| **B05** | `bi_null_amount_normalization`: require `coverage_confirmed is True`, non-null `Decimal` amounts, and `value == 0` for `known_zero` (blocking fake `0 VND` claims across aggregate/change/breakdown) | `bi/normalize.py`, `rules/claims.py` |
| **B06** | `bi_operand_mismatch`: lock `dpl_penalty` BI scope to `metric_id="Revenue"`, `unit="VND"`, `scale=0` (`int`), and `VND` evidence items | `rules/dpl_penalty.py` |
| **B07** | `premise_signed_amount_parsing`: preserve attached minus signs (`"-40 triệu"`, quoted/parenthesized) without matching sentence dashes `" - 40 triệu"` | `planning/{premise_patterns,premises}.py` |
| **B08** | `attached_receipt_tax_oos_routing`: reject out-of-scope VAT deductibility queries even with valid attached `^r[0-9]{4}$` while preserving receipt `vat` lookups, BI queries, and `360/360 G1` | `routing/oos.py`, `planning/premises.py` |
| **B09** | `single_agent_receipt_subject`: run `sanitize_receipt_subject` before trace recording and next-turn LLM serialization in `S` | `orchestrator/single_agent.py` |
| **B12** | `eval_value_matcher_precision`: close 3 grader false-positive classes (`known_zero` numeric guard, word-boundary `_TOKEN_SYNONYMS` preserving Vietnamese fractions & symbols, `ratio` currency/unit rejection) | `eval/grade/values.py` |
| **B13** | `retrieval_cache_key_collision`: replace 6-decimal rounding with lossless `float(min_s).hex()` (finite check, `"bm25:default"` preserved) | `legal/vector_index.py` |
| **B20** | `anthropic_open_schema_bloat`: `strip_schema_titles` (preserving `"title"` inside `"properties"`) + compact `(",", ":")` serialization on Anthropic open-schema payloads (`DraftExecutionPlan`), keeping closed-schema & `240/240 G2` keys intact | `llm/{base,anthropic}.py` |
| **B22** | `repeated_yaml_schema_parse`: `@lru_cache` by YAML content for `load_runtime_budgets()` and `@lru_cache(maxsize=16)` + `deepcopy` for `model_json_schema()` | `orchestrator/runtime.py`, `llm/base.py` |
| **B23** | `ocr_eval_double_read`: pass `staged_entry=raw` into `backend.get_receipt` to eliminate duplicate disk reads | `scripts/v34_ocr_eval.py` |
| **B24** | `single_agent_runtime_ceilings`: enforce cumulative `max_llm_calls_per_run=5`, `max_tokens_in=12_000`, `max_tokens_out=2_000` (exempting cache hits from live token spend, permitting exact final-turn stop) | `orchestrator/{runtime,single_agent}.py` |
| **B25** | `plan_receipt_overflow`: reserve `max_steps=8` specialist slots in `decomposer.py` and propagate `omitted_receipts` to `budget_exceeded` in `engine.py` | `planning/{models,decomposer}.py`, `orchestrator/engine.py` |
| **B26** | `offline_replay_error_classification`: narrow `is_replay_miss_error` to typed `ReplayCacheMissError` (defined in `shared/json_utils.py`, re-exported by `llm/base.py`) so `IndexError`/`KeyError` are never swallowed | `shared/json_utils.py`, `llm/base.py` |
| **B27** | `sync_tool_timeout_starvation`: offload synchronous in-process tool handlers via `asyncio.to_thread` | `orchestrator/mcp_pool.py` |
| **B28** | `live_image_path_confinement`: thread explicit `images_root` from `mcp_servers/receipt.py` into `receipt/verify.py`, fail-closed on missing root, symlinks/ELOOP, or parent escape | `mcp_servers/receipt.py`, `receipt/verify.py` |
| **B29** | `replay_store_scrub_parity`: unify tool/direct replay writes onto `scrub_replay_payload` | `llm/replay.py` |
| **B30** | `replay_partial_write`: write replay JSON atomically via `atomic_write_bytes` (same-dir temp + `fsync` + `os.replace`) | `shared/json_utils.py`, `llm/replay.py` |
| **B31** | `approval_eviction_metadata_loss`: atomically capture `(variant, states_visited)` in `api/app.py` across `TraceStore` (`256`) & `_pending_traces` (`1024`) eviction; cap decided-only records (`maxlen=2048`, never evicting `pending`) | `api/{app,schemas}.py`, `approval/{models,queue}.py` |
| **B32** | *Deferred / Single-Process Boundary:* `AppendOnlyAuditLogger` serializes multi-thread writes within one instance via `self._lock` (requiring one writer instance per audit file); cross-process multi-worker file locking is outside v3.6 single-process scope | `audit/chain.py` *(documented boundary)* |
| **B33** | `caller_decimal_context_drift`: isolate covered monetary summation/formatting/comparisons in `exact_decimal_context(38)` (`decimal.Context` isolated traps/Emax/rounding) and direct `copy_abs() <= Decimal("1e18")` checks | `shared/json_utils.py`, `rules/{common,ewallet,dpl_penalty}.py`, `approval/queue.py`, `api/schemas.py` |

---

## 6. Verification & Offline Reproduction Commands (`$0.00` API)

All commands target **Windows PowerShell 5.1** (never use POSIX double-ampersand chaining; chain with `; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }`).

```powershell
# 1. Environment sync (Python 3.12 + dev dependencies)
uv sync --python 3.12 --dev

# 2. Unified check gates (Fast | Standard | Full)
# Fast:     ruff format/check, anchored quality_gates, non-slow pytest, dev G1
# Standard: + pyright, leak_index, unanchored quality_gates, commit diff <= 500L,
#           legal/OCR ONNX snapshot --verify-committed, full pytest, all G1 + G4
# Full:     + unwaived 240/240 G2 local replay (0 misses)
powershell -ExecutionPolicy Bypass -File tools/check.ps1 -Mode Fast
powershell -ExecutionPolicy Bypass -File tools/check.ps1 -Mode Standard
powershell -ExecutionPolicy Bypass -File tools/check.ps1 -Mode Full

# 3. Standalone Golden, Snapshot & Audit Verification ($0.00 API)
uv run --python 3.12 python scripts/golden_check.py --verify --allow-diff tests/golden/allow_diff.json
uv run --python 3.12 python scripts/grade_golden.py --verify
uv run --python 3.12 python scripts/replay_check.py --verify `
    --allow-output-diff tests/golden/g2_allow_diff.json `
    --expected-outputs tests/golden/g2_unwaived_bd82356.json
uv run --python 3.12 python scripts/build_legal_vectors.py --verify-committed
uv run --python 3.12 python scripts/build_receipt_ocr_fixtures.py --verify-committed
uv run --python 3.12 python -m eval.datasets.schema eval/datasets/dev.jsonl
uv run --python 3.12 python -m evidence_route.audit verify "path/to/audit.jsonl"

# 4. Offline Local Subsystem Benchmarks ($0.00 API)
uv run --python 3.12 python scripts/v34_ocr_eval.py --mode precomputed --require-complete
uv run --python 3.12 python scripts/v35_hybrid_eval.py --skip-benchmark `
    --dataset dev_v3_check --replay-root "path/to/replay_root" --require-complete --aggregate-only
```
