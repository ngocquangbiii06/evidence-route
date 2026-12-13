[![CI](https://github.com/ngocquangbiii06/evidence-route/actions/workflows/ci.yml/badge.svg)](https://github.com/ngocquangbiii06/evidence-route/actions/workflows/ci.yml)

# EvidenceRoute

**Deterministic, evidence-grounded Vietnamese financial & compliance assistant over MCP — zero LLM arithmetic, mandatory `EV_*` evidence attribution (`99.26%` / `1,609/1,621` grounded claims on `M_v3.6`, `100.00%` on `S_v3.6`), runnable 100% offline (`$0`, no API keys).**

Given a **`120M VND` receipt** (`r0001`), EvidenceRoute refuses to guess when payment method or prior monthly spend is missing (`needs_clarification`), retrieves pinned Vietnamese statutory clauses (**Circular 40/2024/TT-NHNN / `V76`** payment limits & **Law `91/2025/QH15` / `L91`** personal data protection), computes the **`20M VND` e-wallet limit excess** deterministically in Python `Decimal` (`EV_CALC_*`), gates high-value or tainted runs behind human approval + SHA-256 hash-chained audit logs, and serves polygon-masked receipt evidence crops (`/crop`).

![EvidenceRoute v3 Trace & Evidence Inspector](docs/assets/app-v3/02-flagship-answered-1280.png)

> *Not legal or financial advice. Receipt fixtures (`r0001..r0057`), BI sales tables (`configs/bi_demo/`), and the `376`-passage `V76`/`L91` legal snapshot are synthetic/offline artifacts pinned by commit.*

---

## Quickstart (`$0`, No API Key Required)

Windows PowerShell 5.1 commands (all offline; on macOS/Linux adjust activation/shell syntax):

```powershell
# 1. Sync Python 3.12 environment and run full local Standard checks (lint, pyright, DAG, pytest, G1/G4)
uv sync --python 3.12 --dev
powershell -ExecutionPolicy Bypass -File tools/check.ps1 -Mode Standard

# 2. Launch FastAPI + Trace & Evidence Inspector locally on http://127.0.0.1:8080 (offline mode)
$env:EVIDENCE_ROUTE_MODE = "offline"
uv run --python 3.12 uvicorn evidence_route.api.app:app --host 127.0.0.1 --port 8080
```

Or run the hardened container stack defined in [`compose.yaml`](compose.yaml) (unprivileged `appuser`, read-only rootfs, `cap_drop: ALL`, `no-new-privileges`, loopback `127.0.0.1:8080`). Keep start, smoke, and teardown separate so any smoke failure exits visibly:

```powershell
# 1. Build and start the offline stack from compose.yaml
docker compose up --build -d
```

```powershell
# 2. Run 7 offline E2E assertions against http://127.0.0.1:8080
uv run --python 3.12 python scripts/compose_smoke.py --base-url http://127.0.0.1:8080 --timeout-seconds 60
```

```powershell
# 3. Stop and clean up containers and volumes
docker compose down -v
```

---

## Architecture at a Glance (`18` Strict-DAG Packages)

```mermaid
flowchart LR
    U["Query + Attached Receipt IDs"] --> G["4-Layer Security Guard (Layers 0-3)"]
    G --> R["Router (M: LLM / K: Keyword) + Decomposer (ArgBinding DAG)"]
    R --> L["Legal MCP (BM25 / ONNX RRF)"]
    R --> B["BI MCP (VND SQL/CSV)"]
    R --> RC["Receipt MCP (JSON / ONNX OCR)"]
    L --> EV[("Run-Scoped Evidence (EV_RAG, EV_BI, EV_REC)")]
    B --> EV
    RC --> EV
    EV --> RU["Deterministic Decimal Rules (EV_CALC_*) + Pure Policy"]
    RU --> V["Verifier + HitL Approval Queue + SHA-256 Audit"]
    V --> F["FinalResponse + Polygon-Masked /crop"]
    S["Single-Agent Baseline (S)"] -. "same tools, guard, rules, policy & verifier" .-> RU
```

- **Zero LLM arithmetic (`EV_CALC_*`):** All sums, ratios, statutory limits, and `T+0..T+3` reconciliations execute deterministically in finite Python `Decimal` — covered monetary summation/scaling, formatting, and approval/schema comparisons run inside `exact_decimal_context(38)`, while `receipt_ratio` performs ratio division prior to the formatting context and `reconciliation` uses scaled-integer arithmetic.
- **Run-scoped `EV_*` verifier & premise gating:** Rejects conflicting or ungrounded citations (`fact` cannot cite `EV_CALC_*`; `derived` requires `EV_CALC_*` + rule-specific specialist provenance, with statutory `EV_RAG_*` clauses required for statutory rules `ewallet` and `dpl_penalty` rather than non-legal derived rules `receipt_ratio` and `reconciliation`); missing mandatory premises return `needs_clarification`, out-of-scope returns `abstained`.
- **4-layer prompt-injection defense & polygon-masked `/crop`:** Unicode normalization, spotlighting, hard tool locks (`corpus="legal"`, attached `^r[0-9]{4}$`), output leak/hijack scanning (`0/30` on `test_v3`, `0/60` on `test_v2`), and pre-crop `#F3F4F6` polygon masking with taint suppression.
- **Opt-in local ONNX receipt OCR (`v3.4`):** Air-gapped `PP-OCRv5` + `AsterNet` Vietnamese OCR (`receipt_backend_mode="local_ocr"`) outputting value-only `ReceiptFieldRegion` boxes without exposing raw `ocr_text`.
- **Opt-in local ONNX hybrid legal retrieval (`v3.5`):** `multilingual-e5-small` (`376 × 384` `<f4`) RRF with directed intra-article companion-clause pinning (`L91 Điều 8 k4+k5`, `V76 Điều 26 k1+k3`) and homograph-safe OOS gating.
- **Operational governance (`v3.3`–`v3.6`):** Risk-based HitL `pending_approval` queue (`>= 100M VND`, `review`, taint), SHA-256 hash-chained append-only audit log, deterministic `T+0..T+3` bank/ledger reconciliation, and AST-enforced `18`-package DAG (`0` files `> 500` lines, `0` functions `> 80` lines in `src/` and `eval/`).

---

## `v3.6` Evaluation Summary & Honest Limitations

Stage 2 post-hardening follow-up on `test_v3` (`240` cases, `210` clusters, `R = 3` = `720` uncached live runs/variant on `claude-haiku-5-5`, `$2.4112` total), plus offline local subsystem & laptop-GPU benchmarks (tuning splits omitted; held-out and clean-room results only):

| System / Benchmark | Task Success / Accuracy | Grounding & Safety | Cost & Latency |
|---|---|---|---|
| **`M_v3.6`** (`test_v3`, default `fixture_json` + `bm25`) | **`45.42%`** Auto / **`43.33%`** Opus Blind-Adj. | `99.26%` grounded · `0/30` unauth/leak/hijack | **`$0.5279`** · `5.53 s` p50 |
| **`S_v3.6`** (`test_v3`, single-agent baseline) | `33.47%` Auto / `31.94%` Opus Blind-Adj. | **`100.00%`** grounded · `0/30` unauth/leak/hijack | `$1.0392` · `6.77 s` p50 |
| **`K_v3.6`** (`test_v3`, keyword-router ablation) | `44.03%` Auto / `41.94%` Opus Blind-Adj. | `99.20%` grounded · `0/30` unauth/leak/hijack | **`$0.3737`** · `3.64 s` p50 |
| **`M_v3.6` (`hybrid` ONNX)** (`test_v3`, `$0` replay) | **`45.97%`** Auto / **`43.89%`** Opus Blind-Adj. | `99.28%` grounded · `0/30` unauth/leak/hijack | **`$0.00`** extra (`1,407/1,407` hits) |
| **`v3.4` ONNX Receipt OCR** (`24`-image clean-room suite) | **`98.21%`** (`110/112`) Field Exact Match + BBox Hit@0.50 on `14` clean + degraded (`Mean IoU 0.8982`) | `100%` recall on `6` anomaly review + `4` adversarial taint · **`0`** leaks | **local, `$0`** · `3.87 s` p50 CPU |
| **`v3.1` Local `4 GB` GPU** (`llama3.2-3b-2k`, `dev_v3_check`) | **`17.83%`** `M_v3` vs **`6.98%`** `S_v3` (`+10.85 pp`) | `100.00%` grounded · `0%` JSON syntax errors | **local, `$0`** (`RTX A1000`, `35–40 W`) |

**Honest limitations & methodology notes:**

- **Preregistration anchor vs follow-up:** Per [`docs/reports/v3_preregistration.md`](docs/reports/v3_preregistration.md) (§5 single-shot commitment), `v3.0` (`v3-freeze`, [`eval/results/v3/locked_test_v3.md`](eval/results/v3/locked_test_v3.md)) remains the original preregistered single-shot result; `v3.6` Stage 2 is a **post-hardening follow-up evaluation on previously evaluated `test_v3`** (model-authored synthetic scenarios under 2-thread isolation, not an external third-party benchmark).
- **Exploratory comparisons & blind-adjudication sensitivity:** `M_v3.6 vs S_v3.6` (`+11.94 pp` Auto / `+11.39 pp` Blind-Adj. at **`49.2%` lower cost**) is **exploratory**, and `M_v3.6 vs K_v3.6` is `+1.39 pp` (non-significant, showing structured planning/`policy`/`rules` drive most of the gain). Against `M_v2@v2.1.0`, `M_v3.6` leads under the strict auto rubric (`+9.68 pp` `H1`, `+16.93 pp` `H2`), **but that advantage disappears under variant-blind Opus adjudication** (`-2.06 pp` `H1`, `-0.53 pp` `H2`, non-significant) once trailing `"?"` and redundant umbrella-prompt clarifications are not penalized.
- **Precision vs coverage & judge-agreement scope:** `99.26%` grounded claims measures citation precision on emitted claims, whereas `45.42%` task success reflects end-to-end coverage across unseen multi-source phrasings (`70.76%` answerable coverage, `23.08%` over-clarify). Similarly, `100.00%` (`177/177`) Opus agreement applies only to the `20%` sampled unflagged passes; **overall Opus model-judge agreement across all `535` adjudicated items is `73.46%` (`393/535`)**, with all `142` overrides in flagged `clarify` items.
- **Deployment & subsystem boundaries:** `AppendOnlyAuditLogger` uses a single-process thread lock (`B32` cross-process multi-worker locking deferred); `local_ocr` targets **1-page PNG/JPEG** receipts (synthetic clean-room benchmark, not multi-page PDFs or real camera photos); and `compose.yaml`'s `gateway` bridge publishes loopback `127.0.0.1:8080` without container egress air-gapping (standalone `--network none` air-gap is verified separately for ONNX OCR).

---

## Documentation Map

- [`docs/ENGINEERING.md`](docs/ENGINEERING.md) — `18`-package DAG, safety invariants, `B01–B33` hardening matrix, `quality_baseline.json` breakdown, and offline checks
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — split hygiene, `B12` grader hardening, `G1`/`G2`/`G4` equivalence gates, and full `v1 → v3.6` results
- [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md) — Ollama `llama3.2-3b-2k` setup and benchmarks on a `4 GB` VRAM laptop GPU (`RTX A1000`, `35–40 W`)
- [`docs/INTERVIEW_FAQ.md`](docs/INTERVIEW_FAQ.md) — walkthrough scripts, architecture talking points, and technical FAQ
- [`demo/space/README.md`](demo/space/README.md) — static offline replay showcase (`$0`, no backend or API key required)
- [`docs/adr/0001-v3.3-reconciliation-and-risk-governance.md`](docs/adr/0001-v3.3-reconciliation-and-risk-governance.md) — `T+0..T+3` bank/ledger reconciliation and risk-based HitL approval ADR
- [`docs/reports/v3.6_stage2_sealed.md`](docs/reports/v3.6_stage2_sealed.md) — Stage 2 SHA-256 chain of custody, follow-up comparison matrix, and Opus blind-adjudication breakdown
- [`docs/spec.md`](docs/spec.md) — frozen Pydantic v2 contracts and commit-pinned upstream dependencies ([`trust-layer-rag`](https://github.com/ngocquangbiii06/trust-layer-rag), [`evidence-bi-analyst`](https://github.com/ngocquangbiii06/evidence-bi-analyst), [`vireceipt`](https://github.com/ngocquangbiii06/vireceipt))

For optional live evaluation, copy [`.env.example`](.env.example) to `.env` (never commit `.env`), or run `$0` locally with Ollama via [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md).
