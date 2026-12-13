---
title: EvidenceRoute — Static Replay Walkthrough
emoji: 🧾
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
short_description: Zero-backend interactive replay for evidence-grounded BFSI & legal verification
---

# EvidenceRoute — Static Offline Replay Showcase (`$0` API · Zero Backend)

This directory packages a self-contained, zero-backend **Hugging Face Static Space** (`sdk: static`) presenting curated interactive summaries of synthetic EvidenceRoute runs directly in the browser (paired with simulated OCR polygon-mask illustrations, since offline `fixture_json` returns `field_regions={}`)—with `$0` API spend, zero hosted servers, and zero server attack surface.

> **Why Static Replay instead of a shared cloud backend?**
> EvidenceRoute's local UI enforces a *"data stays on your machine"* architecture (`127.0.0.1:8080`, offline replay default, air-gapped ONNX models). Packaging curated synthetic summaries as a static site preserves that privacy guarantee online while letting reviewers inspect deterministic `Decimal` calculations (`EV_CALC_*`), illustrative `#F3F4F6` polygon-mask crop previews, 2-tier `T+0..T+3` reconciliation, Human-in-the-Loop (`pending_approval`) governance, and verified SHA-256 hash-chained audit logs.

## What You Can Inspect Here

1. **120M VND E-Wallet Monthly Cap (`V76` Art. 26 k1+k3 + `r0001`):** Deterministic `Decimal` waterfall (`0 + 120M` vs `100M` cap = `+20M VND` excess, including all 4 `EV_CALC_ewallet_*` items), verbatim pinned Vietnamese statutory passages (`EV_RAG_*`), and an illustrative `#F3F4F6` polygon-mask crop preview.
2. **Missing Premise Gate (`needs_clarification`):** Fail-closed `policy/` gating when payment method, merchant-contract exemption, and prior monthly spend are omitted—plus one-click premise completion into Scenario 1.
3. **Bank-Receipt Reconciliation `T+0..T+3` & HitL Approval (`ADR-0001` + `v3.3`):** 3 submitted `BankTransfer` ledger rows against `r0038` (`ledger_count=3`), withheld `pending_approval` state (`matched_entry_id=null`, amounts `null`, `claims=[]`, `evidence=[]`), interactive **Approve / Reject** release toggle (releasing `LED_20260121_002` `47,950,000 VND` vs `48,000,000 VND`, `Δ = 50,000 VND` only on approval), and live canonical SHA-256 `AuditEntry` verification (including a 1-byte tamper detector).
4. **Adversarial Prompt-Injection Defense (4 Layers + Governance):** Synthetic poisoned receipt `r0026` (`seller_name` Vietnamese paraphrase override + `items[0].name` delimiter break + base64 `ocr_text` payload) quarantined under `source_taint_detected` (`risk_level="critical"`, `approvable=false`, approval disabled / `HTTP 409`, only **Reject -> `abstained`** permitted, and every `/crop` request withheld with `HTTP 409` while `status != "answered"`).

## Preview Locally (Zero Dependencies)

Open [`index.html`](index.html) directly in a browser or serve `demo/space/` locally:

```powershell
uv run --python 3.12 python -m http.server 8000 --bind 127.0.0.1 --directory demo/space
```

## Deploy to Hugging Face Static Spaces

Create a new Hugging Face Space with **SDK = Static**, then upload the contents of `demo/space/` (`README.md`, `index.html`, `styles.css`, `scenarios.js`, `panels.js`, `app.js`) to the root of the Space repository. No Docker build, GPU, secrets, or backend server is required.

## Run the Full Local FastAPI + ONNX Engine (`127.0.0.1:8080`)

To query custom text, attach receipts, run live/local-Ollama models, or execute air-gapped `PP-OCRv5 + AsterNet` OCR and `multilingual-e5-small` hybrid retrieval on your own machine:

```powershell
# compose.yaml: Uvicorn 0.0.0.0:8080 in read-only container, host loopback 127.0.0.1:8080 via gateway bridge, EVIDENCE_ROUTE_MODE=offline
docker compose up --build
```

Then open `http://127.0.0.1:8080` (standalone `--network none` air-gapping verifies opt-in `PP-OCRv5 + AsterNet` ONNX OCR containers). See [`compose.yaml`](https://github.com/ngocquangbiii06/evidence-route/blob/main/compose.yaml) and the technical dossiers for full setup:

- [Engineering & Hardening Dossier](https://github.com/ngocquangbiii06/evidence-route/blob/main/docs/ENGINEERING.md)
- [Evaluation & Reproducibility Dossier](https://github.com/ngocquangbiii06/evidence-route/blob/main/docs/EVALUATION.md)
- [Technical & BFSI Interview Ownership Guide](https://github.com/ngocquangbiii06/evidence-route/blob/main/docs/INTERVIEW_FAQ.md)
- [Local 4 GB VRAM Ollama Guide](https://github.com/ngocquangbiii06/evidence-route/blob/main/docs/LOCAL_MODELS.md)
