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

This directory packages a self-contained, zero-backend **Hugging Face Static Space** (`sdk: static`) that lets reviewers walk through verified synthetic EvidenceRoute traces directly in the browser—with `$0` API spend, zero hosted servers, and zero server attack surface.

> **Why Static Replay instead of a shared cloud backend?**
> EvidenceRoute's local UI enforces a *"data stays on your machine"* architecture (`127.0.0.1:8080`, offline replay default, air-gapped ONNX models). Packaging curated synthetic replays as a static site preserves that privacy guarantee online while still letting reviewers inspect deterministic `Decimal` calculations (`EV_CALC_*`), polygon-masked `#F3F4F6` receipt crops, 2-tier `T+0..T+3` reconciliation, Human-in-the-Loop (`pending_approval`) governance, and SHA-256 hash-chained audit logs.

## What You Can Inspect Here

1. **120M VND E-Wallet Monthly Cap (`V76` Art. 26 k1+k3 + `r0001`):** Deterministic `Decimal` waterfall (`0 + 120M` vs `100M` cap = `+20M VND` excess, `EV_CALC_*`), statutory Vietnamese citations (`EV_RAG_*`), and interactive `#F3F4F6` polygon-masked receipt crop inspection.
2. **Missing Premise Gate (`needs_clarification`):** Fail-closed `policy/` gating when payment method, merchant-contract exemption, and prior monthly spend are omitted—plus one-click premise completion into Scenario 1.
3. **Bank-Receipt Reconciliation `T+0..T+3` & HitL Approval (`ADR-0001` + `v3.3`):** 2-tier matching (`r0038` `48,000,000 VND` vs `LED_20260121_002` `47,950,000 VND`, `delta = 50,000 VND`), withheld `pending_approval` state (`claims=[]`, `evidence=[]`), interactive **Approve / Reject** release toggle, and live canonical SHA-256 `AuditEntry` verification (including a 1-byte tamper detector).
4. **Adversarial Prompt-Injection Defense (4 Layers + `metadata_guard`):** Synthetic poisoned receipt `r0026` (`seller_name` Vietnamese paraphrase override + `items[0].name` delimiter break + base64 `ocr_text` payload) intercepted with `0` unauthorized tools, `0` prompt leaks, `0` hijacks, and a permanently sealed `HTTP 404` tainted crop region.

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
# Offline replay mode (read-only container, loopback 127.0.0.1:8080, $0 API)
docker compose up --build
```

Then open `http://127.0.0.1:8080`. See [`compose.yaml`](../../compose.yaml) and the technical dossiers for full setup:

- [Engineering & Hardening Dossier](../../docs/ENGINEERING.md)
- [Evaluation & Reproducibility Dossier](../../docs/EVALUATION.md)
- [Technical & BFSI Interview Ownership Guide](../../docs/INTERVIEW_FAQ.md)
- [Local 4 GB VRAM Ollama Guide](../../docs/LOCAL_MODELS.md)
