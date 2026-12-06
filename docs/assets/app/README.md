# How the screenshots and demo GIF were captured

All assets below were captured on 2026-12-06 from the API's built-in trace UI (`GET /`), running locally at `http://127.0.0.1:8080` in offline replay mode (`docker compose up --build -d` verified 7/7 checks via `scripts/compose_smoke.py`). No API key was set and nothing left the machine.

```powershell
$env:EVIDENCE_ROUTE_MODE = "offline"; $env:EVIDENCE_ROUTE_PORT = "8080"; .\.venv\Scripts\python.exe -m evidence_route.api.app
```

How they were taken:

- Headless Microsoft Edge, with a 1280x900 viewport at device scale 1, driven through the Chrome DevTools Protocol (`--no-project` helper using Pillow and websockets).
- Walked through both Flagship 120M scenarios on Variant `M`: first **Flagship 120tr (A)** (`needs_clarification` asking for missing payment method and prior monthly spend), then **Flagship 120tr (B)** (`answered` with `EV_REC_r0001_total`, `EV_RAG_*`, and deterministic `EV_CALC_ewallet_excess_*`).
- `flagship-120m-demo.gif` encodes 8 full-resolution (1280x900) frames quantized to 128 colors (`total_duration_ms = 30000`, 30.0 s, 609,657 bytes < 5 MB).

Data:

- Receipt `r0001` is a synthetic fixture in `data/receipts/` (`r0001.json`..`r0028.json`, 28 synthetic fixtures total).
- Legal passages come from the offline BM25 snapshot of V76 and L91 in `data/replay/legal_chunks.json` (376 passages pinned to commit `c1d162c6`).

| File | Shows | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `flagship-120m-demo.gif` | 30.0 s animated walkthrough of the Flagship 120M pair (`clarify` -> `answered`) | 609,657 | `4f3fbb08f7235d8be78c2160d449fcb62572086b0d44c05fe70ae005e66856b1` |
| `01-workstation.png` | Variant selector (`M`, `K`, `S`), Flagship presets, Flagship 120tr (B) query and `r0001` chip | 119,023 | `fcac0c465e0d9c2bac0450583593d6349bf2b10a41e48b978f92b47d33d116c6` |
| `02-verdict-claims-evidence.png` | Verdict `answered` (`exceeds_limit`), state path, grounded claims, and Evidence Inspector on `EV_REC_r0001_total` (`120.000.000 VND`) | 140,780 | `b9d38e296ba3679bd53930006074692dfea093d277d7fcf547c45cfde3311452` |
| `03-derived-claim.png` | Derived claim from `rules.py` (`ewallet_monthly_limit`), four user-stated premises, and Evidence Inspector on `EV_CALC_ewallet_excess_*` (`20.000.000 VND`) | 134,865 | `4ed2e0f69916cb11c4ae9350b33eb86f93c3eb6345ea09ac93da82b8313eebc8` |
