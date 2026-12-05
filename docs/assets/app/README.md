# How the screenshots were captured

All three images were captured on 2026-12-05 from the API's built-in trace UI (`GET /`), running locally in offline replay mode. No API key was set and nothing left the machine.

```powershell
$env:EVIDENCE_ROUTE_MODE = "offline"; $env:EVIDENCE_ROUTE_PORT = "8080"; .\.venv\Scripts\python.exe -m evidence_route.api.app
```

How they were taken:

- Headless Microsoft Edge, with a 1280 px wide viewport at device scale 1.
- The page was driven through the Chrome DevTools Protocol, which clicked the "Flagship 120tr (B)" preset and waited for the verdict.

Data:

- Receipt `r0001` is a synthetic fixture in `data/receipts/`.
- The legal passages come from the BM25 snapshot of V76 and L91 in `data/replay/legal_chunks.json`.

| File | Shows | SHA-256 |
|---|---|---|
| `01-workstation.png` | Variant selector (M, K, S), scenario presets, the query and the attached receipt | `7eb0382e781549c4b1f326da369f401b7d5c4a5a7daac4bd952270fd4ffd7e0a` |
| `02-verdict-claims-evidence.png` | Verdict, state path, grounded claims with `EV_*` chips, and the Evidence Inspector | `363b7d364f20f710a24037162544f6a90cd3d37147c4dbfa39708d9b716b76c8` |
| `03-derived-claim.png` | The derived claim from `rules.py` (`ewallet_monthly_limit`), its premises, and the `EV_CALC_*` evidence it cites | `11156ea69be2b0e5eada63d150c30ff3f99d0084043dfa048f7717b24fd4ad6b` |
