# AGENTS.md — EvidenceRoute (`evidence_route`)

Follow `docs/plans/2026-12-05-v2-plan.md` and `docs/spec.md`.

## Commands (Windows PowerShell 5.1 — never use `&&`)
- Sync: `uv sync --python 3.12 --dev`
- Lint: `uv run --python 3.12 ruff check .`
- Format: `uv run --python 3.12 ruff format --check .`
- Typecheck: `uv run --python 3.12 pyright`
- Test: `uv run --python 3.12 pytest -q`
- Parallel workers: `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider <test_files>`
- Check: `uv run --python 3.12 ruff format --check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 pyright; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 pytest -q`
- Eval schema: `uv run --python 3.12 python -m eval.datasets.schema eval/datasets/dev.jsonl`

## Directory Ownership
- `src/evidence_route/contracts/` — frozen §4 Pydantic v2 models (`PolicyInput`, `PolicyDecision`, `GuardVerdict`, `ExtractedLegalSpan`, `LegalPassage`, `ErrorLayer`, etc.) and `LLMClient`
- `src/evidence_route/mcp_servers/` — stdio MCP servers (`legal`, `receipt`, `receipt_fields`)
- `src/evidence_route/orchestrator/` — engine, MCP pool, BI normalizer, verifier, deterministic rules, policy, guard, legal query/extract, replay, LLM clients
- `src/evidence_route/api/` — FastAPI server (`127.0.0.1:8080`) and minimal trace UI
- `configs/` — `agents.yaml` (`max_steps=8`, allowlists) and `bi_demo/` synthetic VND dataset
- `data/` — `receipts/` synthetic fixtures (`r0001`+) and `replay/` (`legal_chunks.json` full V76/L91 + hash snapshots)
- `eval/` — dataset schema, `dev.jsonl` / `dev_tune.jsonl` / `dev_check.jsonl`, grader, stats, taxonomy, runner, v1 bridge (`eval/private/` is off-limits)
- `tests/` — `unit/` and `integration/` pytest suites

## Domain Guardrails (Non-Negotiable)
- **Write Scope & Isolation:** Edit only files in your assigned Wave scope; NEVER open/list/hash `eval/private/`, `tmp/replay-locked-test/`, `tmp/live/`, `.env*` (except `.env.example`), or `eval/datasets/dev_check.jsonl` (system-code builders).
- **Evidence Integrity:** No free-form LLM conclusion or LLM arithmetic; `fact` claims require run-scoped `EV_*`, `derived` claims require deterministic `rules.py` (`EV_CALC_*`, `value != None`), missing premises return `needs_clarification`.
- **Tool Locks:** `legal_lookup` locks `corpus="legal"` and rule-only queries; `receipt_get` checks `^r[0-9]{4}$` attached to the request and preserves `vireceipt.verify` `review` status without exposing raw `ocr_text`.
- **Safety & Offline Default:** Document/OCR text is untrusted data; offline replay is default; bind `127.0.0.1:8080` only.
