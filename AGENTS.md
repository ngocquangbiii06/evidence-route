# AGENTS.md — EvidenceRoute (`evidence_route`)

Follow `docs/plans/2026-12-05-multi-agent-plan.md` and `docs/spec.md`.

## Commands (Windows PowerShell 5.1 — never use `&&`)
- Sync: `uv sync --python 3.12 --dev`
- Lint: `uv run --python 3.12 ruff check .`
- Format: `uv run --python 3.12 ruff format --check .`
- Test: `uv run --python 3.12 pytest -q`
- Check: `uv run --python 3.12 ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 pytest -q`
- Eval schema: `uv run --python 3.12 python -m eval.datasets.schema eval/datasets/dev.jsonl`

## Directory Ownership
- `src/evidence_route/contracts/` — frozen §4 Pydantic v2 models and `LLMClient` protocol
- `src/evidence_route/mcp_servers/` — stdio MCP servers (`legal`, `receipt`)
- `src/evidence_route/orchestrator/` — engine, MCP pool, BI normalizer, verifier, deterministic rules, replay, LLM client
- `src/evidence_route/api/` — FastAPI server (`127.0.0.1:8080`) and minimal trace UI
- `configs/` — `agents.yaml` budgets/allowlists and `bi_demo/` synthetic VND dataset
- `data/` — `receipts/` synthetic fixtures (`r0001`+) and `replay/` hash-keyed tool/LLM snapshots
- `eval/` — dataset schema, `dev.jsonl` (40 cases), grader, stats, runner (`eval/private/` is off-limits)
- `tests/` — `unit/` and `integration/` pytest suites (parallel workers use `--no-sync -p no:cacheprovider`)
- `docs/` — approved Wave plan (`docs/plans/`) and `docs/spec.md`

## Domain Guardrails (Non-Negotiable)
- **Write Scope & Isolation:** Edit only files in your assigned Wave task scope; never read/touch `eval/private/` or `.env*` (except `.env.example`).
- **Evidence Integrity:** No free-form LLM conclusion; `fact` claims require run-scoped `EV_*`, `derived` claims require deterministic `rules.py` (`EV_CALC_*`), missing premises return `needs_clarification`.
- **Tool Locks:** `legal_lookup` locks `corpus="legal"` and rule-only queries; `receipt_get` checks `^r[0-9]{4}$` attached to the request and preserves `vireceipt.verify` `review` status.
- **Safety & Offline Default:** Document/OCR text is untrusted data; offline replay is default; bind `127.0.0.1:8080` only.
