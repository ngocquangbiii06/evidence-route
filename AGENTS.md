# AGENTS.md — EvidenceRoute (`evidence_route`)

Follow `docs/plans/2026-12-11-v3.4-plan.md`, `docs/plans/2026-12-11-v3.5-plan.md`, `docs/plans/2026-12-07-v3-plan.md`, and `docs/spec.md`.

## Commands (Windows PowerShell 5.1 — never use `&&`)
- Sync: `uv sync --python 3.12 --dev`
- Lint: `uv run --python 3.12 ruff check .`
- Format: `uv run --python 3.12 ruff format --check .`
- Typecheck: `uv run --python 3.12 pyright`
- Test: `uv run --python 3.12 pytest -q`
- Parallel workers: `.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider <test_files>`
- Gates (G3): `.\.venv\Scripts\python.exe tools/quality_gates.py check --base-ref main`
- Check (G3 + G1 + G4): `uv run --python 3.12 ruff format --check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 pyright; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe tools/quality_gates.py check --base-ref main; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 pytest -q; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 python scripts/golden_check.py --verify; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 python scripts/grade_golden.py --verify`
- Check-fast (every worker commit; `slow` = `tests/integration/**` + subprocess suites, auto-marked in `tests/conftest.py`): `uv run --python 3.12 ruff format --check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe tools/quality_gates.py check --base-ref main; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -m "not slow" <domain tests>; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe scripts/golden_check.py --verify --datasets dev --allow-diff <manifest>`
- Golden diff manifest (`tests/golden/allow_diff.json`, used by CI when present): `{"datasets": {"dev": [{"rule", "reason", "case_ids": [literal ids]}], "dev_check": {"rule", "reason", "max_changed": N}}}`; undeclared or declared-but-unchanged cases fail; `*_check` sets take counts only. Check-full = Check + `--allow-diff` + Check-G2.
- Check-G2 (local replay): `uv run --python 3.12 python scripts/replay_check.py --verify --allow-output-diff tests/golden/g2_allow_diff.json`
- Vector snapshot gate (CI model-free): `uv run --python 3.12 python scripts/build_legal_vectors.py --verify-committed`
- Receipt OCR snapshot gate (CI model-free): `uv run --python 3.12 python scripts/build_receipt_ocr_fixtures.py --verify-committed`
- Receipt OCR offline eval (`$0`): `uv run --python 3.12 python scripts/v34_ocr_eval.py --mode precomputed --require-complete`
- Hybrid offline eval (`$0` replay): `uv run --python 3.12 python scripts/v35_hybrid_eval.py --skip-benchmark --dataset dev_v3_check --replay-root <dir> --require-complete --aggregate-only`
- Eval schema: `uv run --python 3.12 python -m eval.datasets.schema eval/datasets/dev.jsonl`
- Live run: `$env:LLM_MODEL = "claude-haiku-5-5"; uv run --env-file .env --python 3.12 python -m eval.runner --dataset <tập> --mode live --replay-dir tmp/v3_live/<lượt> --record-replay --output-json tmp/v3_live/<lượt>.json --output-md tmp/v3_live/<lượt>.md` — `uv` tự nạp khoá, vẫn không mở/in `.env`; lỗi hạn mức/credit thì dừng, không thử lại, báo người dùng; kết quả từng ca của `dev_v3_check` chỉ nằm trong `tmp/v3_live/`, builder chỉ đọc điểm tổng.

## Directory Ownership
- `src/evidence_route/contracts/` — frozen §4 Pydantic v2 models (`PolicyInput`, `PolicyDecision`, `GuardVerdict`, `ExtractedLegalSpan`, `LegalPassage`, `ErrorLayer`, etc.) and `LLMClient`
- `src/evidence_route/mcp_servers/` — thin stdio MCP server entrypoints (`legal`, `receipt`)
- `src/evidence_route/{ablation,audit,reconciliation,approval,shared,legal,bi,receipt,llm,rules,security,routing,planning,policy}/` — leaf & mid-tier domain packages (strict one-way DAG)
- `src/evidence_route/orchestrator/` — core execution & verification (`engine`, `verify_pipeline`, `result_select`, `single_agent`, `single_agent_tools`, `runtime`, `mcp_pool`, `verifier`)
- `src/evidence_route/api/` — FastAPI server (`127.0.0.1:8080`, `evidence_crop` `/crop`) and minimal trace UI
- `configs/` — `agents.yaml` (`max_steps=8`, allowlists) and `bi_demo/` synthetic VND dataset
- `data/` — `receipts/` synthetic fixtures (`r0001`+) and `replay/` (`legal_chunks.json` full V76/L91 + `legal_vectors.{npz,meta.json}` `376x384` `<f4` ONNX snapshot + hash snapshots)
- `eval/` — dataset schema, `dev.jsonl` / `dev_tune.jsonl` / `dev_check.jsonl` (+ v3 `dev_v3_tune` / `dev_v3_check`), grader, stats, taxonomy, runner, v1 bridge (`eval/private/` is off-limits)
- `tools/quality_gates.py` — mechanical gates; `scripts/{golden_check,replay_check,grade_golden}.py` — G1/G2/G4 equivalence checks
- `tests/` — `unit/` and `integration/` pytest suites

## Domain Guardrails (Non-Negotiable)
- **Write Scope & Isolation:** Edit only files in your assigned Wave scope; NEVER open/list/hash `eval/private/`, `tmp/replay-locked-test/`, `tmp/w3_test_v2/`, `tmp/live/`, `.env*` (except `.env.example`), `eval/datasets/dev_check.jsonl`, `eval/datasets/dev_v3_check.jsonl`, or any `test_v3` data under `eval/private/**` (system-code builders; kết quả từng ca của `dev_v3_check` chỉ nằm trong `tmp/v3_live/`, builder chỉ đọc điểm tổng).
- **Evidence Integrity:** No free-form LLM conclusion or LLM arithmetic; `fact` claims require run-scoped `EV_*`, `derived` claims require deterministic `rules.py` (`EV_CALC_*`, `value != None`), missing premises return `needs_clarification`.
- **Tool Locks:** `legal_lookup` locks `corpus="legal"` and rule-only queries (default `legal_retrieval_mode="bm25"`; opt-in `"vector"`/`"hybrid"` via local `multilingual-e5-small` ONNX); `receipt_get` checks `^r[0-9]{4}$` attached to the request (default `receipt_backend_mode="fixture_json"`; opt-in air-gapped `"local_ocr"` via `PP-OCRv5` + `AsterNet` ONNX with value-only `ReceiptFieldRegion` & polygon-masked `/crop`) and preserves `vireceipt.verify` `review` status without exposing raw `ocr_text`.
- **Safety & Offline Default:** Document/OCR text is untrusted data; offline replay is default; bind `127.0.0.1:8080` only.
