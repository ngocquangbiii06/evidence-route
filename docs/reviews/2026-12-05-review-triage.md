# Triage: Codex review round 1 (findings in `tmp/review/codex-findings.md`)

This is review–fix round 1 of 2. Round 2, the Codex re-audit, only confirms that the P0/P1 items marked "fix" are gone.

Every "fix" row already has a failing test committed, so a fix is done when its test passes and the full check is green:

```powershell
$env:TEMP = "$env:LOCALAPPDATA\Temp"; $env:TMP = "$env:LOCALAPPDATA\Temp"; .\.venv\Scripts\python.exe -m ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe -m pytest -q
```

Never open `eval/private/`.

| ID | Decision | Where | Failing test(s) | Status |
|---|---|---|---|---|
| R01 | Fix. Offline replay must compute the same key as `AnthropicLLMClient` (shared cache params, no `temperature` for anthropic). | `llm.py` `build_default_llm_client`, `ReplayLLMClient`; `anthropic_llm.py` | `test_anthropic_llm.py::test_offline_replay_client_reads_claude_recordings` | todo |
| R02 | Fix. Add CLI `--replay-dir` / `--record-replay`. A locked **live** run requires an isolated, empty replay dir (`_require_isolated_replay_dir`). Policy, to state in the README: within one run, identical requests (e.g. M and K decomposer calls with the same agents) share one recorded reply. | `eval/runner.py` | `test_eval_runner.py::test_locked_live_run_requires_an_isolated_empty_replay_dir`, `::test_parse_args_accepts_replay_dir_and_record_flags` | todo |
| R03 | Fix. `_validate_injected_llm_client_for_locked_test(client, mode=...)` rejects `ReplayLLMClient` when mode is live. | `eval/runner.py` | `test_eval_runner.py::test_locked_live_run_rejects_injected_replay_only_client` | todo |
| R04 | Fix. Downgraded to P2 in practice, since the model never sees the key, but it is cheap: drop mapping keys that contain a secret. | `llm.py` `scrub_replay_payload` | `test_anthropic_llm.py::test_replay_scrub_drops_mapping_keys_that_contain_a_secret` | todo |
| R05 | **Deferred (Complexity Gate, user decides).** Binding the ratio rule to the clause it answers needs clause-level parsing. The selector in `engine.py` `_select_segment_bi_result` is shared by M, S and K, so the comparison stays fair. Document it as a README Limitation. | `engine.py` | none | ask user |
| R06 | Fix. Reject conflicting alias values: a dimension both nested and top-level with different values, or `start` and `start_date` that differ. Equal duplicates are fine. | `decomposer.py` `_canonicalize_bi_args` | `test_router_decomposer.py::test_decomposer_rejects_conflicting_bi_arg_spellings`, `::test_decomposer_accepts_duplicate_bi_spellings_with_equal_values` | todo |
| R07 | Fix. `describe_dataset` with scope args (dimension, dates or filters) is rejected so the fallback aggregate is restored; `metric_id` alone is allowed. | `decomposer.py` `_canonicalize_bi_args` | `::test_decomposer_rejects_scoped_describe_dataset_and_restores_aggregate` | todo |
| R08 | Fix. Persist raw assistant content blocks (thinking + tool_use) in the replay payload as `{"response": ..., "anthropic_content": [...]}` and restore them on a cache hit. `_deserialize_llm_response` already reads `payload["response"]`. | `anthropic_llm.py` `complete`, `_to_llm_response` | `test_anthropic_llm.py::test_cached_tool_turn_restores_thinking_blocks_on_a_fresh_client` | todo |
| R09 | Deferred to the backlog (P2 in practice). Only Pydantic schemas (`ExecutionPlan`, `RouteDecision`) are passed from `src/`. | none | none | backlog |
| R10 | Fix. Forward `max_tokens` and `params["effort"]` to `AnthropicLLMClient`; never put `temperature` in anthropic params. `repr` shows model/effort/max_tokens, and the CLI summary prints the client `repr`. README states that Claude rejects sampling params. | `llm.py`, `eval/runner.py`, `anthropic_llm.py` | `test_anthropic_llm.py::test_locked_factory_forwards_effort_and_max_tokens_without_temperature` | todo |
| R11 | Fix. A payment method that sits in the same clause as an uncertainty marker ("không biết / không rõ / không nhớ / không chắc / whether / not sure / do not know") or in an "A hay B" alternative is not a premise. Clause boundaries are `, . ; ? !`. | `decomposer.py` `_extract_payment_method` | `::test_extract_premises_ignores_uncertain_payment_method`, `::test_extract_premises_keeps_asserted_payment_method_next_to_a_question` | todo |
| R12 | Fix. A derived claim needs a **result-bearing** `EV_CALC` (`value is not None`); the premise item alone is not enough. Apply this in both the verifier and the grader. | `verifier.py` `_validate_claim`; `eval/grade.py` (~line 1440) | `test_verifier_rules.py::test_premise_only_calc_citation_does_not_ground_a_derived_claim` | todo |
| R13 | Fix. A tool message without `tool_call_id` raises `LLMClientError` before any request is sent. | `anthropic_llm.py` `_convert_messages` | `test_anthropic_llm.py::test_tool_message_without_call_id_is_rejected` | todo |
| R14 | Skip, backlog. The project does not use prompt caching, so there are no 1-hour cache writes. | none | none | backlog |
| R15 | Fix. UI premise regex becomes `^([a-z_]+)=(.+) \[([a-z_]+)\]$`. | `api/static/index.html` | `test_verifier_rules.py::test_trace_ui_premise_pattern_accepts_multiword_values` | todo |

After all fixes, re-run the live dev eval (about $0.03) to check for regressions against run 2, where M, S and K scored 39/40, 38/40 and 39/40:

```powershell
$env:LLM_MODEL = "claude-haiku-5-5"; uv run --env-file .env python -m eval.runner --mode live --replay-dir tmp/replay-live-dev --record-replay --output-json tmp/live/dev_run3.json --output-md tmp/live/dev_run3.md
```

Run 2 per-case rows for comparison are in `tmp/live/dev_run2.rows.jsonl`; the JSON report is `tmp/live/dev_run2.json`. Never read `.env`; `uv --env-file` loads it.
