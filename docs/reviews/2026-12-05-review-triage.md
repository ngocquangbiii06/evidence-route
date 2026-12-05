# Triage: Codex review round 1 (findings in `tmp/review/codex-findings.md`)

This is review–fix round 1 of 2. Round 2, the Codex re-audit, only confirms that the P0/P1 items marked "fix" are gone.

Every "fix" row already has a failing test committed, so a fix is done when its test passes and the full check is green:

```powershell
$env:TEMP = "$env:LOCALAPPDATA\Temp"; $env:TMP = "$env:LOCALAPPDATA\Temp"; .\.venv\Scripts\python.exe -m ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe -m pytest -q
```

Never open `eval/private/`.

| ID | Decision | Where | Failing test(s) | Status |
|---|---|---|---|---|
| R01 | Fix. Offline replay must compute the same key as `AnthropicLLMClient` (shared cache params, no `temperature` for anthropic). | `llm.py` `build_default_llm_client`, `ReplayLLMClient`; `anthropic_llm.py` | `test_anthropic_llm.py::test_offline_replay_client_reads_claude_recordings` | done |
| R02 | Fix. Add CLI `--replay-dir` / `--record-replay`. A locked **live** run requires an isolated, empty replay dir (`_require_isolated_replay_dir`). Policy, to state in the README: within one run, identical requests (e.g. M and K decomposer calls with the same agents) share one recorded reply. | `eval/runner.py` | `test_eval_runner.py::test_locked_live_run_requires_an_isolated_empty_replay_dir`, `::test_parse_args_accepts_replay_dir_and_record_flags`; round 2: `::test_locked_live_replay_policy_requires_recording_and_an_empty_dir` | done (round 2 fix) |
| R03 | Fix. `_validate_injected_llm_client_for_locked_test(client, mode=...)` rejects `ReplayLLMClient` when mode is live. | `eval/runner.py` | `test_eval_runner.py::test_locked_live_run_rejects_injected_replay_only_client`; round 2: `::test_locked_live_run_rejects_wrapped_replay_only_client` | done (round 2 fix) |
| R04 | Fix. Downgraded to P2 in practice, since the model never sees the key, but it is cheap: drop mapping keys that contain a secret. | `llm.py` `scrub_replay_payload` | `test_anthropic_llm.py::test_replay_scrub_drops_mapping_keys_that_contain_a_secret` | done |
| R05 | **Accepted as a README Limitation (user, 2026-12-05).** Binding the ratio rule to the clause it answers needs clause-level parsing. The selector in `engine.py` `_select_segment_bi_result` is shared by M, S and K, so the comparison stays fair. Document it as a README Limitation. | `engine.py` | none | limitation |
| R06 | Fix. Reject conflicting alias values: a dimension both nested and top-level with different values, or `start` and `start_date` that differ. Equal duplicates are fine. | `decomposer.py` `_canonicalize_bi_args` | `test_router_decomposer.py::test_decomposer_rejects_conflicting_bi_arg_spellings`, `::test_decomposer_accepts_duplicate_bi_spellings_with_equal_values` | done |
| R07 | Fix. `describe_dataset` with scope args (dimension, dates or filters) is rejected so the fallback aggregate is restored; `metric_id` alone is allowed. | `decomposer.py` `_canonicalize_bi_args` | `::test_decomposer_rejects_scoped_describe_dataset_and_restores_aggregate` | done |
| R08 | Fix. Persist raw assistant content blocks (thinking + tool_use) in the replay payload as `{"response": ..., "anthropic_content": [...]}` and restore them on a cache hit. `_deserialize_llm_response` already reads `payload["response"]`. | `anthropic_llm.py` `complete`, `_to_llm_response` | `test_anthropic_llm.py::test_cached_tool_turn_restores_thinking_blocks_on_a_fresh_client` | done |
| R09 | Deferred to the backlog (P2 in practice). Only Pydantic schemas (`ExecutionPlan`, `RouteDecision`) are passed from `src/`. | none | none | backlog |
| R10 | Fix. Forward `max_tokens` and `params["effort"]` to `AnthropicLLMClient`; never put `temperature` in anthropic params. `repr` shows model/effort/max_tokens, and the CLI summary prints the client `repr`. README states that Claude rejects sampling params. | `llm.py`, `eval/runner.py`, `anthropic_llm.py` | `test_anthropic_llm.py::test_locked_factory_forwards_effort_and_max_tokens_without_temperature` | done |
| R11 | Fix. A payment method that sits in the same clause as an uncertainty marker ("không biết / không rõ / không nhớ / không chắc / whether / not sure / do not know") or in an "A hay B" alternative is not a premise. Clause boundaries are `, . ; ? !`. | `decomposer.py` `_extract_payment_method` | `::test_extract_premises_ignores_uncertain_payment_method`, `::test_extract_premises_keeps_asserted_payment_method_next_to_a_question`; round 2: `::test_extract_premises_treats_khong_biet_about_the_method_as_unknown`, `::test_extract_premises_keeps_method_when_khong_biet_softens_another_question` | done (round 2 fix) |
| R12 | Fix. A derived claim needs a **result-bearing** `EV_CALC` (`value is not None`); the premise item alone is not enough. Apply this in both the verifier and the grader. | `verifier.py` `_validate_claim`; `eval/grade.py` (~line 1440) | `test_verifier_rules.py::test_premise_only_calc_citation_does_not_ground_a_derived_claim` | done |
| R13 | Fix. A tool message without `tool_call_id` raises `LLMClientError` before any request is sent. | `anthropic_llm.py` `_convert_messages` | `test_anthropic_llm.py::test_tool_message_without_call_id_is_rejected` | done |
| R14 | Skip, backlog. The project does not use prompt caching, so there are no 1-hour cache writes. | none | none | backlog |
| R15 | Fix. UI premise regex becomes `^([a-z_]+)=(.+) \[([a-z_]+)\]$`. | `api/static/index.html` | `test_verifier_rules.py::test_trace_ui_premise_pattern_accepts_multiword_values` | done |

After all fixes, re-run the live dev eval (about $0.03) to check for regressions against run 2, where M, S and K scored 39/40, 38/40 and 39/40:

```powershell
$env:LLM_MODEL = "claude-haiku-5-5"; uv run --env-file .env python -m eval.runner --mode live --replay-dir tmp/replay-live-dev --record-replay --output-json tmp/live/dev_run3.json --output-md tmp/live/dev_run3.md
```

Run 2 per-case rows for comparison are in `tmp/live/dev_run2.rows.jsonl`; the JSON report is `tmp/live/dev_run2.json`. Never read `.env`; `uv --env-file` loads it.

## Round 1 result (2026-12-05)

- All "fix" rows are done.
- Full check: `ruff format --check`, `ruff check` and `pytest` (401 passed). Two old grade fixtures now carry the calc values real rules emit, as R12 requires.
- Offline CI eval is unchanged: M 40/40, S 26/40, K 40/40.
- Live dev run 3 through the CLI (`--replay-dir tmp/replay-live-dev --record-replay`) matches run 2: M 39/40, S 38/40, K 39/40, with 0 new API calls.
- Offline replay of those recordings, with no key and no network, reproduces exactly the same numbers. That confirms R01 end to end.
- Next: Codex re-audit round 2 confirms only R01–R04 and R06–R13 (except R09). R05 is a README Limitation, not a code change.

## Round 2 result (2026-12-05)

The Codex re-audit (`tmp/review/codex-reaudit-2.md`, at `2392edd`) passed 9 of 12 items and found no new P0. R02, R03 and R11 failed. This was the last review–fix round allowed, so Claude fixed the three items directly, each with a failing test first:

- **R02:** a locked live run now also requires `--record-replay`, so identical M and K requests share one saved reply. The empty-dir check also covers a `replay_store` passed to `run_evaluation`, through its `base_dir`.
- **R03:** the validator unwraps `.inner` (for example `_CountingLLMClient`) before rejecting a replay-only client on a live run.
- **R11:** "không biết" or "liệu" earlier in the method's clause makes the method unknown unless that clause is itself a question, either ending in `?` or with a "không"/"chưa" tail. So "Tôi không biết liệu mình đã trả bằng thẻ." gives no premise, while "Không biết hóa đơn r0001 trả bằng ví điện tử có vượt hạn mức tháng không?" keeps `e_wallet`.

Results:

- Full check: `ruff format --check`, `ruff check`, and `pytest` with 406 passed.
- Offline dev eval unchanged: M 40/40, S 26/40, K 40/40.
- `extract_premises` gives identical output on all 40 dev queries before and after the change.

**These round-2 fixes have not been independently re-audited.** The Playbook stops after round 2, so the user decides whether to go ahead with the freeze and the locked run.

## README Limitation to carry into W4-Final (R05)

The `receipt_to_segment_revenue_ratio` rule picks its BI aggregate by preference: a filtered sub-annual result first, then a full-year one. It does not bind the aggregate to the clause that asks for the ratio. So when one query asks for a ratio against one scope and separately asks for a figure in another scope, the rule can use the wrong denominator. Codex's synthetic repro gives 3.61% instead of 0.08%. M, S and K share this rule, so the M-vs-S comparison stays fair, but absolute task success on such queries is affected.
